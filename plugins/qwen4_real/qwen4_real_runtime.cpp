#include "qwen4_real_runtime.hpp"
#include "../hip_a2/hip_a2_api.h"
#include "../hip_fused/hip_fused_api.h"
#include "a2_avx2_kernels.hpp"
#include "bpe_tokenizer.hpp"
#include "navisalt/hardware_probe.hpp"
#include "navisalt/plugin_abi.h"
#include "qwen4_weights.hpp"
#include <chrono>
#include <cmath>
#include <filesystem>
#include <hip/hip_runtime_api.h>
#include <immintrin.h>
#include <numeric>
#include <random>

extern "C" const NavisaltPluginDesc *navisalt_plugin_register();
namespace navisalt::qwen4 {
namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
void require(bool ok, const std::string &msg) {
    if (!ok)
        throw std::runtime_error(msg);
}
void check(int status) {
    if (status)
        throw std::runtime_error("HIP error " + std::to_string(status));
}
constexpr int D = 2048, H = 4 * D, V = 248320;
constexpr size_t bytes(int r, int c) { return a2::a2_matrix_bytes(r, c, a2::kA28lTileBytes); }
float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
float silu(float x) { return x * sigmoid(x); }
const float *fp(const TensorRef &t) {
    require(t.ggml_type == 0 && t.valid(), "Expected F32 " + t.name);
    return reinterpret_cast<const float *>(t.ptr);
}
float dot(const float *x, const float *y, int n) {
    float sum = 0;
#pragma omp simd reduction(+ : sum)
    for (int i = 0; i < n; i++)
        sum += x[i] * y[i];
    return sum;
}
void norm(const float *x, const float *w, float *y, int n, float eps) {
    float scale = 1.0 / std::sqrt(double(dot(x, x, n)) / n + eps);
    for (int i = 0; i < n; i++)
        y[i] = x[i] * scale * w[i];
}
void combine(float *r, const float *y, const float *inj) {
    for (int c = 0; c < 4; c++) {
        float g = 2 * sigmoid(inj[c]);
        for (int i = 0; i < D; i++)
            r[c * D + i] += g * y[i];
    }
}
size_t free_vram() {
    size_t avail, total;
    check(hipMemGetInfo(&avail, &total));
    // HIP can report only this process's allocations. Include desktop usage.
    char pci[32]{};
    check(hipDeviceGetPCIBusId(pci, sizeof pci, 0));
    std::string dir = std::string("/sys/bus/pci/devices/") + pci + "/";
    size_t used;
    if (std::ifstream(dir + "mem_info_vram_used") >> used)
        avail = std::min(avail, total - std::min(total, used));
    return avail;
}
struct Gpu {
    NavisaltHipA2Ctx *ctx = nullptr;
    NavisaltHipFusedCtx *fused = nullptr;
    std::vector<void *> device, pinned;
    float *x, *y;
    // Pack small matrices together to avoid per-allocation VRAM rounding.
    uint8_t *cursor = nullptr;
    size_t remaining = 0;
    ~Gpu() {
        if (fused)
            navisalt_hip_fused_destroy(fused);
        if (ctx)
            navisalt_hip_a2_destroy(ctx);
        for (auto p : device)
            (void)hipFree(p);
        for (auto p : pinned)
            (void)hipHostFree(p);
    }
    template <class T> T *alloc(size_t n, const T *src = nullptr) {
        void *p = nullptr;
        size_t bytes = (n * sizeof(T) + 255) & ~size_t(255);
        constexpr size_t chunk = 64u << 20;
        if (bytes > chunk / 2) {
            check(hipMalloc(&p, bytes));
            device.push_back(p);
        } else {
            if (bytes > remaining) {
                check(hipMalloc(&p, chunk));
                device.push_back(p);
                cursor = static_cast<uint8_t *>(p);
                remaining = chunk;
            }
            p = cursor;
            cursor += bytes;
            remaining -= bytes;
        }
        if (src)
            check(navisalt_hip_a2_h2d(ctx, p, src, n * sizeof(T)));
        return static_cast<T *>(p);
    }
    uint8_t *q8(const TensorRef &t, int rows, int cols) {
        require(t.ggml_type == 8 && t.byte_size == size_t(rows) * cols / 32 * 34, "Expected Q8_0 " + t.name);
        return alloc(t.byte_size, t.ptr);
    }
    void put(const float *in, int n) { check(navisalt_hip_a2_h2d(ctx, x, in, n * sizeof(float))); }
    void get(float *out, int n) { check(navisalt_hip_a2_d2h(ctx, out, y, n * sizeof(float))); }
    void gemv(const uint8_t *w, const float *in, float *out, int rows, int cols) {
        put(in, cols);
        check(navisalt_hip_a2_q8_0_gemv_async(ctx, w, x, y, rows, cols));
        get(out, rows);
    }
    void dense(const uint8_t *w, const float *in, float *out, int rows, int cols, const float *scale,
               uint64_t seed) {
        float a[4096];
        for (int i = 0; i < cols; i++)
            a[i] = in[i] * scale[i];
        put(a, cols);
        check(navisalt_hip_a2_8l_gemv_async(ctx, w, x, y, rows, cols, seed, 1));
        get(out, rows);
    }
};
struct HC {
    const float *weight;
    uint8_t *down, *up;
};
struct KV {
    int8_t k[512], v[512];
    float ks[2], vs[2];
};
struct Layer {
    SmoothScalesOut scales, *gpu_scales;
    HC attn, ffn;
    uint8_t *in, *out, *shared, *router, *ba = nullptr, *experts = nullptr, *overflow = nullptr;
    int rank[256];
    std::vector<float> conv;
    std::vector<uint16_t> state;
    std::vector<KV> kv;
    float raw_keys[4][128];
    std::vector<std::array<uint16_t, 128>> pooled;
};
} // namespace
struct Qwen4RealRuntime::Impl {
    RealRunConfig cfg;
    Qwen4WeightManifest m;
    BpeTokenizer tokenizer;
    Gpu gpu;
    Layer layers[40];
    HC head;
    uint8_t *lm, *key, *value;
    uint32_t *sign = nullptr, *candidates = nullptr;
    int32_t *ids;
    float *weights;
    float residual[H], mixed[D], ple_filter[4 * H], ple_history[9 * H];
    int resident = 0;
    const NavisaltQuantVTable *quant =
        static_cast<const NavisaltQuantVTable *>(navisalt_plugin_register()->vtable);
    explicit Impl(const RealRunConfig &config) : cfg(config) {
        require(cfg.max_seq > 0 && cfg.threads > 0 && cfg.threads <= 256 && cfg.vram_reserve_mib >= 0,
                "Invalid sequence, thread or VRAM limits");
        std::string err;
        if (!m.open(cfg.model_dir, &err) || !tokenizer.open(m.gguf_path, &err))
            throw std::runtime_error(err);
        require(m.n_layers == 40 && m.hidden_dim == D && m.vocab_size == V && m.token_embd.ggml_type == 8 &&
                    m.token_embd.byte_size == size_t(V) * D / 32 * 34 && m.ple_config.ple_layer == 1 &&
                    m.ple_config.ngram_size == 3 && m.ple_config.conv_kernel == 4 &&
                    m.ple_config.n_heads == 16 && m.engram_head_dim == 128 && m.engram.direct_io(),
                "Unsupported model or Engram configuration");
        check(navisalt_hip_a2_create(&gpu.ctx));
        gpu.x = gpu.alloc<float>(H);
        gpu.y = gpu.alloc<float>(V);
        ids = gpu.alloc<int32_t>(9);
        weights = gpu.alloc<float>(9);
        lm = gpu.q8(m.output, V, D);
        head = {fp(m.output_hc_norm), gpu.q8(m.output_hc_down, 256, H), gpu.q8(m.output_hc_up, H, 256)};
        if (cfg.use_sieve_lm_head) {
            check(navisalt_hip_fused_create(&gpu.fused, 1));
            sign = gpu.alloc<uint32_t>(V * D / 32);
            candidates = gpu.alloc<uint32_t>(1025);
            check(navisalt_lm_head_pack_1bit(gpu.fused, lm, sign, V, D));
            check(navisalt_hip_fused_sync(gpu.fused));
        }
        size_t stride = 0;
        for (int i = 0; i < 40; i++) {
            auto &l = layers[i];
            auto &t = m.layers[i];
            require(m.read_smooth_scales(i, &l.scales), "Missing smooth scales");
            l.gpu_scales = gpu.alloc(1, &l.scales);
            l.attn = {fp(t.hc_attn_norm), gpu.q8(t.hc_attn_down_inj, 260, H), gpu.q8(t.hc_attn_up, H, 256)};
            l.ffn = {fp(t.hc_ffn_norm), gpu.q8(t.hc_ffn_down_inj, 260, H), gpu.q8(t.hc_ffn_up, H, 256)};
            if (t.is_ple) {
                key = gpu.q8(t.ple_key, H, D);
                value = gpu.q8(t.ple_value, D, D);
                require(t.ple_conv1d.ggml_type == 30 &&
                            !quant->dequant_row_f32(NAVISALT_DTYPE_BF16, t.ple_conv1d.ptr, ple_filter, 4 * H),
                        "Bad PLE filter");
            }
            if (!t.is_full_attn)
                l.ba = gpu.q8(t.ssm_ba, 64, D);
            int rows = t.is_full_attn ? 9216 : 12288;
            size_t size = bytes(rows, D) + bytes(D, 4096) + a2::kExpertA28lBytes;
            require(size <= m.cache.file_size() && t.dense_cache_off <= m.cache.file_size() - size,
                    "Truncated dense cache");
            l.in = gpu.alloc(size, m.cache.dense_layer_ptr(i));
            l.out = l.in + bytes(rows, D);
            l.shared = l.out + bytes(D, 4096);
            // Match the reference's blockwise F32 router conversion.
            std::vector<uint8_t> packed(256 * D / 32 * 34);
            const float *r = fp(t.router);
            for (int b = 0; b < 256 * D / 32; b++, r += 32) {
                float peak = 0;
                for (int j = 0; j < 32; j++)
                    peak = std::max(peak, std::abs(r[j]));
                uint16_t scale = _cvtss_sh(peak > 1e-12f ? peak / 127 : 1, 0);
                memcpy(&packed[b * 34], &scale, 2);
                float inv = peak > 1e-12f ? 127 / peak : 0;
                for (int j = 0; j < 32; j++)
                    packed[b * 34 + 2 + j] = uint8_t(std::lrintf(r[j] * inv));
            }
            l.router = gpu.alloc(packed.size(), packed.data());
            auto order = m.cache.hot_order(i);
            require(order && t.exp_bytes == (t.exp_fmt ? a2::kExpertA28lBytes : a2::kExpertH25Bytes),
                    "Bad expert cache");
            std::fill_n(l.rank, 256, -1);
            for (int j = 0; j < 256; j++) {
                require(order[j] < 256 && l.rank[order[j]] == -1, "Invalid expert order");
                l.rank[order[j]] = j;
            }
            stride += t.exp_bytes;
        }
        size_t available = free_vram(), reserve = size_t(cfg.vram_reserve_mib) << 20;
        require(available > reserve, "Insufficient VRAM for reserve");
        resident = std::min<size_t>(256, (available - reserve) / stride);
        // Budget whole 2 MiB GPU pages per expert pool.
        while (resident > 0) {
            size_t cost = 0;
            constexpr size_t page = 2u << 20;
            for (auto &t : m.layers)
                cost += (resident * t.exp_bytes + page - 1) / page * page;
            if (cost <= available - reserve)
                break;
            --resident;
        }
        preload();
    }
    void preload() {
        int fd = open(m.cache_path.c_str(), O_RDONLY);
        require(fd >= 0, "Cannot open expert cache");
        struct FileGuard {
            int handle;
            ~FileGuard() { close(handle); }
        } guard{fd};
        std::vector<uint8_t> buf;
        for (int i = 0; i < 40; i++) {
            auto &l = layers[i];
            auto &t = m.layers[i];
            size_t n = t.exp_bytes * resident, rest = t.exp_bytes * (256 - resident);
            buf.resize(n);
            auto read = [&](void *dst, size_t len, size_t off) {
                require(pread(fd, dst, len, t.exp_layer_off + off) == ssize_t(len), "Expert read failed");
            };
            if (n) {
                read(buf.data(), n, 0);
                l.experts = gpu.alloc(n, buf.data());
            }
            if (rest) {
                void *p = nullptr;
                check(hipHostMalloc(&p, rest, hipHostMallocDefault));
                gpu.pinned.push_back(p);
                l.overflow = static_cast<uint8_t *>(p);
                read(p, rest, n);
            }
            posix_fadvise(fd, t.exp_layer_off, n + rest, POSIX_FADV_DONTNEED);
        }
    }
    void mix(const HC &hc, float *inj) {
        float xn[H], lo[260], gate[H];
        for (int c = 0; c < H; c += D)
            norm(residual + c, hc.weight + c, xn + c, D, m.rms_eps);
        gpu.gemv(hc.down, xn, lo, inj ? 260 : 256, H);
        if (inj)
            for (int c = 0; c < 4; c++)
                inj[c] = lo[256 + c] * .25f;
        for (int i = 0; i < 256; i++)
            lo[i] = silu(lo[i] * .25f);
        gpu.gemv(hc.up, lo, gate, H, 256);
        std::fill_n(mixed, D, 0.f);
        for (int j = 0; j < H; j++)
            mixed[j % D] += .25f * xn[j] * sigmoid(gate[j]);
    }
    void ple(const LayerWeightManifest &t, const int32_t *history, int pos) {
        int32_t rows[16];
        ple_hash_rows(m.ple_config, history, pos, rows);
        float emb[D], k[H], v[D], q[D], gated[D], z[D];
        require(m.engram.gather_rows_f32(rows, 16, emb), "Engram gather failed");
        gpu.gemv(key, emb, k, H, D);
        gpu.gemv(value, emb, v, D, D);
        for (int c = 0; c < H; c += D) {
            norm(k + c, fp(t.ple_norm_key) + c, k + c, D, m.rms_eps);
            norm(residual + c, fp(t.ple_norm_query) + c, q, D, m.rms_eps);
            double sum = 0;
            for (int j = 0; j < D; j++)
                sum += double(k[c + j]) * q[j];
            float s = float(sum) / std::sqrt(float(D));
            float g = sigmoid(s == 0 ? 0 : std::copysign(std::sqrt(std::max(std::abs(s), 1e-6f)), s));
            for (int j = 0; j < D; j++)
                gated[j] = g * v[j];
            norm(gated, fp(t.ple_norm_conv) + c, z, D, m.rms_eps);
            // Kernel 4, dilation 3. The current ring slot holds t-9.
            for (int j = 0; j < D; j++) {
                int ch = c + j;
                auto w = ple_filter + 4 * ch;
                float a = z[j] * w[3];
                for (int tap = 0; tap < 3; tap++)
                    a += ple_history[((pos + 3 * tap) % 9) * H + ch] * w[tap];
                ple_history[(pos % 9) * H + ch] = z[j];
                residual[ch] += gated[j] + silu(a);
            }
        }
    }
    void delta(Layer &l, const LayerWeightManifest &t, float *p, float *out) {
        float ba[64];
        gpu.gemv(l.ba, mixed, ba, 64, D);
        auto w = fp(t.ssm_conv1d);
        for (int i = 0; i < H; i++) {
            float *s = l.conv.data() + 3 * i;
            float a = s[0] * w[i * 4] + s[1] * w[i * 4 + 1] + s[2] * w[i * 4 + 2] + p[i] * w[i * 4 + 3];
            s[0] = s[1];
            s[1] = s[2];
            s[2] = p[i];
            p[i] = silu(a);
        }
        for (int i = 0; i < 4096; i += 128) {
            double sum = m.rms_eps;
            for (int j = 0; j < 128; j++)
                sum += p[i + j] * p[i + j];
            float scale = (i < D ? 1.f / std::sqrt(128.f) : 1.f) / float(std::sqrt(sum));
            for (int j = 0; j < 128; j++)
                p[i + j] *= scale;
        }
        const float *bias = fp(t.ssm_dt_bias), *a = fp(t.ssm_a), *weight = fp(t.ssm_norm);
#pragma omp parallel for num_threads(cfg.threads)
        for (int h = 0; h < 32; h++) {
            auto q = p + (h % 16) * 128, k = q + D, v = p + 4096 + h * 128, z = p + 8192 + h * 128;
            float beta = sigmoid(ba[h]), alpha = ba[h + 32] + bias[h];
            float decay = std::exp(a[h] * (alpha > 20 ? alpha : std::log1p(std::exp(alpha))));
            auto y = out + h * 128;
            for (int r = 0; r < 128; r++) {
                auto row = l.state.data() + (h * 128 + r) * 128;
                alignas(32) float tmp[128];
                for (int i = 0; i < 128; i += 8) {
                    auto old = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(row + i)));
                    _mm256_store_ps(tmp + i, _mm256_mul_ps(old, _mm256_set1_ps(decay)));
                }
                float update = beta * (v[r] - dot(tmp, k, 128));
                for (int i = 0; i < 128; i += 8) {
                    auto next = _mm256_fmadd_ps(_mm256_set1_ps(update), _mm256_loadu_ps(k + i),
                                                _mm256_load_ps(tmp + i));
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(row + i), _mm256_cvtps_ph(next, 0));
                    _mm256_store_ps(tmp + i, next);
                }
                y[r] = dot(tmp, q, 128);
            }
            norm(y, weight, y, 128, m.rms_eps);
            for (int i = 0; i < 128; i++)
                y[i] *= sigmoid(z[i]);
        }
    }
    void rope(float *x, int pos) {
        for (int i = 0; i < 32; i++) {
            double ang = pos / std::pow(double(m.rope_theta), double(i) / 32);
            float cs = std::cos(ang), sn = std::sin(ang), a = x[i], b = x[i + 32];
            x[i] = a * cs - b * sn;
            x[i + 32] = a * sn + b * cs;
        }
    }
    static float pack(const float *x, int8_t *y) {
        float peak = 0;
        for (int i = 0; i < 256; i++)
            peak = std::max(peak, std::abs(x[i]));
        float scale = _cvtsh_ss(_cvtss_sh(peak / 127, 0));
        float inv = scale ? 1.f / scale : 0;
        for (int i = 0; i < 256; i++)
            y[i] = std::clamp(std::lrintf(x[i] * inv), -127L, 127L);
        return scale;
    }
    // Beyond the dense window QSA scores complete four-token blocks.
    // Keep the best 512 in causal order, followed by the unpooled tail.
    std::vector<int> select(Layer &l, const LayerWeightManifest &t, int pos) {
        auto project = [&](const TensorRef &w, float *out, int rows) {
            require(w.ggml_type == 30 && w.byte_size == size_t(rows) * D * 2 &&
                        !quant->gemv_f32(NAVISALT_DTYPE_BF16, w.ptr, mixed, out, rows, D, cfg.threads),
                    "Invalid QSA indexer");
        };
        project(t.idx_k_proj, l.raw_keys[pos % 4], 128);
        if (pos % 4 == 3) {
            float k[128]{};
            for (auto &row : l.raw_keys)
                for (int i = 0; i < 128; i++)
                    k[i] += .25f * row[i];
            norm(k, fp(t.idx_k_norm), k, 128, m.rms_eps);
            rope(k, pos - 3);
            auto &pooled = l.pooled.emplace_back();
            for (int i = 0; i < 128; i++)
                pooled[i] = _cvtss_sh(k[i], 0);
        }
        if (pos < 2048)
            return {};
        float q[512];
        project(t.idx_q_proj, q, 512);
        for (int i = 0; i < 512; i += 128) {
            norm(q + i, fp(t.idx_q_norm), q + i, 128, m.rms_eps);
            rope(q + i, pos);
        }
        std::vector<std::pair<float, int>> blocks;
        for (int b = 0; b < int(l.pooled.size()); b++) {
            float k[128], score = 0;
            for (int i = 0; i < 128; i++)
                k[i] = _cvtsh_ss(l.pooled[b][i]);
            for (int i = 0; i < 512; i += 128)
                score += std::max(0.f, dot(q + i, k, 128));
            blocks.emplace_back(score / std::sqrt(128.f), b);
        }
        std::partial_sort(blocks.begin(), blocks.begin() + 512, blocks.end(),
                          [](auto a, auto b) { return a.first > b.first; });
        blocks.resize(512);
        std::sort(blocks.begin(), blocks.end(), [](auto a, auto b) { return a.second < b.second; });
        std::vector<int> positions;
        positions.reserve(2051);
        for (auto b : blocks)
            for (int i = 0; i < 4; i++)
                positions.push_back(4 * b.second + i);
        for (int j = (pos + 1) / 4 * 4; j <= pos; j++)
            positions.push_back(j);
        return positions;
    }
    void qsa(Layer &l, const LayerWeightManifest &t, float *p, float *out, int pos) {
        auto &kv = l.kv[pos];
        for (int h = 0; h < 2; h++) {
            float *k = p + H + h * 256;
            norm(k, fp(t.attn_k_norm), k, 256, m.rms_eps);
            rope(k, pos);
            kv.ks[h] = pack(k, kv.k + h * 256);
            kv.vs[h] = pack(k + 512, kv.v + h * 256);
        }
        auto qw = fp(t.attn_q_norm);
        std::vector<int> positions;
        if (cfg.max_seq > 2048)
            positions = select(l, t, pos);
        int count = positions.empty() ? pos + 1 : int(positions.size());
#pragma omp parallel for num_threads(cfg.threads)
        for (int h = 0; h < 16; h++) {
            int group = h / 8;
            float *q = p + 512 * h, *y = out + 256 * h;
            norm(q, qw, q, 256, m.rms_eps);
            rope(q, pos);
            float scores[2051];
            if (!positions.empty()) {
                float peak = 0;
                for (int i = 0; i < 256; i++)
                    peak = std::max(peak, std::abs(q[i]));
                if (peak > 1e-12f)
                    for (int i = 0; i < 256; i++)
                        q[i] = std::nearbyint(q[i] * (127.f / peak)) * (peak / 127.f);
            }
            for (int j = 0; j < count; j++) {
                const auto &slot = l.kv[positions.empty() ? j : positions[j]];
                auto k = slot.k + group * 256;
                float sum = 0;
#pragma omp simd reduction(+ : sum)
                for (int d = 0; d < 256; d++)
                    sum += q[d] * k[d];
                scores[j] = sum * slot.ks[group] / 16;
            }
            float peak = *std::max_element(scores, scores + count), mass = 0;
            for (int j = 0; j < count; j++)
                mass += scores[j] = std::exp(scores[j] - peak);
            std::fill_n(y, 256, 0.f);
            for (int j = 0; j < count; j++) {
                const auto &slot = l.kv[positions.empty() ? j : positions[j]];
                float a = scores[j] / mass * slot.vs[group];
                for (int d = 0; d < 256; d++)
                    y[d] += a * slot.v[group * 256 + d];
            }
            for (int d = 0; d < 256; d++)
                y[d] *= sigmoid(q[256 + d]);
        }
    }
    int moe(Layer &l, const LayerWeightManifest &t, float *out) {
        float logits[256];
        gpu.gemv(l.router, mixed, logits, 256, D);
        float peak = *std::max_element(logits, logits + 256), mass = 0;
        std::pair<float, int> route[256];
        for (auto &x : logits)
            mass += x = std::exp(x - peak);
        for (int j = 0; j < 256; j++)
            route[j] = {logits[j] / mass, j};
        std::partial_sort(route, route + 8, route + 256, [](auto a, auto b) { return a.first > b.first; });
        mass = 0;
        for (int j = 0; j < 8; j++)
            mass += route[j].first;
        int32_t slots[9]{};
        float prob[9]{};
        int hot = 0, cold = 0;
        for (int j = 0; j < 8; j++) {
            int rank = l.rank[route[j].second];
            int index = rank < resident ? hot++ : 7 - cold++;
            slots[index] = rank;
            prob[index] = route[j].first / mass;
        }
        prob[8] = sigmoid(dot(fp(t.shexp_gate_w), mixed, D));
        // Router GEMV leaves mixed on device. Slot 8 dispatches the shared A2-8L expert.
        check(navisalt_hip_a2_h2d(gpu.ctx, ids, slots, sizeof slots));
        check(navisalt_hip_a2_h2d(gpu.ctx, weights, prob, sizeof prob));
        auto s = l.gpu_scales;
        auto seed = a2::layer_seed(t.layer, 2);
        check(navisalt_hip_a2_moe_topk_async(gpu.ctx, gpu.x, s->inv_s_moe, s->inv_s_shexp_dn, l.shared,
                                             a2::kExpertA28lBytes, 1, ids + 8, weights + 8, gpu.y, 1, seed,
                                             seed, seed + 1));
        if (hot)
            check(navisalt_hip_a2_moe_topk_async(gpu.ctx, gpu.x, s->inv_s_moe, s->inv_s_exp_dn, l.experts,
                                                 t.exp_bytes, t.exp_fmt, ids, weights, gpu.y + D, hot, seed,
                                                 seed, seed + 2));
        float cpu[8][D], result[2 * D];
#pragma omp parallel for if (cold > 1) num_threads(std::max(1, std::min(cfg.threads, cold)))
        for (int j = hot; j < 8; j++)
            a2::moe_expert_swiglu_a2(l.overflow + (slots[j] - resident) * t.exp_bytes, t.exp_fmt, mixed,
                                     l.scales.inv_s_moe, l.scales.inv_s_exp_dn, cpu[j], seed, seed, seed + 2);
        gpu.get(result, hot ? 2 * D : D);
        for (int i = 0; i < D; i++)
            out[i] = result[i] + (hot ? result[D + i] : 0);
        for (int j = hot; j < 8; j++)
            for (int i = 0; i < D; i++)
                out[i] += prob[j] * cpu[j][i];
        return cold;
    }
    void step(const int32_t *history, int pos, RealRunStats &stats) {
        auto row = m.token_embd.ptr + size_t(history[pos]) * (D / 32 * 34);
        require(!quant->dequant_row_f32(NAVISALT_DTYPE_Q8_0, row, residual, D), "Bad embedding");
        for (int j = D; j < H; j += D)
            std::copy_n(residual, D, residual + j);
        float projections[12288], context[4096], out[D], inj[4];
        for (int i = 0; i < 40; i++) {
            auto &l = layers[i];
            auto &t = m.layers[i];
            if (t.is_ple) {
                auto start = Clock::now();
                ple(t, history, pos);
                stats.ple_ms += elapsed(start);
            }
            auto start = Clock::now();
            mix(l.attn, inj);
            gpu.dense(l.in, mixed, projections, t.is_full_attn ? 9216 : 12288, D, l.scales.inv_s_attn,
                      a2::layer_seed(i, 0));
            if (t.is_full_attn)
                qsa(l, t, projections, context, pos);
            else
                delta(l, t, projections, context);
            gpu.dense(l.out, context, out, D, 4096, l.scales.inv_s_out, a2::layer_seed(i, 1));
            combine(residual, out, inj);
            (t.is_full_attn ? stats.qsa_ms : stats.hc_dn_ms) += elapsed(start);
            start = Clock::now();
            mix(l.ffn, inj);
            stats.cpu_overflow_hits += moe(l, t, out);
            combine(residual, out, inj);
            stats.moe_ms += elapsed(start);
        }
    }
    std::vector<float> scores;
    std::mt19937 rng{std::random_device{}()};
    int predict(float temp) {
        // output_hc_norm is part of the final mixer, not a second output RMSNorm.
        mix(head, nullptr);
        uint32_t selected[1024];
        if (sign) {
            gpu.put(mixed, D);
            check(navisalt_lm_head_sieve_q8_0_async(gpu.fused, gpu.x, sign, lm, candidates, gpu.y, ids,
                                                    gpu.y + 1024, V, D, 1024));
            check(navisalt_hip_memcpy_d2h(gpu.fused, selected, candidates, sizeof selected));
            check(navisalt_hip_memcpy_d2h(gpu.fused, scores.data(), gpu.y, 1024 * sizeof(float)));
        } else
            gpu.gemv(lm, mixed, scores.data(), V, D);
        auto best = std::max_element(scores.begin(), scores.end());
        float peak = *best;
        require(std::isfinite(peak), "Nonfinite logits");
        int id = best - scores.begin();
        if (temp > 0) {
            for (float &x : scores)
                x = std::exp((x - peak) / temp);
            id = std::discrete_distribution<int>(scores.begin(), scores.end())(rng);
        }
        return sign ? int(selected[id]) : id;
    }
};
Qwen4RealRuntime::Qwen4RealRuntime(const RealRunConfig &cfg) : impl(std::make_unique<Impl>(cfg)) {}
Qwen4RealRuntime::~Qwen4RealRuntime() = default;
void Qwen4RealRuntime::generate(const std::string &prompt, int count, float temp, bool raw, std::string *out,
                                RealRunStats *stats, bool stream) {
    auto &r = *impl;
    require(count > 0 && temp >= 0 && std::isfinite(temp), "Invalid generation parameters");
    auto tokens =
        r.tokenizer.encode(raw ? prompt
                               : "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n" +
                                     (r.cfg.no_think ? "<think>\n\n</think>\n\n" : "<think>"));
    require(!tokens.empty() && tokens.size() + count - 1 <= size_t(r.cfg.max_seq),
            "Empty input or sequence exceeds max_seq");
    if (out)
        out->clear();
    int end = r.tokenizer.token_to_id.at("<|im_end|>"), eot = r.tokenizer.token_to_id.at("<|endoftext|>");
    std::fill_n(r.ple_history, 9 * H, 0.f);
    for (int i = 0; i < 40; i++) {
        auto &l = r.layers[i];
        if (r.m.layers[i].is_full_attn) {
            l.kv.resize(tokens.size() + count - 1);
            l.pooled.clear();
        } else {
            l.conv.assign(3 * H, 0);
            l.state.assign(32 * 128 * 128, 0);
        }
    }
    r.scores.resize(r.sign ? 1024 : V);
    RealRunStats s, pre;
    s.vram_experts_per_layer = r.resident;
    s.prefill_tokens = tokens.size();
    auto start = Clock::now();
    for (int i = 0; i < s.prefill_tokens; i++)
        r.step(tokens.data(), i, pre);
    int next = r.predict(temp);
    s.prefill_ms = elapsed(start);
    s.prefill_tok_s = 1000 * s.prefill_tokens / s.prefill_ms;
    for (int i = 0; i < count; i++) {
        if (next == end || next == eot || next == r.tokenizer.eos_id)
            break;
        auto piece = r.tokenizer.decode_token(next);
        if (out)
            *out += piece;
        if (stream) {
            fwrite(piece.data(), 1, piece.size(), stdout);
            fflush(stdout);
        }
        if (i + 1 == count)
            break;
        tokens.push_back(next);
        start = Clock::now();
        r.step(tokens.data(), tokens.size() - 1, s);
        auto head = Clock::now();
        next = r.predict(temp);
        s.lm_head_ms += elapsed(head);
        s.decode_ms += elapsed(start);
        s.decode_tokens++;
    }
    if (s.decode_tokens)
        s.decode_tok_s = 1000 * s.decode_tokens / s.decode_ms;
    auto mem = probe_process_mem();
    s.vm_rss_kb = mem.vm_rss_kb;
    s.vm_swap_kb = mem.vm_swap_kb;
    s.eviction_readable = read_amd_evicted_vram_kib(&s.amd_evicted_vram_kib);
    for (auto &e : std::filesystem::directory_iterator("/proc/self/fdinfo")) {
        std::ifstream f(e.path());
        std::string line;
        while (std::getline(f, line)) {
            unsigned long v;
            if (sscanf(line.c_str(), "amd-evicted-vram: %lu", &v) == 1) {
                s.eviction_readable = true;
                s.amd_evicted_vram_kib = std::max(s.amd_evicted_vram_kib, v);
            }
        }
    }
    if (stats)
        *stats = s;
}
} // namespace navisalt::qwen4
