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
#include <algorithm>
#include <array>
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
constexpr size_t bytes(int r, int c) {
    return a2::a2_matrix_bytes(r, c, a2::kA28lTileBytes);
}
float sigmoid(float x) {
    return 1.f / (1.f + std::exp(-x));
}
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
    hipStream_t stream{};
    // Start, attention and MoE per layer, one PLE, final LM head.
    std::array<hipEvent_t, 1 + 2 * 40 + 1 + 1> events{};
    float *upload(const TensorRef &t, size_t n) {
        require(t.byte_size == n * sizeof(float), "Wrong size " + t.name);
        return alloc(n, fp(t));
    }
    // Pack small matrices together to avoid per-allocation VRAM rounding.
    uint8_t *cursor = nullptr;
    size_t remaining = 0;
    ~Gpu() {
        for (auto e : events)
            if (e)
                (void)hipEventDestroy(e);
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
};
struct Layer {
    SmoothScalesOut *gpu_scales;
    A2Mixer attn, ffn;
    A2Delta delta{};
    A2Experts moe{};
    uint8_t *in, *out;
    A2KV *cache = nullptr;
    float *qn = nullptr, *kn = nullptr;
    std::vector<A2KV> kv;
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
    A2Mixer head;
    A2Ple ple{};
    uint8_t *lm;
    uint32_t *sign = nullptr, *candidates = nullptr;
    int32_t *ids;
    static constexpr int B = NAVISALT_A2_BATCH;
    float *residual, *inj, *projections, *context, *emb;
    float mixed[D]; // CPU sparse indexer for long contexts
    std::vector<float> staging = std::vector<float>(B * H);
    bool sparse = false;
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
        require(std::count_if(m.layers.begin(), m.layers.end(), [](const auto &t) { return t.is_ple; }) ==
                        1 &&
                    m.layers[1].is_ple,
                "Expected one PLE at layer one");
        check(navisalt_hip_a2_create(&gpu.ctx));
        gpu.stream = static_cast<hipStream_t>(navisalt_a2_stream(gpu.ctx));
        for (auto &e : gpu.events)
            check(hipEventCreate(&e));
        gpu.x = gpu.alloc<float>(B * D);
        gpu.y = gpu.alloc<float>(V);
        residual = gpu.alloc<float>(B * H);
        inj = gpu.alloc<float>(B * 4);
        projections = gpu.alloc<float>(B * 12288);
        context = gpu.alloc<float>(B * 4096);
        emb = gpu.alloc<float>(B * D);
        ids = gpu.alloc<int32_t>(1);
        lm = gpu.q8(m.output, V, D);
        head = {gpu.upload(m.output_hc_norm, H), gpu.q8(m.output_hc_down, 256, H),
                gpu.q8(m.output_hc_up, H, 256)};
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
            SmoothScalesOut scales;
            require(m.read_smooth_scales(i, &scales), "Missing smooth scales");
            l.gpu_scales = gpu.alloc(1, &scales);
            l.attn = {gpu.upload(t.hc_attn_norm, H), gpu.q8(t.hc_attn_down_inj, 260, H),
                      gpu.q8(t.hc_attn_up, H, 256)};
            l.ffn = {gpu.upload(t.hc_ffn_norm, H), gpu.q8(t.hc_ffn_down_inj, 260, H),
                     gpu.q8(t.hc_ffn_up, H, 256)};
            if (t.is_ple) {
                float ple_filter[4 * H];
                ple.key = gpu.q8(t.ple_key, H, D);
                ple.value = gpu.q8(t.ple_value, D, D);
                require(t.ple_conv1d.ggml_type == 30 &&
                            !quant->dequant_row_f32(NAVISALT_DTYPE_BF16, t.ple_conv1d.ptr, ple_filter, 4 * H),
                        "Bad PLE filter");
                ple.filter = gpu.alloc(4 * H, ple_filter);
                ple.history = gpu.alloc<float>(9 * H);
                ple.kn = gpu.upload(t.ple_norm_key, H);
                ple.qn = gpu.upload(t.ple_norm_query, H);
                ple.cn = gpu.upload(t.ple_norm_conv, H);
            }
            if (!t.is_full_attn) {
                l.delta = {gpu.q8(t.ssm_ba, 64, D),
                           gpu.upload(t.ssm_conv1d, 4 * H),
                           gpu.upload(t.ssm_dt_bias, 32),
                           gpu.upload(t.ssm_a, 32),
                           gpu.upload(t.ssm_norm, 128),
                           gpu.alloc<float>(3 * H),
                           gpu.alloc<uint16_t>(32 * 128 * 128)};
            } else {
                l.cache = gpu.alloc<A2KV>(std::min(cfg.max_seq, 2048));
                l.qn = gpu.upload(t.attn_q_norm, 256);
                l.kn = gpu.upload(t.attn_k_norm, 256);
            }
            int rows = t.is_full_attn ? 9216 : 12288;
            size_t size = bytes(rows, D) + bytes(D, 4096) + a2::kExpertA28lBytes;
            require(size <= m.cache.file_size() && t.dense_cache_off <= m.cache.file_size() - size,
                    "Truncated dense cache");
            l.in = gpu.alloc(size, m.cache.dense_layer_ptr(i));
            l.out = l.in + bytes(rows, D);
            l.moe.shared = l.out + bytes(D, 4096);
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
            l.moe.router = gpu.alloc(packed.size(), packed.data());
            auto order = m.cache.hot_order(i);
            require(order && t.exp_bytes == (t.exp_fmt ? a2::kExpertA28lBytes : a2::kExpertH25Bytes),
                    "Bad expert cache");
            int rank[256];
            std::fill_n(rank, 256, -1);
            for (int j = 0; j < 256; j++) {
                require(order[j] < 256 && rank[order[j]] == -1, "Invalid expert order");
                rank[order[j]] = j;
            }
            l.moe.rank = gpu.alloc(256, rank);
            l.moe.gate = gpu.upload(t.shexp_gate_w, D);
            l.moe.inv = l.gpu_scales->inv_s_moe;
            l.moe.shared_dn = l.gpu_scales->inv_s_shexp_dn;
            l.moe.expert_dn = l.gpu_scales->inv_s_exp_dn;
            l.moe.fmt = t.exp_fmt;
            l.moe.stride = t.exp_bytes;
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
            l.moe.resident = resident;
            buf.resize(n);
            auto read = [&](void *dst, size_t len, size_t off) {
                require(pread(fd, dst, len, t.exp_layer_off + off) == ssize_t(len), "Expert read failed");
            };
            if (n) {
                read(buf.data(), n, 0);
                l.moe.hot = gpu.alloc(n, buf.data());
            }
            if (rest) {
                // Let the GPU fetch selected cold tiles over PCIe without a
                // host routing barrier. No experts run on CPU in this path.
                void *p = nullptr;
                check(hipHostMalloc(&p, rest, hipHostMallocMapped));
                gpu.pinned.push_back(p);
                void *mapped = nullptr;
                check(hipHostGetDevicePointer(&mapped, p, 0));
                l.moe.cold = static_cast<uint8_t *>(mapped);
                read(p, rest, n);
            }
            posix_fadvise(fd, t.exp_layer_off, n + rest, POSIX_FADV_DONTNEED);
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
    void step(const int32_t *history, int pos, int n, bool profile) {
        auto input = staging.data();
        for (int b = 0; b < n; b++) {
            auto row = m.token_embd.ptr + size_t(history[pos + b]) * (D / 32 * 34);
            float *x = input + b * H;
            require(!quant->dequant_row_f32(NAVISALT_DTYPE_Q8_0, row, x, D), "Bad embedding");
            for (int j = D; j < H; j += D)
                std::copy_n(x, D, x + j);
        }
        auto c = gpu.ctx;
        check(navisalt_hip_a2_h2d(c, residual, input, n * H * sizeof(float)));
        int event = 0;
        auto mark = [&] {
            if (profile)
                check(hipEventRecord(gpu.events[event++], gpu.stream));
        };
        mark();
        for (int i = 0; i < 40; i++) {
            auto &l = layers[i];
            auto &t = m.layers[i];
            if (t.is_ple) {
                // Gather while layer zero is in flight.
                for (int b = 0; b < n; b++) {
                    int32_t rows[16];
                    ple_hash_rows(m.ple_config, history, pos + b, rows);
                    require(m.engram.gather_rows_f32(rows, 16, input + b * D), "Engram gather failed");
                }
                check(navisalt_hip_a2_h2d(c, emb, input, n * D * sizeof(float)));
                check(navisalt_a2_ple(c, ple, emb, residual, m.rms_eps, pos, n));
                mark();
            }
            check(navisalt_a2_mix(c, l.attn, residual, gpu.x, inj, m.rms_eps, n));
            check(navisalt_a2_dense(c, l.in, gpu.x, projections, t.is_full_attn ? 9216 : 12288, D,
                                    l.gpu_scales->inv_s_attn, a2::layer_seed(i, 0), n));
            if (!t.is_full_attn)
                check(navisalt_a2_delta(c, l.delta, gpu.x, projections, context, m.rms_eps, n));
            else if (!sparse)
                check(navisalt_a2_attention(c, l.cache, l.qn, l.kn, projections, context, m.rms_eps,
                                            m.rope_theta, pos, n));
            else {
                float p[9216], out[4096];
                for (int b = 0; b < n; b++) {
                    check(navisalt_hip_a2_d2h(c, mixed, gpu.x + b * D, sizeof mixed));
                    check(navisalt_hip_a2_d2h(c, p, projections + b * 9216, sizeof p));
                    qsa(l, t, p, out, pos + b);
                    check(navisalt_hip_a2_h2d(c, context + b * 4096, out, sizeof out));
                }
            }
            check(navisalt_a2_dense(c, l.out, context, gpu.y, D, 4096, l.gpu_scales->inv_s_out,
                                    a2::layer_seed(i, 1), n));
            check(navisalt_a2_combine(c, residual, gpu.y, inj, n));
            mark();
            check(navisalt_a2_mix(c, l.ffn, residual, gpu.x, inj, m.rms_eps, n));
            check(navisalt_a2_moe(c, l.moe, gpu.x, residual, inj, a2::layer_seed(i, 2), n));
            mark();
        }
    }
    void timings(RealRunStats &stats) {
        int index = 0;
        auto interval = [&] {
            float ms;
            check(hipEventElapsedTime(&ms, gpu.events[index], gpu.events[index + 1]));
            index++;
            return ms;
        };
        for (auto &t : m.layers) {
            if (t.is_ple)
                stats.ple_ms += interval();
            (t.is_full_attn ? stats.qsa_ms : stats.hc_dn_ms) += interval();
            stats.moe_ms += interval();
        }
        stats.lm_head_ms += interval();
    }
    std::vector<float> scores;
    std::mt19937 rng{std::random_device{}()};
    int predict(float temp, int last, bool profile) {
        // output_hc_norm is part of the final mixer, not a second output RMSNorm.
        check(navisalt_a2_mix(gpu.ctx, head, residual + last * H, gpu.x, nullptr, m.rms_eps, 1));
        uint32_t selected[1024];
        if (sign) {
            check(navisalt_hip_a2_sync(gpu.ctx));
            check(navisalt_lm_head_sieve_q8_0_async(gpu.fused, gpu.x, sign, lm, candidates, gpu.y, ids,
                                                    gpu.y + 1024, V, D, 1024));
            check(navisalt_hip_memcpy_d2h(gpu.fused, selected, candidates, sizeof selected));
            check(navisalt_hip_memcpy_d2h(gpu.fused, scores.data(), gpu.y, 1024 * sizeof(float)));
            if (profile)
                check(hipEventRecord(gpu.events.back(), gpu.stream));
            check(navisalt_hip_a2_sync(gpu.ctx));
        } else {
            check(navisalt_hip_a2_q8_0_gemv_async(gpu.ctx, lm, gpu.x, gpu.y, V, D));
            if (!temp)
                check(navisalt_a2_argmax(gpu.ctx, gpu.y, ids));
            if (profile)
                check(hipEventRecord(gpu.events.back(), gpu.stream));
            if (!temp) {
                int id;
                check(navisalt_hip_a2_d2h(gpu.ctx, &id, ids, sizeof id));
                require(id >= 0 && id < V, "Invalid best token");
                return id;
            }
            check(navisalt_hip_a2_d2h(gpu.ctx, scores.data(), gpu.y, V * sizeof(float)));
        }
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
Qwen4RealRuntime::Qwen4RealRuntime(const RealRunConfig &cfg) : impl(std::make_unique<Impl>(cfg)) {
}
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
    r.sparse = tokens.size() + count - 1 > 2048;
    check(hipMemsetAsync(r.ple.history, 0, 9 * H * sizeof(float), r.gpu.stream));
    for (int i = 0; i < 40; i++) {
        auto &l = r.layers[i];
        if (r.m.layers[i].is_full_attn) {
            if (r.sparse)
                l.kv.resize(tokens.size() + count - 1);
            l.pooled.clear();
        } else {
            check(hipMemsetAsync(l.delta.conv, 0, 3 * H * sizeof(float), r.gpu.stream));
            check(hipMemsetAsync(l.delta.state, 0, 32 * 128 * 128 * sizeof(uint16_t), r.gpu.stream));
        }
    }
    r.scores.resize(r.sign ? 1024 : (temp > 0 ? V : 0));
    RealRunStats s;
    s.vram_experts_per_layer = r.resident;
    s.prefill_tokens = tokens.size();
    auto start = Clock::now();
    for (int i = 0; i < s.prefill_tokens; i += Impl::B)
        r.step(tokens.data(), i, std::min(Impl::B, s.prefill_tokens - i), false);
    int next = r.predict(temp, (s.prefill_tokens - 1) % Impl::B, false);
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
        r.step(tokens.data(), tokens.size() - 1, 1, true);
        next = r.predict(temp, 0, true);
        r.timings(s);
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
