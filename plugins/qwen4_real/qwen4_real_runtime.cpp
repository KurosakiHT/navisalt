#include "../speculation/mtp_speculator.hpp"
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
    A2Index index{};
};
struct DraftCache {
    std::vector<A2KV> kv;
    // Retain the incomplete previous block across a rejected K=3 chain.
    float raw_keys[8][128];
    std::vector<std::array<uint16_t, 128>> pooled;
};
// The draft head shares the trunk embedding and LM head. All other weights
// remain in host memory. A routed expert is three equal-sized Q8 matrices.
struct Mtp {
    static constexpr int width = 512;
    static constexpr size_t matrix_bytes = width * D / 32 * 34;
    struct Slot {
        int id = -1;
        uint64_t age = 0;
        std::vector<uint8_t> bytes;
    };
    std::array<Slot, 128> pool;
    uint64_t clock = 0;
    int fd = -1;
    std::array<uint64_t, 3> offsets;
    LayerWeightManifest t;
    DraftCache cache{};
    TensorRef hn, en, eh, head_norm, head_down, head_up;
    float hidden[H], mixed[D];
    std::vector<float> logits = std::vector<float>(V);
    int threads, base = 0;
    float eps;
    explicit Mtp(const Qwen4WeightManifest &model, int nt) : threads(nt), eps(model.rms_eps) {
        auto get = [&](std::string name, size_t elements, unsigned type = 8) {
            name = "blk.40." + name + ".weight";
            for (auto &w : model.gguf.tensors())
                if (w.name == name) {
                    size_t size = type == 8 ? elements / 32 * 34 : elements * (type == 30 ? 2 : 4);
                    auto ptr = model.gguf.tensor_data(w);
                    require(w.ggml_type == type && size == w.byte_size && ptr, "Invalid " + name);
                    return TensorRef{name, type, w.dims, model.gguf.data_offset() + w.offset, size, ptr};
                }
            throw std::runtime_error("Missing " + name);
        };
        hn = get("nextn.hnorm", H, 0);
        en = get("nextn.enorm", D, 0);
        eh = get("nextn.eh_proj", 2 * D * D);
        head_norm = get("nextn.hc_head_norm", H, 0);
        head_down = get("nextn.hc_head_down", 256 * H);
        head_up = get("nextn.hc_head_up", H * 256);
        t.hc_attn_norm = get("hc_attn_norm", H, 0);
        t.hc_attn_down_inj = get("hc_attn_down_inject", 260 * H);
        t.hc_attn_up = get("hc_attn_up", H * 256);
        t.hc_ffn_norm = get("hc_ffn_norm", H, 0);
        t.hc_ffn_down_inj = get("hc_ffn_down_inject", 260 * H);
        t.hc_ffn_up = get("hc_ffn_up", H * 256);
        t.attn_q = get("attn_q", H * D);
        t.attn_k = get("attn_k", 512 * D);
        t.attn_v = get("attn_v", 512 * D);
        t.attn_o = get("attn_output", D * 4096);
        t.attn_k_norm = get("attn_k_norm", 256, 0);
        t.attn_q_norm = get("attn_q_norm", 256, 0);
        t.idx_k_proj = get("indexer.k_proj", 128 * D, 30);
        t.idx_q_proj = get("indexer.q_proj", 512 * D, 30);
        t.idx_k_norm = get("indexer.k_norm", 128, 0);
        t.idx_q_norm = get("indexer.q_norm", 128, 0);
        t.router = get("ffn_gate_inp", 256 * D, 0);
        t.shexp_gate_w = get("ffn_gate_inp_shexp", D, 0);
        t.sh_g = get("ffn_gate_shexp", width * D);
        t.sh_u = get("ffn_up_shexp", width * D);
        t.sh_d = get("ffn_down_shexp", width * D);
        int j = 0;
        for (auto name : {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"})
            offsets[j++] = get(name, 256 * width * D).abs_offset;
        fd = open(model.gguf_path.c_str(), O_RDONLY | O_CLOEXEC);
        require(fd >= 0, "Cannot open MTP experts");
        posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
    }
    ~Mtp() {
        if (fd >= 0)
            close(fd);
    }
    const uint8_t *expert(int id) {
        auto slot = pool.data();
        for (auto &s : pool) {
            if (s.id == id) {
                s.age = ++clock;
                return s.bytes.data();
            }
            if (s.age < slot->age)
                slot = &s;
        }
        slot->id = -1;
        slot->bytes.resize(3 * matrix_bytes);
        for (int j = 0; j < 3; j++) {
            size_t off = offsets[j] + id * matrix_bytes;
            require(pread(fd, slot->bytes.data() + j * matrix_bytes, matrix_bytes, off) ==
                        ssize_t(matrix_bytes),
                    "MTP expert read failed");
            posix_fadvise(fd, off, matrix_bytes, POSIX_FADV_DONTNEED);
        }
        slot->id = id;
        slot->age = ++clock;
        return slot->bytes.data();
    }
    void gemv(const uint8_t *w, const float *x, float *y, int rows, int cols) const {
#pragma omp parallel for num_threads(threads) schedule(static)
        for (int r = 0; r < rows; r++) {
            auto p = w + size_t(r) * (cols / 32) * 34;
            __m256 acc = _mm256_setzero_ps();
            for (int j = 0; j < cols; j += 32, p += 34) {
                uint16_t scale;
                memcpy(&scale, p, 2);
                __m256 block = _mm256_setzero_ps();
                for (int k = 0; k < 32; k += 8) {
                    auto q =
                        _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p + 2 + k)));
                    block = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q), _mm256_loadu_ps(x + j + k), block);
                }
                acc = _mm256_fmadd_ps(block, _mm256_set1_ps(_cvtsh_ss(scale)), acc);
            }
            auto v = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
            v = _mm_hadd_ps(v, v);
            y[r] = _mm_cvtss_f32(_mm_hadd_ps(v, v));
        }
    }
    void mix(const TensorRef &weight, const TensorRef &down, const TensorRef &up, float *inject) {
        float x[H], low[260], gate[H];
        for (int c = 0; c < H; c += D)
            norm(hidden + c, fp(weight) + c, x + c, D, eps);
        gemv(down.ptr, x, low, inject ? 260 : 256, H);
        for (int j = 0; j < 256; j++) {
            float a = .25f * low[j];
            low[j] = a * sigmoid(a);
        }
        if (inject)
            for (int j = 0; j < 4; j++)
                inject[j] = 2 * sigmoid(.25f * low[256 + j]);
        gemv(up.ptr, low, gate, H, 256);
        std::fill_n(mixed, D, 0.f);
        for (int j = 0; j < H; j++)
            mixed[j % D] += .25f * x[j] * sigmoid(gate[j]);
    }
    void combine(const float *value, const float *inject) {
        for (int j = 0; j < H; j++)
            hidden[j] += inject[j / D] * value[j % D];
    }
    void prepare(const float *h, const float *embedding, float *p, float *inject, bool prime) {
        float x[2 * D], normalized[H];
        norm(h, fp(hn), normalized, H, eps);
        norm(embedding, fp(en), x, D, eps);
        for (int j = 0; j < H; j += D) {
            std::copy_n(normalized + j, D, x + D);
            gemv(eh.ptr, x, hidden + j, D, 2 * D);
        }
        mix(t.hc_attn_norm, t.hc_attn_down_inj, t.hc_attn_up, inject);
        if (!prime)
            gemv(t.attn_q.ptr, mixed, p, H, D);
        gemv(t.attn_k.ptr, mixed, p + H, 512, D);
        gemv(t.attn_v.ptr, mixed, p + H + 512, 512, D);
    }
    void finish(const float *attention, float *inject) {
        float value[D];
        gemv(t.attn_o.ptr, attention, value, D, 4096);
        combine(value, inject);
        mix(t.hc_ffn_norm, t.hc_ffn_down_inj, t.hc_ffn_up, inject);
        std::pair<float, int> top[256];
        auto router = fp(t.router);
        for (int j = 0; j < 256; j++)
            top[j] = {dot(router + j * D, mixed, D), j};
        std::partial_sort(top, top + 8, top + 256, std::greater<>());
        float mass = 0, peak = top[0].first;
        for (int j = 0; j < 8; j++)
            mass += top[j].first = std::exp(top[j].first - peak);
        std::fill_n(value, D, 0.f);
        auto accumulate = [&](const uint8_t *g, const uint8_t *u, const uint8_t *d, float weight) {
            float gate[width], up[width], out[D];
            gemv(g, mixed, gate, width, D);
            gemv(u, mixed, up, width, D);
            for (int j = 0; j < width; j++)
                gate[j] *= sigmoid(gate[j]) * up[j];
            gemv(d, gate, out, D, width);
            for (int j = 0; j < D; j++)
                value[j] += weight * out[j];
        };
        accumulate(t.sh_g.ptr, t.sh_u.ptr, t.sh_d.ptr, sigmoid(dot(fp(t.shexp_gate_w), mixed, D)));
        for (int j = 0; j < 8; j++) {
            auto w = expert(top[j].second);
            accumulate(w, w + matrix_bytes, w + 2 * matrix_bytes, top[j].first / mass);
        }
        combine(value, inject);
        mix(head_norm, head_down, head_up, nullptr);
    }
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
    float *saved_ple = nullptr;
    static constexpr int state_size = 32 * 128 * 128, conv_size = 3 * H;
    void copy_device(void *dst, const void *src, size_t size) {
        check(hipMemcpyAsync(dst, src, size, hipMemcpyDeviceToDevice, gpu.stream));
    }
    void rollback(int pos, int kept, int n) {
        // KV and index caches are addressed by logical position. Their
        // rejected entries are overwritten before any future causal read.
        for (auto &l : layers)
            if (l.delta.state) {
                copy_device(l.delta.conv, l.delta.saved_conv + (kept - 1) * conv_size,
                            conv_size * sizeof(float));
                copy_device(l.delta.state, l.delta.saved_state + (kept - 1) * state_size,
                            state_size * sizeof(uint16_t));
            }
        for (int j = kept; j < n; j++) {
            int offset = (pos + j) % 9 * H;
            copy_device(ple.history + offset, saved_ple + offset, H * sizeof(float));
        }
    }
    uint8_t *lm;
    uint32_t *sign = nullptr, *candidates = nullptr;
    int32_t *ids;
    static constexpr int B = NAVISALT_A2_BATCH;
    float *residual, *inj, *projections, *context, *emb;
    std::unique_ptr<Mtp> mtp;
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
        ids = gpu.alloc<int32_t>(B);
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
                           gpu.alloc<uint16_t>(32 * 128 * 128),
                           nullptr,
                           nullptr};
            } else {
                l.cache = gpu.alloc<A2KV>(cfg.max_seq);
                if (cfg.max_seq > 2048) {
                    auto project = [&](const TensorRef &w, int rows) {
                        require(w.ggml_type == 30 && w.byte_size == size_t(rows) * D * 2,
                                "Invalid QSA indexer");
                        return gpu.alloc(rows * D, reinterpret_cast<const uint16_t *>(w.ptr));
                    };
                    int blocks = (cfg.max_seq + 3) / 4;
                    l.index = {project(t.idx_k_proj, 128),        project(t.idx_q_proj, 512),
                               gpu.upload(t.idx_k_norm, 128),     gpu.upload(t.idx_q_norm, 128),
                               gpu.alloc<uint16_t>(blocks * 128), gpu.alloc<float>(32 * 128),
                               gpu.alloc<float>(B * 512),         gpu.alloc<float>(B * blocks),
                               gpu.alloc<int>(B * 512),           blocks};
                }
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
        if (cfg.spec_mode != SpecMode::NONE) {
            saved_ple = gpu.alloc<float>(9 * H);
            for (auto &l : layers)
                if (l.delta.state) {
                    l.delta.saved_conv = gpu.alloc<float>(4 * conv_size);
                    l.delta.saved_state = gpu.alloc<uint16_t>(4 * state_size);
                }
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
        if (cfg.spec_mode == SpecMode::MTP)
            mtp = std::make_unique<Mtp>(m, cfg.threads);
        preload();
    }
    void preload() {
        int fd = open(m.cache_path.c_str(), O_RDONLY);
        require(fd >= 0, "Cannot open expert cache");
        struct FileGuard {
            int handle;
            ~FileGuard() {
                close(handle);
            }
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
    std::vector<int> select(DraftCache &l, const LayerWeightManifest &t, int pos) {
        auto project = [&](const TensorRef &w, float *out, int rows) {
            require(w.ggml_type == 30 && w.byte_size == size_t(rows) * D * 2 &&
                        !quant->gemv_f32(NAVISALT_DTYPE_BF16, w.ptr, mtp->mixed, out, rows, D, cfg.threads),
                    "Invalid QSA indexer");
        };
        project(t.idx_k_proj, l.raw_keys[pos % 8], 128);
        if (pos % 4 == 3) {
            float k[128]{};
            for (int j = pos - 3; j <= pos; j++)
                for (int i = 0; i < 128; i++)
                    k[i] += .25f * l.raw_keys[j % 8][i];
            norm(k, fp(t.idx_k_norm), k, 128, m.rms_eps);
            rope(k, mtp->base + pos - 3);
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
            rope(q + i, mtp->base + pos);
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
    void draft_qsa(float *p, float *out, int pos, bool prime) {
        auto &l = mtp->cache;
        auto &t = mtp->t;
        l.pooled.resize(pos / 4);
        l.kv.resize(pos + 1);
        auto &kv = l.kv[pos];
        for (int h = 0; h < 2; h++) {
            float *k = p + H + h * 256;
            norm(k, fp(t.attn_k_norm), k, 256, m.rms_eps);
            rope(k, mtp->base + pos);
            kv.ks[h] = pack(k, kv.k + h * 256);
            kv.vs[h] = pack(k + 512, kv.v + h * 256);
        }
        auto qw = fp(t.attn_q_norm);
        std::vector<int> positions;
        if (cfg.max_seq - mtp->base > 2048)
            positions = select(l, t, pos);
        if (prime)
            return;
        int count = positions.empty() ? pos + 1 : int(positions.size());
#pragma omp parallel for num_threads(cfg.threads)
        for (int h = 0; h < 16; h++) {
            int group = h / 8;
            float *q = p + 512 * h, *y = out + 256 * h;
            norm(q, qw, q, 256, m.rms_eps);
            rope(q, mtp->base + pos);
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
    // Position p pairs the trunk residual at p with the token at p+1.
    // Priming needs only the KV projections. Rebuild accepted draft pairs
    // from verified residuals so chained hidden states never enter history.
    void draft_forward(const float *h, int token, int pos, bool prime) {
        float embedding[D], p[9216], inject[4], attention[4096];
        auto row = m.token_embd.ptr + size_t(token) * (D / 32 * 34);
        require(!quant->dequant_row_f32(NAVISALT_DTYPE_Q8_0, row, embedding, D), "Bad draft embedding");
        mtp->prepare(h, embedding, p, inject, prime);
        draft_qsa(p, attention, pos - mtp->base, prime);
        if (!prime)
            mtp->finish(attention, inject);
    }
    void prime_pairs(const int32_t *tokens, int pos, int n) {
        if (n <= 0)
            return;
        check(navisalt_hip_a2_d2h(gpu.ctx, staging.data(), residual, n * H * sizeof(float)));
        for (int j = 0; j < n; j++)
            if (pos + j >= mtp->base)
                draft_forward(staging.data() + j * H, tokens[pos + j + 1], pos + j, true);
    }
    int chain(int last, int pos, int token, int limit, int32_t *draft, float *conf,
              const spec::TurboMtpConfig &config) {
        check(navisalt_hip_a2_d2h(gpu.ctx, mtp->hidden, residual + last * H, H * sizeof(float)));
        float gates[] = {config.conf_k1, config.conf_k2, config.conf_k3};
        for (int j = 0; j < limit; j++) {
            draft_forward(mtp->hidden, token, pos + j, false);
            check(navisalt_hip_a2_h2d(gpu.ctx, gpu.x, mtp->mixed, D * sizeof(float)));
            check(navisalt_hip_a2_q8_0_gemv_async(gpu.ctx, lm, gpu.x, gpu.y, V, D));
            auto &logits = mtp->logits;
            check(navisalt_hip_a2_d2h(gpu.ctx, logits.data(), gpu.y, V * sizeof(float)));
            auto best = std::max_element(logits.begin(), logits.end());
            double mass = 0;
            for (float x : logits)
                mass += std::exp(x - *best);
            conf[j] = 1. / mass;
            if (!(conf[j] >= gates[j]))
                return j;
            token = draft[j] = best - logits.begin();
        }
        return limit;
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
        if (profile && n > 1)
            copy_device(saved_ple, ple.history, 9 * H * sizeof(float));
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
            if (!t.is_full_attn) {
                auto delta = l.delta;
                if (!profile || n == 1) {
                    delta.saved_conv = nullptr;
                    delta.saved_state = nullptr;
                }
                check(navisalt_a2_delta(c, delta, gpu.x, projections, context, m.rms_eps, n));
            } else if (!sparse)
                check(navisalt_a2_attention(c, l.cache, l.qn, l.kn, projections, context, m.rms_eps,
                                            m.rope_theta, pos, n));
            else
                check(navisalt_a2_indexed_attention(c, l.index, gpu.x, l.cache, l.qn, l.kn, projections,
                                                    context, m.rms_eps, m.rope_theta, pos, n));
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
    std::array<int32_t, B> predict_batch(int n, float temp) {
        std::array<int32_t, B> result{};
        if (sign || n == 1) {
            for (int i = 0; i < n; i++)
                result[i] = predict(temp, i, i + 1 == n);
        } else {
            check(navisalt_a2_mix(gpu.ctx, head, residual, gpu.x, nullptr, m.rms_eps, n));
            for (int i = 0; i < n; i++) {
                check(navisalt_hip_a2_q8_0_gemv_async(gpu.ctx, lm, gpu.x + i * D, gpu.y, V, D));
                check(navisalt_a2_argmax(gpu.ctx, gpu.y, ids + i));
            }
            check(hipEventRecord(gpu.events.back(), gpu.stream));
            check(navisalt_hip_a2_d2h(gpu.ctx, result.data(), ids, n * sizeof(int32_t)));
        }
        return result;
    }
    std::vector<spec::SamplingDistribution> predict_distributions(int n, float temp) {
        std::vector<spec::SamplingDistribution> result;
        result.reserve(static_cast<std::size_t>(n));
        if (sign) {
            std::array<int32_t, 1024> token_ids{};
            for (int i = 0; i < n; i++) {
                check(navisalt_a2_mix(gpu.ctx, head, residual + i * H, gpu.x, nullptr, m.rms_eps, 1));
                check(navisalt_hip_a2_sync(gpu.ctx));
                uint32_t selected[1024];
                check(navisalt_lm_head_sieve_q8_0_async(gpu.fused, gpu.x, sign, lm, candidates,
                                                        gpu.y, ids, gpu.y + 1024, V, D, 1024));
                check(navisalt_hip_memcpy_d2h(gpu.fused, selected, candidates, sizeof selected));
                check(navisalt_hip_memcpy_d2h(gpu.fused, scores.data(), gpu.y,
                                              1024 * sizeof(float)));
                if (i + 1 == n)
                    check(hipEventRecord(gpu.events.back(), gpu.stream));
                check(navisalt_hip_a2_sync(gpu.ctx));
                for (int j = 0; j < 1024; j++)
                    token_ids[j] = static_cast<int32_t>(selected[j]);
                auto dist = spec::build_sampling_distribution(scores.data(), 1024, token_ids.data(),
                                                              temp, cfg.top_k, cfg.top_p);
                require(!dist.empty(), "Empty sampling distribution");
                result.push_back(std::move(dist));
            }
        } else {
            check(navisalt_a2_mix(gpu.ctx, head, residual, gpu.x, nullptr, m.rms_eps, n));
            for (int i = 0; i < n; i++) {
                check(navisalt_hip_a2_q8_0_gemv_async(gpu.ctx, lm, gpu.x + i * D, gpu.y, V, D));
                if (i + 1 == n)
                    check(hipEventRecord(gpu.events.back(), gpu.stream));
                check(navisalt_hip_a2_d2h(gpu.ctx, scores.data(), gpu.y, V * sizeof(float)));
                auto dist = spec::build_sampling_distribution(scores.data(), V, nullptr, temp,
                                                              cfg.top_k, cfg.top_p);
                require(!dist.empty(), "Empty sampling distribution");
                result.push_back(std::move(dist));
            }
        }
        return result;
    }
    std::vector<float> scores;
    std::mt19937_64 rng{std::random_device{}()};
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
        if (temp > 0) {
            if (sign) {
                std::array<int32_t, 1024> token_ids{};
                for (int i = 0; i < 1024; i++)
                    token_ids[i] = static_cast<int32_t>(selected[i]);
                auto dist = spec::build_sampling_distribution(scores.data(), 1024, token_ids.data(),
                                                              temp, cfg.top_k, cfg.top_p);
                require(!dist.empty(), "Empty sampling distribution");
                return spec::sample_distribution(dist, rng);
            }
            auto dist = spec::build_sampling_distribution(scores.data(), V, nullptr, temp,
                                                          cfg.top_k, cfg.top_p);
            require(!dist.empty(), "Empty sampling distribution");
            return spec::sample_distribution(dist, rng);
        }
        auto best = std::max_element(scores.begin(), scores.end());
        float peak = *best;
        require(std::isfinite(peak), "Nonfinite logits");
        int id = best - scores.begin();
        return sign ? int(selected[id]) : id;
    }
};
Qwen4RealRuntime::Qwen4RealRuntime(const RealRunConfig &cfg) : impl(std::make_unique<Impl>(cfg)) {}
Qwen4RealRuntime::~Qwen4RealRuntime() = default;
void Qwen4RealRuntime::generate(const std::string &prompt, int count, float temp, bool raw, std::string *out,
                                RealRunStats *stats, bool stream) {
    auto &r = *impl;
    require(count > 0 && temp >= 0 && std::isfinite(temp), "Invalid generation parameters");
    require(r.cfg.top_p >= 0.f && r.cfg.top_p <= 1.f && r.cfg.top_k >= 0, "Invalid top_p/top_k");
    r.rng.seed(r.cfg.seed);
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
        if (!r.m.layers[i].is_full_attn) {
            check(hipMemsetAsync(l.delta.conv, 0, 3 * H * sizeof(float), r.gpu.stream));
            check(hipMemsetAsync(l.delta.state, 0, 32 * 128 * 128 * sizeof(uint16_t), r.gpu.stream));
        }
    }
    r.scores.resize(r.sign ? 1024 : (temp > 0 ? V : 0));
    RealRunStats s;
    s.vram_experts_per_layer = r.resident;
    s.prefill_tokens = tokens.size();
    auto start = Clock::now();
    bool speculative = r.cfg.spec_mode != SpecMode::NONE;
    spec::SuffixAutomaton sam;
    spec::TurboMtpController controller;
    if (speculative)
        sam.seed_document(tokens.data(), tokens.size());
    if (r.mtp)
        r.mtp->base = std::max(0, s.prefill_tokens - 64) / 4 * 4;
    for (int i = 0; i < s.prefill_tokens; i += Impl::B) {
        int n = std::min(Impl::B, s.prefill_tokens - i);
        r.step(tokens.data(), i, n, false);
        if (r.mtp && i + n > r.mtp->base)
            r.prime_pairs(tokens.data(), i, std::min(n, s.prefill_tokens - i - 1));
    }
    int last = (s.prefill_tokens - 1) % Impl::B;
    int next = r.predict(temp, last, false);
    s.prefill_ms = elapsed(start);
    s.prefill_tok_s = 1000 * s.prefill_tokens / s.prefill_ms;
    auto stop = [&](int id) { return id == end || id == eot || id == r.tokenizer.eos_id; };
    auto emit = [&](int id) {
        if (stats)
            s.generated_ids.push_back(id);
        auto piece = r.tokenizer.decode_token(id);
        if (out)
            *out += piece;
        if (stream) {
            fwrite(piece.data(), 1, piece.size(), stdout);
            fflush(stdout);
        }
    };
    int emitted = 0;
    while (emitted < count && !stop(next)) {
        emit(next);
        if (++emitted == count)
            break;
        start = Clock::now();
        int pos = tokens.size();
        tokens.push_back(next);
        spec::DraftBatch draft;
        int limit = std::min(4, count - emitted - 1);
        if (speculative && limit) {
            controller.config.sam_first_batch = limit;
            int32_t candidates[3]{};
            float confidence[3]{};
            int k = 0;
            if (r.mtp) {
                auto begin = Clock::now();
                k = r.chain(last, pos - 1, next, std::min(3, limit), candidates, confidence,
                            controller.config);
                s.mtp_ms += elapsed(begin);
            }
            draft = controller.propose(tokens.data(), tokens.size(), candidates, confidence, k, &sam);
        }
        int n = draft.count + 1;
        tokens.insert(tokens.end(), draft.tokens, draft.tokens + draft.count);
        auto verify = Clock::now();
        r.step(tokens.data(), pos, n, true);
        std::array<int32_t, Impl::B> target{};
        std::vector<spec::SamplingDistribution> target_dist;
        if (temp > 0)
            target_dist = r.predict_distributions(n, temp);
        else
            target = r.predict_batch(n, temp);
        r.timings(s);
        int accepted = 0;
        if (temp > 0) {
            spec::verify_deterministic_batch(draft.tokens, draft.count, target_dist.data(),
                                             int(target_dist.size()), r.rng, target.data(),
                                             &accepted);
        } else {
            spec::verify_greedy(draft.tokens, draft.count, target.data(), n, nullptr, &accepted);
        }
        for (int j = 0; j < accepted; j++)
            if (stop(target[j])) {
                accepted = j;
                break;
            }
        int kept = 1 + accepted;
        if (n > kept) {
            r.rollback(pos, kept, n);
            check(navisalt_hip_a2_sync(r.gpu.ctx));
        }
        tokens.resize(pos + kept);
        next = target[accepted];
        s.verify_ms += elapsed(verify);
        last = accepted;
        if (r.mtp && accepted) {
            auto begin = Clock::now();
            r.prime_pairs(tokens.data(), pos, accepted);
            s.mtp_ms += elapsed(begin);
        }
        if (speculative) {
            controller.record_accept(draft, accepted);
            for (int j = 0; j < kept; j++)
                sam.extend(tokens[pos + j]);
        }
        double ms = elapsed(start);
        s.best_tok_s = std::max(s.best_tok_s, 1000 * kept / ms);
        s.decode_ms += ms;
        s.decode_tokens += kept;
        for (int j = 0; j < accepted; j++)
            emit(target[j]);
        emitted += accepted;
    }
    auto &t = controller.telemetry;
    s.spec_steps = t.total_steps;
    s.mean_accept_len = t.tokens_per_step();
    s.d1_proposed = t.d1_proposed;
    s.d1_accepted = t.d1_accepted;
    s.d2_proposed = t.d2_proposed;
    s.d2_accepted = t.d2_accepted;
    s.d3_proposed = t.d3_proposed;
    s.d3_accepted = t.d3_accepted;
    s.suf_proposed = t.suf_proposed;
    s.suf_accepted = t.suf_accepted;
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
        *stats = std::move(s);
}
} // namespace navisalt::qwen4
