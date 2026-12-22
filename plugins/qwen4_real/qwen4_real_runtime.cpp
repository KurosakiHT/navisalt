#include "../speculation/mtp_speculator.hpp"
#include "qwen4_real_runtime.hpp"
#include "../hip_a2/hip_a2_api.h"
#include "../hip_fused/hip_fused_api.h"
#include "../hip_mtp/hip_mtp_api.h"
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
#include <atomic>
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
static constexpr int kInitialVramKvCap = 102400;
static constexpr int kVramIndexCap = 172032;
static constexpr int kInitialMtpKvCap = 16384;
constexpr int D = 2048, H = 4 * D, V = 248320;
struct MappedAlloc {
    void *host = nullptr, *dev = nullptr;
    void alloc(size_t size) {
        void *h = nullptr, *d = nullptr;
        check(hipHostMalloc(&h, size, hipHostMallocMapped));
        try {
            check(hipHostGetDevicePointer(&d, h, 0));
        } catch (...) {
            (void)hipHostFree(h);
            throw;
        }
        host = h;
        dev = d;
    }
    ~MappedAlloc() {
        if (host)
            (void)hipHostFree(host);
    }
    void *take_host() {
        void *h = host;
        host = nullptr;
        return h;
    }
    MappedAlloc() = default;
    MappedAlloc(const MappedAlloc &) = delete;
    MappedAlloc &operator=(const MappedAlloc &) = delete;
};
void release_buffer(void *dev, void *host, bool pinned) {
    if (!dev)
        return;
    if (pinned) {
        if (host)
            (void)hipHostFree(host);
    } else
        (void)hipFree(dev);
}
constexpr size_t bytes(int r, int c) {
    return a2::a2_matrix_bytes(r, c, a2::kA28lTileBytes);
}
const float *fp(const TensorRef &t) {
    require(t.ggml_type == 0 && t.valid(), "Expected F32 " + t.name);
    return reinterpret_cast<const float *>(t.ptr);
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
    void *cache_host = nullptr;
    float *qn = nullptr, *kn = nullptr;
    A2Index index{};
    void *pool_host = nullptr;
};
// The draft head shares the trunk embedding and LM head. Its blk.40 weights,
// 4-bit packed routed experts, KV/index caches and K=3 scratch are
// device-resident and are allocated before the trunk resident-expert budget
// is computed.
struct Mtp {
    static constexpr int width = NAVISALT_MTP_WIDTH;
    static constexpr size_t matrix_bytes = NAVISALT_MTP_MATRIX_BYTES;
    static constexpr size_t q4_matrix_bytes = NAVISALT_MTP_Q4_MATRIX_BYTES;
    Gpu *gpu = nullptr;
    NavisaltMtpWeights weights{};
    int base = 0;
    int max_seq_ = 0;
    float eps = 0;
    float *hidden, *mixed, *norm_h, *norm_e, *emb, *p, *attention, *value, *low, *gate;
    float *inject, *route_scores, *inter, *out_tmp, *raw_keys, *query, *scores = nullptr, *expert_w;
    uint8_t *row;
    int *selected, *expert_ids;
    NavisaltMtpKV *kv = nullptr;
    uint16_t *pooled = nullptr;
    NavisaltMtpResult *result;
    int kv_cap = 0;
    bool kv_pinned = false;
    void *kv_host = nullptr, *pooled_host = nullptr, *scores_host = nullptr;
    explicit Mtp(const Qwen4WeightManifest &model, Gpu &g, int max_seq)
        : gpu(&g), max_seq_(max_seq), eps(model.rms_eps) {
        auto get = [&](std::string name, size_t elements, unsigned type = 8) {
            name = "blk.40." + name + ".weight";
            for (auto &tensor : model.gguf.tensors())
                if (tensor.name == name) {
                    size_t size = type == 8 ? elements / 32 * 34 : elements * (type == 30 ? 2 : 4);
                    auto ptr = model.gguf.tensor_data(tensor);
                    require(tensor.ggml_type == type && size == tensor.byte_size && ptr, "Invalid " + name);
                    return TensorRef{name, type, tensor.dims, model.gguf.data_offset() + tensor.offset, size,
                                     ptr};
                }
            throw std::runtime_error("Missing " + name);
        };
        auto f32 = [&](const char *name, size_t n) {
            auto t = get(name, n, 0);
            return gpu->upload(t, n);
        };
        auto q8 = [&](const char *name, int rows, int cols) {
            auto t = get(name, size_t(rows) * cols, 8);
            return gpu->q8(t, rows, cols);
        };
        auto bf16 = [&](const char *name, int rows) {
            auto t = get(name, size_t(rows) * D, 30);
            require(t.ggml_type == 30 && t.byte_size == size_t(rows) * D * 2, "Invalid " + t.name);
            return gpu->alloc<uint16_t>(size_t(rows) * D, reinterpret_cast<const uint16_t *>(t.ptr));
        };
        auto experts = [&](const char *name) {
            auto t = get(name, 256ULL * width * D, 8);
            require(t.ggml_type == 8 && t.byte_size == 256ULL * matrix_bytes, "Invalid " + t.name);
            std::vector<uint8_t> packed(256ULL * q4_matrix_bytes);
            for (int e = 0; e < 256; e++)
                check(navisalt_mtp_pack_q4_host(t.ptr + size_t(e) * matrix_bytes,
                                                packed.data() + size_t(e) * q4_matrix_bytes,
                                                matrix_bytes / 34));
            return gpu->alloc<uint8_t>(packed.size(), packed.data());
        };
        weights.hn = f32("nextn.hnorm", H);
        weights.en = f32("nextn.enorm", D);
        weights.eh = q8("nextn.eh_proj", D, 2 * D);
        weights.head_norm = f32("nextn.hc_head_norm", H);
        weights.head_down = q8("nextn.hc_head_down", 256, H);
        weights.head_up = q8("nextn.hc_head_up", H, 256);
        weights.hc_attn_norm = f32("hc_attn_norm", H);
        weights.hc_attn_down = q8("hc_attn_down_inject", 260, H);
        weights.hc_attn_up = q8("hc_attn_up", H, 256);
        weights.hc_ffn_norm = f32("hc_ffn_norm", H);
        weights.hc_ffn_down = q8("hc_ffn_down_inject", 260, H);
        weights.hc_ffn_up = q8("hc_ffn_up", H, 256);
        weights.attn_q = q8("attn_q", H, D);
        weights.attn_k = q8("attn_k", 512, D);
        weights.attn_v = q8("attn_v", 512, D);
        weights.attn_o = q8("attn_output", D, 4096);
        weights.attn_k_norm = f32("attn_k_norm", 256);
        weights.attn_q_norm = f32("attn_q_norm", 256);
        weights.idx_k_proj = bf16("indexer.k_proj", 128);
        weights.idx_q_proj = bf16("indexer.q_proj", 512);
        weights.idx_k_norm = f32("indexer.k_norm", 128);
        weights.idx_q_norm = f32("indexer.q_norm", 128);
        weights.router = f32("ffn_gate_inp", 256 * D);
        weights.shexp_gate = f32("ffn_gate_inp_shexp", D);
        weights.sh_g = q8("ffn_gate_shexp", width, D);
        weights.sh_u = q8("ffn_up_shexp", width, D);
        weights.sh_d = q8("ffn_down_shexp", D, width);
        weights.exp_gate = experts("ffn_gate_exps");
        weights.exp_up = experts("ffn_up_exps");
        weights.exp_down = experts("ffn_down_exps");
        hidden = gpu->alloc<float>(H);
        mixed = gpu->alloc<float>(D);
        norm_h = gpu->alloc<float>(H);
        norm_e = gpu->alloc<float>(D);
        emb = gpu->alloc<float>(D);
        p = gpu->alloc<float>(9216);
        attention = gpu->alloc<float>(4096);
        value = gpu->alloc<float>(D);
        low = gpu->alloc<float>(260);
        gate = gpu->alloc<float>(H);
        inject = gpu->alloc<float>(4);
        route_scores = gpu->alloc<float>(256);
        inter = gpu->alloc<float>(9 * width);
        out_tmp = gpu->alloc<float>(9 * D);
        expert_w = gpu->alloc<float>(9);
        row = gpu->alloc<uint8_t>(D / 32 * 34);
        raw_keys = gpu->alloc<float>(8 * 128);
        query = gpu->alloc<float>(512);
        selected = gpu->alloc<int>(512);
        expert_ids = gpu->alloc<int>(8);
        result = gpu->alloc<NavisaltMtpResult>(1);
        kv_cap = std::min(max_seq, kInitialMtpKvCap);
        int blocks = (kv_cap + 3) / 4;
        void *pooled_dev = nullptr, *scores_dev = nullptr, *kv_dev = nullptr;
        check(hipMalloc(&pooled_dev, size_t(blocks) * 128 * sizeof(uint16_t)));
        try {
            check(hipMalloc(&scores_dev, size_t(blocks) * sizeof(float)));
            try {
                check(hipMalloc(&kv_dev, size_t(kv_cap) * sizeof(NavisaltMtpKV)));
            } catch (...) {
                (void)hipFree(scores_dev);
                throw;
            }
        } catch (...) {
            (void)hipFree(pooled_dev);
            throw;
        }
        pooled = static_cast<uint16_t *>(pooled_dev);
        scores = static_cast<float *>(scores_dev);
        kv = static_cast<NavisaltMtpKV *>(kv_dev);
    }
    ~Mtp() {
        if (gpu && gpu->stream)
            (void)hipStreamSynchronize(gpu->stream);
        release_buffer(kv, kv_host, kv_pinned);
        release_buffer(pooled, pooled_host, kv_pinned);
        release_buffer(scores, scores_host, kv_pinned);
    }
    void ensure_kv_capacity(int needed_local, int keep_len = 0) {
        if (needed_local <= kv_cap)
            return;
        int target = std::min(max_seq_, needed_local);
        int new_cap = std::min(max_seq_, ((std::max(target, kv_cap * 2) + 3) / 4) * 4);
        if (new_cap < target)
            new_cap = target;
        if (new_cap <= kv_cap)
            return;
        int new_blocks = (new_cap + 3) / 4;
        int old_blocks = (kv_cap + 3) / 4;
        MappedAlloc new_kv, new_pooled, new_scores;
        new_kv.alloc(size_t(new_cap) * sizeof(NavisaltMtpKV));
        new_pooled.alloc(size_t(new_blocks) * 128 * sizeof(uint16_t));
        new_scores.alloc(size_t(new_blocks) * sizeof(float));
        if (keep_len > 0) {
            int kept = std::min(keep_len, kv_cap);
            if (kept > 0)
                check(hipMemcpyAsync(new_kv.dev, kv, size_t(kept) * sizeof(NavisaltMtpKV), hipMemcpyDefault,
                                     gpu->stream));
            int kept_blocks = std::min((keep_len + 3) / 4, old_blocks);
            if (kept_blocks > 0)
                check(hipMemcpyAsync(new_pooled.dev, pooled,
                                     size_t(kept_blocks) * 128 * sizeof(uint16_t), hipMemcpyDefault,
                                     gpu->stream));
        }
        check(hipStreamSynchronize(gpu->stream));
        release_buffer(kv, kv_host, kv_pinned);
        release_buffer(pooled, pooled_host, kv_pinned);
        release_buffer(scores, scores_host, kv_pinned);
        kv = static_cast<NavisaltMtpKV *>(new_kv.dev);
        kv_host = new_kv.take_host();
        pooled = static_cast<uint16_t *>(new_pooled.dev);
        pooled_host = new_pooled.take_host();
        scores = static_cast<float *>(new_scores.dev);
        scores_host = new_scores.take_host();
        kv_cap = new_cap;
        kv_pinned = true;
    }
    void reclaim_kv_to_vram(size_t reserve_bytes) {
        if (!kv_pinned)
            return;
        int vram_cap = std::min(max_seq_, kInitialMtpKvCap);
        int blocks = (vram_cap + 3) / 4;
        size_t kv_bytes = size_t(vram_cap) * sizeof(NavisaltMtpKV);
        size_t pooled_bytes = size_t(blocks) * 128 * sizeof(uint16_t);
        size_t scores_bytes = size_t(blocks) * sizeof(float);
        size_t total_bytes = kv_bytes + pooled_bytes + scores_bytes;
        size_t free_b = 0, total_b = 0;
        if (hipMemGetInfo(&free_b, &total_b) != hipSuccess || free_b < total_bytes + reserve_bytes)
            return;
        void *kv_dev = nullptr, *pooled_dev = nullptr, *scores_dev = nullptr;
        if (hipMalloc(&kv_dev, kv_bytes) != hipSuccess)
            return;
        if (hipMalloc(&pooled_dev, pooled_bytes) != hipSuccess) {
            (void)hipFree(kv_dev);
            return;
        }
        if (hipMalloc(&scores_dev, scores_bytes) != hipSuccess) {
            (void)hipFree(pooled_dev);
            (void)hipFree(kv_dev);
            return;
        }
        check(hipStreamSynchronize(gpu->stream));
        release_buffer(kv, kv_host, true);
        release_buffer(pooled, pooled_host, true);
        release_buffer(scores, scores_host, true);
        kv = static_cast<NavisaltMtpKV *>(kv_dev);
        pooled = static_cast<uint16_t *>(pooled_dev);
        scores = static_cast<float *>(scores_dev);
        kv_host = nullptr;
        pooled_host = nullptr;
        scores_host = nullptr;
        kv_cap = vram_cap;
        kv_pinned = false;
    }
    void finish() {
        auto c = gpu->ctx;
        auto s = gpu->stream;
        check(navisalt_hip_a2_q8_0_gemv_async(c, weights.attn_o, attention, value, D, 4096));
        check(navisalt_mtp_combine(s, hidden, value, inject, D));
        check(navisalt_mtp_norm_chunks(s, hidden, weights.hc_ffn_norm, norm_h, D, 4, eps));
        check(navisalt_hip_a2_q8_0_gemv_async(c, weights.hc_ffn_down, norm_h, low, 260, H));
        check(navisalt_mtp_act_low(s, low, inject, 1));
        check(navisalt_hip_a2_q8_0_gemv_async(c, weights.hc_ffn_up, low, gate, H, 256));
        check(navisalt_mtp_mix(s, norm_h, gate, mixed, D));
        check(navisalt_mtp_route(s, weights.router, weights.shexp_gate, mixed, route_scores, expert_ids,
                                 expert_w, D));
        check(navisalt_mtp_moe(s, weights, mixed, expert_ids, expert_w, inter, out_tmp, hidden, inject, D));
        check(navisalt_mtp_norm_chunks(s, hidden, weights.head_norm, norm_h, D, 4, eps));
        check(navisalt_hip_a2_q8_0_gemv_async(c, weights.head_down, norm_h, low, 256, H));
        check(navisalt_mtp_act_low(s, low, nullptr, 0));
        check(navisalt_hip_a2_q8_0_gemv_async(c, weights.head_up, low, gate, H, 256));
        check(navisalt_mtp_mix(s, norm_h, gate, mixed, D));
    }
};
} // namespace
struct Qwen4RealRuntime::Impl {
    RealRunConfig cfg;
    std::atomic<float> live_top_p{0.95f};
    std::atomic<int> live_top_k{20};
    std::atomic<float> live_presence_penalty{0.0f};
    std::atomic<bool> live_no_think{false};
    std::atomic<int> prog_phase{0};
    std::atomic<int> prog_prefill_done{0};
    std::atomic<int> prog_prefill_total{0};
    std::atomic<int> prog_prefill_cached{0};
    std::atomic<int> prog_decode_done{0};
    std::atomic<int> prog_decode_limit{0};
    std::atomic<int> prog_context_used{0};
    std::atomic<bool> prog_kv_spilled{false};
    std::atomic<float> prog_tok_s{0.0f};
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
    int32_t *topk_ids = nullptr;
    float *topk_vals = nullptr;
    int32_t *penalty_ids = nullptr;
    int32_t *dry_ids = nullptr;
    float *dry_vals = nullptr;
    static constexpr int B = NAVISALT_A2_BATCH;
    float *residual, *inj, *projections, *context, *emb;
    std::unique_ptr<Mtp> mtp;
    NavisaltMtpHead draft_head{};
    static constexpr int draft_shortlist = 1024;
    std::vector<float> staging = std::vector<float>(B * H);
    float *batch_logits = nullptr;
    size_t batch_floats = 0;
    bool sparse = false;
    struct PrefixCheckpoint {
        std::vector<int32_t> tokens;
        bool sparse = false;
        std::vector<float> ple_history, delta_conv, index_raw;
        std::vector<uint16_t> delta_state;
        uint64_t last_use = 0;
    };
    std::vector<PrefixCheckpoint> prefix_cache;
    uint64_t prefix_clock = 0;
    std::vector<int32_t> live_kv_tokens;
    bool live_kv_sparse = false;

    // KV slots and completed four-token pools stay on device. Only the
    // unfinished block needs raw keys. The 32-row ring retains its accepted
    // rows across verification, and rejected rows are rewritten before pooling.
    static constexpr int raw_size = 32 * 128;
    void transfer_prefix(PrefixCheckpoint &cp, bool restore) {
        auto copy = [&](auto *device, auto *host, size_t count) {
            size_t bytes = count * sizeof(*device);
            if (restore)
                check(hipMemcpyAsync(device, host, bytes, hipMemcpyHostToDevice, gpu.stream));
            else
                check(hipMemcpyAsync(host, device, bytes, hipMemcpyDeviceToHost, gpu.stream));
        };
        copy(ple.history, cp.ple_history.data(), 9 * H);
        int delta = 0, index = 0;
        for (auto &l : layers) {
            if (l.delta.state) {
                copy(l.delta.conv, cp.delta_conv.data() + delta * conv_size, conv_size);
                copy(l.delta.state, cp.delta_state.data() + delta * state_size, state_size);
                delta++;
            } else if (sparse) {
                copy(l.index.raw, cp.index_raw.data() + index * raw_size, raw_size);
                index++;
            }
        }
        check(hipStreamSynchronize(gpu.stream));
    }

    int restore_prefix(const std::vector<int32_t> &tokens, const std::vector<int32_t> &live) {
        PrefixCheckpoint *best = nullptr;
        for (auto &cp : prefix_cache) {
            size_t n = cp.tokens.size();
            if (n < 4 || n >= tokens.size() || n > live.size() || (best && n <= best->tokens.size()) ||
                (mtp && n > size_t(mtp->base)) || (sparse && (!cp.sparse || !live_kv_sparse)))
                continue;
            if (std::equal(cp.tokens.begin(), cp.tokens.end(), tokens.begin()) &&
                std::equal(cp.tokens.begin(), cp.tokens.end(), live.begin()))
                best = &cp;
        }
        if (best) {
            best->last_use = ++prefix_clock;
            transfer_prefix(*best, true);
            return int(best->tokens.size());
        }
        check(hipMemsetAsync(ple.history, 0, 9 * H * sizeof(float), gpu.stream));
        for (auto &l : layers)
            if (l.delta.state) {
                check(hipMemsetAsync(l.delta.conv, 0, conv_size * sizeof(float), gpu.stream));
                check(hipMemsetAsync(l.delta.state, 0, state_size * sizeof(uint16_t), gpu.stream));
            }
        return 0;
    }

    void save_prefix(const std::vector<int32_t> &tokens, size_t n) {
        for (auto &cp : prefix_cache)
            if (cp.sparse == sparse && cp.tokens.size() == n &&
                std::equal(cp.tokens.begin(), cp.tokens.end(), tokens.begin())) {
                cp.last_use = ++prefix_clock;
                return;
            }
        auto &cp = prefix_cache.size() < 4
                       ? prefix_cache.emplace_back()
                       : *std::min_element(prefix_cache.begin(), prefix_cache.end(),
                                           [](const auto &a, const auto &b) { return a.last_use < b.last_use; });
        // Publish the token key only after every copy succeeds.
        cp.tokens.clear();
        cp.sparse = sparse;
        cp.ple_history.resize(9 * H);
        size_t delta_layers = 0;
        for (auto &l : layers)
            if (l.delta.state)
                delta_layers++;
        cp.delta_conv.resize(delta_layers * conv_size);
        cp.delta_state.resize(delta_layers * state_size);
        cp.index_raw.resize(sparse ? (std::size(layers) - delta_layers) * raw_size : 0);
        transfer_prefix(cp, false);
        cp.tokens.assign(tokens.begin(), tokens.begin() + n);
        cp.last_use = ++prefix_clock;
    }

    int resident = 0;
    int kv_cap = 0;
    bool kv_pinned = false;
    float *shared_index_scores = nullptr;
    void *shared_index_scores_host = nullptr;
    int index_cap = 0;
    bool index_pinned = false;
    const NavisaltQuantVTable *quant =
        static_cast<const NavisaltQuantVTable *>(navisalt_plugin_register()->vtable);
    ~Impl() {
        if (gpu.stream)
            (void)hipStreamSynchronize(gpu.stream);
        for (auto &l : layers) {
            release_buffer(l.cache, l.cache_host, kv_pinned);
            if (cfg.max_seq > 2048)
                release_buffer(l.index.pool, l.pool_host, index_pinned);
        }
        if (cfg.max_seq > 2048)
            release_buffer(shared_index_scores, shared_index_scores_host, index_pinned);
    }
    void ensure_kv_capacity(int needed, int keep_prefix_len = 0) {
        require(needed >= 0 && needed <= cfg.max_seq, "KV capacity exceeds max_seq");
        if (needed > kv_cap) {
            int new_cap = std::min(cfg.max_seq, ((std::max(needed, kv_cap * 2) + 3) / 4) * 4);
            if (new_cap < needed)
                new_cap = cfg.max_seq;
            int kept = std::min(keep_prefix_len, kv_cap);
            MappedAlloc new_cache[40];
            for (int i = 0; i < 40; i++)
                if (layers[i].cache)
                    new_cache[i].alloc(size_t(new_cap) * sizeof(A2KV));
            if (kept > 0) {
                size_t cache_bytes = size_t(kept) * sizeof(A2KV);
                for (int i = 0; i < 40; i++)
                    if (layers[i].cache)
                        check(hipMemcpyAsync(new_cache[i].dev, layers[i].cache, cache_bytes, hipMemcpyDefault,
                                             gpu.stream));
            }
            check(hipStreamSynchronize(gpu.stream));
            for (int i = 0; i < 40; i++) {
                auto &l = layers[i];
                if (!l.cache)
                    continue;
                release_buffer(l.cache, l.cache_host, kv_pinned);
                l.cache = static_cast<A2KV *>(new_cache[i].dev);
                l.cache_host = new_cache[i].take_host();
                l.index.kv_is_host = 1;
            }
            kv_cap = new_cap;
            kv_pinned = true;
        }
        if (cfg.max_seq > 2048 && needed > index_cap) {
            int new_index_cap = std::min(cfg.max_seq, ((std::max(needed, index_cap * 2) + 3) / 4) * 4);
            if (new_index_cap < needed)
                new_index_cap = cfg.max_seq;
            int new_blocks = (new_index_cap + 3) / 4;
            int old_blocks = (index_cap + 3) / 4;
            int kept_blocks = std::min((keep_prefix_len + 3) / 4, old_blocks);
            MappedAlloc new_pool[40], new_scores;
            for (int i = 0; i < 40; i++)
                if (layers[i].cache)
                    new_pool[i].alloc(size_t(new_blocks) * 128 * sizeof(uint16_t));
            new_scores.alloc(size_t(B) * new_blocks * sizeof(float));
            if (kept_blocks > 0) {
                size_t pool_bytes = size_t(kept_blocks) * 128 * sizeof(uint16_t);
                for (int i = 0; i < 40; i++)
                    if (layers[i].index.pool)
                        check(hipMemcpyAsync(new_pool[i].dev, layers[i].index.pool, pool_bytes,
                                             hipMemcpyDefault, gpu.stream));
            }
            check(hipStreamSynchronize(gpu.stream));
            for (int i = 0; i < 40; i++) {
                auto &l = layers[i];
                if (!l.index.pool)
                    continue;
                release_buffer(l.index.pool, l.pool_host, index_pinned);
                l.index.pool = static_cast<uint16_t *>(new_pool[i].dev);
                l.pool_host = new_pool[i].take_host();
                l.index.blocks = new_blocks;
            }
            release_buffer(shared_index_scores, shared_index_scores_host, index_pinned);
            shared_index_scores = static_cast<float *>(new_scores.dev);
            shared_index_scores_host = new_scores.take_host();
            for (auto &l : layers)
                if (l.index.pool)
                    l.index.scores = shared_index_scores;
            index_cap = new_index_cap;
            index_pinned = true;
        }
    }
    void reclaim_kv_to_vram(int keep_prefix_len) {
        if (!kv_pinned)
            return;
        int vram_cap = std::min(cfg.max_seq, kInitialVramKvCap);
        if (keep_prefix_len > vram_cap)
            return;
        int qsa_count = 0;
        for (int i = 0; i < 40; i++)
            if (layers[i].cache)
                qsa_count++;
        size_t per_layer = size_t(vram_cap) * sizeof(A2KV);
        size_t total_bytes = size_t(qsa_count) * per_layer;
        size_t reserve_bytes = size_t(std::max(0, cfg.vram_reserve_mib - 32)) * 1024 * 1024;
        size_t free_b = 0, total_b = 0;
        if (hipMemGetInfo(&free_b, &total_b) != hipSuccess || free_b < total_bytes + reserve_bytes)
            return;
        void *new_dev[40]{};
        for (int i = 0; i < 40; i++) {
            if (!layers[i].cache)
                continue;
            if (hipMalloc(&new_dev[i], per_layer) != hipSuccess) {
                for (int j = 0; j < i; j++)
                    if (new_dev[j])
                        (void)hipFree(new_dev[j]);
                return;
            }
        }
        if (keep_prefix_len > 0) {
            size_t cache_bytes = size_t(keep_prefix_len) * sizeof(A2KV);
            for (int i = 0; i < 40; i++)
                if (layers[i].cache)
                    check(hipMemcpyAsync(new_dev[i], layers[i].cache, cache_bytes, hipMemcpyDefault,
                                         gpu.stream));
        }
        check(hipStreamSynchronize(gpu.stream));
        for (int i = 0; i < 40; i++) {
            if (!layers[i].cache)
                continue;
            release_buffer(layers[i].cache, layers[i].cache_host, true);
            layers[i].cache = static_cast<A2KV *>(new_dev[i]);
            layers[i].cache_host = nullptr;
            layers[i].index.kv_is_host = 0;
        }
        kv_cap = vram_cap;
        kv_pinned = false;
    }
    explicit Impl(const RealRunConfig &config)
        : cfg(config), live_top_p(config.top_p), live_top_k(config.top_k),
          live_presence_penalty(config.presence_penalty), live_no_think(config.no_think) {
        require(cfg.max_seq > 0 && cfg.threads > 0 && cfg.threads <= 256 && cfg.vram_reserve_mib >= 0 &&
                    std::isfinite(cfg.presence_penalty) && cfg.presence_penalty >= 0.0f &&
                    cfg.presence_penalty <= 2.0f,
                "Invalid sequence, thread, VRAM or penalty limits");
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
        kv_cap = std::min(cfg.max_seq, kInitialVramKvCap);
        if (cfg.max_seq > 2048) {
            index_cap = std::min(cfg.max_seq, kVramIndexCap);
            void *scores_dev = nullptr;
            check(hipMalloc(&scores_dev, size_t(B) * ((index_cap + 3) / 4) * sizeof(float)));
            shared_index_scores = static_cast<float *>(scores_dev);
        }
        check(navisalt_hip_a2_create(&gpu.ctx));
        gpu.stream = static_cast<hipStream_t>(navisalt_a2_stream(gpu.ctx));
        batch_logits = navisalt_hip_a2_batch_scratch(gpu.ctx, &batch_floats);
        if (cfg.profile)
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
        topk_ids = gpu.alloc<int32_t>(B * 64);
        topk_vals = gpu.alloc<float>(B * 64);
        penalty_ids = gpu.alloc<int32_t>(2048);
        dry_ids = gpu.alloc<int32_t>(64);
        dry_vals = gpu.alloc<float>(64);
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
                void *cache_dev = nullptr;
                check(hipMalloc(&cache_dev, size_t(kv_cap) * sizeof(A2KV)));
                l.cache = static_cast<A2KV *>(cache_dev);
                if (cfg.max_seq > 2048) {
                    auto project = [&](const TensorRef &w, int rows) {
                        require(w.ggml_type == 30 && w.byte_size == size_t(rows) * D * 2,
                                "Invalid QSA indexer");
                        return gpu.alloc(rows * D, reinterpret_cast<const uint16_t *>(w.ptr));
                    };
                    int blocks = (index_cap + 3) / 4;
                    void *pool_dev = nullptr;
                    check(hipMalloc(&pool_dev, size_t(blocks) * 128 * sizeof(uint16_t)));
                    l.index = {project(t.idx_k_proj, 128),             project(t.idx_q_proj, 512),
                               gpu.upload(t.idx_k_norm, 128),          gpu.upload(t.idx_q_norm, 128),
                               static_cast<uint16_t *>(pool_dev),      gpu.alloc<float>(32 * 128),
                               gpu.alloc<float>(B * 512),              shared_index_scores,
                               gpu.alloc<int>(B * 512),                blocks, 0};
                }
                l.qn = gpu.upload(t.attn_q_norm, 256);
                l.kn = gpu.upload(t.attn_k_norm, 256);
            }
            int rows = t.is_full_attn ? 9216 : 12288;
            size_t size = bytes(rows, D) + bytes(D, 4096) + a2::kExpertA28lBytes;
            uint64_t dense_extent = 0;
            const uint8_t* dense_ptr = m.cache.dense_layer_ptr(i, &dense_extent);
            require(dense_ptr != nullptr && static_cast<uint64_t>(size) <= dense_extent,
                    "Truncated dense cache");
            l.in = gpu.alloc(size, dense_ptr);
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
        if (cfg.spec_mode == SpecMode::MTP) {
            mtp = std::make_unique<Mtp>(m, gpu, cfg.max_seq);
            // Draft-only sign-bit shortlist over the LM head. Packed signs are
            // immutable; share the target sieve buffer when it is enabled.
            draft_head.sign = sign ? reinterpret_cast<unsigned *>(sign)
                             : gpu.alloc<unsigned>(size_t(V) * (D / 32));
            draft_head.xsign = gpu.alloc<unsigned>(D / 32);
            draft_head.histogram = gpu.alloc<int>(D + 1);
            draft_head.similarity = gpu.alloc<int>(V);
            draft_head.offsets = gpu.alloc<int>((V + 255) / 256);
            draft_head.state = gpu.alloc<int>(3);
            draft_head.ids = gpu.alloc<unsigned>(draft_shortlist);
            draft_head.scores = gpu.alloc<float>(draft_shortlist);
            draft_head.shortlist = draft_shortlist;
            check(navisalt_mtp_head_pack(gpu.stream, lm, &draft_head, V, D));
            check(navisalt_hip_a2_sync(gpu.ctx));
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
    void draft_qsa(int pos, bool prime) {
        auto &d = *mtp;
        auto s = gpu.stream;
        check(navisalt_mtp_kv_pack(s, d.kv, d.p, d.weights.attn_k_norm, m.rms_eps, m.rope_theta,
                                   d.base + pos, pos));
        bool indexed = cfg.max_seq - d.base > 2048;
        if (indexed) {
            check(navisalt_mtp_index_key(s, d.weights.idx_k_proj, d.mixed, d.raw_keys, pos, D));
            if (pos % 4 == 3)
                check(navisalt_mtp_index_pool(s, d.raw_keys, d.weights.idx_k_norm, d.pooled, pos,
                                              d.base + pos - 3, m.rms_eps, m.rope_theta));
        }
        if (prime)
            return;
        bool sparse = indexed && pos >= 2048;
        if (sparse) {
            check(navisalt_mtp_index_query(s, d.weights.idx_q_proj, d.mixed, d.weights.idx_q_norm,
                                           d.query, m.rms_eps, m.rope_theta, d.base + pos, D));
            check(navisalt_mtp_index_scores(s, d.query, d.pooled, d.scores, pos));
            check(navisalt_mtp_index_select(s, d.scores, d.selected, pos));
        }
        check(navisalt_mtp_attention(s, d.kv, d.weights.attn_q_norm, d.p, d.attention, m.rms_eps,
                                     m.rope_theta, d.base + pos, pos, sparse ? 1 : 0, d.selected));
    }
    // Position p pairs the trunk residual at p with the token at p+1.
    // Priming needs only the KV projections. Rebuild accepted draft pairs
    // from verified residuals so chained hidden states never enter history.
    void draft_forward(int token, int pos, bool prime) {
        auto &d = *mtp;
        auto *row = m.token_embd.ptr + size_t(token) * (D / 32 * 34);
        check(hipMemcpyAsync(d.row, row, D / 32 * 34, hipMemcpyHostToDevice, gpu.stream));
        check(navisalt_mtp_embed(gpu.stream, d.row, d.emb, D));
        check(navisalt_mtp_norm(gpu.stream, d.hidden, d.weights.hn, d.norm_h, H, m.rms_eps));
        check(navisalt_mtp_norm(gpu.stream, d.emb, d.weights.en, d.norm_e, D, m.rms_eps));
        check(navisalt_mtp_eh_proj(gpu.stream, d.weights.eh, d.norm_e, d.norm_h, d.hidden));
        check(navisalt_mtp_norm_chunks(gpu.stream, d.hidden, d.weights.hc_attn_norm, d.norm_h, D, 4,
                                       m.rms_eps));
        check(navisalt_hip_a2_q8_0_gemv_async(gpu.ctx, d.weights.hc_attn_down, d.norm_h, d.low, 260, H));
        check(navisalt_mtp_act_low(gpu.stream, d.low, d.inject, 1));
        check(navisalt_hip_a2_q8_0_gemv_async(gpu.ctx, d.weights.hc_attn_up, d.low, d.gate, H, 256));
        check(navisalt_mtp_mix(gpu.stream, d.norm_h, d.gate, d.mixed, D));
        if (!prime)
            check(navisalt_hip_a2_q8_0_gemv_async(gpu.ctx, d.weights.attn_q, d.mixed, d.p, H, D));
        check(navisalt_hip_a2_q8_0_gemv_async(gpu.ctx, d.weights.attn_k, d.mixed, d.p + H, 512, D));
        check(navisalt_hip_a2_q8_0_gemv_async(gpu.ctx, d.weights.attn_v, d.mixed, d.p + H + 512, 512, D));
        draft_qsa(pos - d.base, prime);
        if (!prime)
            d.finish();
    }
    void prime_pairs(const int32_t *tokens, int pos, int n) {
        if (n <= 0)
            return;
        for (int j = 0; j < n; j++)
            if (pos + j >= mtp->base) {
                copy_device(mtp->hidden, residual + j * H, H * sizeof(float));
                draft_forward(tokens[pos + j + 1], pos + j, true);
            }
    }
    int chain(int last, int pos, int token, int limit, int32_t *draft, float *conf,
              const spec::TurboMtpConfig &config) {
        copy_device(mtp->hidden, residual + last * H, H * sizeof(float));
        float gates[] = {config.conf_k1, config.conf_k2, config.conf_k3};
        for (int j = 0; j < limit; j++) {
            draft_forward(token, pos + j, false);
            check(navisalt_mtp_head_run(gpu.stream, mtp->mixed, lm, &draft_head, V, D, mtp->result));
            NavisaltMtpResult res{};
            check(navisalt_hip_a2_d2h(gpu.ctx, &res, mtp->result, sizeof res));
            conf[j] = res.conf;
            if (!(conf[j] >= gates[j]))
                return j;
            require(res.token >= 0 && res.token < V, "Invalid draft token");
            token = draft[j] = res.token;
        }
        return limit;
    }
    void step(const int32_t *history, int pos, int n, bool snapshot, bool profile) {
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
        if (snapshot)
            copy_device(saved_ple, ple.history, 9 * H * sizeof(float));
        mark();
        for (int i = 0; i < 40; i++) {
            auto &l = layers[i];
            auto &t = m.layers[i];
            if (t.is_ple) {
                // Gather while layer zero is in flight.
                std::array<int32_t, B * 16> rows{};
                for (int b = 0; b < n; b++)
                    ple_hash_rows(m.ple_config, history, pos + b, rows.data() + b * 16);
                require(m.engram.gather_batch_f32(rows.data(), n, 16, input, cfg.threads),
                        "Engram gather failed");
                check(navisalt_hip_a2_h2d(c, emb, input, n * D * sizeof(float)));
                check(navisalt_a2_ple(c, ple, emb, residual, m.rms_eps, pos, n));
                mark();
            }
            check(navisalt_a2_mix(c, l.attn, residual, gpu.x, inj, m.rms_eps, n));
            check(navisalt_a2_dense(c, l.in, gpu.x, projections, t.is_full_attn ? 9216 : 12288, D,
                                    l.gpu_scales->inv_s_attn, a2::layer_seed(i, 0), n));
            if (!t.is_full_attn) {
                auto delta = l.delta;
                if (!snapshot) {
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
    std::array<int32_t, B> predict_batch(int n, float temp, bool profile, const int32_t *history = nullptr,
                                         int history_len = 0) {
        std::array<int32_t, B> result{};
        if (sign || n == 1 || size_t(n) * V > batch_floats) {
            for (int i = 0; i < n; i++)
                result[i] = predict(temp, i, profile && i + 1 == n, history,
                                    history ? history_len + i : 0);
        } else {
            check(navisalt_a2_mix(gpu.ctx, head, residual, gpu.x, nullptr, m.rms_eps, n));
            check(navisalt_hip_a2_q8_0_gemv_batch_async(gpu.ctx, lm, gpu.x, batch_logits, V, D, n));
            for (int i = 0; i < n; i++)
                check(navisalt_a2_argmax(gpu.ctx, batch_logits + size_t(i) * V, ids + i));
            if (profile)
                check(hipEventRecord(gpu.events.back(), gpu.stream));
            check(navisalt_hip_a2_d2h(gpu.ctx, result.data(), ids, n * sizeof(int32_t)));
        }
        return result;
    }
    std::vector<spec::SamplingDistribution> predict_distributions(int n, float temp, bool profile,
                                                                  const int32_t *history = nullptr,
                                                                  int history_len = 0,
                                                                  const int32_t *seq = nullptr,
                                                                  int seq_len = 0) {
        std::vector<spec::SamplingDistribution> result;
        result.reserve(static_cast<std::size_t>(n));
        const bool fast_topk = !sign && temp > 0 && cfg.top_k > 0 && cfg.top_k <= 64 && n <= B;
        std::array<int32_t, 2048> penalty_host{};
        auto upload_penalty_ids = [&](const int32_t *hist, int hist_len) {
            if (!hist || hist_len <= 0 || !(cfg.presence_penalty > 0.0f))
                return 0;
            const int start = hist_len > 2048 ? hist_len - 2048 : 0;
            constexpr int kTableSize = 4096;
            constexpr uint32_t kTableMask = kTableSize - 1;
            int32_t seen_tab[kTableSize];
            std::fill_n(seen_tab, kTableSize, -1);
            int count = 0;
            for (int i = hist_len - 1; i >= start; --i) {
                const int32_t token = hist[i];
                if (token < 0 || token >= V)
                    continue;
                uint32_t slot = (static_cast<uint32_t>(token) * 2654435761u) & kTableMask;
                while (seen_tab[slot] != -1 && seen_tab[slot] != token)
                    slot = (slot + 1u) & kTableMask;
                if (seen_tab[slot] == token)
                    continue;
                seen_tab[slot] = token;
                penalty_host[static_cast<std::size_t>(count++)] = token;
            }
            if (count > 0)
                check(navisalt_hip_a2_h2d(gpu.ctx, penalty_ids, penalty_host.data(),
                                          static_cast<std::size_t>(count) * sizeof(int32_t)));
            return count;
        };
        auto upload_and_apply_dry = [&](float *d_logits, const int32_t *cur_seq, int cur_len) {
            if (!cur_seq || cur_len <= 10)
                return;
            spec::DryPenaltyEntry entries[64];
            const int n_dry = spec::collect_dry_penalties(cur_seq, cur_len, entries, 64);
            if (n_dry <= 0)
                return;
            std::array<int32_t, 64> ids_host{};
            std::array<float, 64> vals_host{};
            for (int j = 0; j < n_dry; ++j) {
                ids_host[static_cast<std::size_t>(j)] = entries[j].token;
                vals_host[static_cast<std::size_t>(j)] = entries[j].penalty;
            }
            check(navisalt_hip_a2_h2d(gpu.ctx, dry_ids, ids_host.data(),
                                      static_cast<std::size_t>(n_dry) * sizeof(int32_t)));
            check(navisalt_hip_a2_h2d(gpu.ctx, dry_vals, vals_host.data(),
                                      static_cast<std::size_t>(n_dry) * sizeof(float)));
            check(navisalt_a2_apply_penalties_async(gpu.ctx, d_logits, V, dry_ids, dry_vals, n_dry));
        };
        auto topk_distribution = [&](float *d_logits, std::size_t slot, const int32_t *hist,
                                     int hist_len, const int32_t *cur_seq, int cur_len) {
            upload_and_apply_dry(d_logits, cur_seq, cur_len);
            const int n_penalty = upload_penalty_ids(hist, hist_len);
            check(navisalt_a2_penalty_topk_async(gpu.ctx, d_logits, V, penalty_ids, n_penalty,
                                                 cfg.presence_penalty, cfg.top_k,
                                                 topk_ids + slot * 64, topk_vals + slot * 64));
            std::array<int32_t, 64> host_ids{};
            std::array<float, 64> host_vals{};
            check(navisalt_hip_a2_d2h(gpu.ctx, host_ids.data(), topk_ids + slot * 64,
                                      static_cast<std::size_t>(cfg.top_k) * sizeof(int32_t)));
            check(navisalt_hip_a2_d2h(gpu.ctx, host_vals.data(), topk_vals + slot * 64,
                                      static_cast<std::size_t>(cfg.top_k) * sizeof(float)));
            return spec::build_sampling_distribution(host_vals.data(), cfg.top_k, host_ids.data(),
                                                     temp, cfg.top_k, cfg.top_p);
        };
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
                if (profile && i + 1 == n)
                    check(hipEventRecord(gpu.events.back(), gpu.stream));
                check(navisalt_hip_a2_sync(gpu.ctx));
                for (int j = 0; j < 1024; j++)
                    token_ids[j] = static_cast<int32_t>(selected[j]);
                if (history)
                    spec::apply_presence_penalty(scores.data(), 1024, token_ids.data(), history,
                                                 history_len + i, cfg.presence_penalty);
                if (seq && seq_len + i > 10)
                    spec::apply_dry_penalty(scores.data(), 1024, token_ids.data(), seq, seq_len + i);
                auto dist = spec::build_sampling_distribution(scores.data(), 1024, token_ids.data(),
                                                              temp, cfg.top_k, cfg.top_p);
                require(!dist.empty(), "Empty sampling distribution");
                result.push_back(std::move(dist));
            }
        } else if (n > 1 && size_t(n) * V <= batch_floats) {
            check(navisalt_a2_mix(gpu.ctx, head, residual, gpu.x, nullptr, m.rms_eps, n));
            check(navisalt_hip_a2_q8_0_gemv_batch_async(gpu.ctx, lm, gpu.x, batch_logits, V, D, n));
            if (profile)
                check(hipEventRecord(gpu.events.back(), gpu.stream));
            if (fast_topk) {
                for (int i = 0; i < n; i++) {
                    auto dist = topk_distribution(batch_logits + size_t(i) * V, static_cast<std::size_t>(i),
                                                  history, history ? history_len + i : 0,
                                                  seq, seq ? seq_len + i : 0);
                    require(!dist.empty(), "Empty sampling distribution");
                    result.push_back(std::move(dist));
                }
            } else {
                for (int i = 0; i < n; i++) {
                    check(navisalt_hip_a2_d2h(gpu.ctx, scores.data(), batch_logits + size_t(i) * V,
                                              V * sizeof(float)));
                    if (history)
                        spec::apply_presence_penalty(scores.data(), V, nullptr, history,
                                                     history_len + i, cfg.presence_penalty);
                    if (seq && seq_len + i > 10)
                        spec::apply_dry_penalty(scores.data(), V, nullptr, seq, seq_len + i);
                    auto dist = spec::build_sampling_distribution(scores.data(), V, nullptr, temp,
                                                                  cfg.top_k, cfg.top_p);
                    require(!dist.empty(), "Empty sampling distribution");
                    result.push_back(std::move(dist));
                }
            }
        } else {
            check(navisalt_a2_mix(gpu.ctx, head, residual, gpu.x, nullptr, m.rms_eps, n));
            for (int i = 0; i < n; i++) {
                check(navisalt_hip_a2_q8_0_gemv_async(gpu.ctx, lm, gpu.x + i * D, gpu.y, V, D));
                if (profile && i + 1 == n)
                    check(hipEventRecord(gpu.events.back(), gpu.stream));
                if (fast_topk) {
                    auto dist = topk_distribution(gpu.y, 0, history,
                                                  history ? history_len + i : 0,
                                                  seq, seq ? seq_len + i : 0);
                    require(!dist.empty(), "Empty sampling distribution");
                    result.push_back(std::move(dist));
                } else {
                    check(navisalt_hip_a2_d2h(gpu.ctx, scores.data(), gpu.y, V * sizeof(float)));
                    if (history)
                        spec::apply_presence_penalty(scores.data(), V, nullptr, history,
                                                     history_len + i, cfg.presence_penalty);
                    if (seq && seq_len + i > 10)
                        spec::apply_dry_penalty(scores.data(), V, nullptr, seq, seq_len + i);
                    auto dist = spec::build_sampling_distribution(scores.data(), V, nullptr, temp,
                                                                  cfg.top_k, cfg.top_p);
                    require(!dist.empty(), "Empty sampling distribution");
                    result.push_back(std::move(dist));
                }
            }
        }
        return result;
    }
    std::vector<float> scores;
    std::mt19937_64 rng{std::random_device{}()};
    int predict(float temp, int last, bool profile, const int32_t *history = nullptr,
                int history_len = 0, const int32_t *seq = nullptr, int seq_len = 0) {
        // output_hc_norm is part of the final mixer, not a second output RMSNorm.
        check(navisalt_a2_mix(gpu.ctx, head, residual + last * H, gpu.x, nullptr, m.rms_eps, 1));
        uint32_t selected[1024];
        const bool fast_topk = !sign && temp > 0 && cfg.top_k > 0 && cfg.top_k <= 64;
        std::array<int32_t, 2048> penalty_host{};
        auto upload_penalty_ids = [&](const int32_t *hist, int hist_len) {
            if (!hist || hist_len <= 0 || !(cfg.presence_penalty > 0.0f))
                return 0;
            const int start = hist_len > 2048 ? hist_len - 2048 : 0;
            constexpr int kTableSize = 4096;
            constexpr uint32_t kTableMask = kTableSize - 1;
            int32_t seen_tab[kTableSize];
            std::fill_n(seen_tab, kTableSize, -1);
            int count = 0;
            for (int i = hist_len - 1; i >= start; --i) {
                const int32_t token = hist[i];
                if (token < 0 || token >= V)
                    continue;
                uint32_t slot = (static_cast<uint32_t>(token) * 2654435761u) & kTableMask;
                while (seen_tab[slot] != -1 && seen_tab[slot] != token)
                    slot = (slot + 1u) & kTableMask;
                if (seen_tab[slot] == token)
                    continue;
                seen_tab[slot] = token;
                penalty_host[static_cast<std::size_t>(count++)] = token;
            }
            if (count > 0)
                check(navisalt_hip_a2_h2d(gpu.ctx, penalty_ids, penalty_host.data(),
                                          static_cast<std::size_t>(count) * sizeof(int32_t)));
            return count;
        };
        auto topk_distribution = [&](float *d_logits) {
            if (seq && seq_len > 10) {
                spec::DryPenaltyEntry entries[64];
                const int n_dry = spec::collect_dry_penalties(seq, seq_len, entries, 64);
                if (n_dry > 0) {
                    std::array<int32_t, 64> ids_host{};
                    std::array<float, 64> vals_host{};
                    for (int j = 0; j < n_dry; ++j) {
                        ids_host[static_cast<std::size_t>(j)] = entries[j].token;
                        vals_host[static_cast<std::size_t>(j)] = entries[j].penalty;
                    }
                    check(navisalt_hip_a2_h2d(gpu.ctx, dry_ids, ids_host.data(),
                                              static_cast<std::size_t>(n_dry) * sizeof(int32_t)));
                    check(navisalt_hip_a2_h2d(gpu.ctx, dry_vals, vals_host.data(),
                                              static_cast<std::size_t>(n_dry) * sizeof(float)));
                    check(navisalt_a2_apply_penalties_async(gpu.ctx, d_logits, V, dry_ids, dry_vals,
                                                            n_dry));
                }
            }
            const int n_penalty = upload_penalty_ids(history, history_len);
            check(navisalt_a2_penalty_topk_async(gpu.ctx, d_logits, V, penalty_ids, n_penalty,
                                                 cfg.presence_penalty, cfg.top_k, topk_ids, topk_vals));
            std::array<int32_t, 64> host_ids{};
            std::array<float, 64> host_vals{};
            check(navisalt_hip_a2_d2h(gpu.ctx, host_ids.data(), topk_ids,
                                      static_cast<std::size_t>(cfg.top_k) * sizeof(int32_t)));
            check(navisalt_hip_a2_d2h(gpu.ctx, host_vals.data(), topk_vals,
                                      static_cast<std::size_t>(cfg.top_k) * sizeof(float)));
            return spec::build_sampling_distribution(host_vals.data(), cfg.top_k, host_ids.data(),
                                                     temp, cfg.top_k, cfg.top_p);
        };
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
            if (!fast_topk)
                check(navisalt_hip_a2_d2h(gpu.ctx, scores.data(), gpu.y, V * sizeof(float)));
        }
        if (temp > 0) {
            if (sign) {
                std::array<int32_t, 1024> token_ids{};
                for (int i = 0; i < 1024; i++)
                    token_ids[i] = static_cast<int32_t>(selected[i]);
                if (history)
                    spec::apply_presence_penalty(scores.data(), 1024, token_ids.data(), history,
                                                 history_len, cfg.presence_penalty);
                if (seq && seq_len > 10)
                    spec::apply_dry_penalty(scores.data(), 1024, token_ids.data(), seq, seq_len);
                auto dist = spec::build_sampling_distribution(scores.data(), 1024, token_ids.data(),
                                                              temp, cfg.top_k, cfg.top_p);
                require(!dist.empty(), "Empty sampling distribution");
                return spec::sample_distribution(dist, rng);
            }
            if (fast_topk) {
                auto dist = topk_distribution(gpu.y);
                require(!dist.empty(), "Empty sampling distribution");
                return spec::sample_distribution(dist, rng);
            }
            if (history)
                spec::apply_presence_penalty(scores.data(), V, nullptr, history, history_len,
                                             cfg.presence_penalty);
            if (seq && seq_len > 10)
                spec::apply_dry_penalty(scores.data(), V, nullptr, seq, seq_len);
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
void Qwen4RealRuntime::update_runtime_config(float top_p, int top_k, float presence_penalty,
                                              bool no_think) {
    impl->live_top_p.store(top_p, std::memory_order_relaxed);
    impl->live_top_k.store(top_k, std::memory_order_relaxed);
    impl->live_presence_penalty.store(presence_penalty, std::memory_order_relaxed);
    impl->live_no_think.store(no_think, std::memory_order_relaxed);
}
LiveProgress Qwen4RealRuntime::live_progress() const {
    const auto &r = *impl;
    LiveProgress p;
    p.phase = r.prog_phase.load(std::memory_order_relaxed);
    p.prefill_done = r.prog_prefill_done.load(std::memory_order_relaxed);
    p.prefill_total = r.prog_prefill_total.load(std::memory_order_relaxed);
    p.prefill_cached = r.prog_prefill_cached.load(std::memory_order_relaxed);
    p.decode_done = r.prog_decode_done.load(std::memory_order_relaxed);
    p.decode_limit = r.prog_decode_limit.load(std::memory_order_relaxed);
    p.context_used = r.prog_context_used.load(std::memory_order_relaxed);
    p.kv_vram_cap = std::min(r.cfg.max_seq, kInitialVramKvCap);
    p.kv_spilled = r.prog_kv_spilled.load(std::memory_order_relaxed);
    p.vram_experts = r.resident;
    p.tok_s = r.prog_tok_s.load(std::memory_order_relaxed);
    return p;
}
void Qwen4RealRuntime::generate(const std::string &prompt, int count, float temp, bool raw, std::string *out,
                                RealRunStats *stats, bool stream) {
    generate(prompt, count, temp, raw, out, stats, stream, {});
}
void Qwen4RealRuntime::generate(const std::string &prompt, int count, float temp, bool raw, std::string *out,
                                RealRunStats *stats, bool stream,
                                const std::function<bool(const std::string &)> &on_piece,
                                int no_think_override) {
    auto &r = *impl;
    r.cfg.top_p = r.live_top_p.load(std::memory_order_relaxed);
    r.cfg.top_k = r.live_top_k.load(std::memory_order_relaxed);
    r.cfg.presence_penalty = r.live_presence_penalty.load(std::memory_order_relaxed);
    r.cfg.no_think = r.live_no_think.load(std::memory_order_relaxed);
    // Leave no reusable KV on exceptions.
    std::vector<int32_t> previous_kv;
    previous_kv.swap(r.live_kv_tokens);
    require(count > 0 && temp >= 0 && std::isfinite(temp), "Invalid generation parameters");
    require(r.cfg.top_p >= 0.f && r.cfg.top_p <= 1.f && r.cfg.top_k >= 0, "Invalid top_p/top_k");
    if (r.cfg.seed != 0)
        r.rng.seed(r.cfg.seed);
    const bool eff_no_think = (no_think_override < 0) ? r.cfg.no_think : (no_think_override != 0);
    auto tokens =
        r.tokenizer.encode(raw ? prompt
                               : "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n" +
                                     (eff_no_think ? "<think>\n\n</think>\n\n" : "<think>"));
    require(!tokens.empty(), "Empty input");
    require(tokens.size() <= size_t(r.cfg.max_seq), "Prompt exceeds max_seq");
    const size_t avail = size_t(r.cfg.max_seq) - tokens.size() + 1;
    if (size_t(count) > avail)
        count = int(avail);
    if (out)
        out->clear();
    int end = r.tokenizer.token_to_id.at("<|im_end|>"), eot = r.tokenizer.token_to_id.at("<|endoftext|>");
    r.sparse = tokens.size() + count - 1 > 2048;
    r.scores.resize(r.sign ? 1024 : (temp > 0 ? V : 0));
    RealRunStats s;
    s.vram_experts_per_layer = r.resident;
    s.prefill_tokens = static_cast<int>(tokens.size());
    const int prompt_len = s.prefill_tokens;
    auto start = Clock::now();
    bool speculative = r.cfg.spec_mode != SpecMode::NONE;
    spec::SuffixAutomaton sam;
    spec::TurboMtpController controller;
    if (speculative)
        sam.seed_document(tokens.data(), tokens.size());
    if (r.mtp) {
        r.mtp->base = std::max(0, s.prefill_tokens - 64) / 4 * 4;
        if (r.mtp->kv_pinned)
            r.mtp->reclaim_kv_to_vram(size_t(std::max(0, r.cfg.vram_reserve_mib - 32)) * 1024 * 1024);
        r.mtp->ensure_kv_capacity(std::min<int>(s.prefill_tokens - r.mtp->base + 64, r.cfg.max_seq), 0);
    }
    s.prefix_cached_tokens = r.restore_prefix(tokens, previous_kv);
    const int initial_needed = std::min<int>(s.prefill_tokens + 16, r.cfg.max_seq);
    const int vram_kv_cap = std::min(r.cfg.max_seq, kInitialVramKvCap);
    if (r.kv_pinned && initial_needed <= vram_kv_cap)
        r.reclaim_kv_to_vram(s.prefix_cached_tokens);
    r.ensure_kv_capacity(initial_needed, s.prefix_cached_tokens);
    const int save_at = (r.mtp ? r.mtp->base : prompt_len - 1) / Impl::B * Impl::B;
    struct ProgressGuard {
        std::atomic<int> &phase;
        ~ProgressGuard() { phase.store(0, std::memory_order_relaxed); }
    } prog_guard{r.prog_phase};
    r.prog_phase.store(1, std::memory_order_relaxed);
    r.prog_prefill_total.store(prompt_len, std::memory_order_relaxed);
    r.prog_prefill_cached.store(s.prefix_cached_tokens, std::memory_order_relaxed);
    r.prog_prefill_done.store(s.prefix_cached_tokens, std::memory_order_relaxed);
    r.prog_decode_done.store(0, std::memory_order_relaxed);
    r.prog_decode_limit.store(count, std::memory_order_relaxed);
    r.prog_context_used.store(s.prefix_cached_tokens, std::memory_order_relaxed);
    r.prog_kv_spilled.store(r.kv_pinned, std::memory_order_relaxed);
    r.prog_tok_s.store(0.0f, std::memory_order_relaxed);
    int last = 0;
    for (int i = s.prefix_cached_tokens; i < prompt_len;) {
        // Resume on the cold batch boundaries, including the switch to sparse attention at 2048.
        int n = std::min(Impl::B - i % Impl::B, prompt_len - i);
        r.step(tokens.data(), i, n, false, false);
        if (r.mtp && i + n > r.mtp->base)
            r.prime_pairs(tokens.data(), i, std::min(n, s.prefill_tokens - i - 1));
        i += n;
        last = n - 1;
        if (i == save_at)
            r.save_prefix(tokens, i);
        r.prog_prefill_done.store(i, std::memory_order_relaxed);
        r.prog_context_used.store(i, std::memory_order_relaxed);
        r.prog_kv_spilled.store(r.kv_pinned, std::memory_order_relaxed);
        const double ms_so_far = std::max(1.0, elapsed(start));
        r.prog_tok_s.store(static_cast<float>(1000.0 * (i - s.prefix_cached_tokens) / ms_so_far),
                           std::memory_order_relaxed);
    }
    int next = r.predict(temp, last, false);
    s.prefill_ms = elapsed(start);
    s.prefill_tok_s = 1000 * s.prefill_tokens / s.prefill_ms;
    if (stats) {
        stats->prefill_tokens = s.prefill_tokens;
        stats->prefix_cached_tokens = s.prefix_cached_tokens;
    }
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
        return !on_piece || on_piece(piece);
    };
    int emitted = 0;
    bool aborted = false;
    r.prog_phase.store(2, std::memory_order_relaxed);
    r.prog_prefill_done.store(prompt_len, std::memory_order_relaxed);
    r.prog_context_used.store(prompt_len, std::memory_order_relaxed);
    r.prog_kv_spilled.store(r.kv_pinned, std::memory_order_relaxed);
    while (emitted < count && !stop(next)) {
        if (!emit(next)) {
            aborted = true;
            break;
        }
        if (++emitted == count)
            break;
        start = Clock::now();
        int pos = tokens.size();
        if (r.mtp) {
            int local = pos - r.mtp->base;
            r.mtp->ensure_kv_capacity(std::min<int>(local + 8, r.cfg.max_seq), std::max(0, local));
        }
        tokens.push_back(next);
        spec::DraftBatch draft;
        int limit = std::min(4, count - emitted - 1);
        if (speculative && limit) {
            controller.config.sam_first_batch = r.mtp ? std::min(limit, 3) : limit;
            int32_t candidates[3]{};
            float confidence[3]{};
            int k = 0;
            if (r.mtp) {
                auto begin = Clock::now();
                k = r.chain(last, pos - 1, next, std::min(3, limit), candidates, confidence,
                            controller.config);
                s.mtp_ms += elapsed(begin);
            }
            draft = controller.propose(tokens.data(), tokens.size(), candidates, confidence, k, &sam,
                                       r.mtp ? 4 : 3);
        }
        int n = draft.count + 1;
        tokens.insert(tokens.end(), draft.tokens, draft.tokens + draft.count);
        auto verify = Clock::now();
        r.ensure_kv_capacity(std::min<int>(pos + n, r.cfg.max_seq), pos);
        r.step(tokens.data(), pos, n, n > 1, r.cfg.profile);
        std::array<int32_t, Impl::B> target{};
        std::vector<spec::SamplingDistribution> target_dist;
        const int32_t *history = tokens.data() + prompt_len;
        const int history_len = pos - prompt_len + 1;
        if (temp > 0)
            target_dist = r.predict_distributions(n, temp, r.cfg.profile, history, history_len,
                                                  history, history_len);
        else
            target = r.predict_batch(n, temp, r.cfg.profile, history, history_len);
        if (r.cfg.profile)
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
        r.prog_decode_done.store(emitted + accepted, std::memory_order_relaxed);
        r.prog_context_used.store(static_cast<int>(tokens.size()), std::memory_order_relaxed);
        r.prog_kv_spilled.store(r.kv_pinned, std::memory_order_relaxed);
        r.prog_tok_s.store(
            static_cast<float>(s.decode_ms > 0.0 ? (1000.0 * s.decode_tokens / s.decode_ms) : 0.0),
            std::memory_order_relaxed);
        for (int j = 0; j < accepted; j++) {
            if (!emit(target[j])) {
                aborted = true;
                break;
            }
        }
        emitted += accepted;
        if (aborted)
            break;
    }
    // The final prediction has not been stepped. tokens contains only
    // verified input rows, with any rejected suffix already rolled back.
    if (tokens.size() >= 16)
        r.save_prefix(tokens, tokens.size());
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
    r.live_kv_tokens = std::move(tokens);
    r.live_kv_sparse = r.sparse;
}
} // namespace navisalt::qwen4
