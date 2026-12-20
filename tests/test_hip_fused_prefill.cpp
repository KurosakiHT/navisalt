#include "hip_fused_api.h"
#include "navisalt/hardware_probe.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using Vec = std::vector<float>;
void check(int status, const char *name) {
    if (status)
        throw std::runtime_error(std::string(name) + " failed with status " + std::to_string(status));
}
#define CHECK(expr) check((expr), #expr)
template <class T> T symbol(void *lib, const char *name) {
    auto p = dlsym(lib, name);
    if (!p)
        throw std::runtime_error(dlerror());
    return reinterpret_cast<T>(p);
}
struct Device {
    void *lib;
    NavisaltHipFusedCtx *ctx{};
    std::vector<void *> allocations;
    float *state{};
#define LOAD(name)                                                                                      \
    decltype(&navisalt_##name) name = symbol<decltype(&navisalt_##name)>(lib, "navisalt_" #name)
    LOAD(hip_fused_create);
    LOAD(hip_fused_destroy);
    LOAD(hip_fused_sync);
    LOAD(hip_malloc);
    LOAD(hip_free);
    LOAD(hip_memcpy_h2d);
    LOAD(hip_memcpy_d2h);
    LOAD(hip_event_start);
    LOAD(hip_event_elapsed_ms);
    LOAD(fused_hc_deltanet_alloc);
    LOAD(fused_hc_deltanet_free);
    LOAD(fused_hc_deltanet_upload_state);
    LOAD(fused_hc_deltanet_download_state);
    LOAD(fused_hc_deltanet_step_async);
    LOAD(prefill_gemm_f32);
    LOAD(prefill_gemm_q8_0);
    LOAD(moe_topk_q8_0_async);
    LOAD(moe_batch_async);
    LOAD(lm_head_pack_1bit);
    LOAD(lm_head_sieve_q8_0_async);
    LOAD(qsa_int8_decode_resident_async);
    LOAD(qsa_batch_async);
#undef LOAD
    explicit Device(void *handle) : lib(handle) { CHECK(hip_fused_create(&ctx, 256)); }
    ~Device() {
        if (state)
            fused_hc_deltanet_free(state);
        for (auto p : allocations)
            hip_free(p);
        hip_fused_destroy(ctx);
    }
    template <class T = float> T *alloc(size_t n) {
        void *p = nullptr;
        CHECK(hip_malloc(&p, n * sizeof(T)));
        allocations.push_back(p);
        return static_cast<T *>(p);
    }
    template <class T> T *put(const std::vector<T> &x) {
        auto p = alloc<T>(x.size());
        CHECK(hip_memcpy_h2d(ctx, p, x.data(), x.size() * sizeof(T)));
        return p;
    }
    Vec get(float *p, size_t n) {
        Vec x(n);
        CHECK(hip_memcpy_d2h(ctx, x.data(), p, n * sizeof(float)));
        return x;
    }
    template <class F> float measure(F run, int repeats = 20) {
        run();
        CHECK(hip_fused_sync(ctx));
        CHECK(hip_event_start(ctx));
        for (int i = 0; i < repeats; i++)
            run();
        float ms = 0;
        CHECK(hip_event_elapsed_ms(ctx, &ms));
        if (!(ms > 0))
            throw std::runtime_error("Invalid event time");
        return ms / repeats;
    }
};
std::mt19937 rng(1234);
Vec random_vec(size_t n, float range = 0.1f) {
    Vec x(n);
    std::uniform_real_distribution<float> dist(-range, range);
    for (float &v : x)
        v = dist(rng);
    return x;
}
float error(const Vec &ref, const Vec &got, float limit) {
    float result = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        float diff = std::abs(ref[i] - got.at(i));
        if (!(diff < limit))
            throw std::runtime_error("Mismatch at " + std::to_string(i) + " error " +
                                     std::to_string(diff));
        result = std::max(result, diff);
    }
    return result;
}
void recurrent(Device &gpu) {
    constexpr int S = 4, H = 16, D = 128, L = H * D;
    constexpr float eps = 1e-5f;
    Vec in = random_vec(L * S), mix = {.3f, -.2f, .6f, .4f}, comb = {.5f, .2f, -.7f, .8f},
        w = random_vec(L, 2);
    Vec q = random_vec(L), k = random_vec(L), v = random_vec(L), beta = random_vec(H, .8f),
        decay = random_vec(H, .1f);
    for (auto &f : decay)
        f += .89f;
    Vec state = random_vec(H * D * D), norm(L), out(L * S);
    auto a = gpu.put(in), b = gpu.alloc(out.size()), m = gpu.put(mix), r = gpu.put(w),
         co = gpu.put(comb), dq = gpu.put(q), dk = gpu.put(k), dv = gpu.put(v), db = gpu.put(beta),
         dd = gpu.put(decay), dn = gpu.alloc(L);
    CHECK(gpu.fused_hc_deltanet_alloc(&gpu.state, H, D));
    auto reset = [&] {
        CHECK(gpu.fused_hc_deltanet_upload_state(gpu.ctx, gpu.state, state.data(), state.size()));
    };
    auto step = [&] {
        CHECK(gpu.fused_hc_deltanet_step_async(gpu.ctx, a, b, m, r, co, dq, dk, dv, db, dd, gpu.state, S,
                                               H, D, eps, dn));
        std::swap(a, b);
    };
    // An even warmup/timing count leaves the original pointer order intact.
    reset();
    float us = gpu.measure([&] {
        for (int t = 0; t < 4; t++)
            step();
    }) * 250;
    reset();
    CHECK(gpu.hip_memcpy_h2d(gpu.ctx, a, in.data(), in.size() * sizeof(float)));
    float en = 0, eo = 0, es = 0;
    for (int t = 0; t < 4; t++) {
        step();
        float ss = 0;
        for (int i = 0; i < L; i++) {
            norm[i] = 0;
            for (int s = 0; s < S; s++)
                norm[i] += mix[s] * in[s * L + i];
            ss += norm[i] * norm[i];
        }
        for (int i = 0; i < L; i++)
            norm[i] = norm[i] / std::sqrt(ss / L + eps) * w[i];
        for (int h = 0; h < H; h++)
            for (int c = 0; c < D; c++) {
                int i = h * D + c;
                float kv = 0, sum = 0;
                for (int j = 0; j < D; j++) {
                    float &f = state[(h * D + j) * D + c];
                    f *= decay[h];
                    kv += f * k[h * D + j];
                }
                float delta = (v[i] - kv) * beta[h];
                for (int j = 0; j < D; j++) {
                    float &f = state[(h * D + j) * D + c];
                    f += k[h * D + j] * delta;
                    sum += q[h * D + j] * f;
                }
                for (int s = 0; s < S; s++)
                    out[s * L + i] = in[s * L + i] + comb[s] * sum;
            }
        Vec actual(state.size());
        CHECK(gpu.fused_hc_deltanet_download_state(gpu.ctx, actual.data(), gpu.state, actual.size()));
        es = std::max(es, error(state, actual, 1e-4f));
        en = std::max(en, error(norm, gpu.get(dn, L), 1e-4f));
        eo = std::max(eo, error(out, gpu.get(a, out.size()), 1e-4f));
        in.swap(out);
    }
    printf("HC+DeltaNet 4 steps max_abs_err normed=%.9g streams_out=%.9g state=%.9g %.3f us/step\n", en,
           eo, es, us);
}
struct Block {
    uint16_t scale;
    int8_t qs[32];
};
static_assert(sizeof(Block) == 34);
using Pool = std::vector<Block>;
Pool pool(size_t n) {
    Pool w(n / 32);
    for (auto &block : w) {
        block.scale = (rng() & 1) ? 0x1400 : 0x1000;
        for (auto &v : block.qs)
            v = int(rng() % 255) - 127;
    }
    return w;
}
float dot(const float *x, const Block *w, int K) {
    float sum = 0;
    for (int p = 0; p < K / 32; p++) {
        float scale = w[p].scale == 0x1400 ? 1.f / 1024 : 1.f / 2048;
        for (int j = 0; j < 32; j++)
            sum += x[p * 32 + j] * (w[p].qs[j] * scale);
    }
    return sum;
}
void sieve(Device &gpu) {
    constexpr int H = 2048, V = 4099, K = 1024;
    auto x = random_vec(H);
    auto w = pool(size_t(V) * H);
    // The final row attains the maximum possible exact dot. The other
    // random rows exercise selection, including ties at the cutoff.
    for (int i = 0; i < H; i++) {
        auto &block = w[(V - 1) * (H / 32) + i / 32];
        block.scale = 0x1400;
        block.qs[i % 32] = x[i] >= 0 ? 127 : -127;
    }
    std::vector<int> order(V), similarity(V);
    Vec ref(V);
    for (int r = 0; r < V; r++) {
        order[r] = r;
        auto row = w.data() + r * (H / 32);
        ref[r] = dot(x.data(), row, H);
        for (int i = 0; i < H; i++)
            similarity[r] += (x[i] >= 0) == (row[i / 32].qs[i % 32] >= 0);
    }
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return similarity[a] > similarity[b]; });
    order.resize(K);
    std::sort(order.begin(), order.end());
    auto dw = gpu.put(w);
    auto sign = gpu.alloc<uint32_t>(V * (H / 32)), ids = gpu.alloc<uint32_t>(K);
    auto dx = gpu.put(x), scores = gpu.alloc(K), value = gpu.alloc(1);
    auto best = gpu.alloc<int32_t>(1);
    CHECK(gpu.lm_head_pack_1bit(gpu.ctx, dw, sign, V, H));
    CHECK(gpu.lm_head_sieve_q8_0_async(gpu.ctx, dx, sign, dw, ids, scores, best, value, V, H, K));
    std::vector<uint32_t> got(K);
    int32_t id;
    CHECK(gpu.hip_memcpy_d2h(gpu.ctx, got.data(), ids, K * sizeof(uint32_t)));
    CHECK(gpu.hip_memcpy_d2h(gpu.ctx, &id, best, sizeof(id)));
    Vec want(K);
    for (int i = 0; i < K; i++)
        want[i] = ref.at(got[i]);
    std::sort(got.begin(), got.end());
    if (!std::equal(got.begin(), got.end(), order.begin()) ||
        id != std::max_element(ref.begin(), ref.end()) - ref.begin())
        throw std::runtime_error("Wrong shortlist or exact winner");
    error({ref[id]}, gpu.get(value, 1), 1e-4f);
    printf("LM sign top-1024 winner %d max_abs_err %.9g\n", id, error(want, gpu.get(scores, K), 1e-4f));
}
void sieve_nonfinite(Device &gpu) {
    constexpr int H = 2048, V = 64, K = 32;
    auto x = random_vec(H);
    auto w = pool(size_t(V) * H);
    for (int r = 0; r < V; ++r) {
        auto row = w.data() + r * (H / 32);
        for (int b = 0; b < H / 32; ++b) {
            row[b].scale = 0x1000;
            for (int j = 0; j < 32; ++j)
                row[b].qs[j] = 1;
        }
    }
    auto set_scale = [&](int r, uint16_t scale) {
        for (int b = 0; b < H / 32; ++b)
            w[r * (H / 32) + b].scale = scale;
    };
    set_scale(0, 0x7e00); // NaN
    set_scale(1, 0x7c00); // +Inf
    set_scale(2, 0xfc00); // -Inf
    auto dw = gpu.put(w);
    auto sign = gpu.alloc<uint32_t>(V * (H / 32)), ids = gpu.alloc<uint32_t>(K);
    auto dx = gpu.put(x), scores = gpu.alloc(K), value = gpu.alloc(1);
    auto best = gpu.alloc<int32_t>(1);
    CHECK(gpu.lm_head_pack_1bit(gpu.ctx, dw, sign, V, H));
    CHECK(gpu.lm_head_sieve_q8_0_async(gpu.ctx, dx, sign, dw, ids, scores, best, value, V, H, K));
    int32_t id = 0;
    float val = 0.0f;
    CHECK(gpu.hip_memcpy_d2h(gpu.ctx, &id, best, sizeof(id)));
    CHECK(gpu.hip_memcpy_d2h(gpu.ctx, &val, value, sizeof(val)));
    if (id != 3 || !std::isfinite(val))
        throw std::runtime_error("Non-finite shortlist score won argmax");
    for (int r = 0; r < V; ++r)
        set_scale(r, 0x7e00);
    auto dw_bad = gpu.put(w);
    CHECK(gpu.lm_head_sieve_q8_0_async(gpu.ctx, dx, sign, dw_bad, ids, scores, best, value, V, H, K));
    CHECK(gpu.hip_memcpy_d2h(gpu.ctx, &id, best, sizeof(id)));
    CHECK(gpu.hip_memcpy_d2h(gpu.ctx, &val, value, sizeof(val)));
    if (id != -1 || !std::isinf(val) || val > 0)
        throw std::runtime_error("All-non-finite shortlist did not return invalid winner");
    printf("LM non-finite shortlist rows skipped (best=%d)\n", 3);
}
void resident(Device &gpu) {
    constexpr int N = 16, M = 4, D = 128, T = 137, B = 3;
    Vec q = random_vec(B * N * D, 2), ks(T * M), vs(T * M), ref(B * N * D);
    std::vector<int8_t> kv(T * 2 * M * D);
    for (auto &v : kv)
        v = int(rng() % 255) - 127;
    for (int i = 0; i < T * M; i++) {
        ks[i] = .002f * (1 + i % 19);
        vs[i] = .001f * (1 + i % 11);
    }
    float scale = 1 / std::sqrt(float(D));
    auto dq = gpu.put(q), dk = gpu.put(ks), dv = gpu.put(vs), out = gpu.alloc(B * N * D);
    auto cache = gpu.put(kv);
    for (int first : {1, T - B + 1}) {
        for (int b = 0; b < B; b++)
            for (int h = 0; h < N; h++) {
                int g = h / (N / M), offset = (b * N + h) * D;
                Vec logits(first + b);
                for (int t = 0; t < first + b; t++) {
                    for (int i = 0; i < D; i++)
                        logits[t] += q[offset + i] * (kv[(t * 2 * M + g) * D + i] * ks[t * M + g]);
                    logits[t] *= scale;
                }
                float peak = *std::max_element(logits.begin(), logits.end()), z = 0;
                for (auto &v : logits) {
                    v = std::exp(v - peak);
                    z += v;
                }
                for (int i = 0; i < D; i++) {
                    float sum = 0;
                    for (int t = 0; t < first + b; t++)
                        sum += logits[t] * kv[(t * 2 * M + M + g) * D + i] * vs[t * M + g];
                    ref[offset + i] = sum / z;
                }
            }
        CHECK(
            gpu.qsa_int8_decode_resident_async(gpu.ctx, dq, cache, dk, dv, out, N, M, D, first, scale));
        error(Vec(ref.begin(), ref.begin() + N * D), gpu.get(out, N * D), 1e-4f);
        CHECK(gpu.qsa_batch_async(gpu.ctx, dq, cache, dk, dv, out, N, M, D, first, scale, B));
        printf("Resident QSA first_len=%d max_abs_err %.9g\n", first,
               error(ref, gpu.get(out, ref.size()), 1e-4f));
    }
}
void gemm(Device &gpu, int B, int K, int N, bool quant) {
    auto a = random_vec(B * K);
    auto x = gpu.put(a), out = gpu.alloc(B * N);
    Vec ref(B * N);
    float ms;
    if (quant) {
        auto w = pool(K * N);
        auto dev = gpu.put(w);
        ms = gpu.measure([&] { CHECK(gpu.prefill_gemm_q8_0(gpu.ctx, x, dev, out, B, K, N)); });
#pragma omp parallel for
        for (int i = 0; i < B * N; i++)
            ref[i] = dot(a.data() + i / N * K, w.data() + i % N * (K / 32), K);
    } else {
        auto w = random_vec(N * K);
        auto dev = gpu.put(w);
        ms = gpu.measure([&] { CHECK(gpu.prefill_gemm_f32(gpu.ctx, x, dev, out, B, K, N)); });
#pragma omp parallel for
        for (int i = 0; i < B * N; i++) {
            float sum = 0;
            for (int j = 0; j < K; j++)
                sum += a[i / N * K + j] * w[i % N * K + j];
            ref[i] = sum;
        }
    }
    float err = error(ref, gpu.get(out, B * N), 1e-3f);
    printf("%s B=%d K=%d N=%d max_abs_err=%.9g %.6f ms %.4f %sFLOP/s\n", quant ? "Q8_0" : "hipBLAS F32",
           B, K, N, err, ms, 2. * B * K * N / ms / (quant ? 1e6 : 1e9), quant ? "G" : "T");
}
void moe(Device &gpu) {
    constexpr int H = 2048, I = 512, A = 8, P = 16;
    auto gate = pool(P * H * I), up = pool(P * H * I), down = pool(P * H * I);
    std::vector<int32_t> ids = {15, 7, 2, 9, 0, 13, 6, 1};
    Vec weights = {.25f, .2f, .16f, .13f, .1f, .08f, .05f, .03f}, x = random_vec(H, .5f), tmp(A * I),
        out(H);
    auto g = gpu.put(gate), u = gpu.put(up), d = gpu.put(down);
    auto idx = gpu.put(ids);
    auto input = gpu.put(x), wt = gpu.put(weights), scratch = gpu.alloc(A * I), result = gpu.alloc(H);
    float ms = gpu.measure([&] {
        CHECK(gpu.moe_topk_q8_0_async(gpu.ctx, input, g, u, d, idx, wt, scratch, result, A, H, I));
    });
#pragma omp parallel for
    for (int s = 0; s < A; s++)
        for (int i = 0; i < I; i++) {
            int p = (ids[s] * I + i) * (H / 32);
            float a = dot(x.data(), gate.data() + p, H);
            tmp[s * I + i] = a / (1 + std::exp(-a)) * dot(x.data(), up.data() + p, H);
        }
#pragma omp parallel for
    for (int h = 0; h < H; h++)
        for (int s = 0; s < A; s++)
            out[h] += weights[s] * dot(tmp.data() + s * I, down.data() + (ids[s] * H + h) * (I / 32), I);
    printf("MoE K=8 max_abs_err scratch=%.9g out=%.9g %.3f us/all 8 experts\n",
           error(tmp, gpu.get(scratch, A * I), 5e-3f), error(out, gpu.get(result, H), 5e-3f), ms * 1000);
    // Compare mixed routing to the CPU reference, masking one slot in
    // row two and routing row three entirely through CPU overflow.
    auto routes = ids;
    routes.insert(routes.end(), ids.begin(), ids.end());
    routes.back() = -1;
    routes.resize(3 * A, -1);
    Vec batch;
    for (int b = 0; b < 3; b++)
        batch.insert(batch.end(), x.begin(), x.end());
    auto outputs = gpu.alloc(3 * H);
    CHECK(gpu.moe_batch_async(gpu.ctx, gpu.put(batch), g, u, d, gpu.put(routes), wt,
                              gpu.alloc(3 * A * I), outputs, A, H, I, 3));
    out.resize(3 * H);
    for (int h = 0; h < H; h++)
        for (int s = 0; s < A - 1; s++)
            out[H + h] +=
                weights[s] * dot(tmp.data() + s * I, down.data() + (ids[s] * H + h) * (I / 32), I);
    error(out, gpu.get(outputs, 3 * H), 5e-3f);
}
// Some amdgpu drivers expose eviction only on the process DRM descriptors.
bool read_eviction(uint64_t &kib) {
    bool found = navisalt::read_amd_evicted_vram_kib(&kib);
    for (const auto &entry : std::filesystem::directory_iterator("/proc/self/fdinfo")) {
        std::ifstream file(entry.path());
        std::string line;
        while (std::getline(file, line)) {
            uint64_t value;
            if (std::sscanf(line.c_str(), "amd-evicted-vram: %lu", &value) == 1) {
                kib = std::max(kib, value);
                found = true;
            }
        }
    }
    return found;
}
} // namespace
int main() {
    try {
        void *lib = dlopen(FUSED_PLUGIN, RTLD_NOW | RTLD_LOCAL);
        if (!lib)
            throw std::runtime_error(dlerror());
        {
            Device gpu(lib);
            recurrent(gpu);
            gemm(gpu, 256, 2048, 2048, false);
            gemm(gpu, 128, 2048, 512, true);
            gemm(gpu, 5, 96, 67, true);
            gemm(gpu, 1, 2048, 67, true);
            gemm(gpu, 1, 2048, 67, false);
            moe(gpu);
            sieve(gpu);
            sieve_nonfinite(gpu);
            resident(gpu);
            auto mem = navisalt::probe_process_mem();
            uint64_t evicted = 0;
            bool available = read_eviction(evicted);
            printf("VmRSS=%lu kB VmSwap=%lu kB ", mem.vm_rss_kb, mem.vm_swap_kb);
            if (available)
                printf("amd-evicted-vram=%lu KiB\n", evicted);
            else
                puts("amd-evicted-vram unavailable");
            if (!mem.vm_rss_kb || mem.vm_swap_kb || (available && evicted))
                throw std::runtime_error("Memory gate failed");
        }
        dlclose(lib);
    } catch (const std::exception &e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
