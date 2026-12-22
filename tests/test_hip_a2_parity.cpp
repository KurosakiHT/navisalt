#include "hip_a2_api.h"
#include "../plugins/speculation/mtp_speculator.hpp"
#include "tiered_cache.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <hip/hip_runtime_api.h>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using Vec = std::vector<float>;
using Cache = navisalt::qwen4::TieredV2Cache;
void require(bool ok, const std::string &msg) {
    if (!ok)
        throw std::runtime_error(msg);
}
void check(int status) { require(!status, "HIP status " + std::to_string(status)); }
struct Device {
    void *lib = dlopen(NAVISALT_HIP_A2_PATH, RTLD_NOW | RTLD_LOCAL);
    template <class T> T load(const char *name) {
        require(lib, "dlopen failed");
        auto fn = reinterpret_cast<T>(dlsym(lib, name));
        require(fn, name);
        return fn;
    }
#define API(name)                                                                                            \
    decltype(&navisalt_hip_a2_##name) fn_##name =                                                            \
        load<decltype(&navisalt_hip_a2_##name)>("navisalt_hip_a2_" #name)
    API(create);
    API(destroy);
    API(sync);
    API(malloc);
    API(free);
    API(h2d);
    API(d2h);
    API(event_start);
    API(event_elapsed_ms);
    API(8l_gemv_async);
    API(4l_gemv_async);
    API(moe_topk_async);
    API(q8_0_gemv_async);
    API(q8_0_gemv_batch_async);
    API(batch_scratch);
    API(hc_async);
#undef API
    decltype(&navisalt_a2_indexed_attention) fn_indexed =
        load<decltype(&navisalt_a2_indexed_attention)>("navisalt_a2_indexed_attention");
    using MoeFn = int (*)(NavisaltHipA2Ctx *, A2Experts, const float *, float *, const float *, uint64_t, int);
    MoeFn fn_a2_moe = load<MoeFn>("navisalt_a2_moe");
    using PenaltyTopKFn = int (*)(NavisaltHipA2Ctx *, float *, int, const int32_t *, int, float, int,
                                  int32_t *, float *);
    PenaltyTopKFn fn_penalty_topk = load<PenaltyTopKFn>("navisalt_a2_penalty_topk_async");
    using ApplyPenaltiesFn = int (*)(NavisaltHipA2Ctx *, float *, int, const int32_t *, const float *,
                                     int);
    ApplyPenaltiesFn fn_apply_penalties =
        load<ApplyPenaltiesFn>("navisalt_a2_apply_penalties_async");
    NavisaltHipA2Ctx *c{};
    std::vector<void *> buffers;
    Device() { check(fn_create(&c)); }
    ~Device() {
        for (auto p : buffers)
            fn_free(c, p);
        fn_destroy(c);
        dlclose(lib);
    }
    template <class T> T *upload(const T *src, size_t n) {
        void *p = nullptr;
        check(fn_malloc(c, &p, n * sizeof(T)));
        buffers.push_back(p);
        if (src)
            check(fn_h2d(c, p, src, n * sizeof(T)));
        return static_cast<T *>(p);
    }
    void compare(const char *name, const float *ptr, const Vec &ref) {
        Vec got(ref.size());
        check(fn_d2h(c, got.data(), ptr, got.size() * 4));
        double xx = 0, yy = 0, xy = 0, err = 0, peak = 0;
        for (size_t i = 0; i < ref.size(); i++) {
            double x = ref[i], y = got[i];
            xx += x * x;
            yy += y * y;
            xy += x * y;
            err += (x - y) * (x - y);
            peak = std::max(peak, std::abs(x - y));
        }
        double cos = xy / std::sqrt(xx * yy), rel = std::sqrt(err / xx);
        printf("%s max_abs_err=%.10g relative_L2=%.10g cosine=%.12f\n", name, peak, rel, cos);
        require(cos > .9999 && rel < .01, "parity failed");
    }
};
uint64_t q4_layer_seed(int l, int sub) { return 0x40A3B000ULL + l * 16 + sub; }
struct Smooth {
    float attn[2048], out[4096], moe[2048], shared_dn[512], dn[512];
};
// Independent scalar reference. Restart the same sign sequence for each group.
Vec gemv(const uint8_t *m, const Vec &x, int rows, bool eight, uint64_t seed, const float *inv = nullptr,
         bool rotate = true) {
    int ng = x.size() / 256;
    Vec y(rows);
    for (int g = 0; g < ng; g++) {
        float a[256];
        uint64_t state = seed;
        for (int i = 0; i < 256; i++) {
            int j = g * 256 + i;
            a[i] = x[j] * (inv ? inv[j] : 1.f);
            uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            if (rotate && !((z ^ (z >> 31)) & 1))
                a[i] = -a[i];
        }
        if (rotate) {
            for (int h = 1; h < 256; h *= 2)
                for (int i = 0; i < 256; i += 2 * h)
                    for (int j = i; j < i + h; j++) {
                        float u = a[j], v = a[j + h];
                        a[j] = u + v;
                        a[j + h] = u - v;
                    }
            for (float &v : a)
                v /= 16.f;
        }
        float peak = 0;
        for (float v : a)
            peak = std::max(peak, std::abs(v));
        float scale = peak > 1e-12f ? peak / 31.f : 1.f;
        int q[256];
        for (int i = 0; i < 256; i++)
            q[i] = std::clamp(int(std::nearbyint(a[i] * (peak > 1e-12f ? 31.f / peak : 0.f))), -31, 31);
        for (int r = 0; r < rows; r++) {
            auto tile = m + (r / 16 * ng + g) * (eight ? 1568 : 1056);
            _Float16 alpha;
            memcpy(&alpha, tile + 2 * (r % 16), 2);
            int sum = 0;
            for (int i = 0; i < 256; i++) {
                unsigned p = tile[32 + i / 4 * 16 + r % 16] >> (i % 4);
                int code = (p & 1) + 2 * ((p >> 4) & 1);
                if (eight)
                    code += 4 * ((tile[1056 + i / 8 * 16 + r % 16] >> (i % 8)) & 1);
                sum += q[i] * (2 * code - (eight ? 7 : 3));
            }
            y[r] += sum * (float(alpha) * scale);
        }
    }
    return y;
}
float silu(float x) { return x / (1.f + std::exp(-x)); }
void layer(Device &d, Cache &cache, std::ifstream &file, int l, const Vec &x) {
    bool eight = l == 0;
    size_t bytes = eight ? 401408 : 270336, stride = cache.exp_bytes(l);
    require(cache.exp_fmt(l) == unsigned(eight) && stride == 2 * bytes + 401408, "unexpected expert format");
    Smooth s;
    file.seekg(cache.header().smooth_table_off + l * sizeof(s));
    require(bool(file.read(reinterpret_cast<char *>(&s), sizeof(s))), "smooth table");
    std::vector<uint8_t> pool(8 * stride);
    for (int i = 0; i < 8; i++) {
        file.seekg(cache.exp_off(l, i));
        require(bool(file.read(reinterpret_cast<char *>(pool.data() + i * stride), stride)), "expert read");
    }
    printf("Layer %d %s %zu B/expert\n", l, eight ? "A2_8L" : "HYBRID_25B", stride);
    auto m = d.upload(pool.data(), pool.size());
    auto dx = d.upload(x.data(), 2048), y = d.upload<float>(nullptr, 2048);
    auto seed = q4_layer_seed(l, 2), down = q4_layer_seed(l, 4);
    auto project = eight ? d.fn_8l_gemv_async : d.fn_4l_gemv_async;
    for (bool rotate : {true, false}) {
        check(project(d.c, m, dx, y, 512, 2048, seed, rotate));
        d.compare(rotate ? "GEMV" : "GEMV no FWHT", y,
                  gemv(pool.data(), x, 512, eight, seed, nullptr, rotate));
    }
    int32_t ids[] = {3, 7, 1, 4, 0, 6, 5, 2};
    float weights[] = {.31f, .21f, .16f, .11f, .09f, .06f, .04f, .02f};
    auto di = d.upload(ids, 8);
    auto dw = d.upload(weights, 8), moe = d.upload(s.moe, 2048), dn = d.upload(s.dn, 512);
    Vec ref(2048);
    for (int i = 0; i < 8; i++) {
        auto base = pool.data() + ids[i] * stride;
        auto a = gemv(base, x, 512, eight, seed, s.moe);
        auto b = gemv(base + bytes, x, 512, eight, seed, s.moe);
        for (int j = 0; j < 512; j++)
            a[j] = silu(a[j]) * b[j];
        auto v = gemv(base + 2 * bytes, a, 2048, true, down, s.dn);
        for (int j = 0; j < 2048; j++)
            ref[j] += weights[i] * v[j];
    }
    auto run = [&] {
        check(d.fn_moe_topk_async(d.c, dx, moe, dn, m, stride, eight, di, dw, y, 8, seed, seed, down));
    };
    run();
    d.compare("Top-8", y, ref);
    for (int i = 0; i < 50; i++)
        run();
    check(d.fn_event_start(d.c));
    for (int i = 0; i < 500; i++)
        run();
    float ms;
    check(d.fn_event_elapsed_ms(d.c, &ms));
    printf("Top-8 mean %.3f us (500 iterations)\n", ms * 2);
}
void hc(Device &d, Cache &cache, const Vec &x) {
    // DeltaNet layer 0: QKV, gate, SSM out, shared expert.
    constexpr size_t core = (16 + 8 + 8 + 3) * 401408;
    constexpr size_t bytes = 2 * 401408;
    auto base = cache.dense_layer_ptr(0);
    require(base && cache.header().dense_layer_off[1] >= core + 2 * bytes, "missing HC matrices");
    auto m = d.upload(base + core, 2 * bytes);
    auto dx = d.upload(x.data(), 8192), y = d.upload<float>(nullptr, 2048), inj = d.upload<float>(nullptr, 4);
    std::vector<uint8_t> q(4 * 256 * 34);
    Vec ref(4);
    for (int i = 0; i < 1024; i++) {
        auto alpha = static_cast<_Float16>((i % 7 + 1) / 1024.f);
        memcpy(q.data() + i * 34, &alpha, 2);
        for (int j = 0; j < 32; j++) {
            int v = (i * 71 + j * 13) % 255 - 127;
            q[i * 34 + 2 + j] = uint8_t(v);
            ref[i / 256] += float(alpha) * v * x[(i % 256) * 32 + j];
        }
    }
    auto dq = d.upload(q.data(), q.size());
    check(d.fn_q8_0_gemv_async(d.c, dq, dx, inj, 4, 8192));
    d.compare("Q8_0 synthetic", inj, ref);
    auto sd = q4_layer_seed(0, 5), su = q4_layer_seed(0, 6);
    check(d.fn_hc_async(d.c, dx, m, m + bytes, dq, y, inj, sd, su));
    for (auto &v : ref)
        v *= .25f;
    d.compare("HC inject", inj, ref);
    auto lo = gemv(base + core, x, 256, true, sd);
    for (float &v : lo)
        v = silu(.25f * v);
    auto gate = gemv(base + core + bytes, lo, 8192, true, su);
    Vec mixed(2048);
    for (int i = 0; i < 8192; i++)
        mixed[i % 2048] += x[i] / (1.f + std::exp(-gate[i]));
    d.compare("HC mixed", y, mixed);
}
void q8_batch(Device &d) {
    constexpr int rows = 256, cols = 8192, n = 5;
    std::vector<uint8_t> q(size_t(rows) * (cols / 32) * 34);
    std::mt19937 rng(0x5158);
    for (size_t b = 0; b < q.size() / 34; b++) {
        auto block = q.data() + b * 34;
        float scale = 0.001f + float((b * 37) % 97) * 0.00005f;
        uint16_t bits = 0;
        _Float16 half = _Float16(scale);
        std::memcpy(&bits, &half, 2);
        std::memcpy(block, &bits, 2);
        for (int j = 0; j < 32; j++)
            block[2 + j] = uint8_t(int((b * 17 + j * 29) % 255) - 127);
    }
    Vec x(size_t(n) * cols);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    for (float &v : x)
        v = dist(rng);
    auto dm = d.upload(q.data(), q.size());
    auto dx = d.upload(x.data(), x.size());
    Vec ref(size_t(n) * rows), got(size_t(n) * rows);
    for (int r = 0; r < n; r++) {
        auto dy = d.upload<float>(nullptr, rows);
        check(d.fn_q8_0_gemv_async(d.c, dm, dx + size_t(r) * cols, dy, rows, cols));
        check(d.fn_d2h(d.c, ref.data() + size_t(r) * rows, dy, rows * sizeof(float)));
    }
    auto dy = d.upload<float>(nullptr, size_t(n) * rows);
    check(d.fn_q8_0_gemv_batch_async(d.c, dm, dx, dy, rows, cols, n));
    check(d.fn_d2h(d.c, got.data(), dy, got.size() * sizeof(float)));
    require(std::memcmp(ref.data(), got.data(), got.size() * sizeof(float)) == 0,
            "Q8_0 batch GEMV differs from per-row accumulation");
    size_t capacity = 0;
    float *scratch = d.fn_batch_scratch(d.c, &capacity);
    require(scratch && capacity >= static_cast<size_t>(n) * rows, "Q8_0 batch scratch too small");
    check(d.fn_q8_0_gemv_batch_async(d.c, dm, dx, scratch, rows, cols, n));
    check(d.fn_d2h(d.c, got.data(), scratch, got.size() * sizeof(float)));
    require(std::memcmp(ref.data(), got.data(), got.size() * sizeof(float)) == 0,
            "Q8_0 scratch batch GEMV differs from per-row accumulation");
    require(d.fn_q8_0_gemv_batch_async(d.c, dm, dx, dy, rows, cols, 0) != 0,
            "Q8_0 batch GEMV accepted zero rows");
    printf("Q8_0 batch GEMV matches per-row accumulation bitwise (%d x %d rows)\n", n, rows);
}
void compare_prefill(Device &d, const char *name, const float *batch, const float *single, size_t count) {
    Vec got(count), ref(count);
    check(d.fn_d2h(d.c, got.data(), batch, count * sizeof(float)));
    check(d.fn_d2h(d.c, ref.data(), single, count * sizeof(float)));
    float peak = 0;
    for (size_t i = 0; i < count; i++) {
        float diff = std::abs(got[i] - ref[i]);
        require(std::isfinite(diff), "nonfinite prefill result");
        peak = std::max(peak, diff);
    }
    printf("%s max_abs_err=%.10g\n", name, peak);
    require(peak < 1e-4f, name);
}

void check_k8_v4(Device &d) {
    static_assert(sizeof(A2KV) == 808);
    Vec p(9216), norm(256, 1), out(4096);
    for (int i = 0; i < 512; i++)
        p[8704 + i] = (i / 32) * ((i % 32) - 15.f) / 64.f;
    auto scale = d.upload(norm.data(), norm.size());
    auto kv = d.upload<A2KV>(nullptr, 1);
    auto y = d.upload<float>(nullptr, out.size());
    // Use dense attention directly so the sole token has unit softmax weight.
    auto attention = d.load<decltype(&navisalt_a2_attention)>("navisalt_a2_attention");
    check(attention(d.c, kv, scale, scale, d.upload(p.data(), p.size()), y, 1e-6f, 10000.f, 0, 1));
    A2KV slot{};
    check(d.fn_d2h(d.c, &slot, kv, sizeof slot));
    check(d.fn_d2h(d.c, out.data(), y, out.size() * sizeof(float)));
    float peak = 0;
    for (int i = 0; i < 512; i++) {
        _Float16 h;
        std::memcpy(&h, &slot.vs[i / 32], 2);
        float step = float(h);
        require(step == float(_Float16((i / 32) * .25f / 7)), "V scale mismatch");
        int q = (slot.v[i / 2] >> (4 * (i % 2))) & 15;
        require(q != 8, "INT4 value outside symmetric range");
        float value = float(q < 8 ? q : q - 16) * step;
        float error = std::abs(value - p[8704 + i]);
        require(error <= step * .501f, "INT4 reconstruction exceeds half step");
        peak = std::max(peak, error);
        for (int head = 0; head < 8; head++)
            require(out[(i / 256 * 8 + head) * 256 + i % 256] == value * .5f, "dense V decode");
    }
    printf("K8_V4 sizeof(A2KV)=%zu max_abs_err=%g\n", sizeof(A2KV), peak);
}

void indexed_prefill(Device &d, int pos) {
    constexpr int n = 16;
    int blocks = (pos + n + 3) / 4;
    std::mt19937 rng(721);
    Vec mixed(n * 2048), projection(n * 9216), norm(256, 1);
    for (auto &v : mixed)
        v = std::uniform_real_distribution<float>(-1, 1)(rng);
    for (auto &v : projection)
        v = std::uniform_real_distribution<float>(-1, 1)(rng);
    std::vector<uint16_t> weights(640 * 2048), pool(blocks * 128);
    for (auto &v : weights)
        v = (rng() & 1) ? 0x3c80 : 0xbc80; // BF16 +/- 1/64
    for (auto &v : pool)
        v = (rng() & 1) ? 0x3c00 : 0xbc00; // FP16 +/- 1
    std::vector<A2KV> history(pos + n);
    for (auto &kv : history) {
        for (int i = 0; i < 512; i++) {
            kv.k[i] = int(rng() % 127) - 63;
            if (!(i & 1)) {
                int lo = int(rng() % 15) - 7, hi = int(rng() % 15) - 7;
                kv.v[i / 2] = (lo & 15) | ((hi & 15) << 4);
            }
        }
        kv.ks[0] = kv.ks[1] = .02f;
        for (auto &scale : kv.vs)
            scale = 0x3000 + rng() % 1024;
    }
    auto w = d.upload(weights.data(), weights.size());
    auto scale = d.upload(norm.data(), norm.size());
    auto x = d.upload(mixed.data(), mixed.size());
    Vec sentinel(n * blocks, -1.f);
    auto run = [&](int step, A2KV *mapped = nullptr, int staged = 0) {
        auto kv = mapped ? mapped : d.upload(history.data(), history.size());
        auto p = d.upload(projection.data(), projection.size());
        auto out = d.upload<float>(nullptr, n * 4096);
        auto scores = d.upload(sentinel.data(), sentinel.size());
        A2Index idx{w, w + 128 * 2048, scale, scale, d.upload(pool.data(), pool.size()),
                    d.upload<float>(nullptr, 32 * 128), d.upload<float>(nullptr, n * 512),
                    scores, d.upload<int>(nullptr, n * 512), blocks, staged};
        for (int b = 0; b < n; b += step) {
            idx.scores = scores + b * blocks;
            check(d.fn_indexed(d.c, idx, x + b * 2048, kv, scale, scale, p + b * 9216,
                               out + b * 4096, 1e-6f, 10000.f, pos + b, step));
        }
        if (pos == 32768 && staged) {
            std::vector<int> selected(n * 512);
            check(d.fn_d2h(d.c, selected.data(), idx.selected, selected.size() * sizeof(int)));
            std::sort(selected.begin(), selected.end());
            auto count = std::unique(selected.begin(), selected.end()) - selected.begin();
            require(count > 4096, "expected staging overflow");
            printf("Mapped KV overflow fallback unique blocks=%td\n", count);
        }
        return std::pair{out, scores};
    };
    if (pos >= 4096) {
        void *host = nullptr, *mapped = nullptr;
        size_t bytes = history.size() * sizeof(A2KV);
        check(hipHostMalloc(&host, bytes, hipHostMallocMapped));
        check(hipHostGetDevicePointer(&mapped, host, 0));
        for (int step : {1, 4, 16}) {
            if (pos == 32768 && step != n)
                continue;
            Vec direct(n * 4096), staged(n * 4096);
            auto capture = [&](Vec &dst, int flag) {
                std::memcpy(host, history.data(), bytes);
                auto result = run(step, static_cast<A2KV *>(mapped), flag);
                check(d.fn_d2h(d.c, dst.data(), result.first, dst.size() * sizeof(float)));
            };
            capture(direct, 0);
            capture(staged, 1);
            require(std::memcmp(direct.data(), staged.data(), direct.size() * sizeof(float)) == 0,
                    "mapped KV staging mismatch");
            printf("Mapped KV exact parity pos=%d n=%d\n", pos, step);
        }
        check(hipHostFree(host));
        return;
    }
    auto batch = run(n), single = run(1);
    printf("Indexed attention n=%d pos=%d\n", n, pos);
    compare_prefill(d, "Index scores", batch.second, single.second, n * blocks);
    compare_prefill(d, "Indexed attention", batch.first, single.first, n * 4096);
    check(d.fn_d2h(d.c, sentinel.data(), batch.second, sentinel.size() * sizeof(float)));
    for (int b = 0; b < n; b++)
        for (int j = 0; j < blocks; j++) {
            bool valid = pos + b >= 2048 && j < (pos + b + 1) / 4;
            float score = sentinel[b * blocks + j];
            require(valid ? score >= 0 : score == -1, "noncausal index score");
        }
}

void cold_moe(Device &d) {
    constexpr int D = 2048, H = 8192, B = 4;
    // A2_8L expert: 3 matrices, each [rows/16 x cols/256] 1568-byte tiles.
    constexpr size_t tile = 1568, stride = 1204224, matrix = 401408;
    auto fill_a2 = [&](std::vector<uint8_t> &v, uint32_t salt, size_t tile_size = 1568) {
        for (size_t off = 0; off < v.size(); off += tile_size) {
            for (int r = 0; r < 16; r++) {
                uint16_t scale = 0x1400; // 2^-10
                std::memcpy(v.data() + off + 2 * r, &scale, 2);
            }
            for (size_t j = 32; j < tile_size; j++)
                v[off + j] = uint8_t((off * 13 + j * 29 + salt * 71) & 255);
        }
    };
    std::vector<uint8_t> router(256 * 64 * 34);
    for (int r = 0; r < 256; r++)
        for (int b = 0; b < 64; b++) {
            auto p = router.data() + (r * 64 + b) * 34;
            uint16_t scale = 0x3c00; // 1.0
            std::memcpy(p, &scale, 2);
            for (int j = 0; j < 32; j++)
                p[2 + j] = r < 8 ? 1 : 0;
        }
    std::vector<uint8_t> shared(stride);
    fill_a2(shared, 0x51);
    std::vector<uint8_t> pool(8 * stride);
    for (int e = 0; e < 8; e++) {
        size_t off = size_t(e) * stride;
        std::vector<uint8_t> tmp(stride);
        fill_a2(tmp, uint32_t(e + 1));
        std::memcpy(pool.data() + off, tmp.data(), stride);
    }
    require(stride == 3 * matrix, "unexpected A2_8L expert layout");
    std::vector<int32_t> rank(256);
    for (int i = 0; i < 256; i++)
        rank[i] = i;
    std::vector<float> gate(D, 0), inv(D, 1), shared_dn(512, 1), expert_dn(512, 1);
    std::vector<float> x(B * D, 1.f), res0(B * H), inj(B * 4);
    std::mt19937 rng(0xC01D);
    std::uniform_real_distribution<float> dist(-.25f, .25f);
    for (float &v : res0)
        v = dist(rng);
    for (float &v : inj)
        v = dist(rng);
    auto d_router = d.upload(router.data(), router.size());
    auto d_shared = d.upload(shared.data(), shared.size());
    auto d_hot = d.upload(pool.data(), pool.size());
    auto d_hot3 = d.upload(pool.data(), 3 * stride);
    auto d_x = d.upload(x.data(), x.size());
    auto d_inj = d.upload(inj.data(), inj.size());
    auto d_gate = d.upload(gate.data(), gate.size());
    auto d_inv = d.upload(inv.data(), inv.size());
    auto d_sdn = d.upload(shared_dn.data(), shared_dn.size());
    auto d_edn = d.upload(expert_dn.data(), expert_dn.size());
    auto d_rank = d.upload(rank.data(), rank.size());
    void *cold_host = nullptr;
    void *cold_dev = nullptr;
    require(!hipHostMalloc(&cold_host, pool.size(), hipHostMallocMapped), "cold host alloc");
    require(!hipHostGetDevicePointer(&cold_dev, cold_host, 0), "cold mapped pointer");
    std::memcpy(cold_host, pool.data(), pool.size());
    auto run = [&](int resident, const uint8_t *hot, const uint8_t *cold, int n, std::vector<float> &out) {
        A2Experts e{d_router, d_shared, hot, cold, d_gate, d_inv, d_sdn, d_edn, d_rank, resident, 1, stride};
        auto d_out = d.upload(res0.data(), res0.size());
        check(d.fn_a2_moe(d.c, e, d_x, d_out, d_inj, 0x40A3B000ULL, n));
        out.assign(size_t(n) * H, 0);
        check(d.fn_d2h(d.c, out.data(), d_out, out.size() * sizeof(float)));
        check(d.fn_sync(d.c));
        auto elapsed = [&](int iterations) {
            check(d.fn_event_start(d.c));
            for (int i = 0; i < iterations; i++)
                check(d.fn_a2_moe(d.c, e, d_x, d_out, d_inj, 0x40A3B000ULL, n));
            float ms = 0;
            check(d.fn_event_elapsed_ms(d.c, &ms));
            return ms * 1000.0 / iterations;
        };
        elapsed(5);
        double us = elapsed(20);
        printf("Trunk MoE n=%d resident=%d %.1f us\n", n, resident, us);
        return us;
    };
    for (int n : {1, 2, 3, B}) {
        std::vector<float> ref, mixed, all_cold;
        run(8, d_hot, nullptr, n, ref);
        // Cold pool stores only ranks [resident, 256), so skip the hot prefix.
        auto cold = static_cast<uint8_t *>(cold_dev);
        run(3, d_hot3, cold + 3 * stride, n, mixed);
        run(0, nullptr, cold, n, all_cold);
        require(std::memcmp(ref.data(), all_cold.data(), ref.size() * sizeof(float)) == 0,
                "all-cold trunk MoE differs from hot");
        require(std::memcmp(ref.data(), mixed.data(), ref.size() * sizeof(float)) == 0,
                "mixed hot/cold trunk MoE differs from hot");
        printf("Trunk MoE n=%d hot/cold parity\n", n);
    }
    check(d.fn_sync(d.c));
    check(hipHostFree(cold_host));

    // Twelve eligible experts. Vary the router scores so that ranks recur
    // at different positions in the top eight, including across wave boundaries.
    constexpr int N = 16, experts = 12, resident = 5;
    for (int r = 0; r < 256; r++)
        for (int b = 0; b < 64; b++) {
            auto p = router.data() + (r * 64 + b) * 34;
            std::fill(p + 2, p + 34, 0);
            if (r < experts && b == 0)
                p[2 + r] = (r == 0 || r == resident) ? 4 : 1; // One hot and one cold rank in all tokens.
        }
    check(d.fn_h2d(d.c, d_router, router.data(), router.size()));
    x.resize(N * D);
    inj.resize(N * 4);
    res0.resize(N * H);
    for (float &v : x)
        v = .5f + dist(rng);
    for (float &v : inj)
        v = dist(rng);
    d_x = d.upload(x.data(), x.size());
    d_inj = d.upload(inj.data(), inj.size());
    for (int fmt : {0, 1}) {
        size_t gate_bytes = fmt ? matrix : 270336;
        size_t bytes = 2 * gate_bytes + matrix;
        pool.resize(experts * bytes);
        for (int i = 0; i < experts; i++) {
            std::vector<uint8_t> gu(2 * gate_bytes), down(matrix);
            fill_a2(gu, i + 1, fmt ? tile : 1056);
            fill_a2(down, i + 31);
            std::memcpy(pool.data() + i * bytes, gu.data(), gu.size());
            std::memcpy(pool.data() + i * bytes + gu.size(), down.data(), down.size());
        }
        auto hot = d.upload(pool.data(), resident * bytes);
        size_t cold_bytes = (experts - resident) * bytes;
        check(hipHostMalloc(&cold_host, cold_bytes, hipHostMallocMapped));
        check(hipHostGetDevicePointer(&cold_dev, cold_host, 0));
        std::memcpy(cold_host, pool.data() + resident * bytes, cold_bytes);
        A2Experts e{d_router, d_shared, hot, static_cast<const uint8_t *>(cold_dev), d_gate,
                    d_inv, d_sdn, d_edn, d_rank, resident, fmt, bytes};
        auto single = d.upload(res0.data(), res0.size());
        for (int b = 0; b < N; b++)
            check(d.fn_a2_moe(d.c, e, d_x + b * D, single + b * H, d_inj + b * 4, 0x40A3B000ULL, 1));
        for (int n : {5, N}) {
            auto batch = d.upload(res0.data(), res0.size());
            check(d.fn_a2_moe(d.c, e, d_x, batch, d_inj, 0x40A3B000ULL, n));
            printf("Mixed MoE fmt=%d n=%d ", fmt, n);
            compare_prefill(d, "prefill", batch, single, n * H);
        }
        check(hipHostFree(cold_host));
    }
}
void penalty_topk(Device &d) {
    constexpr int V = 248320, K = 20;
    std::mt19937 rng(0x70B7);
    std::uniform_real_distribution<float> dist(-3.f, 3.f);
    std::vector<float> base(V);
    for (float &v : base)
        v = dist(rng);
    for (int i = 0; i < 512; ++i)
        base[static_cast<size_t>(i * 37) % V] = 4.0f;
    for (int i = 0; i < 256; ++i)
        base[static_cast<size_t>(i * 101 + 7) % V] = 4.0f;
    base[0] = 4.0f;
    base[1] = 3.5f;
    base[2] = 3.5f;
    base[123] = -INFINITY;
    base[50] = NAN;
    base[248000] = 4.0f;
    const int32_t penalty_ids[] = {0, 1, 2, 123, 248000, 12345, 200000, 248319};
    const int32_t history[] = {0, 1, 1, 2, 123, 248000, 12345, 200000, 248319, -5, V + 7};
    const float penalty = 0.75f;
    std::vector<float> ref = base;
    navisalt::spec::apply_presence_penalty(ref.data(), V, nullptr, history, 11, penalty);
    std::vector<int> order(V);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + K, order.end(), [&](int a, int b) {
        const bool an = std::isnan(ref[static_cast<size_t>(a)]);
        const bool bn = std::isnan(ref[static_cast<size_t>(b)]);
        if (an != bn) return !an;
        if (!an && ref[static_cast<size_t>(a)] != ref[static_cast<size_t>(b)])
            return ref[static_cast<size_t>(a)] > ref[static_cast<size_t>(b)];
        return a < b;
    });
    auto d_logits = d.upload(base.data(), V);
    auto d_penalty = d.upload(penalty_ids, sizeof(penalty_ids) / sizeof(penalty_ids[0]));
    auto d_ids = d.upload<int32_t>(nullptr, K);
    auto d_vals = d.upload<float>(nullptr, K);
    require(d.fn_penalty_topk(d.c, d_logits, 0, d_penalty, 8, penalty, K, d_ids, d_vals) != 0,
            "penalty top-k accepted zero vocab");
    require(d.fn_penalty_topk(d.c, d_logits, V, d_penalty, 8, penalty, 0, d_ids, d_vals) != 0,
            "penalty top-k accepted k=0");
    require(d.fn_penalty_topk(d.c, d_logits, V, d_penalty, 8, penalty, 65, d_ids, d_vals) != 0,
            "penalty top-k accepted k=65");
    check(d.fn_penalty_topk(d.c, d_logits, V, d_penalty, 8, penalty, K, d_ids, d_vals));
    std::vector<int32_t> got_ids(K);
    std::vector<float> got_vals(K);
    check(d.fn_d2h(d.c, got_ids.data(), d_ids, K * sizeof(int32_t)));
    check(d.fn_d2h(d.c, got_vals.data(), d_vals, K * sizeof(float)));
    for (int i = 0; i < K; ++i) {
        const size_t idx = static_cast<size_t>(order[static_cast<size_t>(i)]);
        require(got_ids[static_cast<size_t>(i)] == order[static_cast<size_t>(i)],
                "penalty top-k id mismatch at " + std::to_string(i));
        require(got_vals[static_cast<size_t>(i)] == ref[idx] ||
                    std::abs(got_vals[static_cast<size_t>(i)] - ref[idx]) < 1e-5f,
                "penalty top-k value mismatch at " + std::to_string(i));
    }
    printf("penalty top-k parity V=%d K=%d\n", V, K);
}
void apply_penalties_vec(Device &d) {
    constexpr int V = 4096;
    Vec logits(V, 1.0f);
    const std::vector<int32_t> ids = {3, 127, 2048, 4095, -1, 5000};
    const std::vector<float> pens = {0.5f, 2.25f, 10.0f, 3.75f, 99.0f, 99.0f};
    Vec ref = logits;
    for (size_t i = 0; i < ids.size(); ++i)
        if (ids[i] >= 0 && ids[i] < V)
            ref[static_cast<size_t>(ids[i])] -= pens[i];
    auto d_logits = d.upload(logits.data(), logits.size());
    auto d_ids = d.upload(ids.data(), ids.size());
    auto d_pens = d.upload(pens.data(), pens.size());
    check(d.fn_apply_penalties(d.c, d_logits, V, d_ids, d_pens, 0));
    check(d.fn_apply_penalties(d.c, d_logits, V, d_ids, d_pens, static_cast<int>(ids.size())));
    Vec got(V);
    check(d.fn_d2h(d.c, got.data(), d_logits, got.size() * sizeof(float)));
    for (int i = 0; i < V; ++i)
        require(std::abs(got[static_cast<size_t>(i)] - ref[static_cast<size_t>(i)]) < 1e-6f,
                "apply_penalties_vec mismatch at " + std::to_string(i));
    printf("apply_penalties_vec parity V=%d n=%zu\n", V, ids.size());
}
void memory() {
    long rss = -1, swap = -1, evicted = -1;
    std::string line;
    std::ifstream status("/proc/self/status");
    while (getline(status, line)) {
        std::sscanf(line.c_str(), "VmRSS: %ld", &rss);
        std::sscanf(line.c_str(), "VmSwap: %ld", &swap);
    }
    for (auto &entry : std::filesystem::directory_iterator("/proc/self/fdinfo")) {
        std::ifstream f(entry.path());
        long n;
        while (getline(f, line))
            if (std::sscanf(line.c_str(), "amd-evicted-vram: %ld", &n) == 1)
                evicted = std::max(evicted, n);
    }
    printf("VmRSS=%ld kB VmSwap=%ld kB amd-evicted-vram=%ld KiB\n", rss, swap, evicted);
    require(rss > 0 && swap == 0 && evicted == 0, "memory counters missing or nonzero swap/eviction");
}
} // namespace
int main() try {
    std::filesystem::path root;
    if (const char *override_dir = std::getenv("NAVISALT_MODEL_DIR");
        override_dir && *override_dir) {
        root = override_dir;
    } else if (const char *home = std::getenv("HOME"); home && *home) {
        root = std::filesystem::path(home) / "models/Qwen4-35B-A3B";
    }
    const std::filesystem::path cache_path = root / "AD-Q4_K_M" /
        "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf.tiered_v2.n100cache";
    std::error_code ec;
    if (root.empty() || !std::filesystem::exists(cache_path, ec)) {
        std::printf("SKIP: model cache not present: %s\n", cache_path.string().c_str());
        return 77;
    }
    const std::string path = cache_path.string();
    Cache cache;
    std::string err;
    if (!cache.open(path, &err))
        throw std::runtime_error(err);
    std::ifstream file(path, std::ios::binary);
    Device d;
    penalty_topk(d);
    apply_penalties_vec(d);
    q8_batch(d);
    cold_moe(d);
    check_k8_v4(d);
    indexed_prefill(d, 4096);
    indexed_prefill(d, 32768);
    indexed_prefill(d, 2060);
    indexed_prefill(d, 2044);
    Vec x(8192);
    std::mt19937 rng(42);
    for (auto &v : x)
        v = std::uniform_real_distribution<float>(-1, 1)(rng);
    for (int l : {0, 20})
        layer(d, cache, file, l, Vec(x.begin(), x.begin() + 2048));
    hc(d, cache, x);
    check(d.fn_sync(d.c));
    memory();
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
