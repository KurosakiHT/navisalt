#include "hip_a2_api.h"
#include "tiered_cache.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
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
    API(hc_async);
#undef API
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
    const std::string path = std::string(getenv("HOME")) +
                             "/models/Qwen4-35B-A3B/AD-Q4_K_M/"
                             "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf.tiered_v2.n100cache";
    Cache cache;
    std::string err;
    if (!cache.open(path, &err))
        throw std::runtime_error(err);
    std::ifstream file(path, std::ios::binary);
    Device d;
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
