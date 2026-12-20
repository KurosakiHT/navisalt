#include "a2_avx2_kernels.hpp"
#include "tiered_cache.hpp"

#include "navisalt/hardware_probe.hpp"

#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <string>
#include <unistd.h>
#include <vector>

namespace a2 = navisalt::a2;

namespace {

struct AlignedBytes {
    uint8_t* ptr = nullptr;
    std::size_t size = 0;

    AlignedBytes() = default;
    ~AlignedBytes() { std::free(ptr); }
    AlignedBytes(const AlignedBytes&) = delete;
    AlignedBytes& operator=(const AlignedBytes&) = delete;

    bool alloc(std::size_t n) {
        if (::posix_memalign(reinterpret_cast<void**>(&ptr), 4096, n) != 0 || ptr == nullptr) {
            ptr = nullptr;
            size = 0;
            return false;
        }
        size = n;
        std::memset(ptr, 0, n);
        return true;
    }
};

struct SmoothScales {
    float inv_s_attn[2048];
    float inv_s_out[4096];
    float inv_s_moe[2048];
    float inv_s_shexp_dn[512];
    float inv_s_exp_dn[512];
};
static_assert(sizeof(SmoothScales) == 9216 * sizeof(float), "SmoothScales layout mismatch");

struct DiffMetrics {
    float max_abs_err = 0.0f;
    double cosine = 0.0;
};

DiffMetrics compare_vectors(const std::vector<float>& a, const std::vector<float>& b) {
    DiffMetrics m;
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double av = static_cast<double>(a[i]);
        const double bv = static_cast<double>(b[i]);
        const double err = std::fabs(av - bv);
        if (err > m.max_abs_err) m.max_abs_err = static_cast<float>(err);
        dot += av * bv;
        na += av * av;
        nb += bv * bv;
    }
    const double denom = std::sqrt(na * nb);
    m.cosine = denom > 0.0 ? dot / denom : 0.0;
    return m;
}

bool check_parity(const char* tag, const std::vector<float>& avx, const std::vector<float>& ref) {
    const DiffMetrics m = compare_vectors(avx, ref);
    std::printf("[parity] %-34s max_abs_err=%.9g cosine=%.12f\n",
                tag, static_cast<double>(m.max_abs_err), m.cosine);
    if (!(m.max_abs_err < 1e-4f)) {
        std::fprintf(stderr, "FAIL: %s max_abs_err %.9g >= 1e-4\n",
                     tag, static_cast<double>(m.max_abs_err));
        return false;
    }
    if (!(m.cosine > 0.999999)) {
        std::fprintf(stderr, "FAIL: %s cosine %.12f <= 0.999999\n", tag, m.cosine);
        return false;
    }
    return true;
}

bool read_smooth_scales(int fd, uint64_t smooth_off, int layer, SmoothScales& out) {
    const off_t off = static_cast<off_t>(
        smooth_off + static_cast<uint64_t>(layer) * sizeof(SmoothScales));
    auto* dst = reinterpret_cast<uint8_t*>(&out);
    std::size_t done = 0;
    while (done < sizeof(out)) {
        const ssize_t r = ::pread(fd, dst + done, sizeof(out) - done,
                                  static_cast<off_t>(off + static_cast<off_t>(done)));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += static_cast<std::size_t>(r);
    }
    return true;
}

bool load_expert(navisalt::qwen4::TieredV2Cache& cache, int layer, AlignedBytes& dst) {
    const uint64_t bytes64 = cache.exp_bytes(layer);
    if (bytes64 == 0 || bytes64 > (16ULL << 20)) {
        std::fprintf(stderr, "FAIL: invalid expert bytes %llu at layer %d\n",
                     static_cast<unsigned long long>(bytes64), layer);
        return false;
    }
    if (!dst.alloc(static_cast<std::size_t>(bytes64))) {
        std::fprintf(stderr, "FAIL: aligned allocation failed\n");
        return false;
    }
    if (!cache.read_expert_direct(layer, 0, dst.ptr, dst.size)) {
        std::fprintf(stderr, "FAIL: read_expert_direct failed layer=%d\n", layer);
        return false;
    }
    std::size_t nonzero = 0;
    for (std::size_t i = 0; i < dst.size; ++i) {
        if (dst.ptr[i] != 0) ++nonzero;
    }
    if (nonzero == 0) {
        std::fprintf(stderr, "FAIL: expert record is all zero at layer %d\n", layer);
        return false;
    }
    std::printf("[load] layer=%d expert=0 bytes=%zu nonzero=%zu\n",
                layer, dst.size, nonzero);
    return true;
}

bool test_fwht() {
    alignas(32) float x[256];
    alignas(32) float y_avx[256];
    alignas(32) float y_scalar[256];
    for (int i = 0; i < 256; ++i) {
        x[i] = std::sin(static_cast<float>(i) * 0.071f) + 0.25f * static_cast<float>((i % 7) - 3);
    }
    a2::fwht256_signed(x, y_avx, a2::layer_seed(0, 2));
    a2::fwht256_signed_scalar(x, y_scalar, a2::layer_seed(0, 2));
    std::vector<float> va(y_avx, y_avx + 256);
    std::vector<float> vs(y_scalar, y_scalar + 256);
    if (!check_parity("fwht256_signed", va, vs)) return false;

    alignas(32) float y_inplace[256];
    std::memcpy(y_inplace, x, sizeof(y_inplace));
    a2::fwht256_signed(y_inplace, y_inplace, a2::layer_seed(20, 4));
    alignas(32) float y_out[256];
    a2::fwht256_signed(x, y_out, a2::layer_seed(20, 4));
    if (std::memcmp(y_inplace, y_out, sizeof(y_inplace)) != 0) {
        std::fprintf(stderr, "FAIL: fwht256_signed in-place mismatch\n");
        return false;
    }
    std::printf("[parity] fwht256_signed in-place check            OK\n");
    return true;
}

void fill_test_vector(std::vector<float>& x, uint64_t seed, float amp) {
    uint64_t state = seed;
    auto next = [&]() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double u = static_cast<double>(next() >> 40) / static_cast<double>(1ULL << 24);
        x[i] = static_cast<float>((u * 2.0 - 1.0) * static_cast<double>(amp));
    }
}

bool test_dequant_rows(const AlignedBytes& h25, const AlignedBytes& a28,
                       uint64_t seed_gate_h25, uint64_t seed_dn_h25,
                       uint64_t seed_gate_a28, uint64_t seed_dn_a28) {
    bool ok = true;
    const int test_a24_rows[3] = {0, 17, 511};
    std::vector<float> va(2048), vs(2048);
    for (int row : test_a24_rows) {
        a2::dequant_a2_4l_row(h25.ptr, row, 512, 2048, seed_gate_h25, va.data());
        a2::dequant_a2_4l_row_scalar(h25.ptr, row, 512, 2048, seed_gate_h25, vs.data());
        const DiffMetrics m = compare_vectors(va, vs);
        if (!(m.max_abs_err < 1e-4f) || !(m.cosine > 0.999999)) {
            std::fprintf(stderr, "FAIL: dequant_a2_4l_row row=%d max_abs_err=%.9g cosine=%.12f\n",
                         row, static_cast<double>(m.max_abs_err), m.cosine);
            ok = false;
        }
    }
    std::printf("[parity] dequant_a2_4l_row H25 gate [512x2048]    OK\n");

    const int test_down_rows[3] = {0, 19, 2047};
    std::vector<float> da(512), ds(512);
    for (int row : test_down_rows) {
        a2::dequant_a2_8l_row(h25.ptr + a2::kExpertH25GateBytes + a2::kExpertH25UpBytes,
                                row, 2048, 512, seed_dn_h25, da.data());
        a2::dequant_a2_8l_row_scalar(h25.ptr + a2::kExpertH25GateBytes + a2::kExpertH25UpBytes,
                                       row, 2048, 512, seed_dn_h25, ds.data());
        const DiffMetrics m = compare_vectors(da, ds);
        if (!(m.max_abs_err < 1e-4f) || !(m.cosine > 0.999999)) {
            std::fprintf(stderr, "FAIL: dequant_a2_8l_row row=%d max_abs_err=%.9g cosine=%.12f\n",
                         row, static_cast<double>(m.max_abs_err), m.cosine);
            ok = false;
        }
    }
    std::printf("[parity] dequant_a2_8l_row H25 down [2048x512]    OK\n");

    std::vector<float> ga(2048), gs(2048);
    for (int row : test_a24_rows) {
        a2::dequant_a2_8l_row(a28.ptr, row, 512, 2048, seed_gate_a28, ga.data());
        a2::dequant_a2_8l_row_scalar(a28.ptr, row, 512, 2048, seed_gate_a28, gs.data());
        const DiffMetrics m = compare_vectors(ga, gs);
        if (!(m.max_abs_err < 1e-4f) || !(m.cosine > 0.999999)) {
            std::fprintf(stderr, "FAIL: dequant_a2_8l_row A2_8L gate row=%d max_abs_err=%.9g cosine=%.12f\n",
                         row, static_cast<double>(m.max_abs_err), m.cosine);
            ok = false;
        }
    }
    std::printf("[parity] dequant_a2_8l_row A2_8L gate [512x2048]  OK\n");

    std::vector<float> d28a(512), d28s(512);
    for (int row : test_down_rows) {
        a2::dequant_a2_8l_row(a28.ptr + a2::kExpertA28lGateBytes + a2::kExpertA28lUpBytes,
                                row, 2048, 512, seed_dn_a28, d28a.data());
        a2::dequant_a2_8l_row_scalar(a28.ptr + a2::kExpertA28lGateBytes + a2::kExpertA28lUpBytes,
                                       row, 2048, 512, seed_dn_a28, d28s.data());
        const DiffMetrics m = compare_vectors(d28a, d28s);
        if (!(m.max_abs_err < 1e-4f) || !(m.cosine > 0.999999)) {
            std::fprintf(stderr, "FAIL: dequant_a2_8l_row A2_8L down row=%d max_abs_err=%.9g cosine=%.12f\n",
                         row, static_cast<double>(m.max_abs_err), m.cosine);
            ok = false;
        }
    }
    std::printf("[parity] dequant_a2_8l_row A2_8L down [2048x512]  OK\n");
    return ok;
}

bool test_gemv(const AlignedBytes& h25, const AlignedBytes& a28,
               const std::vector<float>& x2048,
               uint64_t seed_gate_h25, uint64_t seed_dn_h25,
               uint64_t seed_gate_a28) {
    bool ok = true;

    std::vector<float> y_avx(512), y_ref(512);
    a2::gemv_a2_4l_avx2(h25.ptr, x2048.data(), y_avx.data(),
                          512, 2048, seed_gate_h25, true);
    a2::gemv_a2_4l_scalar(h25.ptr, x2048.data(), y_ref.data(),
                            512, 2048, seed_gate_h25, true);
    if (!check_parity("gemv_a2_4l H25 gate fwht=true", y_avx, y_ref)) ok = false;

    a2::gemv_a2_4l_avx2(h25.ptr, x2048.data(), y_avx.data(),
                          512, 2048, seed_gate_h25, false);
    a2::gemv_a2_4l_scalar(h25.ptr, x2048.data(), y_ref.data(),
                            512, 2048, seed_gate_h25, false);
    if (!check_parity("gemv_a2_4l H25 gate fwht=false", y_avx, y_ref)) ok = false;

    std::vector<float> y8_avx(512), y8_ref(512);
    a2::gemv_a2_8l_avx2(a28.ptr, x2048.data(), y8_avx.data(),
                          512, 2048, seed_gate_a28, true);
    a2::gemv_a2_8l_scalar(a28.ptr, x2048.data(), y8_ref.data(),
                            512, 2048, seed_gate_a28, true);
    if (!check_parity("gemv_a2_8l A2_8L gate fwht=true", y8_avx, y8_ref)) ok = false;

    std::vector<float> yd_avx(2048), yd_ref(2048);
    const uint8_t* dn = h25.ptr + a2::kExpertH25GateBytes + a2::kExpertH25UpBytes;
    a2::gemv_a2_8l_avx2(dn, x2048.data(), yd_avx.data(),
                          2048, 512, seed_dn_h25, true);
    a2::gemv_a2_8l_scalar(dn, x2048.data(), yd_ref.data(),
                            2048, 512, seed_dn_h25, true);
    if (!check_parity("gemv_a2_8l H25 down fwht=true", yd_avx, yd_ref)) ok = false;

    return ok;
}

bool test_moe_swiglu(const AlignedBytes& h25, const AlignedBytes& a28,
                     const std::vector<float>& x,
                     const SmoothScales& ss_a28, const SmoothScales& ss_h25,
                     uint64_t seed_gate_a28, uint64_t seed_dn_a28,
                     uint64_t seed_gate_h25, uint64_t seed_dn_h25) {
    bool ok = true;
    std::vector<float> out_avx(2048), out_ref(2048);

    a2::moe_expert_swiglu_a2(a28.ptr, 1, x.data(),
                               ss_a28.inv_s_moe, ss_a28.inv_s_exp_dn,
                               out_avx.data(),
                               seed_gate_a28, seed_gate_a28, seed_dn_a28);
    a2::moe_expert_swiglu_a2_scalar(a28.ptr, 1, x.data(),
                                      ss_a28.inv_s_moe, ss_a28.inv_s_exp_dn,
                                      out_ref.data(),
                                      seed_gate_a28, seed_gate_a28, seed_dn_a28);
    if (!check_parity("moe_expert_swiglu_a2 A2_8L L0", out_avx, out_ref)) ok = false;

    a2::moe_expert_swiglu_a2(h25.ptr, 0, x.data(),
                               ss_h25.inv_s_moe, ss_h25.inv_s_exp_dn,
                               out_avx.data(),
                               seed_gate_h25, seed_gate_h25, seed_dn_h25);
    a2::moe_expert_swiglu_a2_scalar(h25.ptr, 0, x.data(),
                                      ss_h25.inv_s_moe, ss_h25.inv_s_exp_dn,
                                      out_ref.data(),
                                      seed_gate_h25, seed_gate_h25, seed_dn_h25);
    if (!check_parity("moe_expert_swiglu_a2 H25 L20", out_avx, out_ref)) ok = false;

    return ok;
}

double measure_latency_us(const AlignedBytes& expert, int exp_fmt,
                          const std::vector<float>& x,
                          const SmoothScales& ss,
                          uint64_t seed_gate, uint64_t seed_dn) {
    std::vector<float> out(2048, 0.0f);
    for (int i = 0; i < 16; ++i) {
        a2::moe_expert_swiglu_a2(expert.ptr, exp_fmt, x.data(),
                                   ss.inv_s_moe, ss.inv_s_exp_dn,
                                   out.data(), seed_gate, seed_gate, seed_dn);
    }
    constexpr int kIters = 300;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
        a2::moe_expert_swiglu_a2(expert.ptr, exp_fmt, x.data(),
                                   ss.inv_s_moe, ss.inv_s_exp_dn,
                                   out.data(), seed_gate, seed_gate, seed_dn);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    volatile float sink = out[0] + out[2047];
    (void)sink;
    return us / static_cast<double>(kIters);
}

} // namespace

int main() {
    bool ok = true;

    if (!test_fwht()) ok = false;

    namespace fs = std::filesystem;
    fs::path root;
    if (const char* override_dir = std::getenv("NAVISALT_MODEL_DIR");
        override_dir && *override_dir) {
        root = override_dir;
    } else if (const char* home = std::getenv("HOME"); home && *home) {
        root = fs::path(home) / "models/Qwen4-35B-A3B";
    }
    const fs::path cache_path = root / "AD-Q4_K_M" /
        "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf.tiered_v2.n100cache";
    std::error_code ec;
    if (root.empty() || !fs::exists(cache_path, ec)) {
        std::printf("SKIP: model cache not present: %s\n", cache_path.string().c_str());
        return ok ? 77 : 1;
    }

    navisalt::qwen4::TieredV2Cache cache;
    std::string err;
    if (!cache.open(cache_path.string(), &err)) {
        std::fprintf(stderr, "FAIL: TieredV2Cache open failed: %s\n", err.c_str());
        return 1;
    }
    constexpr int kLayerA28 = 0;
    constexpr int kLayerH25 = 20;
    if (cache.exp_fmt(kLayerA28) != navisalt::qwen4::TieredV2Cache::kA2_8L) {
        std::fprintf(stderr, "FAIL: layer %d is not A2_8L\n", kLayerA28);
        return 1;
    }
    if (cache.exp_fmt(kLayerH25) != navisalt::qwen4::TieredV2Cache::kHybrid25B) {
        std::fprintf(stderr, "FAIL: layer %d is not HYBRID_25B\n", kLayerH25);
        return 1;
    }
    if (cache.exp_bytes(kLayerA28) != a2::kExpertA28lBytes ||
        cache.exp_bytes(kLayerH25) != a2::kExpertH25Bytes) {
        std::fprintf(stderr, "FAIL: cache expert byte sizes differ from kernel constants\n");
        return 1;
    }

    AlignedBytes a28;
    AlignedBytes h25;
    if (!load_expert(cache, kLayerA28, a28) || !load_expert(cache, kLayerH25, h25)) {
        return 1;
    }

    const int smooth_fd = ::open(cache_path.string().c_str(), O_RDONLY);
    if (smooth_fd < 0) {
        std::fprintf(stderr, "FAIL: cannot open cache for smooth scales\n");
        return 1;
    }
    SmoothScales ss_a28{};
    SmoothScales ss_h25{};
    const bool scales_ok = read_smooth_scales(smooth_fd, cache.header().smooth_table_off, kLayerA28, ss_a28) &&
                           read_smooth_scales(smooth_fd, cache.header().smooth_table_off, kLayerH25, ss_h25);
    ::close(smooth_fd);
    if (!scales_ok) {
        std::fprintf(stderr, "FAIL: cannot read smooth scales from cache\n");
        return 1;
    }

    const uint64_t seed_gate_a28 = a2::layer_seed(kLayerA28, 2);
    const uint64_t seed_dn_a28   = a2::layer_seed(kLayerA28, 4);
    const uint64_t seed_gate_h25 = a2::layer_seed(kLayerH25, 2);
    const uint64_t seed_dn_h25   = a2::layer_seed(kLayerH25, 4);

    std::vector<float> x2048(2048);
    fill_test_vector(x2048, 0x13579BDFULL, 0.5f);

    if (!test_dequant_rows(h25, a28, seed_gate_h25, seed_dn_h25,
                           seed_gate_a28, seed_dn_a28)) {
        ok = false;
    }
    if (!test_gemv(h25, a28, x2048, seed_gate_h25, seed_dn_h25, seed_gate_a28)) {
        ok = false;
    }
    if (!test_moe_swiglu(h25, a28, x2048, ss_a28, ss_h25,
                         seed_gate_a28, seed_dn_a28, seed_gate_h25, seed_dn_h25)) {
        ok = false;
    }

    const double h25_us = measure_latency_us(h25, 0, x2048, ss_h25, seed_gate_h25, seed_dn_h25);
    const double a28_us = measure_latency_us(a28, 1, x2048, ss_a28, seed_gate_a28, seed_dn_a28);
    std::printf("[latency] HYBRID_25B single-expert CPU: %.3f us\n", h25_us);
    std::printf("[latency] A2_8L      single-expert CPU: %.3f us\n", a28_us);

    const auto mem = navisalt::probe_process_mem();
    std::printf("[mem] VmRSS=%llu kB VmSwap=%llu kB\n",
                static_cast<unsigned long long>(mem.vm_rss_kb),
                static_cast<unsigned long long>(mem.vm_swap_kb));
    if (mem.vm_swap_kb != 0) {
        std::fprintf(stderr, "FAIL: VmSwap=%llu kB (expected 0)\n",
                     static_cast<unsigned long long>(mem.vm_swap_kb));
        ok = false;
    }
    if (mem.vm_rss_kb > 256ULL * 1024ULL) {
        std::fprintf(stderr, "FAIL: VmRSS=%llu kB exceeds 256 MiB budget\n",
                     static_cast<unsigned long long>(mem.vm_rss_kb));
        ok = false;
    }

    std::printf("%s: test_quant_a2_avx2\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
