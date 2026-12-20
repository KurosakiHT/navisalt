#include "navisalt/hardware_probe.hpp"
#include "navisalt/plugin_registry.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    return 1;
}

uint16_t f32_to_f16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = bits & 0x7fffffu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

struct __attribute__((packed)) BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};

} // namespace

int main() {
    navisalt::PluginRegistry reg;
    std::vector<std::string> errs;
    reg.load_directory(NAVISALT_PLUGIN_DIR, &errs);

    const auto* gpu_p = reg.find(NAVISALT_PLUGIN_BACKEND, "rdna2_hip");
    if (!gpu_p || !gpu_p->as_backend()) return fail("rdna2_hip backend plugin not loaded");

    const auto* cpu_p = reg.find(NAVISALT_PLUGIN_BACKEND, "avx2");
    if (!cpu_p || !cpu_p->as_backend()) return fail("avx2 backend plugin not loaded");

    void* gctx = nullptr;
    if (gpu_p->as_backend()->init(&gctx, nullptr) != 0) {
        return fail("rdna2_hip init failed (ensure ROCm/HIP device is accessible)");
    }

    NavisaltBackendCaps gcaps{};
    if (gpu_p->as_backend()->get_caps(gctx, &gcaps) != 0) return fail("get_caps failed");
    if (!gcaps.is_gpu || gcaps.vendor_id != 0x1002 || gcaps.vram_bytes == 0 || !gcaps.supports_dp4a) {
        return fail("unexpected rdna2_hip caps");
    }
    std::printf("ROCm/HIP backend: %s (vendor=0x%x, vram=%.2f GiB, dp4a=%u, max_buf=%.2f GiB)\n",
                gcaps.device_name,
                gcaps.vendor_id,
                static_cast<double>(gcaps.vram_bytes) / (1024.0 * 1024.0 * 1024.0),
                gcaps.supports_dp4a,
                static_cast<double>(gcaps.max_buffer_bytes) / (1024.0 * 1024.0 * 1024.0));

    void* cctx = nullptr;
    cpu_p->as_backend()->init(&cctx, nullptr);

    // 1. dp4a_dot_i8 exact parity (including -128 * -128 edge case & tail bytes)
    constexpr int N = 1027;
    std::vector<int8_t> a(N), b(N);
    for (int i = 0; i < N; ++i) {
        a[i] = (i == 0) ? static_cast<int8_t>(-128) : static_cast<int8_t>(((i * 37) % 255) - 127);
        b[i] = (i == 0) ? static_cast<int8_t>(-128) : static_cast<int8_t>(((i * 53) % 255) - 127);
    }
    int32_t gpu_dot = 0;
    int32_t cpu_dot = 0;
    if (gpu_p->as_backend()->dp4a_dot_i8(gctx, a.data(), b.data(), &gpu_dot, N) != 0) {
        return fail("gpu dp4a_dot_i8 failed");
    }
    if (cpu_p->as_backend()->dp4a_dot_i8(cctx, a.data(), b.data(), &cpu_dot, N) != 0) {
        return fail("cpu dp4a_dot_i8 failed");
    }
    if (gpu_dot != cpu_dot) {
        std::fprintf(stderr, "dp4a mismatch: gpu=%d cpu=%d\n", gpu_dot, cpu_dot);
        return fail("gpu dp4a_dot_i8 != cpu");
    }

    // 2. gemv_f32 parity (64 x 259)
    constexpr int R = 64;
    constexpr int C = 259;
    std::vector<float> W(static_cast<size_t>(R) * C);
    std::vector<float> x(C);
    std::vector<float> yg(R, 0.0f), yc(R, 0.0f);
    for (int i = 0; i < R * C; ++i) W[i] = static_cast<float>((i % 23) - 11) * 0.0625f;
    for (int i = 0; i < C; ++i) x[i] = static_cast<float>((i % 19) - 9) * 0.125f;

    if (gpu_p->as_backend()->gemv_f32(gctx, W.data(), x.data(), yg.data(), R, C) != 0) {
        return fail("gpu gemv_f32 failed");
    }
    cpu_p->as_backend()->gemv_f32(cctx, W.data(), x.data(), yc.data(), R, C);
    float f32_max_err = 0.0f;
    for (int r = 0; r < R; ++r) {
        const float err = std::fabs(yg[r] - yc[r]);
        if (err > f32_max_err) f32_max_err = err;
        if (err > 1e-4f) {
            std::fprintf(stderr, "gemv_f32 mismatch row %d: gpu=%.6f cpu=%.6f\n", r, yg[r], yc[r]);
            return fail("gpu gemv_f32 mismatch vs cpu");
        }
    }

    // 3. gemv_q8_0 parity (72 x 256)
    constexpr int QR = 72;
    constexpr int QC = 256;
    constexpr int NB = QC / 32;
    std::vector<BlockQ8_0> q8(static_cast<size_t>(QR) * NB);
    std::vector<float> xq(QC);
    std::vector<float> yqg(QR, 0.0f), yqc(QR, 0.0f);
    for (int i = 0; i < QC; ++i) xq[i] = static_cast<float>((i % 13) - 6) * 0.1f;
    for (int r = 0; r < QR; ++r) {
        for (int b = 0; b < NB; ++b) {
            auto& blk = q8[r * NB + b];
            blk.d = f32_to_f16(0.25f + static_cast<float>((r + b) % 5) * 0.125f);
            for (int k = 0; k < 32; ++k) {
                blk.qs[k] = static_cast<int8_t>(((r * 7 + b * 5 + k * 3) % 25) - 12);
            }
        }
    }
    if (gpu_p->as_backend()->gemv_q8_0(gctx, q8.data(), xq.data(), yqg.data(), QR, QC) != 0) {
        return fail("gpu gemv_q8_0 failed");
    }
    cpu_p->as_backend()->gemv_q8_0(cctx, q8.data(), xq.data(), yqc.data(), QR, QC);
    float q8_max_err = 0.0f;
    for (int r = 0; r < QR; ++r) {
        const float err = std::fabs(yqg[r] - yqc[r]);
        if (err > q8_max_err) q8_max_err = err;
        if (err > 1e-3f) {
            std::fprintf(stderr, "gemv_q8_0 mismatch row %d: gpu=%.6f cpu=%.6f\n", r, yqg[r], yqc[r]);
            return fail("gpu gemv_q8_0 mismatch vs cpu");
        }
    }

    // 4. transfer_bench (32 MiB pinned H2D/D2H)
    double h2d = 0.0, d2h = 0.0;
    if (gpu_p->as_backend()->transfer_bench(gctx, 32ull * 1024ull * 1024ull, &h2d, &d2h) != 0) {
        return fail("gpu transfer_bench failed");
    }

    const auto mem = navisalt::probe_process_mem();
    cpu_p->as_backend()->shutdown(cctx);
    gpu_p->as_backend()->shutdown(gctx);

    std::printf("PASS: test_rdna2_hip_backend (dp4a=%d, gemv_f32_err=%.2e, gemv_q8_0_err=%.2e, H2D=%.2f GB/s, D2H=%.2f GB/s, VmSwap=%llu kB)\n",
                gpu_dot, f32_max_err, q8_max_err, h2d, d2h, static_cast<unsigned long long>(mem.vm_swap_kb));
    return 0;
}
