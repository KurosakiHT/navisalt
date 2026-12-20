#include "navisalt/hardware_probe.hpp"
#include "navisalt/plugin_registry.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

int fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    return 1;
}

} // namespace

int main() {
    navisalt::PluginRegistry reg;
    std::vector<std::string> errs;
    reg.load_directory(NAVISALT_PLUGIN_DIR, &errs);

    const auto* gpu_p = reg.find(NAVISALT_PLUGIN_BACKEND, "rdna2_vk");
    if (!gpu_p || !gpu_p->as_backend()) return fail("rdna2_vk backend plugin not loaded");

    const auto* cpu_p = reg.find(NAVISALT_PLUGIN_BACKEND, "avx2");
    if (!cpu_p || !cpu_p->as_backend()) return fail("avx2 backend plugin not loaded");

    void* gctx = nullptr;
    if (gpu_p->as_backend()->init(&gctx, nullptr) != 0) {
        return fail("rdna2_vk init failed (ensure RADV Vulkan device is accessible)");
    }

    NavisaltBackendCaps gcaps{};
    if (gpu_p->as_backend()->get_caps(gctx, &gcaps) != 0) return fail("get_caps failed");
    if (gpu_p->as_backend()->gemv_q8_0) {
        return fail("rdna2_vk must not advertise unimplemented gemv_q8_0");
    }
    std::printf("GPU backend: %s (vendor=0x%x, vram=%.2f GiB, dp4a=%u, max_buf=%llu)\n",
                gcaps.device_name,
                gcaps.vendor_id,
                static_cast<double>(gcaps.vram_bytes) / (1024.0 * 1024.0 * 1024.0),
                gcaps.supports_dp4a,
                static_cast<unsigned long long>(gcaps.max_buffer_bytes));

    // Verify dp4a_dot_i8 exact parity vs AVX2 CPU plugin (including -128 * -128 and tail bytes)
    void* cctx = nullptr;
    cpu_p->as_backend()->init(&cctx, nullptr);

    constexpr int N = 1027; // non-multiple of 4 and 64*4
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

    // Verify gemv_f32 parity vs AVX2 CPU plugin
    constexpr int R = 64;
    constexpr int C = 259; // non-multiple of 64
    std::vector<float> W(static_cast<size_t>(R) * C);
    std::vector<float> x(C);
    std::vector<float> yg(R, 0.0f), yc(R, 0.0f);
    for (int i = 0; i < R * C; ++i) W[i] = static_cast<float>((i % 23) - 11) * 0.0625f;
    for (int i = 0; i < C; ++i) x[i] = static_cast<float>((i % 19) - 9) * 0.125f;

    if (gpu_p->as_backend()->gemv_f32(gctx, W.data(), x.data(), yg.data(), R, C) != 0) {
        return fail("gpu gemv_f32 failed");
    }
    cpu_p->as_backend()->gemv_f32(cctx, W.data(), x.data(), yc.data(), R, C);
    float max_err = 0.0f;
    for (int r = 0; r < R; ++r) {
        const float err = std::fabs(yg[r] - yc[r]);
        if (err > max_err) max_err = err;
        if (err > 1e-3f) {
            std::fprintf(stderr, "gemv mismatch row %d: gpu=%.6f cpu=%.6f\n", r, yg[r], yc[r]);
            return fail("gpu gemv_f32 mismatch vs cpu");
        }
    }

    // Verify transfer_bench
    double h2d = 0.0, d2h = 0.0;
    if (gpu_p->as_backend()->transfer_bench(gctx, 32ull * 1024ull * 1024ull, &h2d, &d2h) != 0) {
        return fail("gpu transfer_bench failed");
    }

    const auto mem = navisalt::probe_process_mem();
    cpu_p->as_backend()->shutdown(cctx);
    gpu_p->as_backend()->shutdown(gctx);

    std::printf("PASS: test_rdna2_vk_backend (dp4a=%d, gemv_max_err=%.2e, H2D=%.2f GB/s, D2H=%.2f GB/s, VmSwap=%llu kB)\n",
                gpu_dot, max_err, h2d, d2h, static_cast<unsigned long long>(mem.vm_swap_kb));
    return 0;
}
