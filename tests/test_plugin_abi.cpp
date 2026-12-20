#include "navisalt/calibrator.hpp"
#include "navisalt/plugin_registry.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
    const size_t n = reg.load_directory(NAVISALT_PLUGIN_DIR, &errs);
    if (n == 0) return fail("expected at least one plugin loaded");

    const auto* avx2_p = reg.find(NAVISALT_PLUGIN_BACKEND, "avx2");
    if (!avx2_p) return fail("avx2 backend plugin not found");
    if (avx2_p->desc->abi_version != NAVISALT_PLUGIN_ABI_VERSION) return fail("ABI version mismatch");

    const auto* vt = avx2_p->as_backend();
    if (!vt || !vt->init || !vt->shutdown || !vt->get_caps || !vt->gemv_f32 ||
        !vt->gemv_q8_0 || !vt->dp4a_dot_i8 || !vt->transfer_bench) {
        return fail("avx2 vtable incomplete");
    }

    void* ctx = nullptr;
    if (vt->init(&ctx, nullptr) != 0) return fail("avx2 init failed");

    NavisaltBackendCaps caps{};
    if (vt->get_caps(ctx, &caps) != 0) return fail("avx2 get_caps failed");
    if (std::strcmp(caps.name, "avx2") != 0 || !caps.supports_avx2 || !caps.supports_fma) {
        return fail("unexpected avx2 caps");
    }

    // 1. gemv_f32 parity
    constexpr int R = 72;
    constexpr int C = 131; // non-multiple of 8/16 to test tail
    std::vector<float> W(static_cast<size_t>(R) * C);
    std::vector<float> x(C);
    std::vector<float> y(R, 0.0f);
    for (int i = 0; i < R * C; ++i) W[i] = static_cast<float>((i % 17) - 8) * 0.125f;
    for (int i = 0; i < C; ++i) x[i] = static_cast<float>((i % 11) - 5) * 0.25f;
    if (vt->gemv_f32(ctx, W.data(), x.data(), y.data(), R, C) != 0) return fail("gemv_f32 failed");
    for (int r = 0; r < R; ++r) {
        float ref = 0.0f;
        for (int c = 0; c < C; ++c) ref += W[r * C + c] * x[c];
        if (std::fabs(y[r] - ref) > 1e-4f) return fail("gemv_f32 mismatch vs scalar");
    }

    // 2. gemv_q8_0 parity
    constexpr int QC = 128;
    constexpr int NB = QC / 32;
    std::vector<BlockQ8_0> q8(static_cast<size_t>(R) * NB);
    std::vector<float> xq(QC);
    for (int i = 0; i < QC; ++i) xq[i] = static_cast<float>((i % 13) - 6) * 0.1f;
    for (int r = 0; r < R; ++r) {
        for (int b = 0; b < NB; ++b) {
            auto& blk = q8[r * NB + b];
            blk.d = f32_to_f16(0.5f);
            for (int k = 0; k < 32; ++k) {
                blk.qs[k] = static_cast<int8_t>(((r * 7 + b * 5 + k) % 25) - 12);
            }
        }
    }
    if (vt->gemv_q8_0(ctx, q8.data(), xq.data(), y.data(), R, QC) != 0) return fail("gemv_q8_0 failed");
    for (int r = 0; r < R; ++r) {
        float ref = 0.0f;
        for (int b = 0; b < NB; ++b) {
            const auto& blk = q8[r * NB + b];
            float acc = 0.0f;
            for (int k = 0; k < 32; ++k) acc += static_cast<float>(blk.qs[k]) * xq[b * 32 + k];
            ref += acc * 0.5f;
        }
        if (std::fabs(y[r] - ref) > 1e-3f) return fail("gemv_q8_0 mismatch vs scalar");
    }

    // 3. dp4a_dot_i8 exact parity including -128 * -128 edge case
    constexpr int N = 103; // non-multiple of 32
    std::vector<int8_t> a(N), b(N);
    int32_t ref_dot = 0;
    for (int i = 0; i < N; ++i) {
        a[i] = (i == 0) ? static_cast<int8_t>(-128) : static_cast<int8_t>((i * 19 % 255) - 127);
        b[i] = (i == 0) ? static_cast<int8_t>(-128) : static_cast<int8_t>((i * 31 % 255) - 127);
        ref_dot += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    int32_t got_dot = 0;
    if (vt->dp4a_dot_i8(ctx, a.data(), b.data(), &got_dot, N) != 0) return fail("dp4a_dot_i8 failed");
    if (got_dot != ref_dot) {
        std::fprintf(stderr, "dot mismatch: got %d, ref %d\n", got_dot, ref_dot);
        return fail("dp4a_dot_i8 mismatch");
    }

    // 4. HardwareProfile JSON round-trip
    navisalt::HardwareProfile p1;
    p1.cpu_model = "Test CPU";
    p1.cpu_threads = 6;
    p1.dram_read_gbps = 35.5;
    p1.gpu_enabled = true;
    p1.gpu_name = "Test RDNA2";
    p1.max_vram_experts = 240;
    p1.cpu_overflow_experts = 16;
    const std::string js = p1.to_json();
    navisalt::HardwareProfile p2;
    if (!navisalt::HardwareProfile::from_json(js, &p2)) return fail("JSON parse failed");
    if (p2.cpu_model != p1.cpu_model || p2.cpu_threads != 6 ||
        p2.max_vram_experts != 240 || p2.cpu_overflow_experts != 16 || !p2.gpu_enabled) {
        return fail("JSON round-trip mismatch");
    }

    vt->shutdown(ctx);
    std::printf("PASS: test_plugin_abi (plugins=%zu, dp4a_dot=%d)\n", n, got_dot);
    return 0;
}
