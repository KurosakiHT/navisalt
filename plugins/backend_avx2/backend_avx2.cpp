#include "navisalt/plugin_abi.h"
#include "simd_compat.hpp"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

struct Avx2Ctx {
    uint32_t num_threads = 6;
};

int avx2_init(void** ctx, const char* /*options_json*/) {
    auto* c = new Avx2Ctx();
    int max_t = omp_get_max_threads();
    // Prefer physical core count heuristic (cap at 6 on 6C/12T Zen 3 when default).
    if (max_t > 6) {
        c->num_threads = static_cast<uint32_t>(max_t / 2);
    } else if (max_t > 0) {
        c->num_threads = static_cast<uint32_t>(max_t);
    }
    *ctx = c;
    return 0;
}

void avx2_shutdown(void* ctx) {
    delete static_cast<Avx2Ctx*>(ctx);
}

int avx2_get_caps(void* ctx, NavisaltBackendCaps* out) {
    if (!out) return -1;
    std::memset(out, 0, sizeof(*out));
    std::strncpy(out->name, "avx2", sizeof(out->name) - 1);
    out->is_gpu = 0;
    out->vendor_id = 0x1022; // AMD
    std::strncpy(out->device_name, "x86_64 AVX2/FMA3/F16C CPU", sizeof(out->device_name) - 1);
    out->vram_bytes = 0;
    out->max_buffer_bytes = 0;
    out->supports_dp4a = 1; // Emulated exact DP4A via AVX2
    out->supports_avx2 = 1;
    out->supports_fma = 1;
    out->supports_f16c = 1;
    const auto* c = static_cast<const Avx2Ctx*>(ctx);
    out->num_threads = c ? c->num_threads : 1u;
    return 0;
}

float dot_f32_avx2(const float* a, const float* b, int n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 15 < n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    for (; i + 7 < n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    float sum = navisalt::simd::hsum_ps(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

int avx2_gemv_f32(void* ctx, const float* weights, const float* x, float* y, int rows, int cols) {
    if (!weights || !x || !y || rows < 0 || cols < 0) return -1;
    const int threads = ctx ? static_cast<int>(static_cast<const Avx2Ctx*>(ctx)->num_threads) : 1;
    if (rows >= 64 && threads > 1) {
#pragma omp parallel for num_threads(threads) schedule(static)
        for (int r = 0; r < rows; ++r) {
            y[r] = dot_f32_avx2(weights + static_cast<size_t>(r) * static_cast<size_t>(cols), x, cols);
        }
    } else {
        for (int r = 0; r < rows; ++r) {
            y[r] = dot_f32_avx2(weights + static_cast<size_t>(r) * static_cast<size_t>(cols), x, cols);
        }
    }
    return 0;
}

// Exact GGML Q8_0 block layout: 2-byte fp16 scale + 32 int8 quants = 34 bytes/block.
struct __attribute__((packed)) BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "Q8_0 block must be 34 bytes");

float f16_to_f32(uint16_t h) {
    const __m128i hv = _mm_cvtsi32_si128(static_cast<int>(h));
    const __m128 fv = _mm_cvtph_ps(hv);
    return _mm_cvtss_f32(fv);
}

float dot_q8_0_row_avx2(const BlockQ8_0* row, const float* x, int n_blocks) {
    __m256 total = _mm256_setzero_ps();
    for (int b = 0; b < n_blocks; ++b) {
        const float d = f16_to_f32(row[b].d);
        const __m256 dv = _mm256_set1_ps(d);
        const int8_t* q = row[b].qs;
        const float* xb = x + b * 32;

        __m256 acc = _mm256_setzero_ps();
        for (int k = 0; k < 32; k += 8) {
            const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + k));
            const __m256i q32 = _mm256_cvtepi8_epi32(q8);
            const __m256 qf = _mm256_cvtepi32_ps(q32);
            const __m256 xf = _mm256_loadu_ps(xb + k);
            acc = _mm256_fmadd_ps(qf, xf, acc);
        }
        total = _mm256_fmadd_ps(acc, dv, total);
    }
    return navisalt::simd::hsum_ps(total);
}

int avx2_gemv_q8_0(void* ctx, const void* weights_q8_0, const float* x, float* y, int rows, int cols) {
    if (!weights_q8_0 || !x || !y || rows < 0 || cols < 0 || (cols % 32) != 0) {
        return -1;
    }
    const int n_blocks = cols / 32;
    const auto* blocks = static_cast<const BlockQ8_0*>(weights_q8_0);
    const int threads = ctx ? static_cast<int>(static_cast<const Avx2Ctx*>(ctx)->num_threads) : 1;
    if (rows >= 64 && threads > 1) {
#pragma omp parallel for num_threads(threads) schedule(static)
        for (int r = 0; r < rows; ++r) {
            y[r] = dot_q8_0_row_avx2(blocks + static_cast<size_t>(r) * static_cast<size_t>(n_blocks), x, n_blocks);
        }
    } else {
        for (int r = 0; r < rows; ++r) {
            y[r] = dot_q8_0_row_avx2(blocks + static_cast<size_t>(r) * static_cast<size_t>(n_blocks), x, n_blocks);
        }
    }
    return 0;
}

int avx2_dp4a_dot_i8(void* /*ctx*/, const int8_t* a, const int8_t* b, int32_t* out, int n) {
    if (!a || !b || !out || n < 0) return -1;
    __m256i acc = _mm256_setzero_si256();
    int i = 0;
    for (; i + 31 < n; i += 32) {
        const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        acc = navisalt::simd::dp4a_s8s8_epi32(acc, va, vb);
    }
    int32_t sum = navisalt::simd::hsum_epi32(acc);
    for (; i < n; ++i) {
        sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    *out = sum;
    return 0;
}

int avx2_transfer_bench(void* ctx, size_t bytes, double* h2d_gbps, double* d2h_gbps) {
    if (!h2d_gbps || !d2h_gbps) return -1;
    const size_t n_floats = std::max<size_t>(bytes / sizeof(float), 1024u);
    const size_t actual_bytes = n_floats * sizeof(float);
    const int threads = ctx ? static_cast<int>(static_cast<const Avx2Ctx*>(ctx)->num_threads) : 1;

    std::vector<float> buf(n_floats, 1.0f);
    // Warm up pages so we measure DRAM bandwidth, not page faults.
    volatile float sink = 0.0f;
    constexpr int kIters = 4;

    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        double partial_sum = 0.0;
#pragma omp parallel num_threads(threads) reduction(+ : partial_sum)
        {
            const int tid = omp_get_thread_num();
            const int nt = omp_get_num_threads();
            const size_t chunk = (n_floats / static_cast<size_t>(nt)) & ~static_cast<size_t>(31);
            const size_t start = static_cast<size_t>(tid) * chunk;
            const size_t end = (tid + 1 == nt) ? n_floats : std::min(n_floats, start + chunk);
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();
            size_t i = start;
            for (; i + 31 < end; i += 32) {
                acc0 = _mm256_add_ps(acc0, _mm256_loadu_ps(buf.data() + i));
                acc1 = _mm256_add_ps(acc1, _mm256_loadu_ps(buf.data() + i + 8));
                acc2 = _mm256_add_ps(acc2, _mm256_loadu_ps(buf.data() + i + 16));
                acc3 = _mm256_add_ps(acc3, _mm256_loadu_ps(buf.data() + i + 24));
            }
            const __m256 sum = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
            partial_sum += static_cast<double>(navisalt::simd::hsum_ps(sum));
        }
        sink = static_cast<float>(partial_sum);
    }
    const auto t1 = std::chrono::steady_clock::now();
    (void)sink;

    const double secs = std::chrono::duration<double>(t1 - t0).count();
    const double gbps = secs > 0.0
        ? (static_cast<double>(actual_bytes) * kIters) / (secs * 1e9)
        : 0.0;
    *h2d_gbps = gbps;
    *d2h_gbps = gbps;
    return 0;
}

const NavisaltBackendVTable kAvx2VTable = {
    avx2_init,
    avx2_shutdown,
    avx2_get_caps,
    avx2_gemv_q8_0,
    avx2_gemv_f32,
    avx2_dp4a_dot_i8,
    avx2_transfer_bench
};

const NavisaltPluginDesc kAvx2Desc = {
    NAVISALT_PLUGIN_ABI_VERSION,
    NAVISALT_PLUGIN_BACKEND,
    "avx2",
    "0.1.0",
    &kAvx2VTable
};

} // namespace

extern "C" const NavisaltPluginDesc* navisalt_plugin_register(void) {
    return &kAvx2Desc;
}
