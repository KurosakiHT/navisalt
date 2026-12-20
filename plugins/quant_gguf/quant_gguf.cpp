#include "navisalt/plugin_abi.h"

#include <immintrin.h>
#include <omp.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

constexpr std::size_t kQ4_0BlockBytes = 18;
constexpr std::size_t kQ8_0BlockBytes = 34;
constexpr std::size_t kQ4_KBlockBytes = 144;
constexpr std::size_t kQ5_KBlockBytes = 176;
constexpr std::size_t kQ6_KBlockBytes = 210;

inline float f16_to_f32(uint16_t h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(static_cast<short>(h))));
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t load_u16(const uint8_t* p) noexcept {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d_out, uint8_t& m_out) noexcept {
    if (j < 4) {
        d_out = static_cast<uint8_t>(q[j] & 63U);
        m_out = static_cast<uint8_t>(q[j + 4] & 63U);
    } else {
        d_out = static_cast<uint8_t>((q[j + 4] & 0x0FU) | ((q[j - 4] >> 6) << 4));
        m_out = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

int quant_supports_dtype(NavisaltDType dtype) {
    switch (dtype) {
        case NAVISALT_DTYPE_F32:
        case NAVISALT_DTYPE_F16:
        case NAVISALT_DTYPE_BF16:
        case NAVISALT_DTYPE_Q8_0:
        case NAVISALT_DTYPE_Q4_0:
        case NAVISALT_DTYPE_Q4_K:
        case NAVISALT_DTYPE_Q5_K:
        case NAVISALT_DTYPE_Q6_K:
            return 1;
        default:
            return 0;
    }
}

size_t quant_row_bytes(NavisaltDType dtype, int cols) {
    if (!quant_supports_dtype(dtype) || cols <= 0) {
        return 0;
    }
    const std::size_t n = static_cast<std::size_t>(cols);
    switch (dtype) {
        case NAVISALT_DTYPE_F32:
            return n * 4ULL;
        case NAVISALT_DTYPE_F16:
        case NAVISALT_DTYPE_BF16:
            return n * 2ULL;
        case NAVISALT_DTYPE_Q8_0:
            if (cols % 32 != 0) return 0;
            return (n / 32ULL) * kQ8_0BlockBytes;
        case NAVISALT_DTYPE_Q4_0:
            if (cols % 32 != 0) return 0;
            return (n / 32ULL) * kQ4_0BlockBytes;
        case NAVISALT_DTYPE_Q4_K:
            if (cols % 256 != 0) return 0;
            return (n / 256ULL) * kQ4_KBlockBytes;
        case NAVISALT_DTYPE_Q5_K:
            if (cols % 256 != 0) return 0;
            return (n / 256ULL) * kQ5_KBlockBytes;
        case NAVISALT_DTYPE_Q6_K:
            if (cols % 256 != 0) return 0;
            return (n / 256ULL) * kQ6_KBlockBytes;
        default:
            return 0;
    }
}

void dequant_row_impl(NavisaltDType dtype, const void* src, float* dst, int cols) noexcept {
    const auto* s = static_cast<const uint8_t*>(src);
    switch (dtype) {
        case NAVISALT_DTYPE_F32: {
            std::memcpy(dst, s, static_cast<std::size_t>(cols) * sizeof(float));
            return;
        }
        case NAVISALT_DTYPE_F16: {
            const auto* p = reinterpret_cast<const uint16_t*>(s);
            int i = 0;
            for (; i + 8 <= cols; i += 8) {
                const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i));
                const __m256 f = _mm256_cvtph_ps(h);
                _mm256_storeu_ps(dst + i, f);
            }
            for (; i < cols; ++i) {
                dst[i] = f16_to_f32(p[i]);
            }
            return;
        }
        case NAVISALT_DTYPE_BF16: {
            const auto* p = reinterpret_cast<const uint16_t*>(s);
            int i = 0;
            for (; i + 8 <= cols; i += 8) {
                const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i));
                const __m256i u = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16);
                _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(u));
            }
            for (; i < cols; ++i) {
                dst[i] = bf16_to_f32(p[i]);
            }
            return;
        }
        case NAVISALT_DTYPE_Q8_0: {
            const int nb = cols / 32;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = s + static_cast<std::size_t>(b) * kQ8_0BlockBytes;
                const float d = f16_to_f32(load_u16(bp));
                const auto* qs = reinterpret_cast<const int8_t*>(bp + 2);
                float* out = dst + static_cast<std::size_t>(b) * 32ULL;
                for (int i = 0; i < 32; ++i) {
                    out[i] = d * static_cast<float>(qs[i]);
                }
            }
            return;
        }
        case NAVISALT_DTYPE_Q4_0: {
            const int nb = cols / 32;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = s + static_cast<std::size_t>(b) * kQ4_0BlockBytes;
                const float d = f16_to_f32(load_u16(bp));
                const uint8_t* qs = bp + 2;
                float* out = dst + static_cast<std::size_t>(b) * 32ULL;
                for (int i = 0; i < 16; ++i) {
                    out[i] = d * static_cast<float>(static_cast<int>(qs[i] & 0x0FU) - 8);
                    out[i + 16] = d * static_cast<float>(static_cast<int>(qs[i] >> 4) - 8);
                }
            }
            return;
        }
        case NAVISALT_DTYPE_Q4_K: {
            const int nb = cols / 256;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = s + static_cast<std::size_t>(b) * kQ4_KBlockBytes;
                const float d = f16_to_f32(load_u16(bp));
                const float dmin = f16_to_f32(load_u16(bp + 2));
                const uint8_t* scales = bp + 4;
                const uint8_t* qs = bp + 16;
                float* out = dst + static_cast<std::size_t>(b) * 256ULL;

                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc = 0, m = 0;
                    get_scale_min_k4(is + 0, scales, sc, m);
                    const float d1 = d * static_cast<float>(sc);
                    const float m1 = dmin * static_cast<float>(m);
                    get_scale_min_k4(is + 1, scales, sc, m);
                    const float d2 = d * static_cast<float>(sc);
                    const float m2 = dmin * static_cast<float>(m);

                    const uint8_t* q = qs + (j / 2);
                    for (int l = 0; l < 32; ++l) {
                        out[j + l] = d1 * static_cast<float>(q[l] & 0x0FU) - m1;
                        out[j + 32 + l] = d2 * static_cast<float>(q[l] >> 4) - m2;
                    }
                    is += 2;
                }
            }
            return;
        }
        case NAVISALT_DTYPE_Q5_K: {
            const int nb = cols / 256;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = s + static_cast<std::size_t>(b) * kQ5_KBlockBytes;
                const float d = f16_to_f32(load_u16(bp));
                const float dmin = f16_to_f32(load_u16(bp + 2));
                const uint8_t* scales = bp + 4;
                const uint8_t* qh = bp + 16;
                const uint8_t* qs = bp + 48;
                float* out = dst + static_cast<std::size_t>(b) * 256ULL;

                int is = 0;
                uint8_t u1 = 1U, u2 = 2U;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc = 0, m = 0;
                    get_scale_min_k4(is + 0, scales, sc, m);
                    const float d1 = d * static_cast<float>(sc);
                    const float m1 = dmin * static_cast<float>(m);
                    get_scale_min_k4(is + 1, scales, sc, m);
                    const float d2 = d * static_cast<float>(sc);
                    const float m2 = dmin * static_cast<float>(m);

                    const uint8_t* ql = qs + (j / 2);
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t h1 = (qh[l] & u1) ? 16U : 0U;
                        const uint8_t h2 = (qh[l] & u2) ? 16U : 0U;
                        out[j + l] = d1 * static_cast<float>((ql[l] & 0x0FU) + h1) - m1;
                        out[j + 32 + l] = d2 * static_cast<float>((ql[l] >> 4) + h2) - m2;
                    }
                    is += 2;
                    u1 = static_cast<uint8_t>(u1 << 2);
                    u2 = static_cast<uint8_t>(u2 << 2);
                }
            }
            return;
        }
        case NAVISALT_DTYPE_Q6_K: {
            const int nb = cols / 256;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = s + static_cast<std::size_t>(b) * kQ6_KBlockBytes;
                const uint8_t* ql = bp;
                const uint8_t* qh = bp + 128;
                const auto* sc = reinterpret_cast<const int8_t*>(bp + 192);
                const float d = f16_to_f32(load_u16(bp + 208));
                float* y = dst + static_cast<std::size_t>(b) * 256ULL;

                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int8_t q1 = static_cast<int8_t>((ql[l + 0] & 0x0FU) | (((qh[l] >> 0) & 3U) << 4)) - 32;
                        const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0x0FU) | (((qh[l] >> 2) & 3U) << 4)) - 32;
                        const int8_t q3 = static_cast<int8_t>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3U) << 4)) - 32;
                        const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3U) << 4)) - 32;
                        y[l + 0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
                        y[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
                        y[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
                        y[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
                    }
                    y += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return;
        }
        default:
            return;
    }
}

int quant_dequant_row_f32(NavisaltDType dtype, const void* src, float* dst, int cols) {
    if (!src || !dst || quant_row_bytes(dtype, cols) == 0) {
        return -1;
    }
    dequant_row_impl(dtype, src, dst, cols);
    return 0;
}

float dot_f32_avx2(const float* a, const float* b, int n) noexcept {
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
    const __m256 total = _mm256_add_ps(acc0, acc1);
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(total), _mm256_extractf128_ps(total, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float sum = _mm_cvtss_f32(s);
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

int quant_gemv_f32(NavisaltDType dtype, const void* weights, const float* x, float* y,
                   int rows, int cols, int threads) {
    if (!weights || !x || !y || rows < 0 || cols <= 0) {
        return -1;
    }
    const std::size_t row_bytes = quant_row_bytes(dtype, cols);
    if (row_bytes == 0) {
        return -1;
    }
    if (rows == 0) {
        return 0;
    }
    const auto* w = static_cast<const uint8_t*>(weights);
    const int nt = threads > 1 ? threads : 1;
    const std::size_t scratch_len = static_cast<std::size_t>(cols);

    if (rows >= 64 && nt > 1) {
#pragma omp parallel num_threads(nt)
        {
            std::vector<float> row_buf(scratch_len);
#pragma omp for schedule(static)
            for (int r = 0; r < rows; ++r) {
                dequant_row_impl(dtype, w + static_cast<std::size_t>(r) * row_bytes,
                                 row_buf.data(), cols);
                y[r] = dot_f32_avx2(row_buf.data(), x, cols);
            }
        }
    } else {
        std::vector<float> row_buf(scratch_len);
        for (int r = 0; r < rows; ++r) {
            dequant_row_impl(dtype, w + static_cast<std::size_t>(r) * row_bytes,
                             row_buf.data(), cols);
            y[r] = dot_f32_avx2(row_buf.data(), x, cols);
        }
    }
    return 0;
}

const NavisaltQuantVTable kQuantGgufVTable = {
    quant_supports_dtype,
    quant_row_bytes,
    quant_dequant_row_f32,
    quant_gemv_f32
};

const NavisaltPluginDesc kQuantGgufDesc = {
    NAVISALT_PLUGIN_ABI_VERSION,
    NAVISALT_PLUGIN_QUANT,
    "quant_gguf",
    "0.1.0",
    &kQuantGgufVTable
};

} // namespace

extern "C" const NavisaltPluginDesc* navisalt_plugin_register(void) {
    return &kQuantGgufDesc;
}
