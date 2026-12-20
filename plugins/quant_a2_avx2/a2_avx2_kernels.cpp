#include "a2_avx2_kernels.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace navisalt::a2 {
namespace {

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
};

inline void fill_signs_256(float* signs, uint64_t seed) noexcept {
    SplitMix64 rng(seed);
    for (int i = 0; i < 256; ++i) {
        signs[i] = (rng.next() & 1ULL) ? 1.0f : -1.0f;
    }
}

inline float f16_to_f32(uint16_t h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

inline uint16_t load_u16(const uint8_t* p) noexcept {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

// Reference normalized FWHT-256 (8 butterfly stages, final scale 1/16).
inline void fwht256_inplace_avx2(float* v) noexcept {
    for (int len = 1; len < 256; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < 256; i += step) {
            if (len >= 8) {
                for (int j = 0; j < len; j += 8) {
                    const __m256 a = _mm256_loadu_ps(v + i + j);
                    const __m256 b = _mm256_loadu_ps(v + i + len + j);
                    _mm256_storeu_ps(v + i + j,       _mm256_add_ps(a, b));
                    _mm256_storeu_ps(v + i + len + j, _mm256_sub_ps(a, b));
                }
            } else {
                for (int j = 0; j < len; ++j) {
                    const float a = v[i + j];
                    const float b = v[i + len + j];
                    v[i + j]       = a + b;
                    v[i + len + j] = a - b;
                }
            }
        }
    }
    const __m256 vnorm = _mm256_set1_ps(1.0f / 16.0f);
    for (int i = 0; i < 256; i += 8) {
        _mm256_storeu_ps(v + i, _mm256_mul_ps(_mm256_loadu_ps(v + i), vnorm));
    }
}

inline void fwht256_inplace_scalar(float* v) noexcept {
    for (int len = 1; len < 256; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < 256; i += step) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + len + j];
                v[i + j]       = a + b;
                v[i + len + j] = a - b;
            }
        }
    }
    for (int i = 0; i < 256; ++i) v[i] *= (1.0f / 16.0f);
}

inline void decode_a2_4l_group_rotated(
    const uint8_t* tile, int r, float alpha, float* out) noexcept {
    const uint8_t* planes = tile + 32;
    for (int p = 0; p < 32; ++p) {
        const uint8_t* pair = planes + static_cast<std::size_t>(p) * 32ULL;
        const uint8_t b0 = pair[r];
        const uint8_t b1 = pair[16 + r];
        for (int b = 0; b < 4; ++b) {
            const int c0 = ((b0 >> b) & 1) | (((b0 >> (4 + b)) & 1) << 1);
            const int c1 = ((b1 >> b) & 1) | (((b1 >> (4 + b)) & 1) << 1);
            out[p * 8 + b]     = alpha * static_cast<float>(2 * c0 - 3);
            out[p * 8 + 4 + b] = alpha * static_cast<float>(2 * c1 - 3);
        }
    }
}

inline void decode_a2_8l_group_rotated(
    const uint8_t* tile, int r, float alpha, float* out) noexcept {
    const uint8_t* planes_01 = tile + 32;
    const uint8_t* plane_2   = tile + 32 + 1024;
    for (int p = 0; p < 32; ++p) {
        const uint8_t* p01 = planes_01 + static_cast<std::size_t>(p) * 32ULL;
        const uint8_t* p2  = plane_2   + static_cast<std::size_t>(p) * 16ULL;
        const uint8_t a0 = p01[r];
        const uint8_t a1 = p01[16 + r];
        const uint8_t b2 = p2[r];
        for (int b = 0; b < 4; ++b) {
            const int c0 = ((a0 >> b) & 1) | (((a0 >> (4 + b)) & 1) << 1) |
                           (((b2 >> b) & 1) << 2);
            const int c1 = ((a1 >> b) & 1) | (((a1 >> (4 + b)) & 1) << 1) |
                           (((b2 >> (4 + b)) & 1) << 2);
            out[p * 8 + b]     = alpha * static_cast<float>(2 * c0 - 7);
            out[p * 8 + 4 + b] = alpha * static_cast<float>(2 * c1 - 7);
        }
    }
}

inline int64_t dot_a2_4l_group_rotated(
    const uint8_t* tile, int r, const int8_t* xq) noexcept {
    const uint8_t* planes = tile + 32;
    int64_t acc = 0;
    for (int p = 0; p < 32; ++p) {
        const uint8_t* pair = planes + static_cast<std::size_t>(p) * 32ULL;
        const uint8_t b0 = pair[r];
        const uint8_t b1 = pair[16 + r];
        const int8_t* xk = xq + p * 8;
        for (int b = 0; b < 4; ++b) {
            const int c0 = ((b0 >> b) & 1) | (((b0 >> (4 + b)) & 1) << 1);
            const int c1 = ((b1 >> b) & 1) | (((b1 >> (4 + b)) & 1) << 1);
            acc += static_cast<int64_t>(2 * c0 - 3) * static_cast<int64_t>(xk[b]);
            acc += static_cast<int64_t>(2 * c1 - 3) * static_cast<int64_t>(xk[4 + b]);
        }
    }
    return acc;
}

inline int64_t dot_a2_8l_group_rotated(
    const uint8_t* tile, int r, const int8_t* xq) noexcept {
    const uint8_t* planes_01 = tile + 32;
    const uint8_t* plane_2   = tile + 32 + 1024;
    int64_t acc = 0;
    for (int p = 0; p < 32; ++p) {
        const uint8_t* p01 = planes_01 + static_cast<std::size_t>(p) * 32ULL;
        const uint8_t* p2  = plane_2   + static_cast<std::size_t>(p) * 16ULL;
        const uint8_t a0 = p01[r];
        const uint8_t a1 = p01[16 + r];
        const uint8_t b2 = p2[r];
        const int8_t* xk = xq + p * 8;
        for (int b = 0; b < 4; ++b) {
            const int c0 = ((a0 >> b) & 1) | (((a0 >> (4 + b)) & 1) << 1) |
                           (((b2 >> b) & 1) << 2);
            const int c1 = ((a1 >> b) & 1) | (((a1 >> (4 + b)) & 1) << 1) |
                           (((b2 >> (4 + b)) & 1) << 2);
            acc += static_cast<int64_t>(2 * c0 - 7) * static_cast<int64_t>(xk[b]);
            acc += static_cast<int64_t>(2 * c1 - 7) * static_cast<int64_t>(xk[4 + b]);
        }
    }
    return acc;
}

struct PreparedActivation {
    std::vector<float>   x_scale;
    std::vector<int32_t> x_bias;
    std::vector<uint8_t> luts;
};

void prepare_activation_avx2(
    const float* x, int cols, uint64_t seed, bool apply_fwht, PreparedActivation& act) {
    const int ng = cols / 256;
    act.x_scale.resize(static_cast<std::size_t>(ng));
    act.x_bias.resize(static_cast<std::size_t>(ng));
    act.luts.resize(static_cast<std::size_t>(ng) * 1024ULL);

    alignas(32) float rademacher[256];
    if (apply_fwht) fill_signs_256(rademacher, seed);

    alignas(32) float buf[256];
    alignas(16) int8_t xq[256];

    for (int g = 0; g < ng; ++g) {
        const float* xg = x + static_cast<std::size_t>(g) * 256ULL;
        if (apply_fwht) {
            for (int i = 0; i < 256; i += 8) {
                _mm256_store_ps(buf + i,
                    _mm256_mul_ps(_mm256_loadu_ps(xg + i), _mm256_load_ps(rademacher + i)));
            }
            fwht256_inplace_avx2(buf);
        } else {
            std::memcpy(buf, xg, 256 * sizeof(float));
        }

        const __m256 signmask = _mm256_set1_ps(-0.0f);
        __m256 vmax = _mm256_setzero_ps();
        for (int i = 0; i < 256; i += 8) {
            vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(signmask, _mm256_load_ps(buf + i)));
        }
        __m128 max4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        max4 = _mm_max_ps(max4, _mm_movehl_ps(max4, max4));
        const float amax = _mm_cvtss_f32(_mm_max_ss(max4, _mm_shuffle_ps(max4, max4, 1)));
        const float scale = amax > 1e-12f ? amax / 31.0f : 1.0f;
        const __m256 inv = _mm256_set1_ps(amax > 1e-12f ? 31.0f / amax : 0.0f);

        const __m256i low = _mm256_set1_epi32(-31);
        const __m256i high = _mm256_set1_epi32(31);
        __m256i sum = _mm256_setzero_si256();
        for (int i = 0; i < 256; i += 8) {
            const __m256i q = _mm256_cvtps_epi32(
                _mm256_mul_ps(_mm256_load_ps(buf + i), inv));
            const __m256i clamped = _mm256_min_epi32(high, _mm256_max_epi32(low, q));
            sum = _mm256_add_epi32(sum, clamped);
            const __m128i short8 = _mm_packs_epi32(
                _mm256_castsi256_si128(clamped), _mm256_extracti128_si256(clamped, 1));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(xq + i), _mm_packs_epi16(short8, short8));
        }
        __m128i sum4 = _mm_add_epi32(
            _mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
        sum4 = _mm_add_epi32(sum4, _mm_shuffle_epi32(sum4, 0x4e));
        const int32_t x_sum = _mm_cvtsi128_si32(
            _mm_add_epi32(sum4, _mm_shuffle_epi32(sum4, 0xb1)));

        act.x_scale[static_cast<std::size_t>(g)] = scale;
        act.x_bias[static_cast<std::size_t>(g)] = 192 * 256 + 3 * x_sum;

        uint8_t* lut_g = act.luts.data() + static_cast<std::size_t>(g) * 1024ULL;
        for (int p = 0; p < 32; ++p) {
            uint8_t* dst = lut_g + static_cast<std::size_t>(p) * 32ULL;
            for (int lane = 0; lane < 2; ++lane) {
                const int kb = p * 8 + lane * 4;
                const int x0 = xq[kb + 0];
                const int x1 = xq[kb + 1];
                const int x2 = xq[kb + 2];
                const int x3 = xq[kb + 3];
                uint8_t* d = dst + lane * 16;
                d[0]  = static_cast<uint8_t>(128);
                d[1]  = static_cast<uint8_t>(x0 + 128);
                d[2]  = static_cast<uint8_t>(x1 + 128);
                d[3]  = static_cast<uint8_t>(x0 + x1 + 128);
                d[4]  = static_cast<uint8_t>(x2 + 128);
                d[5]  = static_cast<uint8_t>(x0 + x2 + 128);
                d[6]  = static_cast<uint8_t>(x1 + x2 + 128);
                d[7]  = static_cast<uint8_t>(x0 + x1 + x2 + 128);
                d[8]  = static_cast<uint8_t>(x3 + 128);
                d[9]  = static_cast<uint8_t>(x0 + x3 + 128);
                d[10] = static_cast<uint8_t>(x1 + x3 + 128);
                d[11] = static_cast<uint8_t>(x0 + x1 + x3 + 128);
                d[12] = static_cast<uint8_t>(x2 + x3 + 128);
                d[13] = static_cast<uint8_t>(x0 + x2 + x3 + 128);
                d[14] = static_cast<uint8_t>(x1 + x2 + x3 + 128);
                d[15] = static_cast<uint8_t>(x0 + x1 + x2 + x3 + 128);
            }
        }
    }
}

void prepare_activation_scalar(
    const float* x, int cols, uint64_t seed, bool apply_fwht,
    std::vector<int8_t>& xq, std::vector<float>& x_scale) {
    const int ng = cols / 256;
    xq.resize(static_cast<std::size_t>(cols));
    x_scale.resize(static_cast<std::size_t>(ng));

    alignas(32) float signs[256];
    if (apply_fwht) fill_signs_256(signs, seed);

    alignas(32) float buf[256];
    for (int g = 0; g < ng; ++g) {
        const float* xg = x + static_cast<std::size_t>(g) * 256ULL;
        if (apply_fwht) {
            for (int i = 0; i < 256; ++i) buf[i] = xg[i] * signs[i];
            fwht256_inplace_scalar(buf);
        } else {
            std::memcpy(buf, xg, 256 * sizeof(float));
        }
        float amax = 0.0f;
        for (int i = 0; i < 256; ++i) {
            const float a = std::fabs(buf[i]);
            if (a > amax) amax = a;
        }
        const float scale = amax > 1e-12f ? amax / 31.0f : 1.0f;
        const float inv = amax > 1e-12f ? 31.0f / amax : 0.0f;
        x_scale[static_cast<std::size_t>(g)] = scale;
        for (int i = 0; i < 256; ++i) {
            const long q = std::lrintf(buf[i] * inv);
            const int qi = static_cast<int>(std::clamp<long>(q, -31L, 31L));
            xq[static_cast<std::size_t>(g) * 256ULL + static_cast<std::size_t>(i)] =
                static_cast<int8_t>(qi);
        }
    }
}

} // namespace

void fwht256_signed(const float* x, float* y, uint64_t seed) {
    assert(x != nullptr && y != nullptr);
    alignas(32) float signs[256];
    fill_signs_256(signs, seed);
    alignas(32) float tmp[256];
    for (int i = 0; i < 256; i += 8) {
        _mm256_store_ps(tmp + i,
            _mm256_mul_ps(_mm256_loadu_ps(x + i), _mm256_load_ps(signs + i)));
    }
    fwht256_inplace_avx2(tmp);
    std::memcpy(y, tmp, sizeof(tmp));
}

void fwht256_signed_scalar(const float* x, float* y, uint64_t seed) {
    assert(x != nullptr && y != nullptr);
    alignas(32) float signs[256];
    fill_signs_256(signs, seed);
    alignas(32) float tmp[256];
    for (int i = 0; i < 256; ++i) tmp[i] = x[i] * signs[i];
    fwht256_inplace_scalar(tmp);
    std::memcpy(y, tmp, sizeof(tmp));
}

void dequant_a2_4l_row(
    const uint8_t* mat, int row, int rows, int cols, uint64_t seed, float* out) {
    assert(mat != nullptr && out != nullptr);
    assert(rows > 0 && cols > 0 && rows % 16 == 0 && cols % 256 == 0);
    assert(row >= 0 && row < rows);
    const int ng = cols / 256;
    const int rb = row / 16;
    const int r  = row % 16;
    const std::size_t rb_stride = static_cast<std::size_t>(ng) * kA24lTileBytes;

    alignas(32) float signs[256];
    fill_signs_256(signs, seed);
    alignas(32) float tmp[256];

    for (int g = 0; g < ng; ++g) {
        const uint8_t* tile = mat + static_cast<std::size_t>(rb) * rb_stride +
                              static_cast<std::size_t>(g) * kA24lTileBytes;
        const float alpha = f16_to_f32(load_u16(tile + 2 * r));
        decode_a2_4l_group_rotated(tile, r, alpha, tmp);
        fwht256_inplace_avx2(tmp);
        float* dst = out + static_cast<std::size_t>(g) * 256ULL;
        for (int i = 0; i < 256; ++i) dst[i] = tmp[i] * signs[i];
    }
}

void dequant_a2_4l_row_scalar(
    const uint8_t* mat, int row, int rows, int cols, uint64_t seed, float* out) {
    assert(mat != nullptr && out != nullptr);
    assert(rows > 0 && cols > 0 && rows % 16 == 0 && cols % 256 == 0);
    assert(row >= 0 && row < rows);
    const int ng = cols / 256;
    const int rb = row / 16;
    const int r  = row % 16;
    const std::size_t rb_stride = static_cast<std::size_t>(ng) * kA24lTileBytes;

    alignas(32) float signs[256];
    fill_signs_256(signs, seed);
    alignas(32) float tmp[256];

    for (int g = 0; g < ng; ++g) {
        const uint8_t* tile = mat + static_cast<std::size_t>(rb) * rb_stride +
                              static_cast<std::size_t>(g) * kA24lTileBytes;
        const float alpha = f16_to_f32(load_u16(tile + 2 * r));
        decode_a2_4l_group_rotated(tile, r, alpha, tmp);
        fwht256_inplace_scalar(tmp);
        float* dst = out + static_cast<std::size_t>(g) * 256ULL;
        for (int i = 0; i < 256; ++i) dst[i] = tmp[i] * signs[i];
    }
}

void dequant_a2_8l_row(
    const uint8_t* mat, int row, int rows, int cols, uint64_t seed, float* out) {
    assert(mat != nullptr && out != nullptr);
    assert(rows > 0 && cols > 0 && rows % 16 == 0 && cols % 256 == 0);
    assert(row >= 0 && row < rows);
    const int ng = cols / 256;
    const int rb = row / 16;
    const int r  = row % 16;
    const std::size_t rb_stride = static_cast<std::size_t>(ng) * kA28lTileBytes;

    alignas(32) float signs[256];
    fill_signs_256(signs, seed);
    alignas(32) float tmp[256];

    for (int g = 0; g < ng; ++g) {
        const uint8_t* tile = mat + static_cast<std::size_t>(rb) * rb_stride +
                              static_cast<std::size_t>(g) * kA28lTileBytes;
        const float alpha = f16_to_f32(load_u16(tile + 2 * r));
        decode_a2_8l_group_rotated(tile, r, alpha, tmp);
        fwht256_inplace_avx2(tmp);
        float* dst = out + static_cast<std::size_t>(g) * 256ULL;
        for (int i = 0; i < 256; ++i) dst[i] = tmp[i] * signs[i];
    }
}

void dequant_a2_8l_row_scalar(
    const uint8_t* mat, int row, int rows, int cols, uint64_t seed, float* out) {
    assert(mat != nullptr && out != nullptr);
    assert(rows > 0 && cols > 0 && rows % 16 == 0 && cols % 256 == 0);
    assert(row >= 0 && row < rows);
    const int ng = cols / 256;
    const int rb = row / 16;
    const int r  = row % 16;
    const std::size_t rb_stride = static_cast<std::size_t>(ng) * kA28lTileBytes;

    alignas(32) float signs[256];
    fill_signs_256(signs, seed);
    alignas(32) float tmp[256];

    for (int g = 0; g < ng; ++g) {
        const uint8_t* tile = mat + static_cast<std::size_t>(rb) * rb_stride +
                              static_cast<std::size_t>(g) * kA28lTileBytes;
        const float alpha = f16_to_f32(load_u16(tile + 2 * r));
        decode_a2_8l_group_rotated(tile, r, alpha, tmp);
        fwht256_inplace_scalar(tmp);
        float* dst = out + static_cast<std::size_t>(g) * 256ULL;
        for (int i = 0; i < 256; ++i) dst[i] = tmp[i] * signs[i];
    }
}

void gemv_a2_4l_avx2(
    const uint8_t* mat, const float* x, float* y,
    int rows, int cols, uint64_t seed, bool apply_fwht) {
    assert(mat != nullptr && x != nullptr && y != nullptr);
    assert(rows > 0 && cols > 0 && rows % 16 == 0 && cols % 256 == 0);

    const int n_rb = rows / 16;
    const int ng   = cols / 256;
    const std::size_t rb_stride = static_cast<std::size_t>(ng) * kA24lTileBytes;

    PreparedActivation act;
    prepare_activation_avx2(x, cols, seed, apply_fwht, act);
    const uint8_t* lut_base = act.luts.data();
    const float*   xs_base  = act.x_scale.data();
    const int32_t* xb_base  = act.x_bias.data();

    for (int rb = 0; rb < n_rb; rb += 2) {
        const bool has_second = (rb + 1) < n_rb;
        const uint8_t* rb0 = mat + static_cast<std::size_t>(rb) * rb_stride;
        if (rb + 1 < n_rb) {
            _mm_prefetch(reinterpret_cast<const char*>(rb0 + rb_stride), _MM_HINT_T0);
        }
        const uint8_t* rb1 = has_second
            ? (mat + static_cast<std::size_t>(rb + 1) * rb_stride) : rb0;

        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const __m256i zero    = _mm256_setzero_si256();

        __m256 f32_00 = _mm256_setzero_ps(), f32_01 = _mm256_setzero_ps();
        __m256 f32_10 = _mm256_setzero_ps(), f32_11 = _mm256_setzero_ps();

        for (int g = 0; g < ng; ++g) {
            const uint8_t* t0 = rb0 + static_cast<std::size_t>(g) * kA24lTileBytes;
            const uint8_t* t1 = rb1 + static_cast<std::size_t>(g) * kA24lTileBytes;
            const uint8_t* p0 = t0 + 32;
            const uint8_t* p1 = t1 + 32;
            const uint8_t* lg = lut_base + static_cast<std::size_t>(g) * 1024ULL;

            __m256i a16_00 = _mm256_setzero_si256(), a16_01 = _mm256_setzero_si256();
            __m256i a16_10 = _mm256_setzero_si256(), a16_11 = _mm256_setzero_si256();

            for (int p = 0; p < 32; ++p) {
                const __m256i lv = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(lg + static_cast<std::size_t>(p) * 32ULL));

                const __m256i w0 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(p0 + static_cast<std::size_t>(p) * 32ULL));
                const __m256i l0_u8 = _mm256_shuffle_epi8(lv, _mm256_and_si256(w0, mask_0f));
                const __m256i h0_u8 = _mm256_shuffle_epi8(
                    lv, _mm256_and_si256(_mm256_srli_epi16(w0, 4), mask_0f));
                const __m256i h0_lo = _mm256_unpacklo_epi8(h0_u8, zero);
                const __m256i h0_hi = _mm256_unpackhi_epi8(h0_u8, zero);
                a16_00 = _mm256_add_epi16(a16_00, _mm256_add_epi16(
                    _mm256_add_epi16(h0_lo, h0_lo), _mm256_unpacklo_epi8(l0_u8, zero)));
                a16_01 = _mm256_add_epi16(a16_01, _mm256_add_epi16(
                    _mm256_add_epi16(h0_hi, h0_hi), _mm256_unpackhi_epi8(l0_u8, zero)));

                const __m256i w1 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(p1 + static_cast<std::size_t>(p) * 32ULL));
                const __m256i l1_u8 = _mm256_shuffle_epi8(lv, _mm256_and_si256(w1, mask_0f));
                const __m256i h1_u8 = _mm256_shuffle_epi8(
                    lv, _mm256_and_si256(_mm256_srli_epi16(w1, 4), mask_0f));
                const __m256i h1_lo = _mm256_unpacklo_epi8(h1_u8, zero);
                const __m256i h1_hi = _mm256_unpackhi_epi8(h1_u8, zero);
                a16_10 = _mm256_add_epi16(a16_10, _mm256_add_epi16(
                    _mm256_add_epi16(h1_lo, h1_lo), _mm256_unpacklo_epi8(l1_u8, zero)));
                a16_11 = _mm256_add_epi16(a16_11, _mm256_add_epi16(
                    _mm256_add_epi16(h1_hi, h1_hi), _mm256_unpackhi_epi8(l1_u8, zero)));
            }

            const __m256i vbias = _mm256_set1_epi32(xb_base[g]);
            const __m256  vxs   = _mm256_set1_ps(xs_base[g]);

            const __m256i d00 = _mm256_sub_epi32(_mm256_slli_epi32(_mm256_add_epi32(
                _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a16_00)),
                _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a16_00, 1))), 1), vbias);
            const __m256i d01 = _mm256_sub_epi32(_mm256_slli_epi32(_mm256_add_epi32(
                _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a16_01)),
                _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a16_01, 1))), 1), vbias);

            const __m256 ws00 = _mm256_mul_ps(
                _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(t0))), vxs);
            const __m256 ws01 = _mm256_mul_ps(
                _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(t0 + 16))), vxs);
            f32_00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d00), ws00, f32_00);
            f32_01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d01), ws01, f32_01);

            if (has_second) {
                const __m256i d10 = _mm256_sub_epi32(_mm256_slli_epi32(_mm256_add_epi32(
                    _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a16_10)),
                    _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a16_10, 1))), 1), vbias);
                const __m256i d11 = _mm256_sub_epi32(_mm256_slli_epi32(_mm256_add_epi32(
                    _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a16_11)),
                    _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a16_11, 1))), 1), vbias);

                const __m256 ws10 = _mm256_mul_ps(
                    _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(t1))), vxs);
                const __m256 ws11 = _mm256_mul_ps(
                    _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(t1 + 16))), vxs);
                f32_10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d10), ws10, f32_10);
                f32_11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d11), ws11, f32_11);
            }
        }

        _mm256_storeu_ps(y + rb * 16,     f32_00);
        _mm256_storeu_ps(y + rb * 16 + 8, f32_01);
        if (has_second) {
            _mm256_storeu_ps(y + (rb + 1) * 16,     f32_10);
            _mm256_storeu_ps(y + (rb + 1) * 16 + 8, f32_11);
        }
    }
}

void gemv_a2_4l_scalar(
    const uint8_t* mat, const float* x, float* y,
    int rows, int cols, uint64_t seed, bool apply_fwht) {
    assert(mat != nullptr && x != nullptr && y != nullptr);
    assert(rows > 0 && cols > 0 && rows % 16 == 0 && cols % 256 == 0);

    const int ng = cols / 256;
    const std::size_t rb_stride = static_cast<std::size_t>(ng) * kA24lTileBytes;
    std::vector<int8_t> xq;
    std::vector<float> x_scale;
    prepare_activation_scalar(x, cols, seed, apply_fwht, xq, x_scale);

    for (int row = 0; row < rows; ++row) {
        const int rb = row / 16;
        const int r  = row % 16;
        const uint8_t* rb0 = mat + static_cast<std::size_t>(rb) * rb_stride;
        double acc = 0.0;
        for (int g = 0; g < ng; ++g) {
            const uint8_t* tile = rb0 + static_cast<std::size_t>(g) * kA24lTileBytes;
            const float alpha = f16_to_f32(load_u16(tile + 2 * r));
            const int64_t dot = dot_a2_4l_group_rotated(
                tile, r, xq.data() + static_cast<std::size_t>(g) * 256ULL);
            acc += static_cast<double>(alpha) * static_cast<double>(x_scale[static_cast<std::size_t>(g)]) *
                   static_cast<double>(dot);
        }
        y[row] = static_cast<float>(acc);
    }
}

void gemv_a2_8l_avx2(
    const uint8_t* mat, const float* x, float* y,
    int rows, int cols, uint64_t seed, bool apply_fwht) {
    assert(mat != nullptr && x != nullptr && y != nullptr);
    assert(rows > 0 && cols > 0 && rows % 16 == 0 && cols % 256 == 0);

    const int n_rb = rows / 16;
    const int ng   = cols / 256;
    const std::size_t rb_stride = static_cast<std::size_t>(ng) * kA28lTileBytes;

    PreparedActivation act;
    prepare_activation_avx2(x, cols, seed, apply_fwht, act);
    const uint8_t* lut_base = act.luts.data();
    const float*   xs_base  = act.x_scale.data();
    const int32_t* xb_base  = act.x_bias.data();

    for (int rb = 0; rb < n_rb; ++rb) {
        const uint8_t* rb0 = mat + static_cast<std::size_t>(rb) * rb_stride;
        if (rb + 1 < n_rb) _mm_prefetch(reinterpret_cast<const char*>(rb0 + rb_stride), _MM_HINT_T0);
        if (rb + 2 < n_rb) _mm_prefetch(reinterpret_cast<const char*>(rb0 + 2 * rb_stride), _MM_HINT_T1);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const __m128i mask_0f_128 = _mm_set1_epi8(0x0F);
        const __m256i zero = _mm256_setzero_si256();

        __m256 f32_00 = _mm256_setzero_ps(), f32_01 = _mm256_setzero_ps();

        for (int g = 0; g < ng; ++g) {
            const uint8_t* t0  = rb0 + static_cast<std::size_t>(g) * kA28lTileBytes;
            const uint8_t* p01 = t0 + 32;
            const uint8_t* p2  = t0 + 32 + 1024;
            const uint8_t* lg  = lut_base + static_cast<std::size_t>(g) * 1024ULL;

            __m256i u0_00 = _mm256_setzero_si256(), u0_01 = _mm256_setzero_si256();
            __m256i u1_00 = _mm256_setzero_si256(), u1_01 = _mm256_setzero_si256();
            __m256i u2_00 = _mm256_setzero_si256(), u2_01 = _mm256_setzero_si256();

            for (int p = 0; p < 32; ++p) {
                const __m256i lv = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(lg + static_cast<std::size_t>(p) * 32ULL));
                const __m256i w01 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(p01 + static_cast<std::size_t>(p) * 32ULL));
                const __m128i w2p = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(p2 + static_cast<std::size_t>(p) * 16ULL));
                const __m256i idx_b2 = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(w2p, 4), mask_0f_128),
                    _mm_and_si128(w2p, mask_0f_128));

                const __m256i v0 = _mm256_shuffle_epi8(lv, _mm256_and_si256(w01, mask_0f));
                const __m256i v1 = _mm256_shuffle_epi8(
                    lv, _mm256_and_si256(_mm256_srli_epi16(w01, 4), mask_0f));
                const __m256i v2 = _mm256_shuffle_epi8(lv, idx_b2);

                u0_00 = _mm256_add_epi16(u0_00, _mm256_unpacklo_epi8(v0, zero));
                u0_01 = _mm256_add_epi16(u0_01, _mm256_unpackhi_epi8(v0, zero));
                u1_00 = _mm256_add_epi16(u1_00, _mm256_unpacklo_epi8(v1, zero));
                u1_01 = _mm256_add_epi16(u1_01, _mm256_unpackhi_epi8(v1, zero));
                u2_00 = _mm256_add_epi16(u2_00, _mm256_unpacklo_epi8(v2, zero));
                u2_01 = _mm256_add_epi16(u2_01, _mm256_unpackhi_epi8(v2, zero));
            }
            const __m256i u16_00 = _mm256_add_epi16(u0_00,
                _mm256_add_epi16(_mm256_slli_epi16(u1_00, 1), _mm256_slli_epi16(u2_00, 2)));
            const __m256i u16_01 = _mm256_add_epi16(u0_01,
                _mm256_add_epi16(_mm256_slli_epi16(u1_01, 1), _mm256_slli_epi16(u2_01, 2)));

            const int32_t x_sum = (xb_base[g] - 192 * 256) / 3;
            const __m256i vbias = _mm256_set1_epi32(114688 + 7 * x_sum);
            const __m256  vxs   = _mm256_set1_ps(xs_base[g]);

            const __m256i d00 = _mm256_sub_epi32(_mm256_slli_epi32(_mm256_add_epi32(
                _mm256_cvtepu16_epi32(_mm256_castsi256_si128(u16_00)),
                _mm256_cvtepu16_epi32(_mm256_extracti128_si256(u16_00, 1))), 1), vbias);
            const __m256i d01 = _mm256_sub_epi32(_mm256_slli_epi32(_mm256_add_epi32(
                _mm256_cvtepu16_epi32(_mm256_castsi256_si128(u16_01)),
                _mm256_cvtepu16_epi32(_mm256_extracti128_si256(u16_01, 1))), 1), vbias);

            const __m256 ws00 = _mm256_mul_ps(
                _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(t0))), vxs);
            const __m256 ws01 = _mm256_mul_ps(
                _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(t0 + 16))), vxs);
            f32_00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d00), ws00, f32_00);
            f32_01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d01), ws01, f32_01);
        }

        _mm256_storeu_ps(y + rb * 16,     f32_00);
        _mm256_storeu_ps(y + rb * 16 + 8, f32_01);
    }
}

void gemv_a2_8l_scalar(
    const uint8_t* mat, const float* x, float* y,
    int rows, int cols, uint64_t seed, bool apply_fwht) {
    assert(mat != nullptr && x != nullptr && y != nullptr);
    assert(rows > 0 && cols > 0 && rows % 16 == 0 && cols % 256 == 0);

    const int ng = cols / 256;
    const std::size_t rb_stride = static_cast<std::size_t>(ng) * kA28lTileBytes;
    std::vector<int8_t> xq;
    std::vector<float> x_scale;
    prepare_activation_scalar(x, cols, seed, apply_fwht, xq, x_scale);

    for (int row = 0; row < rows; ++row) {
        const int rb = row / 16;
        const int r  = row % 16;
        const uint8_t* rb0 = mat + static_cast<std::size_t>(rb) * rb_stride;
        double acc = 0.0;
        for (int g = 0; g < ng; ++g) {
            const uint8_t* tile = rb0 + static_cast<std::size_t>(g) * kA28lTileBytes;
            const float alpha = f16_to_f32(load_u16(tile + 2 * r));
            const int64_t dot = dot_a2_8l_group_rotated(
                tile, r, xq.data() + static_cast<std::size_t>(g) * 256ULL);
            acc += static_cast<double>(alpha) * static_cast<double>(x_scale[static_cast<std::size_t>(g)]) *
                   static_cast<double>(dot);
        }
        y[row] = static_cast<float>(acc);
    }
}

void moe_expert_swiglu_a2(
    const uint8_t* expert_bytes, int exp_fmt,
    const float* x, const float* inv_s_moe, const float* inv_s_dn,
    float* out_hidden,
    uint64_t seed_gate, uint64_t seed_up, uint64_t seed_dn) {
    assert(expert_bytes != nullptr && x != nullptr && out_hidden != nullptr);
    assert(exp_fmt == 0 || exp_fmt == 1);

    alignas(32) float x_scaled[2048];
    for (int i = 0; i < 2048; ++i) {
        x_scaled[i] = inv_s_moe ? (x[i] * inv_s_moe[i]) : x[i];
    }

    alignas(32) float gate[512];
    alignas(32) float up[512];
    alignas(32) float mid_scaled[512];

    if (exp_fmt == 0) {
        gemv_a2_4l_avx2(expert_bytes, x_scaled, gate, 512, 2048, seed_gate, true);
        gemv_a2_4l_avx2(expert_bytes + kExpertH25GateBytes, x_scaled, up,
                        512, 2048, seed_up, true);
        for (int i = 0; i < 512; ++i) {
            const float g = gate[i];
            const float silu = g / (1.0f + std::exp(-g));
            const float mid = silu * up[i];
            mid_scaled[i] = inv_s_dn ? (mid * inv_s_dn[i]) : mid;
        }
        gemv_a2_8l_avx2(expert_bytes + kExpertH25GateBytes + kExpertH25UpBytes,
                        mid_scaled, out_hidden, 2048, 512, seed_dn, true);
    } else {
        gemv_a2_8l_avx2(expert_bytes, x_scaled, gate, 512, 2048, seed_gate, true);
        gemv_a2_8l_avx2(expert_bytes + kExpertA28lGateBytes, x_scaled, up,
                        512, 2048, seed_up, true);
        for (int i = 0; i < 512; ++i) {
            const float g = gate[i];
            const float silu = g / (1.0f + std::exp(-g));
            const float mid = silu * up[i];
            mid_scaled[i] = inv_s_dn ? (mid * inv_s_dn[i]) : mid;
        }
        gemv_a2_8l_avx2(expert_bytes + kExpertA28lGateBytes + kExpertA28lUpBytes,
                        mid_scaled, out_hidden, 2048, 512, seed_dn, true);
    }
}

void moe_expert_swiglu_a2_scalar(
    const uint8_t* expert_bytes, int exp_fmt,
    const float* x, const float* inv_s_moe, const float* inv_s_dn,
    float* out_hidden,
    uint64_t seed_gate, uint64_t seed_up, uint64_t seed_dn) {
    assert(expert_bytes != nullptr && x != nullptr && out_hidden != nullptr);
    assert(exp_fmt == 0 || exp_fmt == 1);

    alignas(32) float x_scaled[2048];
    for (int i = 0; i < 2048; ++i) {
        x_scaled[i] = inv_s_moe ? (x[i] * inv_s_moe[i]) : x[i];
    }

    alignas(32) float gate[512];
    alignas(32) float up[512];
    alignas(32) float mid_scaled[512];

    if (exp_fmt == 0) {
        gemv_a2_4l_scalar(expert_bytes, x_scaled, gate, 512, 2048, seed_gate, true);
        gemv_a2_4l_scalar(expert_bytes + kExpertH25GateBytes, x_scaled, up,
                          512, 2048, seed_up, true);
        for (int i = 0; i < 512; ++i) {
            const float g = gate[i];
            const float silu = g / (1.0f + std::exp(-g));
            const float mid = silu * up[i];
            mid_scaled[i] = inv_s_dn ? (mid * inv_s_dn[i]) : mid;
        }
        gemv_a2_8l_scalar(expert_bytes + kExpertH25GateBytes + kExpertH25UpBytes,
                          mid_scaled, out_hidden, 2048, 512, seed_dn, true);
    } else {
        gemv_a2_8l_scalar(expert_bytes, x_scaled, gate, 512, 2048, seed_gate, true);
        gemv_a2_8l_scalar(expert_bytes + kExpertA28lGateBytes, x_scaled, up,
                          512, 2048, seed_up, true);
        for (int i = 0; i < 512; ++i) {
            const float g = gate[i];
            const float silu = g / (1.0f + std::exp(-g));
            const float mid = silu * up[i];
            mid_scaled[i] = inv_s_dn ? (mid * inv_s_dn[i]) : mid;
        }
        gemv_a2_8l_scalar(expert_bytes + kExpertA28lGateBytes + kExpertA28lUpBytes,
                          mid_scaled, out_hidden, 2048, 512, seed_dn, true);
    }
}

} // namespace navisalt::a2
