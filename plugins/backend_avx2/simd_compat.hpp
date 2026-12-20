#ifndef NAVISALT_SIMD_COMPAT_HPP
#define NAVISALT_SIMD_COMPAT_HPP

#include <immintrin.h>

#include <cstdint>

namespace navisalt::simd {

// Zen 3 AVX2 emulation of vpdpbusd (u8 * i8 -> i32 accumulation).
inline __m256i dpbusd_epi32(__m256i acc, __m256i a_u8, __m256i b_i8) {
#if defined(__AVXVNNI__)
    return _mm256_dpbusd_epi32(acc, a_u8, b_i8);
#else
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i prod16 = _mm256_maddubs_epi16(a_u8, b_i8);
    const __m256i prod32 = _mm256_madd_epi16(prod16, ones);
    return _mm256_add_epi32(acc, prod32);
#endif
}

// Exact signed x signed int8 dot product accumulation (safe even for -128 * -128).
inline __m256i dp4a_s8s8_epi32(__m256i acc, __m256i a_i8, __m256i b_i8) {
    const __m128i a_lo = _mm256_castsi256_si128(a_i8);
    const __m128i a_hi = _mm256_extracti128_si256(a_i8, 1);
    const __m128i b_lo = _mm256_castsi256_si128(b_i8);
    const __m128i b_hi = _mm256_extracti128_si256(b_i8, 1);

    const __m256i p_lo = _mm256_madd_epi16(_mm256_cvtepi8_epi16(a_lo), _mm256_cvtepi8_epi16(b_lo));
    const __m256i p_hi = _mm256_madd_epi16(_mm256_cvtepi8_epi16(a_hi), _mm256_cvtepi8_epi16(b_hi));
    return _mm256_add_epi32(acc, _mm256_add_epi32(p_lo, p_hi));
}

inline int32_t hsum_epi32(__m256i v) {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i sum = _mm_add_epi32(lo, hi);
    sum = _mm_hadd_epi32(sum, sum);
    sum = _mm_hadd_epi32(sum, sum);
    return _mm_cvtsi128_si32(sum);
}

inline float hsum_ps(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(sum);
    sum = _mm_add_ps(sum, shuf);
    shuf = _mm_movehl_ps(shuf, sum);
    sum = _mm_add_ss(sum, shuf);
    return _mm_cvtss_f32(sum);
}

} // namespace navisalt::simd

#endif // NAVISALT_SIMD_COMPAT_HPP
