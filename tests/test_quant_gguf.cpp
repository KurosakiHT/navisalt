#include "navisalt/hardware_probe.hpp"
#include "navisalt/plugin_registry.hpp"

#include <immintrin.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int kRows = 72;
constexpr int kCols = 512;

constexpr std::size_t kQ4_0BlockBytes = 18;
constexpr std::size_t kQ8_0BlockBytes = 34;
constexpr std::size_t kQ4_KBlockBytes = 144;
constexpr std::size_t kQ5_KBlockBytes = 176;
constexpr std::size_t kQ6_KBlockBytes = 210;

int fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    return 1;
}

uint16_t f32_to_f16(float f) {
    return static_cast<uint16_t>(
        _mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT), 0));
}

float f16_to_f32(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(static_cast<short>(h))));
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t load_u16(const uint8_t* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

void store_u16(uint8_t* p, uint16_t v) {
    std::memcpy(p, &v, sizeof(v));
}

void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d_out, uint8_t& m_out) {
    if (j < 4) {
        d_out = static_cast<uint8_t>(q[j] & 63U);
        m_out = static_cast<uint8_t>(q[j + 4] & 63U);
    } else {
        d_out = static_cast<uint8_t>((q[j + 4] & 0x0FU) | ((q[j - 4] >> 6) << 4));
        m_out = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

void ref_dequant(NavisaltDType dtype, const uint8_t* src, float* dst, int cols) {
    switch (dtype) {
        case NAVISALT_DTYPE_F32:
            std::memcpy(dst, src, static_cast<std::size_t>(cols) * sizeof(float));
            break;
        case NAVISALT_DTYPE_F16: {
            const auto* p = reinterpret_cast<const uint16_t*>(src);
            for (int i = 0; i < cols; ++i) dst[i] = f16_to_f32(p[i]);
            break;
        }
        case NAVISALT_DTYPE_BF16: {
            const auto* p = reinterpret_cast<const uint16_t*>(src);
            for (int i = 0; i < cols; ++i) dst[i] = bf16_to_f32(p[i]);
            break;
        }
        case NAVISALT_DTYPE_Q8_0: {
            const int nb = cols / 32;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = src + static_cast<std::size_t>(b) * kQ8_0BlockBytes;
                const float d = f16_to_f32(load_u16(bp));
                const auto* qs = reinterpret_cast<const int8_t*>(bp + 2);
                float* out = dst + static_cast<std::size_t>(b) * 32ULL;
                for (int i = 0; i < 32; ++i) out[i] = d * static_cast<float>(qs[i]);
            }
            break;
        }
        case NAVISALT_DTYPE_Q4_0: {
            const int nb = cols / 32;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = src + static_cast<std::size_t>(b) * kQ4_0BlockBytes;
                const float d = f16_to_f32(load_u16(bp));
                const uint8_t* qs = bp + 2;
                float* out = dst + static_cast<std::size_t>(b) * 32ULL;
                for (int i = 0; i < 16; ++i) {
                    out[i] = d * static_cast<float>(static_cast<int>(qs[i] & 0x0FU) - 8);
                    out[i + 16] = d * static_cast<float>(static_cast<int>(qs[i] >> 4) - 8);
                }
            }
            break;
        }
        case NAVISALT_DTYPE_Q4_K: {
            const int nb = cols / 256;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = src + static_cast<std::size_t>(b) * kQ4_KBlockBytes;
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
            break;
        }
        case NAVISALT_DTYPE_Q5_K: {
            const int nb = cols / 256;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = src + static_cast<std::size_t>(b) * kQ5_KBlockBytes;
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
            break;
        }
        case NAVISALT_DTYPE_Q6_K: {
            const int nb = cols / 256;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = src + static_cast<std::size_t>(b) * kQ6_KBlockBytes;
                const uint8_t* ql = bp;
                const uint8_t* qh = bp + 128;
                const auto* sc = reinterpret_cast<const int8_t*>(bp + 192);
                const float d = f16_to_f32(load_u16(bp + 208));
                float* y = dst + static_cast<std::size_t>(b) * 256ULL;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int8_t q1 = static_cast<int8_t>((ql[l] & 0x0FU) | (((qh[l] >> 0) & 3U) << 4)) - 32;
                        const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0x0FU) | (((qh[l] >> 2) & 3U) << 4)) - 32;
                        const int8_t q3 = static_cast<int8_t>((ql[l] >> 4) | (((qh[l] >> 4) & 3U) << 4)) - 32;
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
            break;
        }
        default:
            break;
    }
}

void pack_scales_k4(const uint8_t sc[8], const uint8_t m[8], uint8_t* packed) {
    for (int j = 0; j < 4; ++j) {
        packed[j] = static_cast<uint8_t>((sc[j] & 63U) | (((sc[j + 4] >> 4) & 3U) << 6));
        packed[j + 4] = static_cast<uint8_t>((m[j] & 63U) | (((m[j + 4] >> 4) & 3U) << 6));
        packed[j + 8] = static_cast<uint8_t>((sc[j + 4] & 15U) | ((m[j + 4] & 15U) << 4));
    }
}

std::vector<uint8_t> make_test_weights(NavisaltDType dtype, size_t row_bytes) {
    std::vector<uint8_t> data(static_cast<size_t>(kRows) * row_bytes, 0);
    for (int r = 0; r < kRows; ++r) {
        uint8_t* row = data.data() + static_cast<size_t>(r) * row_bytes;
        if (dtype == NAVISALT_DTYPE_F32) {
            auto* p = reinterpret_cast<float*>(row);
            for (int c = 0; c < kCols; ++c) {
                p[c] = static_cast<float>(((r * 17 + c * 7) % 23) - 11) * 0.0625f;
            }
        } else if (dtype == NAVISALT_DTYPE_F16) {
            auto* p = reinterpret_cast<uint16_t*>(row);
            for (int c = 0; c < kCols; ++c) {
                const float v = static_cast<float>(((r * 17 + c * 7) % 23) - 11) * 0.0625f;
                p[c] = f32_to_f16(v);
            }
        } else if (dtype == NAVISALT_DTYPE_BF16) {
            auto* p = reinterpret_cast<uint16_t*>(row);
            for (int c = 0; c < kCols; ++c) {
                const float v = static_cast<float>(((r * 13 + c * 5) % 29) - 14) * 0.0625f;
                uint32_t bits = 0;
                std::memcpy(&bits, &v, sizeof(bits));
                p[c] = static_cast<uint16_t>(bits >> 16);
            }
        } else if (dtype == NAVISALT_DTYPE_Q8_0) {
            const int nb = kCols / 32;
            for (int b = 0; b < nb; ++b) {
                uint8_t* bp = row + static_cast<size_t>(b) * kQ8_0BlockBytes;
                float d = 0.001953125f * static_cast<float>(1 + ((r + 2 * b) % 3));
                if (((r + b) & 1) != 0) d = -d;
                store_u16(bp, f32_to_f16(d));
                for (int i = 0; i < 32; ++i) {
                    const int q = ((r * 5 + b * 7 + i * 11) % 255) - 127;
                    bp[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
                }
            }
        } else if (dtype == NAVISALT_DTYPE_Q4_0) {
            const int nb = kCols / 32;
            for (int b = 0; b < nb; ++b) {
                uint8_t* bp = row + static_cast<size_t>(b) * kQ4_0BlockBytes;
                float d = 0.001953125f * static_cast<float>(1 + ((r * 2 + b) % 4));
                if (((r + b) & 1) != 0) d = -d;
                store_u16(bp, f32_to_f16(d));
                for (int i = 0; i < 16; ++i) {
                    const uint8_t lo = static_cast<uint8_t>((r * 3 + b * 5 + i * 7) & 15);
                    const uint8_t hi = static_cast<uint8_t>((r * 2 + b * 3 + i * 11) & 15);
                    bp[2 + i] = static_cast<uint8_t>(lo | (hi << 4));
                }
            }
        } else if (dtype == NAVISALT_DTYPE_Q4_K) {
            const int nb = kCols / 256;
            for (int b = 0; b < nb; ++b) {
                uint8_t* bp = row + static_cast<size_t>(b) * kQ4_KBlockBytes;
                float d = 0.001f * static_cast<float>(1 + ((r + b) % 4));
                if ((r & 3) == 0) d = -d;
                const float dmin = 0.0005f * static_cast<float>(1 + ((r * 3 + b) % 5));
                store_u16(bp, f32_to_f16(d));
                store_u16(bp + 2, f32_to_f16(dmin));
                uint8_t sc[8], m[8];
                for (int i = 0; i < 8; ++i) {
                    sc[i] = static_cast<uint8_t>((r * 7 + b * 11 + i * 13) % 64);
                    m[i] = static_cast<uint8_t>((r * 5 + b * 3 + i * 17) % 64);
                }
                pack_scales_k4(sc, m, bp + 4);
                for (int i = 0; i < 128; ++i) {
                    bp[16 + i] = static_cast<uint8_t>((r * 19 + b * 23 + i * 7) & 0xFF);
                }
            }
        } else if (dtype == NAVISALT_DTYPE_Q5_K) {
            const int nb = kCols / 256;
            for (int b = 0; b < nb; ++b) {
                uint8_t* bp = row + static_cast<size_t>(b) * kQ5_KBlockBytes;
                float d = 0.001f * static_cast<float>(1 + ((r + 2 * b) % 3));
                if ((r & 2) != 0) d = -d;
                const float dmin = 0.0005f * static_cast<float>(1 + ((r * 2 + b) % 4));
                store_u16(bp, f32_to_f16(d));
                store_u16(bp + 2, f32_to_f16(dmin));
                uint8_t sc[8], m[8];
                for (int i = 0; i < 8; ++i) {
                    sc[i] = static_cast<uint8_t>((r * 3 + b * 13 + i * 11) % 64);
                    m[i] = static_cast<uint8_t>((r * 11 + b * 5 + i * 7) % 64);
                }
                pack_scales_k4(sc, m, bp + 4);
                for (int i = 0; i < 32; ++i) {
                    bp[16 + i] = static_cast<uint8_t>((r * 9 + b * 13 + i * 5 + 0x33) & 0xFF);
                }
                for (int i = 0; i < 128; ++i) {
                    bp[48 + i] = static_cast<uint8_t>((r * 17 + b * 29 + i * 3 + 0x5A) & 0xFF);
                }
            }
        } else if (dtype == NAVISALT_DTYPE_Q6_K) {
            const int nb = kCols / 256;
            for (int b = 0; b < nb; ++b) {
                uint8_t* bp = row + static_cast<size_t>(b) * kQ6_KBlockBytes;
                float d = 0.0015f * static_cast<float>(1 + ((r * 2 + b) % 3));
                if ((r + b) % 5 == 0) d = -d;
                for (int i = 0; i < 128; ++i) {
                    bp[i] = static_cast<uint8_t>((r * 7 + b * 11 + i * 13) & 0xFF);
                }
                for (int i = 0; i < 64; ++i) {
                    bp[128 + i] = static_cast<uint8_t>((r * 5 + b * 9 + i * 17 + 0x66) & 0xFF);
                }
                for (int i = 0; i < 16; ++i) {
                    const int8_t s = static_cast<int8_t>(((r * 3 + b * 7 + i * 5) % 17) - 8);
                    bp[192 + i] = static_cast<uint8_t>(s);
                }
                store_u16(bp + 208, f32_to_f16(d));
            }
        }
    }
    return data;
}

const char* dtype_name(NavisaltDType dtype) {
    switch (dtype) {
        case NAVISALT_DTYPE_F32: return "F32";
        case NAVISALT_DTYPE_F16: return "F16";
        case NAVISALT_DTYPE_BF16: return "BF16";
        case NAVISALT_DTYPE_Q8_0: return "Q8_0";
        case NAVISALT_DTYPE_Q4_0: return "Q4_0";
        case NAVISALT_DTYPE_Q4_K: return "Q4_K";
        case NAVISALT_DTYPE_Q5_K: return "Q5_K";
        case NAVISALT_DTYPE_Q6_K: return "Q6_K";
        default: return "UNKNOWN";
    }
}

} // namespace

int main() {
    navisalt::PluginRegistry reg;
    std::vector<std::string> errs;
    reg.load_directory(NAVISALT_PLUGIN_DIR, &errs);
    const auto* loaded = reg.find(NAVISALT_PLUGIN_QUANT, "quant_gguf");
    if (!loaded) return fail("quant_gguf plugin not found");
    if (loaded->desc->abi_version != NAVISALT_PLUGIN_ABI_VERSION) return fail("ABI version mismatch");
    if (loaded->desc->kind != NAVISALT_PLUGIN_QUANT) return fail("plugin kind mismatch");
    const auto* vt = loaded->as_quant();
    if (!vt || !vt->supports_dtype || !vt->row_bytes || !vt->dequant_row_f32 || !vt->gemv_f32) {
        return fail("quant_gguf vtable incomplete");
    }

    struct Case {
        NavisaltDType dtype;
        size_t expected_row_bytes;
        float tol;
    };
    const Case cases[] = {
        {NAVISALT_DTYPE_F32, 512ULL * 4ULL, 1e-4f},
        {NAVISALT_DTYPE_F16, 512ULL * 2ULL, 1e-4f},
        {NAVISALT_DTYPE_BF16, 512ULL * 2ULL, 1e-4f},
        {NAVISALT_DTYPE_Q8_0, 16ULL * kQ8_0BlockBytes, 1e-4f},
        {NAVISALT_DTYPE_Q4_0, 16ULL * kQ4_0BlockBytes, 1e-3f},
        {NAVISALT_DTYPE_Q4_K, 2ULL * kQ4_KBlockBytes, 1e-3f},
        {NAVISALT_DTYPE_Q5_K, 2ULL * kQ5_KBlockBytes, 1e-3f},
        {NAVISALT_DTYPE_Q6_K, 2ULL * kQ6_KBlockBytes, 1e-3f},
    };

    for (const auto& c : cases) {
        if (!vt->supports_dtype(c.dtype)) {
            std::fprintf(stderr, "FAIL: supports_dtype(%s) returned 0\n", dtype_name(c.dtype));
            return 1;
        }
        const size_t rb = vt->row_bytes(c.dtype, kCols);
        if (rb != c.expected_row_bytes) {
            std::fprintf(stderr, "FAIL: row_bytes(%s, %d) = %zu, expected %zu\n",
                         dtype_name(c.dtype), kCols, rb, c.expected_row_bytes);
            return 1;
        }
    }
    if (vt->supports_dtype(NAVISALT_DTYPE_A2_8L) || vt->supports_dtype(NAVISALT_DTYPE_H25)) {
        return fail("unsupported dtype accepted");
    }
    if (vt->row_bytes(NAVISALT_DTYPE_Q8_0, 31) != 0 ||
        vt->row_bytes(NAVISALT_DTYPE_Q4_0, 33) != 0 ||
        vt->row_bytes(NAVISALT_DTYPE_Q4_K, 255) != 0 ||
        vt->row_bytes(NAVISALT_DTYPE_Q5_K, 128) != 0 ||
        vt->row_bytes(NAVISALT_DTYPE_Q6_K, 0) != 0 ||
        vt->row_bytes(NAVISALT_DTYPE_A2_8L, 512) != 0) {
        return fail("row_bytes validation mismatch");
    }
    if (vt->row_bytes(NAVISALT_DTYPE_Q8_0, 32) != 34 || vt->row_bytes(NAVISALT_DTYPE_Q4_0, 32) != 18) {
        return fail("small block row_bytes mismatch");
    }

    std::vector<float> x(kCols);
    for (int i = 0; i < kCols; ++i) {
        x[i] = static_cast<float>(((i * 37) % 29) - 14) * 0.05f;
    }

    float dequant_buf[kCols];
    float ref_buf[kCols];
    std::vector<float> y(kRows);
    std::vector<float> ref_y(kRows);

    for (const auto& c : cases) {
        const size_t rb = vt->row_bytes(c.dtype, kCols);
        const std::vector<uint8_t> weights = make_test_weights(c.dtype, rb);

        if (vt->dequant_row_f32(c.dtype, nullptr, dequant_buf, kCols) != -1 ||
            vt->dequant_row_f32(c.dtype, weights.data(), nullptr, kCols) != -1 ||
            vt->dequant_row_f32(c.dtype, weights.data(), dequant_buf, 0) != -1) {
            return fail("dequant_row_f32 invalid-input check failed");
        }
        if (vt->gemv_f32(c.dtype, nullptr, x.data(), y.data(), kRows, kCols, 6) != -1 ||
            vt->gemv_f32(c.dtype, weights.data(), x.data(), nullptr, kRows, kCols, 6) != -1 ||
            vt->gemv_f32(c.dtype, weights.data(), x.data(), y.data(), kRows, 0, 6) != -1 ||
            vt->gemv_f32(NAVISALT_DTYPE_A2_8L, weights.data(), x.data(), y.data(), 1, kCols, 1) != -1) {
            return fail("gemv_f32 invalid-input check failed");
        }

        float max_dequant_err = 0.0f;
        for (int r = 0; r < kRows; ++r) {
            const uint8_t* row = weights.data() + static_cast<size_t>(r) * rb;
            if (vt->dequant_row_f32(c.dtype, row, dequant_buf, kCols) != 0) {
                return fail("dequant_row_f32 failed");
            }
            ref_dequant(c.dtype, row, ref_buf, kCols);
            for (int i = 0; i < kCols; ++i) {
                const float err = std::fabs(dequant_buf[i] - ref_buf[i]);
                if (err > max_dequant_err) max_dequant_err = err;
            }
        }
        if (max_dequant_err > 1e-6f) {
            std::fprintf(stderr, "FAIL: %s dequant max_abs_err=%.9g\n",
                         dtype_name(c.dtype), static_cast<double>(max_dequant_err));
            return 1;
        }

        std::fill(y.begin(), y.end(), 0.0f);
        if (vt->gemv_f32(c.dtype, weights.data(), x.data(), y.data(), kRows, kCols, 6) != 0) {
            return fail("gemv_f32 failed");
        }

        float max_gemv_err = 0.0f;
        for (int r = 0; r < kRows; ++r) {
            ref_dequant(c.dtype, weights.data() + static_cast<size_t>(r) * rb, ref_buf, kCols);
            float ref = 0.0f;
            for (int i = 0; i < kCols; ++i) {
                ref += ref_buf[i] * x[i];
            }
            ref_y[r] = ref;
            const float err = std::fabs(y[r] - ref);
            if (err > max_gemv_err) max_gemv_err = err;
        }
        std::printf("dtype=%-4s dequant_max_abs_err=%.9g gemv_max_abs_err=%.9g\n",
                    dtype_name(c.dtype), static_cast<double>(max_dequant_err),
                    static_cast<double>(max_gemv_err));
        if (!(max_gemv_err < c.tol)) {
            std::fprintf(stderr, "FAIL: %s gemv max_abs_err=%.9g tol=%g\n",
                         dtype_name(c.dtype), static_cast<double>(max_gemv_err),
                         static_cast<double>(c.tol));
            return 1;
        }
    }

    const navisalt::ProcessMemStats mem = navisalt::probe_process_mem();
    std::printf("PASS: test_quant_gguf (VmSwap=%llu kB)\n",
                static_cast<unsigned long long>(mem.vm_swap_kb));
    return 0;
}
