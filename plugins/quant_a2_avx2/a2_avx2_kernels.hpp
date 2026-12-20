#ifndef NAVISALT_QUANT_A2_AVX2_KERNELS_HPP
#define NAVISALT_QUANT_A2_AVX2_KERNELS_HPP

#include <cstddef>
#include <cstdint>

namespace navisalt::a2 {

// Layout constants matching the Qwen4 tiered_v2.n100cache format.
constexpr std::size_t kA24lTileBytes = 32 + 1024;       // 1056 B per [16 x 256]
constexpr std::size_t kA28lTileBytes = 32 + 1024 + 512; // 1568 B per [16 x 256]

constexpr std::size_t a2_matrix_bytes(int rows, int cols, std::size_t tile_bytes) noexcept {
    return static_cast<std::size_t>(rows / 16) * static_cast<std::size_t>(cols / 256) * tile_bytes;
}

constexpr std::size_t kExpertA28lGateBytes = a2_matrix_bytes(512, 2048, kA28lTileBytes);
constexpr std::size_t kExpertA28lUpBytes   = a2_matrix_bytes(512, 2048, kA28lTileBytes);
constexpr std::size_t kExpertA28lDownBytes = a2_matrix_bytes(2048, 512, kA28lTileBytes);
constexpr std::size_t kExpertA28lBytes =
    kExpertA28lGateBytes + kExpertA28lUpBytes + kExpertA28lDownBytes;

constexpr std::size_t kExpertH25GateBytes = a2_matrix_bytes(512, 2048, kA24lTileBytes);
constexpr std::size_t kExpertH25UpBytes   = a2_matrix_bytes(512, 2048, kA24lTileBytes);
constexpr std::size_t kExpertH25DownBytes = a2_matrix_bytes(2048, 512, kA28lTileBytes);
constexpr std::size_t kExpertH25Bytes =
    kExpertH25GateBytes + kExpertH25UpBytes + kExpertH25DownBytes;

static_assert(kExpertA28lBytes == 1204224, "A2-8L expert record size mismatch");
static_assert(kExpertH25Bytes == 942080, "HYBRID_25B expert record size mismatch");

inline uint64_t layer_seed(int l, int sub) noexcept {
    return 0x40A3B000ULL + static_cast<uint64_t>(l) * 16ULL + static_cast<uint64_t>(sub);
}

// Forward signed randomized Walsh-Hadamard transform: (1/16) H (rademacher(seed) * x).
// In-place safe (x == y).
void fwht256_signed(const float* x, float* y, uint64_t seed);
void fwht256_signed_scalar(const float* x, float* y, uint64_t seed);

// Dequantize one row of the packed matrix back to the original (inverse-transformed) domain.
void dequant_a2_4l_row(const uint8_t* mat, int row, int rows, int cols, uint64_t seed, float* out);
void dequant_a2_4l_row_scalar(const uint8_t* mat, int row, int rows, int cols, uint64_t seed, float* out);
void dequant_a2_8l_row(const uint8_t* mat, int row, int rows, int cols, uint64_t seed, float* out);
void dequant_a2_8l_row_scalar(const uint8_t* mat, int row, int rows, int cols, uint64_t seed, float* out);

// Matrix-vector products directly over packed tiles.
void gemv_a2_4l_avx2(const uint8_t* mat, const float* x, float* y,
                     int rows, int cols, uint64_t seed, bool apply_fwht);
void gemv_a2_4l_scalar(const uint8_t* mat, const float* x, float* y,
                       int rows, int cols, uint64_t seed, bool apply_fwht);
void gemv_a2_8l_avx2(const uint8_t* mat, const float* x, float* y,
                     int rows, int cols, uint64_t seed, bool apply_fwht);
void gemv_a2_8l_scalar(const uint8_t* mat, const float* x, float* y,
                       int rows, int cols, uint64_t seed, bool apply_fwht);

// Complete single-expert SwiGLU forward pass:
//   gate/up [512 x 2048] -> SiLU(gate) * up -> down [2048 x 512] -> out_hidden [2048].
// exp_fmt: 0 = HYBRID_25B (A2-4L gate/up, A2-8L down), 1 = A2_8L.
void moe_expert_swiglu_a2(const uint8_t* expert_bytes, int exp_fmt,
                          const float* x, const float* inv_s_moe, const float* inv_s_dn,
                          float* out_hidden,
                          uint64_t seed_gate, uint64_t seed_up, uint64_t seed_dn);
void moe_expert_swiglu_a2_scalar(const uint8_t* expert_bytes, int exp_fmt,
                                 const float* x, const float* inv_s_moe, const float* inv_s_dn,
                                 float* out_hidden,
                                 uint64_t seed_gate, uint64_t seed_up, uint64_t seed_dn);

} // namespace navisalt::a2

#endif // NAVISALT_QUANT_A2_AVX2_KERNELS_HPP
