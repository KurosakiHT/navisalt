#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// Zero on success, otherwise a HIP error code. One host submitter per context.
// Copies and elapsed_ms wait for the stream. Device allocations belong to caller.
typedef struct NavisaltHipA2Ctx NavisaltHipA2Ctx;
int navisalt_hip_a2_create(NavisaltHipA2Ctx **out);
void navisalt_hip_a2_destroy(NavisaltHipA2Ctx *ctx);
int navisalt_hip_a2_sync(NavisaltHipA2Ctx *ctx);
int navisalt_hip_a2_malloc(NavisaltHipA2Ctx *ctx, void **out, size_t bytes);
int navisalt_hip_a2_free(NavisaltHipA2Ctx *ctx, void *ptr);
int navisalt_hip_a2_h2d(NavisaltHipA2Ctx *ctx, void *dst, const void *src, size_t bytes);
int navisalt_hip_a2_d2h(NavisaltHipA2Ctx *ctx, void *dst, const void *src, size_t bytes);
int navisalt_hip_a2_event_start(NavisaltHipA2Ctx *ctx);
int navisalt_hip_a2_event_elapsed_ms(NavisaltHipA2Ctx *ctx, float *ms);
// Tile256 rows multiple of 16, cols multiple of 256 up to 16384.
int navisalt_hip_a2_8l_gemv_async(NavisaltHipA2Ctx *ctx, const void *d_mat, const float *d_x, float *d_y,
                                  int rows, int cols, uint64_t seed, int apply_fwht);
int navisalt_hip_a2_4l_gemv_async(NavisaltHipA2Ctx *ctx, const void *d_mat, const float *d_x, float *d_y,
                                  int rows, int cols, uint64_t seed, int apply_fwht);
// k_active 1..256, caller supplies valid zero-based resident pool indices.
// Matrix and pool bases and strides must be 4-byte aligned. fmt 0 hybrid, 1 all 8L. Null scales mean unity.
// Qwen4 uses 0x40A3B000 + 16*layer + {2,2,4}.
int navisalt_hip_a2_moe_topk_async(NavisaltHipA2Ctx *ctx, const float *d_x, const float *d_inv_s_moe,
                                   const float *d_inv_s_dn, const uint8_t *d_exp_pool, size_t exp_stride,
                                   int exp_fmt, const int32_t *d_expert_ids, const float *d_expert_weights,
                                   float *d_out, int k_active, uint64_t seed_gate, uint64_t seed_up,
                                   uint64_t seed_dn);
// GGML Q8_0 rows of 34-byte blocks per 32 columns.
int navisalt_hip_a2_q8_0_gemv_async(NavisaltHipA2Ctx *ctx, const void *d_mat, const float *d_x, float *d_y,
                                    int rows, int cols);
// One async call for cached HC on four RMS-normalized branches [4,2048].
// A2-8L down/up, Q8_0 injection [4,8192], outputs mixed[2048], inject[4].
int navisalt_hip_a2_hc_async(NavisaltHipA2Ctx *ctx, const float *d_normalized, const void *d_down,
                             const void *d_up, const void *d_inject_q8, float *d_mixed, float *d_inject,
                             uint64_t seed_down, uint64_t seed_up);
#ifdef __cplusplus
}
#endif
