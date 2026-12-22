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
// Matrix and pool bases and strides must be 4-byte aligned; cold routed
// expert pools must be 16-byte aligned for coalesced mapped-host tile loads.
// fmt 0 hybrid, 1 all 8L. Null scales mean unity.
// Qwen4 uses 0x40A3B000 + 16*layer + {2,2,4}.
int navisalt_hip_a2_moe_topk_async(NavisaltHipA2Ctx *ctx, const float *d_x, const float *d_inv_s_moe,
                                   const float *d_inv_s_dn, const uint8_t *d_exp_pool, size_t exp_stride,
                                   int exp_fmt, const int32_t *d_expert_ids, const float *d_expert_weights,
                                   float *d_out, int k_active, uint64_t seed_gate, uint64_t seed_up,
                                   uint64_t seed_dn);
// GGML Q8_0 rows of 34-byte blocks per 32 columns.
int navisalt_hip_a2_q8_0_gemv_async(NavisaltHipA2Ctx *ctx, const void *d_mat, const float *d_x, float *d_y,
                                    int rows, int cols);
// Subtracts penalty once per listed token id (deduplicated, in range), then
// writes sorted top-k logits/ids (k 1..64, higher logit then smaller id).
int navisalt_a2_penalty_topk_async(NavisaltHipA2Ctx *ctx, float *logits, int vocab,
                                   const int32_t *d_penalty_ids, int n_penalty,
                                   float penalty, int k, int32_t *d_out_ids,
                                   float *d_out_vals);
// Fused n-row Q8_0 GEMV. x is [n,cols], y is [n,rows]; each weight row is read once.
int navisalt_hip_a2_q8_0_gemv_batch_async(NavisaltHipA2Ctx *ctx, const void *d_mat, const float *d_x,
                                          float *d_y, int rows, int cols, int n);
// Idle-workspace logits buffer: capacity in floats, [n,rows] contiguous output.
float *navisalt_hip_a2_batch_scratch(NavisaltHipA2Ctx *ctx, size_t *floats);
// One async call for cached HC on four RMS-normalized branches [4,2048].
// A2-8L down/up, Q8_0 injection [4,8192], outputs mixed[2048], inject[4].
int navisalt_hip_a2_hc_async(NavisaltHipA2Ctx *ctx, const float *d_normalized, const void *d_down,
                             const void *d_up, const void *d_inject_q8, float *d_mixed, float *d_inject,
                             uint64_t seed_down, uint64_t seed_up);

// Qwen4 trained-weight path. Contiguous token-major arrays, 1..16 tokens.
// All pointers refer to device memory (including mapped overflow storage).
enum { NAVISALT_A2_BATCH = 16 };
typedef struct {
    const float *weight;
    const uint8_t *down, *up;
} A2Mixer;
typedef struct {
    const uint8_t *ba;
    const float *filter, *bias, *a, *norm;
    float *conv;
    uint16_t *state;
    // Optional snapshots after each non-final token in a verify batch.
    float *saved_conv;
    uint16_t *saved_state;
} A2Delta;
typedef struct {
    const uint8_t *router, *shared, *hot, *cold;
    const float *gate, *inv, *shared_dn, *expert_dn;
    const int *rank;
    int resident, fmt;
    size_t stride;
} A2Experts;
typedef struct {
    int8_t k[512];
    float ks[2];
    uint8_t v[256]; // Signed INT4, even dimension in the low nibble.
    uint16_t vs[16]; // FP16 scale per 32 values.
} A2KV;
typedef struct {
    const uint8_t *key, *value;
    const float *kn, *qn, *cn, *filter;
    float *history;
} A2Ple;
void *navisalt_a2_stream(NavisaltHipA2Ctx *);
int navisalt_a2_mix(NavisaltHipA2Ctx *, A2Mixer, const float *res, float *mixed, float *inj, float eps,
                    int n);
int navisalt_a2_dense(NavisaltHipA2Ctx *, const uint8_t *, const float *x, float *y, int rows, int cols,
                      const float *inv, uint64_t seed, int n);
int navisalt_a2_combine(NavisaltHipA2Ctx *, float *res, const float *x, const float *inj, int n);
int navisalt_a2_delta(NavisaltHipA2Ctx *, A2Delta, const float *mixed, float *p, float *out, float eps,
                      int n);
int navisalt_a2_moe(NavisaltHipA2Ctx *, A2Experts, const float *mixed, float *res, const float *inj,
                    uint64_t seed, int n);
int navisalt_a2_attention(NavisaltHipA2Ctx *, A2KV *, const float *qn, const float *kn, float *p, float *out,
                          float eps, float theta, int pos, int n);
typedef struct {
    const uint16_t *k, *q;
    const float *kn, *qn;
    uint16_t *pool;
    float *raw, *query, *scores;
    int *selected;
    int blocks;
    int kv_is_host;
} A2Index;
int navisalt_a2_indexed_attention(NavisaltHipA2Ctx *, A2Index, const float *mixed, A2KV *, const float *qn,
                                  const float *kn, float *p, float *out, float eps, float theta, int pos,
                                  int n);
int navisalt_a2_ple(NavisaltHipA2Ctx *, A2Ple, const float *emb, float *res, float eps, int pos, int n);
int navisalt_a2_argmax(NavisaltHipA2Ctx *, const float *scores, int *token);
int navisalt_a2_apply_penalties_async(NavisaltHipA2Ctx *ctx, float *logits, int vocab,
                                      const int32_t *d_ids, const float *d_penalties, int n);
#ifdef __cplusplus
}
#endif
