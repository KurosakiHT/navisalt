#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// Zero means success. Use one host submitter per context. All compute enqueues
// on its nonblocking stream. Copies are blocking and ordered on that stream.
typedef struct NavisaltHipFusedCtx NavisaltHipFusedCtx;
int navisalt_hip_fused_create(NavisaltHipFusedCtx **out, int max_seq_or_batch);
void navisalt_hip_fused_destroy(NavisaltHipFusedCtx *ctx);
int navisalt_hip_fused_sync(NavisaltHipFusedCtx *ctx);
int navisalt_hip_malloc(void **out, size_t bytes);
int navisalt_hip_free(void *p);
int navisalt_hip_memcpy_h2d(NavisaltHipFusedCtx *, void *dst, const void *src, size_t bytes);
int navisalt_hip_memcpy_d2h(NavisaltHipFusedCtx *, void *dst, const void *src, size_t bytes);
int navisalt_hip_event_start(NavisaltHipFusedCtx *);
int navisalt_hip_event_elapsed_ms(NavisaltHipFusedCtx *, float *ms);

// Record stream markers [0,320) and read intervals after the caller's final download.
int navisalt_mark(NavisaltHipFusedCtx *, int index);
int navisalt_interval(NavisaltHipFusedCtx *, int begin, int end, float *ms);
// Sign rows [vocab, hidden/32]. Unsorted candidate arrays contain k entries.
// Supports vocab <= 262144 and hidden <= 8192. Similarity ties favor lower IDs.
int navisalt_lm_head_pack_1bit(NavisaltHipFusedCtx *, const void *, uint32_t *, int vocab, int hidden);
int navisalt_lm_head_sieve_q8_0_async(NavisaltHipFusedCtx *, const float *x, const uint32_t *sign,
                                      const void *w, uint32_t *ids, float *scores, int32_t *best_id,
                                      float *best_score, int vocab, int hidden, int k);
// KV [token,2,kv_heads,dim], scales [token,kv_heads]. dim <= 128.
int navisalt_qsa_int8_decode_resident_async(NavisaltHipFusedCtx *, const float *q, const int8_t *kv,
                                            const float *ks, const float *vs, float *out, int heads,
                                            int kv_heads, int dim, int len, float scale);
int navisalt_qsa_batch_async(NavisaltHipFusedCtx *, const float *q, const int8_t *kv, const float *ks,
                             const float *vs, float *out, int heads, int kv_heads, int dim,
                             int first_len, float scale, int batch);
int navisalt_overflow_rows_async(NavisaltHipFusedCtx *, float *x, float *rows, int hidden, int stride,
                                 int count, int add);
int navisalt_vec_axpy_async(NavisaltHipFusedCtx *, float *dst, const float *base, const float *x,
                            float alpha, int n);
int navisalt_broadcast_to_streams_async(NavisaltHipFusedCtx *, float *dst, const float *src, int n,
                                        int streams);
// ids[batch,active] uses -1 for CPU slots. weights[active] shared across rows.
int navisalt_moe_batch_async(NavisaltHipFusedCtx *, const float *x, const void *gate, const void *up,
                             const void *down, const int32_t *ids, const float *weights, float *scratch,
                             float *out, int active, int hidden, int inter, int batch);

// State [heads,dim,dim] must be initialized before step. Transfer counts in floats.
int navisalt_fused_hc_deltanet_alloc(float **state, int heads, int dim);
int navisalt_fused_hc_deltanet_free(float *state);
int navisalt_fused_hc_deltanet_upload_state(NavisaltHipFusedCtx *, float *device, const float *host,
                                            size_t count);
int navisalt_fused_hc_deltanet_download_state(NavisaltHipFusedCtx *, float *host, const float *device,
                                              size_t count);
// Distinct device buffers. D=heads*dim. normed[D] is RMSNorm(mix * in).
// q,k,v[D] are supplied independently. out[s,d]=in[s,d]+comb[s]*(S_new^T q)[d].
int navisalt_fused_hc_deltanet_step_async(NavisaltHipFusedCtx *, const float *in, float *out,
                                          const float *mix, const float *rms_w, const float *comb,
                                          const float *q, const float *k, const float *v,
                                          const float *beta, const float *decay, float *state,
                                          int streams, int heads, int dim, float eps, float *normed);
// Row-major C[B,N]=A[B,K] W[N,K]^T. Q8_0 rows consist of K/32
// contiguous blocks of a binary16 scale followed by 32 signed bytes.
int navisalt_prefill_gemm_f32(NavisaltHipFusedCtx *, const float *a, const float *w, float *c, int B,
                              int K, int N);
int navisalt_prefill_gemm_q8_0(NavisaltHipFusedCtx *, const float *a, const void *w, float *c, int B,
                               int K, int N);
// Caller supplies valid pool indices. Expert-major gate/up [inter,hidden],
// down [hidden,inter], scratch [active,inter], x and out [hidden].
int navisalt_moe_topk_q8_0_async(NavisaltHipFusedCtx *, const float *x, const void *gate, const void *up,
                                 const void *down, const int32_t *ids, const float *weights,
                                 float *scratch, float *out, int active, int hidden, int inter);
#ifdef __cplusplus
}
#endif
