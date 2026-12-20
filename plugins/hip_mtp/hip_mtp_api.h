#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// Device-side helper kernels for trained blk.40 NextN MTP drafting.
// All calls enqueue on the supplied HIP stream (passed as void*) and return zero on success.
// Routed MTP experts use compact signed 4-bit blocks of 32 values:
// 2-byte binary16 scale followed by 16 nibble bytes (element 2j in the low
// nibble of byte 2+j, element 2j+1 in its high nibble; nibbles are two's complement).
enum { NAVISALT_MTP_D = 2048, NAVISALT_MTP_H = 8192, NAVISALT_MTP_WIDTH = 512,
       NAVISALT_MTP_MATRIX_BYTES = NAVISALT_MTP_WIDTH * NAVISALT_MTP_D / 32 * 34,
       NAVISALT_MTP_Q4_BLOCK_BYTES = 18,
       NAVISALT_MTP_Q4_MATRIX_BYTES =
           NAVISALT_MTP_WIDTH * NAVISALT_MTP_D / 32 * NAVISALT_MTP_Q4_BLOCK_BYTES };
typedef struct {
    int8_t k[512], v[512];
    float ks[2], vs[2];
} NavisaltMtpKV;
typedef struct {
    int32_t token;
    float conf;
} NavisaltMtpResult;
// Draft-only LM head: 1-bit sign shortlist over the Q8_0 LM matrix, then exact
// Q8_0 reranking of the shortlisted rows. sign is shared/immutable once packed.
typedef struct {
    unsigned *sign;     // [vocab * dim/32]
    unsigned *xsign;    // [dim/32]
    int *histogram;     // [dim+1]
    int *similarity;    // [vocab]
    int *offsets;       // [(vocab+255)/256]
    int *state;         // [3] threshold, above, cursor
    unsigned *ids;      // [shortlist]
    float *scores;      // [shortlist]
    int shortlist;
} NavisaltMtpHead;
typedef struct {
    const float *hn, *en, *hc_attn_norm, *hc_ffn_norm, *head_norm, *shexp_gate;
    const float *attn_k_norm, *attn_q_norm, *idx_k_norm, *idx_q_norm, *router;
    const uint8_t *eh, *hc_attn_down, *hc_attn_up, *hc_ffn_down, *hc_ffn_up;
    const uint8_t *attn_q, *attn_k, *attn_v, *attn_o;
    const uint8_t *sh_g, *sh_u, *sh_d, *head_down, *head_up;
    const uint16_t *idx_k_proj, *idx_q_proj;
    // Routed expert matrices use NAVISALT_MTP_Q4_MATRIX_BYTES per expert.
    const uint8_t *exp_gate, *exp_up, *exp_down;
} NavisaltMtpWeights;

// Host-side packing of Q8_0 expert blocks into the compact 4-bit layout.
// Each input block is 34 bytes (binary16 scale + 32 int8 values); each output
// block is NAVISALT_MTP_Q4_BLOCK_BYTES (binary16 scale + 16 nibble bytes).
int navisalt_mtp_pack_q4_host(const uint8_t *src_q8, uint8_t *dst_q4, size_t nblocks);

int navisalt_mtp_embed(void *stream, const uint8_t *row_q8, float *out, int cols);
int navisalt_mtp_norm(void *stream, const float *x, const float *w, float *y, int n, float eps);
int navisalt_mtp_norm_chunks(void *stream, const float *x, const float *w, float *y, int n, int chunks,
                             float eps);
int navisalt_mtp_eh_proj(void *stream, const uint8_t *w, const float *norm_e, const float *norm_h,
                         float *hidden);
int navisalt_mtp_act_low(void *stream, float *low, float *inject, int with_inject);
int navisalt_mtp_mix(void *stream, const float *norm_h, const float *gate, float *mixed, int d);
int navisalt_mtp_combine(void *stream, float *hidden, const float *value, const float *inject, int d);
int navisalt_mtp_kv_pack(void *stream, NavisaltMtpKV *kv, const float *p, const float *k_norm,
                         float eps, float theta, int abs_pos, int local_pos);
int navisalt_mtp_index_key(void *stream, const uint16_t *weight, const float *mixed, float *raw_keys,
                           int local_pos, int d);
int navisalt_mtp_index_pool(void *stream, const float *raw_keys, const float *k_norm, uint16_t *pooled,
                            int local_pos, int abs_first, float eps, float theta);
int navisalt_mtp_index_query(void *stream, const uint16_t *weight, const float *mixed,
                             const float *q_norm, float *query, float eps, float theta, int abs_pos, int d);
int navisalt_mtp_index_scores(void *stream, const float *query, const uint16_t *pooled, float *scores,
                              int local_pos);
int navisalt_mtp_index_select(void *stream, const float *scores, int *selected, int local_pos);
int navisalt_mtp_attention(void *stream, const NavisaltMtpKV *kv, const float *q_norm, const float *p,
                           float *out, float eps, float theta, int abs_pos, int local_pos, int sparse,
                           const int *selected);
int navisalt_mtp_route(void *stream, const float *router, const float *shexp_gate, const float *mixed,
                       float *scores, int *ids, float *weights, int d);
int navisalt_mtp_moe(void *stream, NavisaltMtpWeights w, const float *mixed, const int *ids,
                     const float *weights, float *inter, float *out_tmp, float *hidden, const float *inject,
                     int d);
int navisalt_mtp_argmax_conf(void *stream, const float *logits, int vocab, NavisaltMtpResult *result);
int navisalt_mtp_head_pack(void *stream, const void *lm_q8, NavisaltMtpHead *head, int vocab,
                           int dim);
int navisalt_mtp_head_run(void *stream, const float *x, const void *lm_q8, const NavisaltMtpHead *head,
                          int vocab, int dim, NavisaltMtpResult *result);
#ifdef __cplusplus
}
#endif
