#include "hip_mtp_api.h"
#include <cmath>
#include <cstring>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace {
constexpr int D = NAVISALT_MTP_D;
constexpr int H = NAVISALT_MTP_H;
constexpr int W = NAVISALT_MTP_WIDTH;
#define TRY(expr)                                                                                            \
    do {                                                                                                     \
        auto status = (expr);                                                                                \
        if (status)                                                                                          \
            return status;                                                                                   \
    } while (0)

__device__ float sigmoid(float x) {
    return 1.f / (1.f + expf(-x));
}
__device__ float wave_sum(float v) {
    for (int h = 16; h; h >>= 1)
        v += __shfl_down(v, h);
    return v;
}
template <bool peak = false> __device__ float block_reduce(float v) {
    __shared__ float buf[32];
    int i = threadIdx.x;
    for (int d = 16; d; d >>= 1) {
        float x = __shfl_xor(v, d);
        v = peak ? fmaxf(x, v) : x + v;
    }
    if (!(i % 32))
        buf[i / 32] = v;
    __syncthreads();
    v = buf[i % (blockDim.x / 32)];
    __syncthreads();
    for (int d = blockDim.x / 64; d; d >>= 1) {
        float x = __shfl_xor(v, d);
        v = peak ? fmaxf(x, v) : x + v;
    }
    return v;
}
__device__ float bf16_to_float(uint16_t v) {
    return __uint_as_float(unsigned(v) << 16);
}

__global__ void embed_q8_kernel(const uint8_t *row, float *out, int cols) {
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        const uint8_t *p = row + size_t(j / 32) * 34;
        float d = __half2float(*reinterpret_cast<const __half *>(p));
        out[j] = d * float(int8_t(p[2 + j % 32]));
    }
}
__global__ void rmsnorm_kernel(const float *x, const float *w, float *y, int n, float eps) {
    int i = threadIdx.x;
    float sum = 0;
    for (int j = i; j < n; j += blockDim.x)
        sum += x[j] * x[j];
    float scale = 1.f / sqrtf(block_reduce(sum) / float(n) + eps);
    for (int j = i; j < n; j += blockDim.x)
        y[j] = x[j] * scale * w[j];
}
__global__ void rmsnorm_chunks_kernel(const float *x, const float *w, float *y, int n, float eps) {
    int i = threadIdx.x, base = blockIdx.x * n;
    float sum = 0;
    for (int j = i; j < n; j += blockDim.x)
        sum += x[base + j] * x[base + j];
    float scale = 1.f / sqrtf(block_reduce(sum) / float(n) + eps);
    for (int j = i; j < n; j += blockDim.x)
        y[base + j] = x[base + j] * scale * w[base + j];
}
__global__ void eh_proj_kernel(const uint8_t *w, const float *norm_e, const float *norm_h,
                               float *hidden) {
    int r = blockIdx.x, lane = threadIdx.x;
    int blocks = (2 * D) / 32;
    const uint8_t *row = w + size_t(r) * blocks * 34;
    float acc[4] = {};
    for (int b = 0; b < blocks; b++, row += 34) {
        float scale = __half2float(*reinterpret_cast<const __half *>(row));
        float q = scale * float(int8_t(row[2 + lane]));
        int col = 32 * b + lane;
        if (col < D) {
            float x = q * norm_e[col];
            acc[0] += x;
            acc[1] += x;
            acc[2] += x;
            acc[3] += x;
        } else {
            int d = col - D;
#pragma unroll
            for (int c = 0; c < 4; c++)
                acc[c] += q * norm_h[c * D + d];
        }
    }
#pragma unroll
    for (int c = 0; c < 4; c++) {
        float sum = wave_sum(acc[c]);
        if (!lane)
            hidden[c * D + r] = sum;
    }
}
__global__ void act_low_kernel(float *low, float *inject, int with_inject) {
    int i = threadIdx.x;
    if (i < 256) {
        float a = .25f * low[i];
        low[i] = a * sigmoid(a);
    }
    if (with_inject && i < 4)
        inject[i] = 2.f * sigmoid(.25f * low[256 + i]);
}
__global__ void mix_kernel(const float *norm_h, const float *gate, float *mixed, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d)
        return;
    float s = 0;
    for (int c = 0; c < 4; c++) {
        int j = c * d + i;
        s += .25f * norm_h[j] * sigmoid(gate[j]);
    }
    mixed[i] = s;
}
__global__ void combine_kernel(float *hidden, const float *value, const float *inject, int d) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= 4 * d)
        return;
    hidden[j] += inject[j / d] * value[j % d];
}

__global__ void kv_pack_kernel(NavisaltMtpKV *kv, const float *p, const float *k_norm, float eps,
                               float theta, int abs_pos, int local_pos) {
    __shared__ float buf[256];
    int h = blockIdx.x, i = threadIdx.x;
    const float *k = p + H + h * 256;
    const float *v = k + 512;
    float x = k[i];
    float sum = block_reduce(x * x);
    x = x / sqrtf(sum / 256.f + eps) * k_norm[i];
    buf[i] = x;
    __syncthreads();
    if (i < 32) {
        float a = buf[i], b = buf[i + 32];
        float ang = abs_pos * powf(theta, -float(i) / 32.f);
        float cs = cosf(ang), sn = sinf(ang);
        buf[i] = a * cs - b * sn;
        buf[i + 32] = a * sn + b * cs;
    }
    __syncthreads();
    x = buf[i];
    float pk = block_reduce<true>(fabsf(x));
    float ks = __half2float(__float2half(pk / 127.f));
    float vpk = block_reduce<true>(fabsf(v[i]));
    float vs = __half2float(__float2half(vpk / 127.f));
    auto &slot = kv[local_pos];
    if (!i) {
        slot.ks[h] = ks;
        slot.vs[h] = vs;
    }
    int qk = ks ? max(-127, min(127, int(rintf(x * (1.f / ks))))) : 0;
    int qv = vs ? max(-127, min(127, int(rintf(v[i] * (1.f / vs))))) : 0;
    slot.k[h * 256 + i] = int8_t(qk);
    slot.v[h * 256 + i] = int8_t(qv);
}

__global__ void index_key_kernel(const uint16_t *weight, const float *mixed, float *raw, int local_pos,
                                 int d) {
    int row = blockIdx.x, lane = threadIdx.x;
    const uint16_t *r = weight + size_t(row) * d;
    float sum = 0;
    for (int j = lane; j < d; j += 32)
        sum += bf16_to_float(r[j]) * mixed[j];
    sum = wave_sum(sum);
    if (!lane)
        raw[(local_pos & 7) * 128 + row] = sum;
}
__global__ void index_pool_kernel(const float *raw, const float *kn, uint16_t *pooled, int local_pos,
                                  int abs_first, float eps, float theta) {
    __shared__ float buf[128];
    int i = threadIdx.x;
    float x = 0;
    for (int j = 0; j < 4; j++)
        x += .25f * raw[((local_pos - 3 + j) & 7) * 128 + i];
    float sum = block_reduce(x * x);
    x = x / sqrtf(sum / 128.f + eps) * kn[i];
    buf[i] = x;
    __syncthreads();
    if (i < 32) {
        float a = buf[i], b = buf[i + 32];
        float ang = abs_first * powf(theta, -float(i) / 32.f);
        float cs = cosf(ang), sn = sinf(ang);
        buf[i] = a * cs - b * sn;
        buf[i + 32] = a * sn + b * cs;
    }
    __syncthreads();
    reinterpret_cast<__half *>(pooled)[size_t(local_pos / 4) * 128 + i] = __float2half_rn(buf[i]);
}
__global__ void bf16_gemv_kernel(const uint16_t *weight, const float *x, float *y, int cols) {
    int row = blockIdx.x, lane = threadIdx.x;
    const uint16_t *r = weight + size_t(row) * cols;
    float sum = 0;
    for (int j = lane; j < cols; j += 32)
        sum += bf16_to_float(r[j]) * x[j];
    sum = wave_sum(sum);
    if (!lane)
        y[row] = sum;
}
__global__ void index_query_norm_kernel(float *query, const float *qn, float eps, float theta,
                                        int abs_pos) {
    __shared__ float buf[128];
    int i = threadIdx.x;
    float *x = query + blockIdx.x * 128;
    float sum = block_reduce(x[i] * x[i]);
    float v = x[i] / sqrtf(sum / 128.f + eps) * qn[i];
    buf[i] = v;
    __syncthreads();
    if (i < 32) {
        float a = buf[i], b = buf[i + 32];
        float ang = abs_pos * powf(theta, -float(i) / 32.f);
        float cs = cosf(ang), sn = sinf(ang);
        buf[i] = a * cs - b * sn;
        buf[i + 32] = a * sn + b * cs;
    }
    __syncthreads();
    x[i] = buf[i];
}
__global__ void index_scores_kernel(const float *query, const uint16_t *pooled, float *scores) {
    int b = blockIdx.x, lane = threadIdx.x;
    const __half *k = reinterpret_cast<const __half *>(pooled) + size_t(b) * 128;
    float score = 0;
    for (int h = 0; h < 4; h++) {
        float sum = 0;
        for (int d = lane; d < 128; d += 32)
            sum += query[h * 128 + d] * __half2float(k[d]);
        score += fmaxf(0.f, wave_sum(sum));
    }
    if (!lane)
        scores[b] = score * 0.08838834764831845f;
}
__global__ void index_select_kernel(const float *scores, int *selected, int local_pos) {
    int n = (local_pos + 1) / 4, i = threadIdx.x;
    unsigned cut = 0;
    for (unsigned bit = 1u << 30; bit; bit >>= 1) {
        unsigned trial = cut | bit;
        int count = 0;
        for (int j = i; j < n; j += 256)
            count += __float_as_uint(scores[j]) >= trial;
        if (block_reduce(float(count)) >= 512)
            cut = trial;
    }
    int above = 0;
    for (int j = i; j < n; j += 256)
        above += __float_as_uint(scores[j]) > cut;
    int ties = 512 - int(block_reduce(float(above)));
    if (i >= 32)
        return;
    int offset = 0;
    for (int j = i; j < n + 31; j += 32) {
        unsigned v = j < n ? __float_as_uint(scores[j]) : 0;
        bool equal = j < n && v == cut;
        unsigned eq = __ballot(equal), lower = (1u << i) - 1;
        bool keep = v > cut || (equal && int(__popc(eq & lower)) < ties);
        ties -= __popc(eq);
        unsigned mask = __ballot(keep);
        if (keep)
            selected[offset + __popc(mask & lower)] = j;
        offset += __popc(mask);
    }
}
__global__ void attention_kernel(const NavisaltMtpKV *kv, const float *q_norm, const float *p, float *out,
                                 float eps, float theta, int abs_pos, int local_pos, int sparse,
                                 const int *selected) {
    __shared__ float q[256];
    __shared__ float scores[2051];
    __shared__ int blocks[512];
    int h = blockIdx.x, i = threadIdx.x, g = h / 8;
    if (sparse) {
        blocks[i] = selected[i];
        blocks[i + 256] = selected[i + 256];
    }
    const float *ph = p + h * 512;
    float x = ph[i];
    float sum = block_reduce(x * x);
    x = x / sqrtf(sum / 256.f + eps) * q_norm[i];
    q[i] = x;
    __syncthreads();
    if (i < 32) {
        float a = q[i], b = q[i + 32];
        float ang = abs_pos * powf(theta, -float(i) / 32.f);
        float cs = cosf(ang), sn = sinf(ang);
        q[i] = a * cs - b * sn;
        q[i + 32] = a * sn + b * cs;
    }
    __syncthreads();
    if (sparse) {
        float peak = block_reduce<true>(fabsf(q[i]));
        if (peak > 1e-12f)
            q[i] = rintf(q[i] * (127.f / peak)) * (peak / 127.f);
        __syncthreads();
    }
    int tail = ((local_pos + 1) / 4) * 4;
    int count = sparse ? 2048 + max(0, local_pos - tail + 1) : local_pos + 1;
    auto slot = [&](int j) {
        if (!sparse)
            return j;
        if (j < 2048)
            return blocks[j / 4] * 4 + j % 4;
        return tail + (j - 2048);
    };
    for (int j = i / 32; j < count; j += 8) {
        int idx = slot(j);
        float dot = 0;
        for (int d = i % 32; d < 256; d += 32)
            dot += q[d] * kv[idx].k[g * 256 + d];
        dot = wave_sum(dot);
        if (!(i % 32))
            scores[j] = dot * kv[idx].ks[g] / 16;
    }
    __syncthreads();
    float peak = -INFINITY, mass = 0;
    for (int j = i; j < count; j += 256)
        peak = fmaxf(peak, scores[j]);
    peak = block_reduce<true>(peak);
    for (int j = i; j < count; j += 256) {
        scores[j] = expf(scores[j] - peak);
        mass += scores[j];
    }
    mass = block_reduce(mass);
    for (int j = i; j < count; j += 256)
        scores[j] = scores[j] / mass * kv[slot(j)].vs[g];
    __syncthreads();
    float y = 0;
    int j = 0;
    if (sparse) {
        for (; j < 2048; j += 16) {
#pragma unroll
            for (int k = 0; k < 16; k++)
                y += scores[j + k] * kv[blocks[(j + k) / 4] * 4 + k % 4].v[g * 256 + i];
        }
    }
    for (; j < count; j++)
        y += scores[j] * kv[slot(j)].v[g * 256 + i];
    out[h * 256 + i] = y * sigmoid(ph[256 + i]);
}

__global__ void router_score_kernel(const float *router, const float *mixed, float *scores) {
    int e = blockIdx.x, i = threadIdx.x;
    const float *r = router + size_t(e) * D;
    float sum = 0;
    for (int j = i; j < D; j += 256)
        sum += r[j] * mixed[j];
    sum = block_reduce(sum);
    if (!i)
        scores[e] = sum;
}
__global__ void route_select_kernel(const float *scores, const float *shexp_gate, const float *mixed,
                                    int *ids, float *weights) {
    __shared__ int winner[8];
    __shared__ float best[8];
    int i = threadIdx.x;
    float v = scores[i];
    for (int j = 0; j < 8; j++) {
        float high = block_reduce<true>(v);
        int id = v == high ? i : 256;
        for (int d = 16; d; d >>= 1)
            id = min(id, __shfl_xor(id, d));
        if (!(i % 32))
            winner[i / 32] = id;
        __syncthreads();
        id = winner[i % 8];
        for (int d = 4; d; d >>= 1)
            id = min(id, __shfl_xor(id, d));
        if (!i) {
            ids[j] = id;
            best[j] = high;
        }
        if (i == id)
            v = -INFINITY;
    }
    __syncthreads();
    if (i < 8) {
        float p = expf(best[i] - best[0]), mass = p;
        for (int d = 4; d; d >>= 1)
            mass += __shfl_xor(mass, d, 8);
        weights[i] = p / mass;
    }
    float gate = 0;
    for (int j = i; j < D; j += 256)
        gate += shexp_gate[j] * mixed[j];
    gate = block_reduce(gate);
    if (!i)
        weights[8] = sigmoid(gate);
}
__device__ __forceinline__ float q4_value(const uint8_t *block, int lane) {
    int nib = (block[2 + (lane >> 1)] >> ((lane & 1) * 4)) & 0xF;
    int q = (nib ^ 8) - 8;
    return __half2float(*reinterpret_cast<const __half *>(block)) * float(q);
}
__global__ void moe_gate_up_kernel(NavisaltMtpWeights w, const float *mixed, const int *ids,
                                   float *inter) {
    int r = blockIdx.x, e = blockIdx.y, lane = threadIdx.x;
    int blocks = D / 32;
    float sg = 0, su = 0;
    if (e < 8) {
        int id = ids[e];
        const uint8_t *pg = w.exp_gate + size_t(id) * NAVISALT_MTP_Q4_MATRIX_BYTES +
                            size_t(r) * blocks * NAVISALT_MTP_Q4_BLOCK_BYTES;
        const uint8_t *pu = w.exp_up + size_t(id) * NAVISALT_MTP_Q4_MATRIX_BYTES +
                            size_t(r) * blocks * NAVISALT_MTP_Q4_BLOCK_BYTES;
        for (int b = 0; b < blocks; b++) {
            float xv = mixed[32 * b + lane];
            sg += q4_value(pg + b * NAVISALT_MTP_Q4_BLOCK_BYTES, lane) * xv;
            su += q4_value(pu + b * NAVISALT_MTP_Q4_BLOCK_BYTES, lane) * xv;
        }
    } else {
        const uint8_t *pg = w.sh_g + size_t(r) * blocks * 34;
        const uint8_t *pu = w.sh_u + size_t(r) * blocks * 34;
        for (int b = 0; b < blocks; b++, pg += 34, pu += 34) {
            float scg = __half2float(*reinterpret_cast<const __half *>(pg));
            float scu = __half2float(*reinterpret_cast<const __half *>(pu));
            float xv = mixed[32 * b + lane];
            sg += scg * float(int8_t(pg[2 + lane])) * xv;
            su += scu * float(int8_t(pu[2 + lane])) * xv;
        }
    }
    sg = wave_sum(sg);
    su = wave_sum(su);
    if (!lane)
        inter[e * W + r] = (sg * sigmoid(sg)) * su;
}
__global__ void moe_down_kernel(NavisaltMtpWeights w, const int *ids, const float *inter, float *out) {
    int r = blockIdx.x, e = blockIdx.y, lane = threadIdx.x;
    int blocks = W / 32;
    const float *x = inter + e * W;
    float sum = 0;
    if (e < 8) {
        int id = ids[e];
        const uint8_t *row = w.exp_down + size_t(id) * NAVISALT_MTP_Q4_MATRIX_BYTES +
                             size_t(r) * blocks * NAVISALT_MTP_Q4_BLOCK_BYTES;
        for (int b = 0; b < blocks; b++)
            sum += q4_value(row + b * NAVISALT_MTP_Q4_BLOCK_BYTES, lane) * x[32 * b + lane];
    } else {
        const uint8_t *row = w.sh_d + size_t(r) * blocks * 34;
        for (int b = 0; b < blocks; b++, row += 34) {
            float sc = __half2float(*reinterpret_cast<const __half *>(row));
            sum += sc * float(int8_t(row[2 + lane])) * x[32 * b + lane];
        }
    }
    sum = wave_sum(sum);
    if (!lane)
        out[e * D + r] = sum;
}
__global__ void moe_combine_kernel(const float *out, const float *weights, float *hidden,
                                   const float *inject) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D)
        return;
    float v = weights[8] * out[8 * D + d];
    for (int e = 0; e < 8; e++)
        v += weights[e] * out[e * D + d];
    for (int c = 0; c < 4; c++)
        hidden[c * D + d] += inject[c] * v;
}
__global__ void argmax_conf_kernel(const float *logits, int vocab, NavisaltMtpResult *result) {
    __shared__ float sv[1024];
    __shared__ int si[1024];
    __shared__ double sd[1024];
    __shared__ float peak_s;
    int t = threadIdx.x;
    float best = -INFINITY;
    int id = 0x7fffffff;
    for (int j = t; j < vocab; j += 1024) {
        float v = logits[j];
        if (v > best || (v == best && j < id)) {
            best = v;
            id = j;
        }
    }
    sv[t] = best;
    si[t] = id;
    __syncthreads();
    for (int s = 512; s > 0; s >>= 1) {
        if (t < s) {
            float ov = sv[t + s];
            int oi = si[t + s];
            if (ov > sv[t] || (ov == sv[t] && oi < si[t])) {
                sv[t] = ov;
                si[t] = oi;
            }
        }
        __syncthreads();
    }
    if (!t) {
        int tok = isfinite(sv[0]) ? si[0] : -1;
        result->token = tok;
        peak_s = tok >= 0 ? sv[0] : 0.f;
    }
    __syncthreads();
    float peak = peak_s;
    double sum = 0;
    for (int j = t; j < vocab; j += 1024)
        sum += (double)expf(logits[j] - peak);
    sd[t] = sum;
    __syncthreads();
    for (int s = 512; s > 0; s >>= 1) {
        if (t < s)
            sd[t] += sd[t + s];
        __syncthreads();
    }
    if (!t)
        result->conf = sd[0] > 0 ? float(1.0 / sd[0]) : 0.f;
}

float host_half_to_float(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out;
    if (!exp) {
        if (!mant) {
            out = sign;
        } else {
            int e = -14;
            while (!(mant & 0x400u)) {
                mant <<= 1;
                e--;
            }
            mant &= 0x3FFu;
            out = sign | (uint32_t(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, sizeof f);
    return f;
}
uint16_t host_float_to_half(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof x);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFFu)
        return uint16_t(sign | 0x7C00u | (mant ? 0x0200u | (mant >> 13) : 0u));
    int he = int(exp) - 127 + 15;
    if (he <= 0) {
        if (he < -10)
            return uint16_t(sign);
        mant |= 0x800000u;
        int shift = 14 - he;
        uint32_t hm = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (hm & 1u)))
            hm++;
        return uint16_t(sign | hm);
    }
    if (he >= 31)
        return uint16_t(sign | 0x7C00u);
    uint32_t hm = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
        hm++;
        if (hm == 0x400u) {
            hm = 0;
            he++;
            if (he >= 31)
                return uint16_t(sign | 0x7C00u);
        }
    }
    return uint16_t(sign | (uint32_t(he) << 10) | hm);
}

// Draft-only shortlist over the LM head. Weights are packed once as the sign
// of each Q8_0 byte (scale is positive); each step ranks all rows by sign
// agreement with the draft hidden state, keeps the top shortlist, then
// reranks those rows with the exact Q8_0 dot product.
__global__ void lm_prepare_kernel(const float *x, unsigned *xsign, int *histogram, int dim) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i <= dim)
        histogram[i] = 0;
    if (i < dim) {
        unsigned mask = __ballot(x[i] >= 0.f);
        if (!(i % 32))
            xsign[i / 32] = mask;
    }
}
__global__ void lm_sign_kernel(const uint8_t *w, unsigned *sign, int vocab, int words) {
    int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= vocab)
        return;
    const uint8_t *rp = w + size_t(row) * words * 34;
    for (int b = 0; b < words; b++) {
        unsigned mask = __ballot((rp[b * 34 + 2 + lane] & 0x80) == 0);
        if (!lane)
            sign[size_t(row) * words + b] = mask;
    }
}
__global__ void lm_rank_kernel(const unsigned *xsign, const unsigned *sign, int *similarity,
                               int *histogram, int vocab, int words) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int row = blockIdx.x * (blockDim.x / 32) + warp; row < vocab; row += gridDim.x * (blockDim.x / 32)) {
        const unsigned *w = sign + size_t(row) * words;
        int sim = 0;
        for (int j = lane; j < words; j += 32)
            sim += __popc(~(w[j] ^ xsign[j]));
        for (int d = 16; d; d >>= 1)
            sim += __shfl_down(sim, d, 32);
        if (!lane) {
            similarity[row] = sim;
            atomicAdd(histogram + sim, 1);
        }
    }
}
__global__ void lm_cutoff_kernel(int *state, const int *histogram, int dim, int k) {
    __shared__ int warp_prefix[8];
    int t = threadIdx.x, lane = t % 32, warp = t / 32;
    int chunk = (dim + 1 + 255) / 256;
    int hi = dim - t * chunk, lo = max(0, hi - chunk + 1);
    int sum = 0;
    if (hi >= 0)
        for (int b = hi; b >= lo; b--)
            sum += histogram[b];
    int v = sum;
    for (int d = 1; d < 32; d <<= 1) {
        int x = __shfl_up(v, d, 32);
        if (lane >= d)
            v += x;
    }
    if (lane == 31)
        warp_prefix[warp] = v;
    __syncthreads();
    if (warp == 0) {
        int wv = warp_prefix[lane];
        for (int d = 1; d < 8; d <<= 1) {
            int x = __shfl_up(wv, d, 8);
            if (lane >= d)
                wv += x;
        }
        warp_prefix[lane] = wv;
    }
    __syncthreads();
    int exclusive = v - sum + (warp ? warp_prefix[warp - 1] : 0);
    if (exclusive < k && exclusive + sum >= k) {
        int above = exclusive, h = hi;
        while (h > lo && above + histogram[h] < k)
            above += histogram[h--];
        state[0] = h;
        state[1] = above;
        state[2] = 0;
    }
}
__global__ void lm_count_ties_kernel(const int *similarity, const int *state, int *offsets,
                                     int vocab) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int count = __syncthreads_count(i < vocab && similarity[i] == state[0]);
    if (!threadIdx.x)
        offsets[blockIdx.x] = count;
}
__global__ void lm_prefix_kernel(int *state, int *offsets, int blocks) {
    __shared__ int warp_totals[32];
    int t = threadIdx.x, lane = t % 32, warp = t / 32;
    int v = t < blocks ? offsets[t] : 0;
    int inc = v;
    for (int d = 1; d < 32; d <<= 1) {
        int x = __shfl_up(inc, d, 32);
        if (lane >= d)
            inc += x;
    }
    if (lane == 31)
        warp_totals[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        int wv = warp_totals[lane];
        for (int d = 1; d < 32; d <<= 1) {
            int x = __shfl_up(wv, d, 32);
            if (lane >= d)
                wv += x;
        }
        warp_totals[lane] = wv;
    }
    __syncthreads();
    int excl = inc - v + (warp ? warp_totals[warp - 1] : 0) + state[1];
    if (t < blocks)
        offsets[t] = excl;
}
__global__ void lm_select_kernel(const int *similarity, int *offsets, int *state, unsigned *ids,
                                 int vocab, int k) {
    __shared__ int counts[8];
    int t = threadIdx.x, i = blockIdx.x * 256 + t, lane = t % 32;
    int sim = i < vocab ? similarity[i] : -1;
    int threshold = state[0];
    unsigned mask = __ballot(sim == threshold);
    if (!lane)
        counts[t / 32] = __popc(mask);
    __syncthreads();
    if (sim > threshold)
        ids[atomicAdd(&state[2], 1)] = i;
    if (sim == threshold) {
        int slot = offsets[blockIdx.x] + __popc(mask & ((1u << lane) - 1));
        for (int j = 0; j < t / 32; j++)
            slot += counts[j];
        if (slot < k)
            ids[slot] = i;
    }
}
__global__ void lm_rerank_kernel(const uint8_t *w, const float *x, const unsigned *ids, float *scores,
                                 int k, int blocks) {
    int i = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (i >= k)
        return;
    const uint8_t *row = w + size_t(ids[i]) * blocks * 34;
    float sum = 0;
#pragma unroll 4
    for (int b = 0; b < blocks; b++, row += 34)
        sum += __half2float(*reinterpret_cast<const __half *>(row)) * int8_t(row[2 + lane]) *
               x[32 * b + lane];
    sum = wave_sum(sum);
    if (!lane)
        scores[i] = sum;
}
__global__ void lm_result_kernel(const unsigned *ids, const float *scores, int k,
                                 NavisaltMtpResult *result) {
    __shared__ float sv[256];
    __shared__ int si[256];
    __shared__ double sd[256];
    __shared__ float peak_s;
    int t = threadIdx.x;
    float best = -INFINITY;
    int id = 0x7fffffff;
    for (int i = t; i < k; i += 256) {
        float v = scores[i];
        if (v > best || (v == best && int(ids[i]) < id)) {
            best = v;
            id = int(ids[i]);
        }
    }
    sv[t] = best;
    si[t] = id;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s) {
            float ov = sv[t + s];
            int oi = si[t + s];
            if (ov > sv[t] || (ov == sv[t] && oi < si[t])) {
                sv[t] = ov;
                si[t] = oi;
            }
        }
        __syncthreads();
    }
    if (!t) {
        int tok = isfinite(sv[0]) ? si[0] : -1;
        result->token = tok;
        peak_s = tok >= 0 ? sv[0] : 0.f;
    }
    __syncthreads();
    float peak = peak_s;
    double sum = 0;
    for (int i = t; i < k; i += 256)
        sum += (double)expf(scores[i] - peak);
    sd[t] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s)
            sd[t] += sd[t + s];
        __syncthreads();
    }
    if (!t)
        result->conf = sd[0] > 0 ? float(1.0 / sd[0]) : 0.f;
}
} // namespace

int navisalt_mtp_pack_q4_host(const uint8_t *src_q8, uint8_t *dst_q4, size_t nblocks) {
    if ((!src_q8 || !dst_q4) && nblocks)
        return hipErrorInvalidValue;
    for (size_t b = 0; b < nblocks; b++) {
        const uint8_t *src = src_q8 + b * 34;
        uint8_t *dst = dst_q4 + b * NAVISALT_MTP_Q4_BLOCK_BYTES;
        uint16_t scale_bits = uint16_t(src[0]) | uint16_t(uint16_t(src[1]) << 8);
        float src_scale = host_half_to_float(scale_bits);
        const int8_t *q = reinterpret_cast<const int8_t *>(src + 2);
        int peak = 0;
        for (int i = 0; i < 32; i++) {
            int v = q[i];
            int a = v < 0 ? -v : v;
            if (a > peak)
                peak = a;
        }
        float out_scale = src_scale * (float(peak) / 7.f);
        uint16_t out_bits = (peak && std::isfinite(out_scale)) ? host_float_to_half(out_scale) : 0u;
        float half_scale = host_half_to_float(out_bits);
        dst[0] = uint8_t(out_bits);
        dst[1] = uint8_t(out_bits >> 8);
        if (peak == 0 || !half_scale || !std::isfinite(half_scale)) {
            std::memset(dst + 2, 0, 16);
            continue;
        }
        float ratio = src_scale / half_scale;
        for (int j = 0; j < 16; j++) {
            auto quant = [&](int v) {
                long r = std::lrintf(float(v) * ratio);
                int c = int(r < -7 ? -7 : (r > 7 ? 7 : r));
                return uint8_t(c & 0xF);
            };
            dst[2 + j] = uint8_t(quant(q[2 * j]) | uint8_t(quant(q[2 * j + 1]) << 4));
        }
    }
    return 0;
}

int navisalt_mtp_embed(void *stream, const uint8_t *row, float *out, int cols) {
    if (!stream || !row || !out || cols <= 0 || cols % 32)
        return hipErrorInvalidValue;
    embed_q8_kernel<<<1, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(row, out, cols);
    return hipGetLastError();
}
int navisalt_mtp_norm(void *stream, const float *x, const float *w, float *y, int n, float eps) {
    if (!stream || !x || !w || !y || n <= 0)
        return hipErrorInvalidValue;
    rmsnorm_kernel<<<1, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(x, w, y, n, eps);
    return hipGetLastError();
}
int navisalt_mtp_norm_chunks(void *stream, const float *x, const float *w, float *y, int n, int chunks,
                             float eps) {
    if (!stream || !x || !w || !y || n <= 0 || chunks <= 0)
        return hipErrorInvalidValue;
    rmsnorm_chunks_kernel<<<chunks, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(x, w, y, n, eps);
    return hipGetLastError();
}
int navisalt_mtp_eh_proj(void *stream, const uint8_t *w, const float *norm_e, const float *norm_h,
                         float *hidden) {
    if (!stream || !w || !norm_e || !norm_h || !hidden)
        return hipErrorInvalidValue;
    eh_proj_kernel<<<D, 32, 0, reinterpret_cast<hipStream_t>(stream)>>>(w, norm_e, norm_h, hidden);
    return hipGetLastError();
}
int navisalt_mtp_act_low(void *stream, float *low, float *inject, int with_inject) {
    if (!stream || !low || (with_inject && !inject))
        return hipErrorInvalidValue;
    act_low_kernel<<<1, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(low, inject, with_inject);
    return hipGetLastError();
}
int navisalt_mtp_mix(void *stream, const float *norm_h, const float *gate, float *mixed, int d) {
    if (!stream || !norm_h || !gate || !mixed || d != D)
        return hipErrorInvalidValue;
    mix_kernel<<<d / 256, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(norm_h, gate, mixed, d);
    return hipGetLastError();
}
int navisalt_mtp_combine(void *stream, float *hidden, const float *value, const float *inject, int d) {
    if (!stream || !hidden || !value || !inject || d != D)
        return hipErrorInvalidValue;
    combine_kernel<<<d / 64, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(hidden, value, inject, d);
    return hipGetLastError();
}
int navisalt_mtp_kv_pack(void *stream, NavisaltMtpKV *kv, const float *p, const float *k_norm, float eps,
                         float theta, int abs_pos, int local_pos) {
    if (!stream || !kv || !p || !k_norm || local_pos < 0)
        return hipErrorInvalidValue;
    kv_pack_kernel<<<2, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(kv, p, k_norm, eps, theta, abs_pos,
                                                                         local_pos);
    return hipGetLastError();
}
int navisalt_mtp_index_key(void *stream, const uint16_t *weight, const float *mixed, float *raw_keys,
                           int local_pos, int d) {
    if (!stream || !weight || !mixed || !raw_keys || d != D)
        return hipErrorInvalidValue;
    index_key_kernel<<<128, 32, 0, reinterpret_cast<hipStream_t>(stream)>>>(weight, mixed, raw_keys,
                                                                            local_pos, d);
    return hipGetLastError();
}
int navisalt_mtp_index_pool(void *stream, const float *raw_keys, const float *k_norm, uint16_t *pooled,
                            int local_pos, int abs_first, float eps, float theta) {
    if (!stream || !raw_keys || !k_norm || !pooled || local_pos < 3)
        return hipErrorInvalidValue;
    index_pool_kernel<<<1, 128, 0, reinterpret_cast<hipStream_t>(stream)>>>(raw_keys, k_norm, pooled,
                                                                            local_pos, abs_first, eps, theta);
    return hipGetLastError();
}
int navisalt_mtp_index_query(void *stream, const uint16_t *weight, const float *mixed,
                             const float *q_norm, float *query, float eps, float theta, int abs_pos, int d) {
    if (!stream || !weight || !mixed || !q_norm || !query || d != D)
        return hipErrorInvalidValue;
    auto s = reinterpret_cast<hipStream_t>(stream);
    bf16_gemv_kernel<<<512, 32, 0, s>>>(weight, mixed, query, d);
    TRY(hipGetLastError());
    index_query_norm_kernel<<<4, 128, 0, s>>>(query, q_norm, eps, theta, abs_pos);
    return hipGetLastError();
}
int navisalt_mtp_index_scores(void *stream, const float *query, const uint16_t *pooled, float *scores,
                              int local_pos) {
    int blocks = (local_pos + 1) / 4;
    if (!stream || !query || !pooled || !scores || blocks <= 0)
        return hipErrorInvalidValue;
    index_scores_kernel<<<blocks, 32, 0, reinterpret_cast<hipStream_t>(stream)>>>(query, pooled, scores);
    return hipGetLastError();
}
int navisalt_mtp_index_select(void *stream, const float *scores, int *selected, int local_pos) {
    if (!stream || !scores || !selected || (local_pos + 1) / 4 < 512)
        return hipErrorInvalidValue;
    index_select_kernel<<<1, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(scores, selected, local_pos);
    return hipGetLastError();
}
int navisalt_mtp_attention(void *stream, const NavisaltMtpKV *kv, const float *q_norm, const float *p,
                           float *out, float eps, float theta, int abs_pos, int local_pos, int sparse,
                           const int *selected) {
    if (!stream || !kv || !q_norm || !p || !out || local_pos < 0 || (sparse && !selected))
        return hipErrorInvalidValue;
    attention_kernel<<<16, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(
        kv, q_norm, p, out, eps, theta, abs_pos, local_pos, sparse, selected);
    return hipGetLastError();
}
int navisalt_mtp_route(void *stream, const float *router, const float *shexp_gate, const float *mixed,
                       float *scores, int *ids, float *weights, int d) {
    if (!stream || !router || !shexp_gate || !mixed || !scores || !ids || !weights || d != D)
        return hipErrorInvalidValue;
    auto s = reinterpret_cast<hipStream_t>(stream);
    router_score_kernel<<<256, 256, 0, s>>>(router, mixed, scores);
    TRY(hipGetLastError());
    route_select_kernel<<<1, 256, 0, s>>>(scores, shexp_gate, mixed, ids, weights);
    return hipGetLastError();
}
int navisalt_mtp_moe(void *stream, NavisaltMtpWeights w, const float *mixed, const int *ids,
                     const float *weights, float *inter, float *out_tmp, float *hidden,
                     const float *inject, int d) {
    if (!stream || !mixed || !ids || !weights || !inter || !out_tmp || !hidden || !inject || d != D ||
        !w.exp_gate || !w.exp_up || !w.exp_down || !w.sh_g || !w.sh_u || !w.sh_d)
        return hipErrorInvalidValue;
    auto s = reinterpret_cast<hipStream_t>(stream);
    moe_gate_up_kernel<<<dim3(W, 9), 32, 0, s>>>(w, mixed, ids, inter);
    TRY(hipGetLastError());
    moe_down_kernel<<<dim3(D, 9), 32, 0, s>>>(w, ids, inter, out_tmp);
    TRY(hipGetLastError());
    moe_combine_kernel<<<D / 256, 256, 0, s>>>(out_tmp, weights, hidden, inject);
    return hipGetLastError();
}
int navisalt_mtp_argmax_conf(void *stream, const float *logits, int vocab, NavisaltMtpResult *result) {
    if (!stream || !logits || !result || vocab <= 0)
        return hipErrorInvalidValue;
    argmax_conf_kernel<<<1, 1024, 0, reinterpret_cast<hipStream_t>(stream)>>>(logits, vocab, result);
    return hipGetLastError();
}
int navisalt_mtp_head_pack(void *stream, const void *lm_q8, NavisaltMtpHead *h, int vocab, int dim) {
    if (!stream || !lm_q8 || !h || !h->sign || vocab <= 0 || dim <= 0 || dim > NAVISALT_MTP_H ||
        dim % 32)
        return hipErrorInvalidValue;
    lm_sign_kernel<<<(vocab + 7) / 8, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(
        static_cast<const uint8_t *>(lm_q8), h->sign, vocab, dim / 32);
    return hipGetLastError();
}
int navisalt_mtp_head_run(void *stream, const float *x, const void *lm_q8, const NavisaltMtpHead *h,
                          int vocab, int dim, NavisaltMtpResult *result) {
    if (!stream || !x || !lm_q8 || !h || !result || vocab <= 0 || dim <= 0 || dim > NAVISALT_MTP_H ||
        dim % 32 || !h->sign || !h->xsign || !h->histogram || !h->similarity || !h->offsets ||
        !h->state || !h->ids || !h->scores || vocab > 262144 || h->shortlist <= 0 ||
        h->shortlist > vocab)
        return hipErrorInvalidValue;
    auto s = reinterpret_cast<hipStream_t>(stream);
    int words = dim / 32, k = h->shortlist, blocks = (vocab + 255) / 256;
    lm_prepare_kernel<<<(dim + 256) / 256, 256, 0, s>>>(x, h->xsign, h->histogram, dim);
    TRY(hipGetLastError());
    lm_rank_kernel<<<1024, 256, 0, s>>>(h->xsign, h->sign, h->similarity, h->histogram, vocab, words);
    TRY(hipGetLastError());
    lm_cutoff_kernel<<<1, 256, 0, s>>>(h->state, h->histogram, dim, k);
    TRY(hipGetLastError());
    lm_count_ties_kernel<<<blocks, 256, 0, s>>>(h->similarity, h->state, h->offsets, vocab);
    TRY(hipGetLastError());
    lm_prefix_kernel<<<1, 1024, 0, s>>>(h->state, h->offsets, blocks);
    TRY(hipGetLastError());
    lm_select_kernel<<<blocks, 256, 0, s>>>(h->similarity, h->offsets, h->state, h->ids, vocab, k);
    TRY(hipGetLastError());
    lm_rerank_kernel<<<(k + 7) / 8, 256, 0, s>>>(static_cast<const uint8_t *>(lm_q8), x, h->ids,
                                                h->scores, k, words);
    TRY(hipGetLastError());
    lm_result_kernel<<<1, 256, 0, s>>>(h->ids, h->scores, k, result);
    return hipGetLastError();
}
