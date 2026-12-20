#include "hip_fused_api.h"
#include <climits>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <new>

using Ctx = NavisaltHipFusedCtx;
namespace {
constexpr int max_vocab = 262144, max_hidden = 8192;
struct Sieve {
    unsigned signs[max_hidden / 32];
    int histogram[max_hidden + 1], similarity[max_vocab];
    int above, cursor, threshold, offsets[max_vocab / 256];
};
} // namespace
struct NavisaltHipFusedCtx {
    Sieve *work{};
    hipEvent_t marks[320]{};
    hipStream_t stream{};
    hipEvent_t start{}, stop{};
    hipblasHandle_t blas{};
    int capacity;
};
void navisalt_hip_fused_destroy(Ctx *c) {
    if (!c)
        return;
    if (c->stream)
        (void)hipStreamSynchronize(c->stream);
    for (auto event : c->marks)
        if (event)
            (void)hipEventDestroy(event);
    if (c->work)
        (void)hipFree(c->work);
    if (c->blas)
        (void)hipblasDestroy(c->blas);
    if (c->start)
        (void)hipEventDestroy(c->start);
    if (c->stop)
        (void)hipEventDestroy(c->stop);
    if (c->stream)
        (void)hipStreamDestroy(c->stream);
    delete c;
}
int navisalt_hip_fused_create(Ctx **out, int max) {
    if (!out)
        return -1;
    *out = nullptr;
    if (max <= 0)
        return -1;
    auto c = new (std::nothrow) Ctx{};
    if (!c)
        return -1;
    c->capacity = max;
    if (hipStreamCreateWithFlags(&c->stream, hipStreamNonBlocking) || hipEventCreate(&c->start) ||
        hipEventCreate(&c->stop) || hipMalloc(&c->work, sizeof(Sieve)) || hipblasCreate(&c->blas) ||
        hipblasSetStream(c->blas, c->stream)) {
        navisalt_hip_fused_destroy(c);
        return -1;
    }
    *out = c;
    return 0;
}
int navisalt_hip_fused_sync(Ctx *c) { return c ? int(hipStreamSynchronize(c->stream)) : -1; }
int navisalt_hip_malloc(void **p, size_t bytes) { return p && bytes ? int(hipMalloc(p, bytes)) : -1; }
int navisalt_hip_free(void *p) { return hipFree(p); }
static int copy(Ctx *c, void *d, const void *s, size_t bytes, hipMemcpyKind kind) {
    if (!c || !d || !s)
        return -1;
    int err = hipMemcpyAsync(d, s, bytes, kind, c->stream);
    return err ? err : navisalt_hip_fused_sync(c);
}
int navisalt_hip_memcpy_h2d(Ctx *c, void *d, const void *s, size_t n) {
    return copy(c, d, s, n, hipMemcpyHostToDevice);
}
int navisalt_hip_memcpy_d2h(Ctx *c, void *d, const void *s, size_t n) {
    return copy(c, d, s, n, hipMemcpyDeviceToHost);
}
int navisalt_hip_event_start(Ctx *c) { return c ? int(hipEventRecord(c->start, c->stream)) : -1; }
int navisalt_hip_event_elapsed_ms(Ctx *c, float *ms) {
    if (!c || !ms || hipEventRecord(c->stop, c->stream) || hipEventSynchronize(c->stop))
        return -1;
    return hipEventElapsedTime(ms, c->start, c->stop);
}
int navisalt_fused_hc_deltanet_alloc(float **p, int h, int d) {
    if (!p || h <= 0 || d <= 0 || h > INT_MAX / d || size_t(h) * d > SIZE_MAX / sizeof(float) / d)
        return -1;
    return hipMalloc(p, size_t(h) * d * d * sizeof(float));
}
int navisalt_fused_hc_deltanet_free(float *p) { return navisalt_hip_free(p); }
int navisalt_fused_hc_deltanet_upload_state(Ctx *c, float *d, const float *s, size_t n) {
    return n <= SIZE_MAX / sizeof(float) ? navisalt_hip_memcpy_h2d(c, d, s, n * sizeof(float)) : -1;
}
int navisalt_fused_hc_deltanet_download_state(Ctx *c, float *d, const float *s, size_t n) {
    return n <= SIZE_MAX / sizeof(float) ? navisalt_hip_memcpy_d2h(c, d, s, n * sizeof(float)) : -1;
}

namespace {
__device__ float wave_sum(float x) {
    for (int i = 16; i; i >>= 1)
        x += __shfl_down(x, i, 32);
    return x;
}
// Block zero owns the independent RMS output. Every other block owns
// 32 state columns, with eight waves sharing the row reductions.
__global__ void recurrent(const float *in, float *out, const float *mix, const float *w,
                          const float *comb, const float *q, const float *k, const float *v,
                          const float *beta, const float *decay, float *state, int streams, int heads,
                          int d, float eps, float *norm) {
    __shared__ float partial[8][32];
    int t = threadIdx.x, l = t % 32, y = t / 32;
    size_t D = size_t(heads) * d;
    if (!blockIdx.x) {
        float sum = 0;
        for (size_t i = t; i < D; i += 256) {
            float m = 0;
            for (int s = 0; s < streams; s++)
                m += mix[s] * in[s * D + i];
            norm[i] = m;
            sum += m * m;
        }
        sum = wave_sum(sum);
        if (!l)
            partial[0][y] = sum;
        __syncthreads();
        if (!y) {
            sum = wave_sum(l < 8 ? partial[0][l] : 0);
            if (!l)
                partial[0][0] = rsqrtf(sum / D + eps);
        }
        __syncthreads();
        for (size_t i = t; i < D; i += 256)
            norm[i] *= partial[0][0] * w[i];
        return;
    }
    int tiles = (d + 31) / 32, h = (blockIdx.x - 1) / tiles, col = (blockIdx.x - 1) % tiles * 32 + l;
    size_t base = size_t(h) * d, i = base + col;
    float kv = 0;
    if (col < d)
        for (int r = y; r < d; r += 8)
            kv += state[base * d + size_t(r) * d + col] * decay[h] * k[base + r];
    partial[y][l] = kv;
    __syncthreads();
    kv = 0;
    for (int j = 0; j < 8; j++)
        kv += partial[j][l];
    __syncthreads();
    float sum = 0;
    if (col < d) {
        float delta = (v[i] - kv) * beta[h];
        for (int r = y; r < d; r += 8) {
            float &a = state[base * d + size_t(r) * d + col];
            a = a * decay[h] + k[base + r] * delta;
            sum += a * q[base + r];
        }
    }
    partial[y][l] = sum;
    __syncthreads();
    if (!y && col < d) {
        sum = 0;
        for (int j = 0; j < 8; j++)
            sum += partial[j][l];
        for (int s = 0; s < streams; s++)
            out[s * D + i] = in[s * D + i] + comb[s] * sum;
    }
}
struct Q8 {
    __half scale;
    int8_t qs[32];
};
static_assert(sizeof(Q8) == 34);

// Each thread computes a 4x4 fragment. Stage each weight once per 64 tokens,
// transposing into LDS so a wave reads adjacent output columns.
__global__ void prefill(const float *a, const Q8 *w, float *c, int B, int K, int N) {
    __shared__ float x[32][65], z[32][65];
    int t = threadIdx.x, u = t / 16, v = t % 16;
    size_t b = blockIdx.y * 64, n = blockIdx.x * 64;
    float acc[4][4] = {};
    for (int p = 0; p < K / 32; p++) {
#pragma unroll
        for (int j = 0; j < 64; j += 8) {
            int row = j + t / 32, r = t % 32;
            x[r][row] = b + row < size_t(B) ? a[(b + row) * K + p * 32 + r] : 0;
            float val = 0;
            if (n + row < size_t(N)) {
                const Q8 &block = w[(n + row) * (K / 32) + p];
                val = __half2float(block.scale) * block.qs[r];
            }
            z[r][row] = val;
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < 32; r++) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
#pragma unroll
                for (int j = 0; j < 4; j++)
                    acc[i][j] += x[r][u + i * 16] * z[r][v + j * 16];
            }
        }
        __syncthreads();
    }
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
            size_t row = b + u + i * 16, col = n + v + j * 16;
            if (row < size_t(B) && col < size_t(N))
                c[row * N + col] = acc[i][j];
        }
}

// Eight lanes share each block. memcpy permits two-byte aligned payloads.
__device__ float dot(const Q8 *w, const float *x, int width) {
    int l = threadIdx.x % 32;
    float sum = 0;
    for (int p = l / 8; p < width / 32; p += 4) {
        int off = (l % 8) * 4;
        int8_t bytes[4];
        __builtin_memcpy(bytes, w[p].qs + off, 4);
        float value = 0;
#pragma unroll
        for (int j = 0; j < 4; j++)
            value += x[p * 32 + off + j] * bytes[j];
        sum += value * __half2float(w[p].scale);
    }
    return wave_sum(sum);
}
__global__ void gate_up(const float *x, const Q8 *g, const Q8 *u, const int32_t *ids, float *tmp, int H,
                        int I) {
    int slot = blockIdx.y, row = blockIdx.x * 8 + threadIdx.x / 32;
    x += size_t(blockIdx.z) * H;
    ids += blockIdx.z * gridDim.y;
    tmp += size_t(blockIdx.z) * gridDim.y * I;
    if (row >= I || ids[slot] < 0)
        return;
    size_t off = (size_t(ids[slot]) * I + row) * (H / 32);
    float a = dot(g + off, x, H), b = dot(u + off, x, H);
    if (threadIdx.x % 32 == 0)
        tmp[size_t(slot) * I + row] = a / (1 + expf(-a)) * b;
}
__global__ void reduce_down(const Q8 *d, const int32_t *ids, const float *weights, const float *tmp,
                            float *out, int active, int H, int I) {
    int row = blockIdx.x * 8 + threadIdx.x / 32;
    ids += blockIdx.y * active;
    tmp += size_t(blockIdx.y) * active * I;
    out += size_t(blockIdx.y) * H;
    if (row >= H)
        return;
    float sum = 0;
    for (int s = 0; s < active; s++)
        if (ids[s] >= 0)
            sum += weights[s] * dot(d + (size_t(ids[s]) * H + row) * (I / 32), tmp + size_t(s) * I, I);
    if (threadIdx.x % 32 == 0)
        out[row] = sum;
}
} // namespace
int navisalt_fused_hc_deltanet_step_async(Ctx *c, const float *in, float *out, const float *mix,
                                          const float *w, const float *comb, const float *q,
                                          const float *k, const float *v, const float *beta,
                                          const float *decay, float *state, int streams, int heads,
                                          int d, float eps, float *norm) {
    if (!c || !in || !out || !mix || !w || !comb || !q || !k || !v || !beta || !decay || !state ||
        !norm || streams <= 0 || heads <= 0 || d <= 0 || d > INT_MAX - 31 || heads > (INT_MAX - 1) / d ||
        !(eps > 0))
        return -1;
    recurrent<<<1 + heads *((d + 31) / 32), 256, 0, c->stream>>>(
        in, out, mix, w, comb, q, k, v, beta, decay, state, streams, heads, d, eps, norm);
    return hipGetLastError();
}
namespace {
__global__ void pack_weights(const Q8 *w, unsigned *sign, int blocks) {
    int i = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (i >= blocks)
        return;
    unsigned mask = __ballot(w[i].qs[lane] >= 0);
    if (!lane)
        sign[i] = mask;
}
__global__ void prepare(const float *x, Sieve *s, int h) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i <= h)
        s->histogram[i] = 0;
    if (i < h) {
        unsigned mask = __ballot(x[i] >= 0);
        if (!(i % 32))
            s->signs[i / 32] = mask;
    }
}
__global__ void rank_signs(Sieve *s, const unsigned *w, int n, int words) {
    int i = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (i >= n)
        return;
    int sim = 0;
    for (int j = lane; j < words; j += 32)
        sim += __popc(~(s->signs[j] ^ w[i * words + j]));
    for (int d = 16; d; d >>= 1)
        sim += __shfl_down(sim, d, 32);
    if (!lane) {
        s->similarity[i] = sim;
        atomicAdd(s->histogram + sim, 1);
    }
}
// Reserve the first slots for scores strictly above the cutoff. Prefix sums
// over tied rows then give a deterministic shortlist even for repeated weights.
__global__ void cutoff(Sieve *s, int h, int k) {
    int above = 0;
    while (above + s->histogram[h] < k)
        above += s->histogram[h--];
    s->threshold = h;
    s->above = above;
    s->cursor = 0;
}
__global__ void count_ties(Sieve *s, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int count = __syncthreads_count(i < n && s->similarity[i] == s->threshold);
    if (!threadIdx.x)
        s->offsets[blockIdx.x] = count;
}
__global__ void prefix(Sieve *s, int blocks) {
    int total = s->above;
    for (int i = 0; i < blocks; i++) {
        int count = s->offsets[i];
        s->offsets[i] = total;
        total += count;
    }
}
__global__ void select_rows(Sieve *s, unsigned *ids, int n, int k) {
    __shared__ int counts[8];
    int t = threadIdx.x, i = blockIdx.x * 256 + t, lane = t % 32;
    int sim = i < n ? s->similarity[i] : -1;
    unsigned mask = __ballot(sim == s->threshold);
    if (!lane)
        counts[t / 32] = __popc(mask);
    __syncthreads();
    if (sim > s->threshold)
        ids[atomicAdd(&s->cursor, 1)] = i;
    if (sim == s->threshold) {
        int slot = s->offsets[blockIdx.x] + __popc(mask & ((1u << lane) - 1));
        for (int j = 0; j < t / 32; j++)
            slot += counts[j];
        if (slot < k)
            ids[slot] = i;
    }
}
__global__ void gemv_f32(const float *x, const float *w, float *out, int h, int n) {
    int i = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (i >= n)
        return;
    float sum = 0;
    for (size_t j = lane; j < size_t(h); j += 32)
        sum += x[j] * w[size_t(i) * h + j];
    sum = wave_sum(sum);
    if (!lane)
        out[i] = sum;
}
__global__ void gemv(const float *x, const Q8 *w, float *out, int h, int n, const unsigned *ids) {
    int i = blockIdx.x * 8 + threadIdx.x / 32;
    if (i >= n)
        return;
    float sum = dot(w + size_t(ids ? ids[i] : i) * (h / 32), x, h);
    if (!(threadIdx.x % 32))
        out[i] = sum;
}
__global__ void winner(const unsigned *ids, const float *scores, int *best, float *value, int k) {
    __shared__ float v[256];
    __shared__ int id[256];
    int t = threadIdx.x;
    float a = -INFINITY;
    int b = INT_MAX;
    for (int i = t; i < k; i += 256) {
        float y = scores[i];
        if (!isfinite(y))
            continue;
        if (y > a || (y == a && int(ids[i]) < b)) {
            a = y;
            b = ids[i];
        }
    }
    v[t] = a;
    id[t] = b;
    for (int d = 128; d; d >>= 1) {
        __syncthreads();
        if (t < d && (v[t + d] > v[t] || (v[t + d] == v[t] && id[t + d] < id[t]))) {
            v[t] = v[t + d];
            id[t] = id[t + d];
        }
    }
    if (!t) {
        *best = id[0] == INT_MAX ? -1 : id[0];
        *value = v[0];
    }
}
// Each wave processes a strided subsequence. Merge the eight online
// softmax accumulators in a common exponential scale.
__global__ void attention(const float *q, const int8_t *kv, const float *ks, const float *vs, float *out,
                          int heads, int nh, int d, int first, float scale) {
    __shared__ float peak[8], denom[8], values[8][128];
    int head = blockIdx.x % heads, b = blockIdx.x / heads, h = head / (heads / nh);
    int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    size_t off = size_t(blockIdx.x) * d;
    float query[4] = {}, acc[4] = {}, high = -INFINITY, z = 0;
    for (int j = 0; j < 4; j++)
        if (lane + 32 * j < d)
            query[j] = q[off + lane + 32 * j];
    for (int t = wave; t < first + b; t += 8) {
        size_t idx = size_t(t) * nh + h;
        auto key = kv + (size_t(t) * 2 * nh + h) * d;
        float sum = 0;
        for (int j = 0; j < 4; j++)
            if (lane + 32 * j < d)
                sum += query[j] * key[lane + 32 * j];
        float score = __shfl(wave_sum(sum), 0, 32) * ks[idx] * scale;
        float m = fmaxf(high, score), a = expf(high - m), w = expf(score - m);
        z = z * a + w;
        high = m;
        for (int j = 0; j < 4; j++)
            if (lane + 32 * j < d)
                acc[j] = acc[j] * a + w * vs[idx] * key[nh * d + lane + 32 * j];
    }
    if (!lane) {
        peak[wave] = high;
        denom[wave] = z;
    }
    for (int j = 0; j < 4; j++)
        values[wave][lane + j * 32] = acc[j];
    __syncthreads();
    int i = threadIdx.x;
    if (i < d) {
        float m = peak[0], total = 0, sum = 0;
        for (int j = 1; j < 8; j++)
            m = fmaxf(m, peak[j]);
        for (int j = 0; j < 8; j++) {
            float a = expf(peak[j] - m);
            total += denom[j] * a;
            sum += values[j][i] * a;
        }
        out[off + i] = sum / total;
    }
}
__global__ void axpy(float *dst, const float *base, const float *x, float alpha, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n)
        dst[i] = base[i] + alpha * x[i];
}
__global__ void broadcast(float *dst, const float *src, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n)
        dst[blockIdx.y * n + i] = src[i];
}
} // namespace
int navisalt_mark(Ctx *c, int i) {
    if (!c || i < 0 || i >= 320)
        return -1;
    if (!c->marks[i] && hipEventCreate(&c->marks[i]))
        return -1;
    return hipEventRecord(c->marks[i], c->stream);
}
int navisalt_interval(Ctx *c, int i, int j, float *ms) {
    if (!c || !ms || i < 0 || j < 0 || i >= 320 || j >= 320 || !c->marks[i] || !c->marks[j])
        return -1;
    return hipEventElapsedTime(ms, c->marks[i], c->marks[j]);
}
int navisalt_lm_head_pack_1bit(Ctx *c, const void *w, unsigned *sign, int n, int h) {
    if (!c || !w || !sign || n <= 0 || n > max_vocab || h <= 0 || h > max_hidden || h % 32)
        return -1;
    int blocks = n * (h / 32);
    pack_weights<<<(blocks + 7) / 8, 256, 0, c->stream>>>(static_cast<const Q8 *>(w), sign, blocks);
    return hipGetLastError();
}
int navisalt_lm_head_sieve_q8_0_async(Ctx *c, const float *x, const unsigned *sign, const void *w,
                                      unsigned *ids, float *scores, int *best, float *value, int n,
                                      int h, int k) {
    if (!c || !x || !sign || !w || !ids || !scores || !best || !value || n <= 0 || n > max_vocab ||
        h <= 0 || h > max_hidden || h % 32 || k <= 0 || k > n)
        return -1;
    auto s = c->work;
    int blocks = (n + 255) / 256;
    prepare<<<h / 256 + 1, 256, 0, c->stream>>>(x, s, h);
    rank_signs<<<(n + 7) / 8, 256, 0, c->stream>>>(s, sign, n, h / 32);
    cutoff<<<1, 1, 0, c->stream>>>(s, h, k);
    count_ties<<<blocks, 256, 0, c->stream>>>(s, n);
    prefix<<<1, 1, 0, c->stream>>>(s, blocks);
    select_rows<<<blocks, 256, 0, c->stream>>>(s, ids, n, k);
    gemv<<<(k + 7) / 8, 256, 0, c->stream>>>(x, static_cast<const Q8 *>(w), scores, h, k, ids);
    winner<<<1, 256, 0, c->stream>>>(ids, scores, best, value, k);
    return hipGetLastError();
}
int navisalt_qsa_batch_async(Ctx *c, const float *q, const int8_t *kv, const float *ks, const float *vs,
                             float *out, int heads, int nh, int d, int len, float scale, int b) {
    if (!c || !q || !kv || !ks || !vs || !out || heads <= 0 || nh <= 0 || heads % nh || d <= 0 ||
        d > 128 || nh > INT_MAX / d || len <= 0 || b <= 0 || b > c->capacity || heads > INT_MAX / b ||
        len > INT_MAX - b - 8)
        return -1;
    attention<<<heads * b, 256, 0, c->stream>>>(q, kv, ks, vs, out, heads, nh, d, len, scale);
    return hipGetLastError();
}
int navisalt_qsa_int8_decode_resident_async(Ctx *c, const float *q, const int8_t *kv, const float *ks,
                                            const float *vs, float *out, int heads, int nh, int d,
                                            int len, float scale) {
    return navisalt_qsa_batch_async(c, q, kv, ks, vs, out, heads, nh, d, len, scale, 1);
}
int navisalt_vec_axpy_async(Ctx *c, float *dst, const float *base, const float *x, float alpha, int n) {
    if (!c || !dst || !base || !x || n <= 0)
        return -1;
    axpy<<<(n + 255u) / 256, 256, 0, c->stream>>>(dst, base, x, alpha, n);
    return hipGetLastError();
}
int navisalt_broadcast_to_streams_async(Ctx *c, float *dst, const float *src, int n, int streams) {
    if (!c || !dst || !src || n <= 0 || streams <= 0)
        return -1;
    broadcast<<<dim3((n + 255u) / 256, streams), 256, 0, c->stream>>>(dst, src, n);
    return hipGetLastError();
}
int navisalt_prefill_gemm_f32(Ctx *c, const float *a, const float *w, float *out, int B, int K, int N) {
    if (!c || !a || !w || !out || B <= 0 || B > c->capacity || K <= 0 || N <= 0)
        return -1;
    if (B == 1) {
        gemv_f32<<<(N + 7u) / 8, 256, 0, c->stream>>>(a, w, out, K, N);
        return hipGetLastError();
    }
    const float one = 1, zero = 0;
    // Row-major W and A are K-by-N and K-by-B column-major views.
    return hipblasSgemm(c->blas, HIPBLAS_OP_T, HIPBLAS_OP_N, N, B, K, &one, w, K, a, K, &zero, out, N);
}
int navisalt_prefill_gemm_q8_0(Ctx *c, const float *a, const void *w, float *out, int B, int K, int N) {
    if (!c || !a || !w || !out || B <= 0 || B > c->capacity || K <= 0 || K % 32 || N <= 0)
        return -1;
    if (B == 1) {
        gemv<<<(N + 7u) / 8, 256, 0, c->stream>>>(a, static_cast<const Q8 *>(w), out, K, N, nullptr);
        return hipGetLastError();
    }
    prefill<<<dim3((N + 63u) / 64, (B + 63u) / 64), 256, 0, c->stream>>>(a, static_cast<const Q8 *>(w),
                                                                         out, B, K, N);
    return hipGetLastError();
}
int navisalt_moe_topk_q8_0_async(Ctx *c, const float *x, const void *g, const void *u, const void *d,
                                 const int32_t *ids, const float *weights, float *tmp, float *out,
                                 int active, int H, int I) {
    return navisalt_moe_batch_async(c, x, g, u, d, ids, weights, tmp, out, active, H, I, 1);
}
int navisalt_moe_batch_async(Ctx *c, const float *x, const void *g, const void *u, const void *d,
                             const int32_t *ids, const float *weights, float *tmp, float *out,
                             int active, int H, int I, int batch) {
    if (batch <= 0 || !c || batch > c->capacity || !x || !g || !u || !d || !ids || !weights || !tmp ||
        !out || active <= 0 || H <= 0 || I <= 0 || H % 32 || I % 32)
        return -1;
    gate_up<<<dim3(I / 8, active, batch), 256, 0, c->stream>>>(
        x, static_cast<const Q8 *>(g), static_cast<const Q8 *>(u), ids, tmp, H, I);
    int err = hipGetLastError();
    if (err)
        return err;
    reduce_down<<<dim3(H / 8, batch), 256, 0, c->stream>>>(static_cast<const Q8 *>(d), ids, weights, tmp,
                                                           out, active, H, I);
    return hipGetLastError();
}
// The synthetic trace sends every eighth row to overflow. Explicit decode
// overrides use a single row. Keep unrelated prompt activations on device.
__global__ void overflow_rows(float *x, float *rows, int h, int stride, bool add) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= h)
        return;
    auto &a = x[size_t(blockIdx.y) * stride * h + i];
    auto &b = rows[size_t(blockIdx.y) * h + i];
    if (add)
        a += b;
    else
        b = a;
}
int navisalt_overflow_rows_async(Ctx *c, float *x, float *rows, int h, int stride, int n, int add) {
    if (!c || !x || !rows || h <= 0 || stride <= 0 || n <= 0)
        return -1;
    overflow_rows<<<dim3((h + 255u) / 256, n), 256, 0, c->stream>>>(x, rows, h, stride, add);
    return hipGetLastError();
}
