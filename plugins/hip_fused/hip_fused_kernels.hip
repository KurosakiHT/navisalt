#include "hip_fused_api.h"
#include <climits>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <new>

using Ctx = NavisaltHipFusedCtx;
struct NavisaltHipFusedCtx {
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
        hipEventCreate(&c->stop) || hipblasCreate(&c->blas) || hipblasSetStream(c->blas, c->stream)) {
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
    if (row >= I)
        return;
    size_t off = (size_t(ids[slot]) * I + row) * (H / 32);
    float a = dot(g + off, x, H), b = dot(u + off, x, H);
    if (threadIdx.x % 32 == 0)
        tmp[size_t(slot) * I + row] = a / (1 + expf(-a)) * b;
}
__global__ void reduce_down(const Q8 *d, const int32_t *ids, const float *weights, const float *tmp,
                            float *out, int active, int H, int I) {
    int row = blockIdx.x * 8 + threadIdx.x / 32;
    if (row >= H)
        return;
    float sum = 0;
    for (int s = 0; s < active; s++)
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
int navisalt_prefill_gemm_f32(Ctx *c, const float *a, const float *w, float *out, int B, int K, int N) {
    if (!c || !a || !w || !out || B <= 0 || B > c->capacity || K <= 0 || N <= 0)
        return -1;
    const float one = 1, zero = 0;
    // Row-major W and A are K-by-N and K-by-B column-major views.
    return hipblasSgemm(c->blas, HIPBLAS_OP_T, HIPBLAS_OP_N, N, B, K, &one, w, K, a, K, &zero, out, N);
}
int navisalt_prefill_gemm_q8_0(Ctx *c, const float *a, const void *w, float *out, int B, int K, int N) {
    if (!c || !a || !w || !out || B <= 0 || B > c->capacity || K <= 0 || K % 32 || N <= 0)
        return -1;
    prefill<<<dim3((N + 63u) / 64, (B + 63u) / 64), 256, 0, c->stream>>>(a, static_cast<const Q8 *>(w),
                                                                         out, B, K, N);
    return hipGetLastError();
}
int navisalt_moe_topk_q8_0_async(Ctx *c, const float *x, const void *g, const void *u, const void *d,
                                 const int32_t *ids, const float *weights, float *tmp, float *out,
                                 int active, int H, int I) {
    if (!c || !x || !g || !u || !d || !ids || !weights || !tmp || !out || active <= 0 || H <= 0 ||
        I <= 0 || H % 32 || I % 32)
        return -1;
    gate_up<<<dim3(I / 8, active), 256, 0, c->stream>>>(x, static_cast<const Q8 *>(g),
                                                        static_cast<const Q8 *>(u), ids, tmp, H, I);
    int err = hipGetLastError();
    if (err)
        return err;
    reduce_down<<<H / 8, 256, 0, c->stream>>>(static_cast<const Q8 *>(d), ids, weights, tmp, out, active,
                                              H, I);
    return hipGetLastError();
}
