#include "hip_a2_api.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <new>

struct Group {
    int q[64];
    float scale;
};
struct Workspace {
    Group act[512];
    float gu[256 * 1024], down[256 * 2048];
};
struct NavisaltHipA2Ctx {
    hipStream_t stream{};
    hipEvent_t start{}, end{};
    Workspace *w{};
};
#define TRY(expr)                                                                                            \
    do {                                                                                                     \
        auto status = (expr);                                                                                \
        if (status)                                                                                          \
            return status;                                                                                   \
    } while (0)
using Ctx = NavisaltHipA2Ctx;
void navisalt_hip_a2_destroy(Ctx *c) {
    if (!c)
        return;
    if (c->stream)
        (void)hipStreamSynchronize(c->stream);
    if (c->w)
        (void)hipFree(c->w);
    if (c->start)
        (void)hipEventDestroy(c->start);
    if (c->end)
        (void)hipEventDestroy(c->end);
    if (c->stream)
        (void)hipStreamDestroy(c->stream);
    delete c;
}
int navisalt_hip_a2_create(Ctx **out) {
    if (!out)
        return hipErrorInvalidValue;
    *out = nullptr;
    auto c = new (std::nothrow) Ctx;
    if (!c)
        return hipErrorOutOfMemory;
    auto err = hipStreamCreateWithFlags(&c->stream, hipStreamNonBlocking);
    if (!err)
        err = hipEventCreate(&c->start);
    if (!err)
        err = hipEventCreate(&c->end);
    if (!err)
        err = hipMalloc(&c->w, sizeof(Workspace));
    if (err)
        navisalt_hip_a2_destroy(c);
    else
        *out = c;
    return err;
}
int navisalt_hip_a2_sync(Ctx *c) { return c ? hipStreamSynchronize(c->stream) : hipErrorInvalidValue; }
int navisalt_hip_a2_malloc(Ctx *c, void **p, size_t n) {
    return c && p ? hipMalloc(p, n) : hipErrorInvalidValue;
}
int navisalt_hip_a2_free(Ctx *c, void *p) { return c ? hipFree(p) : hipErrorInvalidValue; }
static int copy_bytes(Ctx *c, void *d, const void *s, size_t n, hipMemcpyKind kind) {
    if (!c)
        return hipErrorInvalidValue;
    TRY(hipMemcpyAsync(d, s, n, kind, c->stream));
    return hipStreamSynchronize(c->stream);
}
int navisalt_hip_a2_h2d(Ctx *c, void *d, const void *s, size_t n) {
    return copy_bytes(c, d, s, n, hipMemcpyHostToDevice);
}
int navisalt_hip_a2_d2h(Ctx *c, void *d, const void *s, size_t n) {
    return copy_bytes(c, d, s, n, hipMemcpyDeviceToHost);
}
int navisalt_hip_a2_event_start(Ctx *c) {
    return c ? hipEventRecord(c->start, c->stream) : hipErrorInvalidValue;
}
int navisalt_hip_a2_event_elapsed_ms(Ctx *c, float *ms) {
    if (!c || !ms)
        return hipErrorInvalidValue;
    TRY(hipEventRecord(c->end, c->stream));
    TRY(hipEventSynchronize(c->end));
    return hipEventElapsedTime(ms, c->start, c->end);
}

namespace {
__device__ float sign256(uint64_t seed, int i) {
    uint64_t z = seed + (i + 1) * 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return ((z ^ (z >> 31)) & 1) ? 1.f : -1.f;
}
__device__ float silu(float x) { return x / (1.f + expf(-x)); }
enum Input { Plain, GateUp, Hidden, LowRank };
template <Input mode>
__global__ void prepare(const float *x, const float *inv, Group *out, uint64_t seed, bool rotate = true,
                        uint64_t up = 0) {
    __shared__ float buf[256];
    const int i = threadIdx.x, g = blockIdx.x, b = blockIdx.y, j = g * 256 + i;
    float v = x[j];
    if constexpr (mode == Hidden) {
        const float *p = x + b * 1024 + j;
        v = silu(p[0]) * p[512];
    }
    if constexpr (mode == LowRank)
        v = silu(v * .25f);
    if (inv)
        v *= inv[j];
    if (rotate) {
        v *= sign256(mode == GateUp && b ? up : seed, i);
#pragma unroll
        for (int h = 1; h < 32; h *= 2) {
            float peer = __shfl_xor(v, h, 32);
            v = peer + ((i & h) ? -v : v);
        }
#pragma unroll
        for (int h = 32; h < 256; h *= 2) {
            buf[i] = v;
            __syncthreads();
            v = buf[i ^ h] + ((i & h) ? -v : v);
            __syncthreads();
        }
        v *= .0625f;
    }
    float peak = fabsf(v);
    for (int h = 16; h; h /= 2)
        peak = fmaxf(peak, __shfl_xor(peak, h, 32));
    if (!(i & 31))
        buf[i / 32] = peak;
    __syncthreads();
    peak = buf[i % 8];
    for (int h = 4; h; h /= 2)
        peak = fmaxf(peak, __shfl_xor(peak, h, 32));
    Group &a = out[b * gridDim.x + g];
    if (!i)
        a.scale = peak > 1e-12f ? peak / 31.f : 1.f;
    reinterpret_cast<int8_t *>(a.q)[i] = int8_t(rintf(v * (peak > 1e-12f ? 31.f / peak : 0.f)));
}
// Scatter four nibble bits to byte LSBs. Bias each byte before flipping
// its sign bit so negative levels cannot borrow across DP4A lanes.
__device__ unsigned spread(unsigned n) { return ((n & 15) * 0x204081u) & 0x01010101u; }
template <bool eight> __device__ int dot(unsigned p, unsigned hi, int x, int sum) {
    unsigned codes = 2 * spread(p) + 4 * spread(p >> 4);
    if constexpr (eight)
        codes += 8 * spread(hi);
    unsigned w = (codes + (eight ? 0x79797979u : 0x7d7d7d7du)) ^ 0x80808080u;
    return __builtin_amdgcn_sdot4(int(w), x, sum, false);
}
__device__ float wave_sum(float v) {
    for (int h = 16; h; h /= 2)
        v += __shfl_down(v, h, 32);
    return v;
}
enum Projection { Dense, Pair, Down };
// Each wave handles four adjacent rows. Lane p reads pair p (8 columns)
// from all four rows, reusing the same two packed activation words.
template <bool eight, Projection kind>
__global__ void project(const uint8_t *m, const Group *a, float *y, int ng, size_t stride = 0,
                        const int32_t *ids = nullptr, int gate_bytes = 0) {
    const int lane = threadIdx.x % 32, r = threadIdx.x / 32 * 4, rb = blockIdx.x, b = blockIdx.y;
    if constexpr (kind != Dense)
        m += size_t(ids[b]) * stride;
    if constexpr (kind == Pair) {
        m += blockIdx.z * gate_bytes;
        a += blockIdx.z * ng;
        y += 1024 * b + 512 * blockIdx.z;
    }
    if constexpr (kind == Down) {
        m += 2 * gate_bytes;
        a += b * ng;
        y += 2048 * b;
    }
    float acc[4] = {};
    for (int g = 0; g < ng; g++) {
        const auto t = m + (size_t(rb) * ng + g) * (eight ? 1568 : 1056);
        const auto p = t + 32 + lane * 32 + r;
        unsigned lo = *reinterpret_cast<const unsigned *>(p);
        unsigned mid = *reinterpret_cast<const unsigned *>(p + 16);
        unsigned hi = eight ? *reinterpret_cast<const unsigned *>(t + 1056 + lane * 16 + r) : 0;
        int x = a[g].q[2 * lane], z = a[g].q[2 * lane + 1];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int sum = dot<eight>(lo, hi, x, 0);
            sum = dot<eight>(mid, hi >> 4, z, sum);
            float scale = __half2float(reinterpret_cast<const __half *>(t)[r + j]) * a[g].scale;
            acc[j] += float(sum) * scale;
            lo >>= 8;
            mid >>= 8;
            hi >>= 8;
        }
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
        float val = wave_sum(acc[j]);
        if (!lane)
            y[rb * 16 + r + j] = val;
    }
}
__global__ void reduce(const float *x, const float *w, float *y, int k) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float sum = 0;
    for (int b = 0; b < k; b++)
        sum += w[b] * x[b * 2048 + i];
    y[i] = sum;
}
template <bool eight>
int gemv(Ctx *c, const void *m, const float *x, float *y, int rows, int cols, uint64_t seed, int rotate) {
    if (!c || !m || !x || !y || rows <= 0 || rows % 16 || cols <= 0 || cols % 256 || cols > 16384)
        return hipErrorInvalidValue;
    prepare<Plain><<<cols / 256, 256, 0, c->stream>>>(x, nullptr, c->w->act, seed, rotate);
    TRY(hipGetLastError());
    project<eight, Dense>
        <<<rows / 16, 128, 0, c->stream>>>(static_cast<const uint8_t *>(m), c->w->act, y, cols / 256);
    return hipGetLastError();
}
__global__ void q8(const uint8_t *m, const float *x, float *y, int blocks, float factor) {
    int row = blockIdx.x, lane = threadIdx.x;
    float sum = 0;
    for (int b = 0; b < blocks; b++) {
        auto p = m + (size_t(row) * blocks + b) * 34;
        sum += __half2float(*reinterpret_cast<const __half *>(p)) * int8_t(p[2 + lane]) * x[32 * b + lane];
    }
    sum = wave_sum(sum);
    if (!lane)
        y[row] = sum * factor;
}
__global__ void mix(const float *x, const float *g, float *y) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float sum = 0;
    for (int j = i; j < 8192; j += 2048)
        sum += x[j] / (1.f + expf(-g[j]));
    y[i] = sum;
}
} // namespace
int navisalt_hip_a2_8l_gemv_async(Ctx *c, const void *m, const float *x, float *y, int rows, int cols,
                                  uint64_t seed, int rotate) {
    return gemv<true>(c, m, x, y, rows, cols, seed, rotate);
}
int navisalt_hip_a2_4l_gemv_async(Ctx *c, const void *m, const float *x, float *y, int rows, int cols,
                                  uint64_t seed, int rotate) {
    return gemv<false>(c, m, x, y, rows, cols, seed, rotate);
}
int navisalt_hip_a2_moe_topk_async(Ctx *c, const float *x, const float *inv, const float *dn,
                                   const uint8_t *m, size_t stride, int fmt, const int32_t *ids,
                                   const float *w, float *y, int k, uint64_t gate, uint64_t up,
                                   uint64_t down) {
    int bytes = fmt ? 401408 : 270336;
    if (!c || !x || !m || !ids || !w || !y || k < 1 || k > 256 || unsigned(fmt) > 1 || stride % 4 ||
        stride < size_t(2 * bytes + 401408))
        return hipErrorInvalidValue;
    auto s = c->stream;
    auto t = c->w;
    prepare<GateUp><<<dim3(8, 2), 256, 0, s>>>(x, inv, t->act, gate, true, up);
    TRY(hipGetLastError());
    dim3 grid(32, k, 2);
    if (fmt)
        project<true, Pair><<<grid, 128, 0, s>>>(m, t->act, t->gu, 8, stride, ids, bytes);
    else
        project<false, Pair><<<grid, 128, 0, s>>>(m, t->act, t->gu, 8, stride, ids, bytes);
    TRY(hipGetLastError());
    prepare<Hidden><<<dim3(2, k), 256, 0, s>>>(t->gu, dn, t->act, down);
    TRY(hipGetLastError());
    project<true, Down><<<dim3(128, k), 128, 0, s>>>(m, t->act, t->down, 2, stride, ids, bytes);
    TRY(hipGetLastError());
    reduce<<<8, 256, 0, s>>>(t->down, w, y, k);
    return hipGetLastError();
}
int navisalt_hip_a2_q8_0_gemv_async(Ctx *c, const void *m, const float *x, float *y, int rows, int cols) {
    if (!c || !m || !x || !y || rows <= 0 || cols <= 0 || cols % 32)
        return hipErrorInvalidValue;
    q8<<<rows, 32, 0, c->stream>>>(static_cast<const uint8_t *>(m), x, y, cols / 32, 1.f);
    return hipGetLastError();
}
int navisalt_hip_a2_hc_async(Ctx *c, const float *x, const void *down, const void *up, const void *inj,
                             float *y, float *inject, uint64_t sd, uint64_t su) {
    if (!c || !up || !inj || !y || !inject)
        return hipErrorInvalidValue;
    auto t = c->w;
    TRY(gemv<true>(c, down, x, t->gu, 256, 8192, sd, 1));
    q8<<<4, 32, 0, c->stream>>>(static_cast<const uint8_t *>(inj), x, inject, 256, .25f);
    TRY(hipGetLastError());
    prepare<LowRank><<<1, 256, 0, c->stream>>>(t->gu, nullptr, t->act, su);
    TRY(hipGetLastError());
    project<true, Dense><<<512, 128, 0, c->stream>>>(static_cast<const uint8_t *>(up), t->act, t->down, 1);
    TRY(hipGetLastError());
    mix<<<8, 256, 0, c->stream>>>(x, t->down, y);
    return hipGetLastError();
}
