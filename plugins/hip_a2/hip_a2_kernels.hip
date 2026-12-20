#include "hip_a2_api.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <new>

struct Group {
    int q[64];
    float scale;
};
static_assert(NAVISALT_A2_BATCH * 9 <= 256);
struct Workspace {
    Group act[512];
    int ids[256];
    float prob[NAVISALT_A2_BATCH * 9];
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
int navisalt_hip_a2_sync(Ctx *c) {
    return c ? hipStreamSynchronize(c->stream) : hipErrorInvalidValue;
}
int navisalt_hip_a2_malloc(Ctx *c, void **p, size_t n) {
    return c && p ? hipMalloc(p, n) : hipErrorInvalidValue;
}
int navisalt_hip_a2_free(Ctx *c, void *p) {
    return c ? hipFree(p) : hipErrorInvalidValue;
}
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
__device__ float silu(float x) {
    return x / (1.f + expf(-x));
}
enum Input { Plain, GateUp, Hidden, LowRank, Batch, Routed };
template <Input mode>
__global__ void prepare(const float *x, const float *inv, Group *out, uint64_t seed, bool rotate = true,
                        uint64_t up = 0, const float *shared_dn = nullptr) {
    __shared__ float buf[256];
    const int i = threadIdx.x, g = blockIdx.x, b = blockIdx.y, j = g * 256 + i;
    if constexpr (mode == Batch)
        x += b * gridDim.x * 256;
    if constexpr (mode == Routed) {
        if (b % 9 == 8) {
            inv = shared_dn;
            seed--;
        }
    }
    float v = x[j];
    if constexpr (mode == Hidden || mode == Routed) {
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
__device__ unsigned spread(unsigned n) {
    return ((n & 15) * 0x204081u) & 0x01010101u;
}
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
template <bool eight, Projection kind, bool routed = false>
__global__ void project(const uint8_t *m, const Group *a, float *y, int ng, size_t stride = 0,
                        const int32_t *ids = nullptr, int gate_bytes = 0, A2Experts e = {}) {
    const int lane = threadIdx.x % 32, r = threadIdx.x / 32 * 4, rb = blockIdx.x;
    int b = blockIdx.y;
    // Routed tokens have nine contiguous slots. Hybrid layers need a separate
    // 8L shared gate/up grid, but all nine slots use the same 8L down kernel.
    if constexpr (routed && kind == Pair) {
        if (!e.fmt)
            b = eight ? b * 9 + 8 : b + b / 8;
    }
    if constexpr (routed) {
        int id = ids[b];
        if (id < 0) {
            m = e.shared;
            gate_bytes = 401408;
        } else {
            m = id < e.resident ? e.hot + size_t(id) * stride : e.cold + size_t(id - e.resident) * stride;
        }
    } else if constexpr (kind != Dense)
        m += size_t(ids[b]) * stride;
    else {
        a += b * ng;
        y += b * gridDim.x * 16;
    }
    if constexpr (kind == Pair) {
        m += blockIdx.z * gate_bytes;
        a += (routed ? b / 9 : blockIdx.z) * ng;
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
#pragma unroll 4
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

void *navisalt_a2_stream(Ctx *c) {
    return c ? c->stream : nullptr;
}
namespace {
constexpr int D = 2048, H = 8192;
__device__ float sigmoid(float x) {
    return 1.f / (1.f + expf(-x));
}
template <bool peak = false> __device__ float block_reduce(float v) {
    __shared__ float buf[32];
    int i = threadIdx.x;
    for (int d = 16; d; d /= 2) {
        float x = __shfl_xor(v, d, 32);
        v = peak ? fmaxf(x, v) : x + v;
    }
    if (!(i % 32))
        buf[i / 32] = v;
    __syncthreads();
    v = buf[i % (blockDim.x / 32)];
    __syncthreads();
    for (int d = blockDim.x / 64; d; d /= 2) {
        float x = __shfl_xor(v, d, 32);
        v = peak ? fmaxf(x, v) : x + v;
    }
    return v;
}
__global__ void normalize(const float *x, const float *w, float *y, float eps) {
    int i = threadIdx.x + blockIdx.x * D + blockIdx.y * H;
    float sum = 0;
    for (int j = 0; j < D; j += 256)
        sum += x[i + j] * x[i + j];
    float scale = rsqrtf(block_reduce(sum) / D + eps);
    for (int j = 0; j < D; j += 256)
        y[i + j] = x[i + j] * scale * w[(i + j) % H];
}
// Split long Q8 rows over several waves to saturate the device even at rank 256.
template <int cols, int nt, bool low = false>
__global__ void rows_q8(const uint8_t *w, const float *x, float *y, float *inj = nullptr) {
    int r = blockIdx.x, b = blockIdx.y, i = threadIdx.x;
    w += r * (cols / 32 * 34);
    x += b * cols;
    float sum = 0;
#pragma unroll 4
    for (int j = i; j < cols; j += nt) {
        auto p = w + (j / 32) * 34;
        sum += __half2float(*reinterpret_cast<const __half *>(p)) * int8_t(p[2 + j % 32]) * x[j];
    }
    if constexpr (nt == 32)
        sum = wave_sum(sum);
    else
        sum = block_reduce(sum);
    if (!i) {
        if constexpr (low) {
            if (r < 256)
                y[b * 256 + r] = silu(sum * .25f);
            else
                inj[b * 4 + r - 256] = 2 * sigmoid(sum * .25f);
        } else
            y[b * gridDim.x + r] = sum;
    }
}
__global__ void hc_gate(const float *x, const float *g, float *y) {
    int i = blockIdx.x * 256 + threadIdx.x, b = blockIdx.y;
    float sum = 0;
    for (int j = b * H + i; j < (b + 1) * H; j += D)
        sum += x[j] * sigmoid(g[j]);
    y[b * D + i] = .25f * sum;
}
template <bool moe>
__global__ void add_output(float *res, const float *x, const float *inj, const float *prob) {
    int i = blockIdx.x * 256 + threadIdx.x, b = blockIdx.y;
    float v = 0;
    if constexpr (moe) {
        for (int j = b * 9; j < b * 9 + 9; j++)
            v += prob[j] * x[j * D + i];
    } else
        v = x[b * D + i];
    for (int j = 0; j < 4; j++)
        res[b * H + j * D + i] += inj[b * 4 + j] * v;
}
__global__ void route(A2Experts e, const float *x, const float *scores, int *ids, float *prob) {
    __shared__ int winner[8];
    __shared__ float best[8];
    int i = threadIdx.x, b = blockIdx.x;
    float v = scores[b * 256 + i], gate = 0;
    for (int j = i; j < D; j += 256)
        gate += x[b * D + j] * e.gate[j];
    gate = block_reduce(gate);
    ids += 9 * b;
    prob += 9 * b;
    for (int j = 0; j < 8; j++) {
        float high = block_reduce<true>(v);
        int id = v == high ? i : 256;
        for (int d = 16; d; d /= 2)
            id = min(id, __shfl_xor(id, d, 32));
        if (!(i % 32))
            winner[i / 32] = id;
        __syncthreads();
        id = winner[i % 8];
        for (int d = 4; d; d /= 2)
            id = min(id, __shfl_xor(id, d, 32));
        if (!i) {
            ids[j] = e.rank[min(id, 255)];
            best[j] = high;
        }
        if (i == id)
            v = -INFINITY;
    }
    __syncthreads();
    // Renormalizing the selected softmax cancels the 256-expert denominator.
    if (i < 8) {
        float p = expf(best[i] - best[0]), mass = p;
        for (int d = 4; d; d /= 2)
            mass += __shfl_xor(mass, d, 8);
        prob[i] = p / mass;
    }
    if (!i) {
        ids[8] = -1;
        prob[8] = sigmoid(gate);
    }
}
} // namespace
int navisalt_a2_mix(Ctx *c, A2Mixer h, const float *res, float *x, float *inj, float eps, int n) {
    if (!c || n < 1 || n > NAVISALT_A2_BATCH)
        return hipErrorInvalidValue;
    auto s = c->stream;
    auto w = c->w;
    normalize<<<dim3(4, n), 256, 0, s>>>(res, h.weight, w->gu, eps);
    rows_q8<H, 256, true><<<dim3(inj ? 260 : 256, n), 256, 0, s>>>(h.down, w->gu, w->down, inj);
    auto gate = w->down + 256 * n;
    rows_q8<256, 32><<<dim3(H, n), 32, 0, s>>>(h.up, w->down, gate);
    hc_gate<<<dim3(8, n), 256, 0, s>>>(w->gu, gate, x);
    return hipGetLastError();
}
int navisalt_a2_combine(Ctx *c, float *res, const float *x, const float *inj, int n) {
    if (!c || n < 1 || n > NAVISALT_A2_BATCH)
        return hipErrorInvalidValue;
    add_output<false><<<dim3(8, n), 256, 0, c->stream>>>(res, x, inj, nullptr);
    return hipGetLastError();
}
int navisalt_a2_dense(Ctx *c, const uint8_t *m, const float *x, float *y, int rows, int cols,
                      const float *inv, uint64_t seed, int n) {
    if (!c || n < 1 || n > NAVISALT_A2_BATCH || rows <= 0 || rows % 16 || cols <= 0 || cols % 256 ||
        cols > 8192)
        return hipErrorInvalidValue;
    prepare<Batch><<<dim3(cols / 256, n), 256, 0, c->stream>>>(x, inv, c->w->act, seed);
    project<true, Dense><<<dim3(rows / 16, n), 128, 0, c->stream>>>(m, c->w->act, y, cols / 256);
    return hipGetLastError();
}
int navisalt_a2_moe(Ctx *c, A2Experts e, const float *x, float *res, const float *inj, uint64_t seed, int n) {
    if (!c || n < 1 || n > NAVISALT_A2_BATCH || unsigned(e.fmt) > 1 || unsigned(e.resident) > 256)
        return hipErrorInvalidValue;
    auto s = c->stream;
    auto w = c->w;
    rows_q8<D, 256><<<dim3(256, n), 256, 0, s>>>(e.router, x, w->gu);
    route<<<n, 256, 0, s>>>(e, x, w->gu, w->ids, w->prob);
    prepare<Batch><<<dim3(8, n), 256, 0, s>>>(x, e.inv, w->act, seed);
    int bytes = e.fmt ? 401408 : 270336;
    if (!e.fmt)
        project<false, Pair, true>
            <<<dim3(32, n * 8, 2), 128, 0, s>>>(e.hot, w->act, w->gu, 8, e.stride, w->ids, bytes, e);
    project<true, Pair, true>
        <<<dim3(32, e.fmt ? n * 9 : n, 2), 128, 0, s>>>(e.hot, w->act, w->gu, 8, e.stride, w->ids, bytes, e);
    prepare<Routed>
        <<<dim3(2, n * 9), 256, 0, s>>>(w->gu, e.expert_dn, w->act, seed + 2, true, 0, e.shared_dn);
    project<true, Down, true>
        <<<dim3(128, n * 9), 128, 0, s>>>(e.hot, w->act, w->down, 2, e.stride, w->ids, bytes, e);
    add_output<true><<<dim3(8, n), 256, 0, s>>>(res, w->down, inj, w->prob);
    return hipGetLastError();
}

namespace {
__global__ void convolution(A2Delta l, float *p, float eps, int n) {
    int i = blockIdx.x * 128 + threadIdx.x;
    float a = l.conv[i], b = l.conv[H + i], c = l.conv[2 * H + i];
    float4 f = reinterpret_cast<const float4 *>(l.filter)[i];
    for (int j = 0; j < n; j++, p += 12288) {
        float d = p[i], v = silu(a * f.x + b * f.y + c * f.z + d * f.w);
        a = b;
        b = c;
        c = d;
        if (l.saved_conv && j + 1 < n) {
            auto dst = l.saved_conv + j * 3 * H + i;
            dst[0] = a;
            dst[H] = b;
            dst[2 * H] = c;
        }
        if (i < 4096)
            v *= rsqrtf(block_reduce(v * v) + eps) * (i < D ? .08838834764831845f : 1.f);
        p[i] = v;
    }
    l.conv[i] = a;
    l.conv[H + i] = b;
    l.conv[2 * H + i] = c;
}
// One wave per value channel. Keep the row across prompt tokens, rounding
// to FP16 between updates just as when decoding one token at a time.
__global__ void recurrence(A2Delta l, const float *p, const float *ba, float *out, int n) {
    int lane = threadIdx.x % 32, r = blockIdx.x * 4 + threadIdx.x / 32, h = r / 128;
    auto state = reinterpret_cast<__half *>(l.state) + 128 * r + lane;
    float row[4];
    for (int i = 0; i < 4; i++)
        row[i] = __half2float(state[i * 32]);
    for (int b = 0; b < n; b++, p += 12288, ba += 64) {
        auto q = p + (h % 16) * 128 + lane, k = q + D;
        float alpha = ba[32 + h] + l.bias[h];
        float decay = expf(l.a[h] * (alpha > 20 ? alpha : log1pf(expf(alpha))));
        float sum = 0;
        for (int j = 0; j < 4; j++) {
            row[j] *= decay;
            sum += row[j] * k[j * 32];
        }
        float update = sigmoid(ba[h]) * (p[4096 + r] - __shfl(wave_sum(sum), 0, 32));
        sum = 0;
        for (int j = 0; j < 4; j++) {
            float next = fmaf(update, k[j * 32], row[j]);
            sum += next * q[j * 32];
            row[j] = __half2float(__float2half(next));
            if (l.saved_state && b + 1 < n)
                reinterpret_cast<__half *>(l.saved_state)[b * 524288 + 128 * r + lane + j * 32] =
                    __float2half(next);
        }
        sum = wave_sum(sum);
        if (!lane)
            out[b * 4096 + r] = sum;
    }
    for (int j = 0; j < 4; j++)
        state[j * 32] = __float2half(row[j]);
}
__global__ void delta_gate(const float *w, const float *p, float *out, float eps) {
    int i = blockIdx.x * 128 + threadIdx.x, b = blockIdx.y;
    float x = out[b * 4096 + i];
    out[b * 4096 + i] =
        x * rsqrtf(block_reduce(x * x) / 128 + eps) * w[threadIdx.x] * sigmoid(p[b * 12288 + H + i]);
}
__global__ void kv_pack(A2KV *kv, const float *w, float *p, float eps, float theta, int pos) {
    int i = threadIdx.x, b = blockIdx.y, h = blockIdx.x;
    float *k = p + b * 9216 + H + h * 256;
    float x = k[i], v = k[512 + i];
    x = x * rsqrtf(block_reduce(x * x) / 256 + eps) * w[i];
    k[i] = x;
    __syncthreads();
    if (i < 64) {
        float a = (pos + b) * powf(theta, -float(i % 32) / 32);
        x = x * cosf(a) + (i < 32 ? -1 : 1) * k[i ^ 32] * sinf(a);
    }
    float ks = __half2float(__float2half(block_reduce<true>(fabsf(x)) / 127));
    float vs = __half2float(__float2half(block_reduce<true>(fabsf(v)) / 127));
    auto &slot = kv[pos + b];
    if (!i) {
        slot.ks[h] = ks;
        slot.vs[h] = vs;
    }
    slot.k[h * 256 + i] = ks ? fmaxf(-127.f, fminf(127.f, rintf(x * (1.f / ks)))) : 0;
    slot.v[h * 256 + i] = vs ? fmaxf(-127.f, fminf(127.f, rintf(v * (1.f / vs)))) : 0;
}

// A verify batch can overwrite up to four rejected raw keys. A 32-slot
// ring also holds the preceding incomplete block throughout a 16-row launch.
__global__ void index_project(A2Index idx, const float *mixed, int pos) {
    int b = blockIdx.y, r = blockIdx.x, i = threadIdx.x;
    bool key = r < 128;
    if (!key && pos + b < 2048)
        return;
    auto row = key ? idx.k + r * D : idx.q + (r - 128) * D;
    float sum = 0;
    for (int j = i; j < D; j += 256)
        sum += __uint_as_float(unsigned(row[j]) << 16) * mixed[b * D + j];
    sum = block_reduce(sum);
    if (!i) {
        if (key)
            idx.raw[((pos + b) % 32) * 128 + r] = sum;
        else
            idx.query[b * 512 + r - 128] = sum;
    }
}
__global__ void index_norm(A2Index idx, float eps, float theta, int pos) {
    int b = blockIdx.y, h = blockIdx.x, i = threadIdx.x, t = pos + b;
    bool key = h == 4;
    if (key ? t % 4 != 3 : t < 2048)
        return;
    float x = 0;
    if (key) {
        t -= 3;
        for (int j = 0; j < 4; j++)
            x += idx.raw[((t + j) % 32) * 128 + i] * .25f;
    } else
        x = idx.query[b * 512 + h * 128 + i];
    x = x * rsqrtf(block_reduce(x * x) / 128 + eps) * (key ? idx.kn : idx.qn)[i];
    __shared__ float v[128];
    v[i] = x;
    __syncthreads();
    if (i < 64) {
        float a = t * powf(theta, -float(i % 32) / 32);
        x = x * cosf(a) + (i < 32 ? -1 : 1) * v[i ^ 32] * sinf(a);
    }
    if (key)
        reinterpret_cast<__half *>(idx.pool)[t / 4 * 128 + i] = __float2half(x);
    else
        idx.query[b * 512 + h * 128 + i] = x;
}
__global__ void index_score(A2Index idx, int pos) {
    int b = blockIdx.y, i = threadIdx.x % 32, j = blockIdx.x * 8 + threadIdx.x / 32;
    if (pos + b < 2048 || j >= (pos + b + 1) / 4)
        return;
    auto k = reinterpret_cast<const __half *>(idx.pool) + j * 128;
    float score = 0;
    for (int h = 0; h < 4; h++) {
        float sum = 0;
        for (int d = i; d < 128; d += 32)
            sum += idx.query[b * 512 + h * 128 + d] * __half2float(k[d]);
        score += fmaxf(0.f, wave_sum(sum));
    }
    if (!i)
        idx.scores[b * idx.blocks + j] = score;
}
// Positive IEEE floats have unsigned integer order. Find the 512th
// score by radix selection, then compact in time order, breaking ties
// by earliest block. Only completed blocks participate.
__global__ void index_select(A2Index idx, int pos) {
    int b = blockIdx.x, n = (pos + b + 1) / 4, i = threadIdx.x;
    if (pos + b < 2048)
        return;
    auto scores = idx.scores + b * idx.blocks;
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
            idx.selected[b * 512 + offset + __popc(mask & lower)] = 4 * j;
        offset += __popc(mask);
    }
}
template <bool indexed>
__global__ void attention(const A2KV *kv, const float *w, const float *p, float *out, float eps, float theta,
                          int pos, const int *selected) {
    __shared__ float q[256], scores[indexed ? 2051 : 2048];
    int i = threadIdx.x, b = blockIdx.y, h = blockIdx.x, g = h / 8, count = pos + b + 1;
    bool sparse = indexed && count > 2048;
    int tail = count / 4 * 4;
    __shared__ int blocks[indexed ? 512 : 1];
    if (sparse) {
        count = 2048 + count % 4;
        blocks[i] = selected[b * 512 + i];
        blocks[i + 256] = selected[b * 512 + i + 256];
        __syncthreads();
    }
    auto slot = [&](int j) { return !sparse ? j : j < 2048 ? blocks[j / 4] + j % 4 : tail + j - 2048; };
    p += b * 9216 + h * 512;
    float x = p[i];
    x = x * rsqrtf(block_reduce(x * x) / 256 + eps) * w[i];
    q[i] = x;
    __syncthreads();
    if (i < 64) {
        float a = (pos + b) * powf(theta, -float(i % 32) / 32);
        x = x * cosf(a) + (i < 32 ? -1 : 1) * q[i ^ 32] * sinf(a);
    }
    __syncthreads();
    if (sparse) {
        float peak = block_reduce<true>(fabsf(x));
        if (peak > 1e-12f)
            x = rintf(x * (127.f / peak)) * (peak / 127.f);
    }
    q[i] = x;
    __syncthreads();
    for (int j = i / 32; j < count; j += 8) {
        float dot = 0;
        for (int d = i % 32; d < 256; d += 32)
            dot += q[d] * kv[slot(j)].k[g * 256 + d];
        dot = wave_sum(dot);
        if (!(i % 32))
            scores[j] = dot * kv[slot(j)].ks[g] / 16;
    }
    __syncthreads();
    float peak = -INFINITY, mass = 0;
    for (int j = i; j < count; j += 256)
        peak = fmaxf(peak, scores[j]);
    peak = block_reduce<true>(peak);
    for (int j = i; j < count; j += 256)
        mass += scores[j] = expf(scores[j] - peak);
    mass = block_reduce(mass);
    for (int j = i; j < count; j += 256)
        scores[j] = scores[j] / mass * kv[slot(j)].vs[g];
    __syncthreads();
    float y = 0;
    // Fetch multiple scattered micro-blocks before accumulating the
    // values in causal order. Preserve the single-token reduction order.
    int j = 0;
    if (sparse) {
        for (; j < 2048; j += 16) {
#pragma unroll
            for (int k = 0; k < 16; k++)
                y += scores[j + k] * kv[blocks[(j + k) / 4] + k % 4].v[g * 256 + i];
        }
    }
    for (; j < count; j++)
        y += scores[j] * kv[slot(j)].v[g * 256 + i];
    out[b * 4096 + h * 256 + i] = y * sigmoid(p[256 + i]);
}
__global__ void ple_gate(A2Ple l, float *res, float *k, const float *v, float eps, int pos, int n) {
    int i = threadIdx.x, c = blockIdx.x * D;
    for (int b = 0; b < n; b++) {
        auto q = res + b * H + c;
        auto key = k + b * H + c;
        float kk = 0, qq = 0;
        for (int j = i; j < D; j += 256) {
            kk += key[j] * key[j];
            qq += q[j] * q[j];
        }
        float sk = rsqrtf(block_reduce(kk) / D + eps), sq = rsqrtf(block_reduce(qq) / D + eps);
        float dot = 0;
        for (int j = i; j < D; j += 256)
            dot += (key[j] * sk * l.kn[c + j]) * (q[j] * sq * l.qn[c + j]);
        float s = block_reduce(dot) * .02209708691207961f;
        float gate = sigmoid(s == 0 ? 0 : copysignf(sqrtf(fmaxf(fabsf(s), 1e-6f)), s));
        float sum = 0;
        for (int j = i; j < D; j += 256) {
            float a = v[b * D + j] * gate;
            sum += a * a;
        }
        float scale = rsqrtf(block_reduce(sum) / D + eps);
        for (int j = i; j < D; j += 256) {
            float a = v[b * D + j] * gate, z = a * scale * l.cn[c + j];
            auto w = l.filter + 4 * (c + j);
            auto hist = l.history + c + j;
            float val = z * w[3];
            for (int t = 0; t < 3; t++)
                val += hist[((pos + b + 3 * t) % 9) * H] * w[t];
            hist[((pos + b) % 9) * H] = z;
            q[j] += a + silu(val);
        }
    }
}
template <bool final> __global__ void best_token(const float *x, int *partial, int *token) {
    int i = threadIdx.x, b = blockIdx.x;
    int id = final ? partial[i] : b * 256 + i;
    float best = x[id];
    if constexpr (!final) {
        for (int j = id + 65536; j < 248320; j += 65536)
            if (x[j] > best) {
                best = x[j];
                id = j;
            }
    }
    float peak = block_reduce<true>(best);
    __shared__ int winner;
    if (!i)
        winner = 248320;
    __syncthreads();
    if (best == peak)
        atomicMin(&winner, id);
    __syncthreads();
    if (!i) {
        if constexpr (final)
            *token = isfinite(peak) ? winner : -1;
        else
            partial[b] = winner < 248320 ? winner : b * 256;
    }
}
} // namespace
int navisalt_a2_delta(Ctx *c, A2Delta l, const float *mixed, float *p, float *out, float eps, int n) {
    if (!c || n < 1 || n > NAVISALT_A2_BATCH)
        return hipErrorInvalidValue;
    auto s = c->stream;
    rows_q8<D, 256><<<dim3(64, n), 256, 0, s>>>(l.ba, mixed, c->w->gu);
    convolution<<<64, 128, 0, s>>>(l, p, eps, n);
    recurrence<<<1024, 128, 0, s>>>(l, p, c->w->gu, out, n);
    delta_gate<<<dim3(32, n), 128, 0, s>>>(l.norm, p, out, eps);
    return hipGetLastError();
}
int navisalt_a2_attention(Ctx *c, A2KV *kv, const float *qn, const float *kn, float *p, float *out, float eps,
                          float theta, int pos, int n) {
    if (!c || n < 1 || n > NAVISALT_A2_BATCH || pos < 0 || pos > 2048 - n)
        return hipErrorInvalidValue;
    kv_pack<<<dim3(2, n), 256, 0, c->stream>>>(kv, kn, p, eps, theta, pos);
    attention<false><<<dim3(16, n), 256, 0, c->stream>>>(kv, qn, p, out, eps, theta, pos, nullptr);
    return hipGetLastError();
}
int navisalt_a2_ple(Ctx *c, A2Ple l, const float *emb, float *res, float eps, int pos, int n) {
    if (!c || n < 1 || n > NAVISALT_A2_BATCH)
        return hipErrorInvalidValue;
    auto w = c->w;
    rows_q8<D, 32><<<dim3(H, n), 32, 0, c->stream>>>(l.key, emb, w->gu);
    rows_q8<D, 32><<<dim3(D, n), 32, 0, c->stream>>>(l.value, emb, w->down);
    ple_gate<<<4, 256, 0, c->stream>>>(l, res, w->gu, w->down, eps, pos, n);
    return hipGetLastError();
}
int navisalt_a2_argmax(Ctx *c, const float *scores, int *token) {
    if (!c || !scores || !token)
        return hipErrorInvalidValue;
    best_token<false><<<256, 256, 0, c->stream>>>(scores, c->w->ids, token);
    best_token<true><<<1, 256, 0, c->stream>>>(scores, c->w->ids, token);
    return hipGetLastError();
}

int navisalt_a2_indexed_attention(Ctx *c, A2Index idx, const float *mixed, A2KV *kv, const float *qn,
                                  const float *kn, float *p, float *out, float eps, float theta, int pos,
                                  int n) {
    if (!c || n < 1 || n > NAVISALT_A2_BATCH || pos < 0 || pos + n > idx.blocks * 4)
        return hipErrorInvalidValue;
    auto s = c->stream;
    index_project<<<dim3(pos + n > 2048 ? 640 : 128, n), 256, 0, s>>>(idx, mixed, pos);
    index_norm<<<dim3(5, n), 128, 0, s>>>(idx, eps, theta, pos);
    if (pos + n <= 2048)
        return navisalt_a2_attention(c, kv, qn, kn, p, out, eps, theta, pos, n);
    index_score<<<dim3((pos + n + 31) / 32, n), 256, 0, s>>>(idx, pos);
    index_select<<<n, 256, 0, s>>>(idx, pos);
    kv_pack<<<dim3(2, n), 256, 0, s>>>(kv, kn, p, eps, theta, pos);
    attention<true><<<dim3(16, n), 256, 0, s>>>(kv, qn, p, out, eps, theta, pos, idx.selected);
    return hipGetLastError();
}
