#include "hip_a2_api.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <new>

struct Group {
    int q[64];
    float scale;
};
static_assert(NAVISALT_A2_BATCH * 9 <= 256);
constexpr int A2Scores = 2051;
// Routing picks distinct experts per token, so each rank has at most one
// physical slot per token (including the gap for each shared expert).
struct ExpertGroups {
    int count, ids[NAVISALT_A2_BATCH * 8];
    int sizes[256];
    uint8_t slots[256][NAVISALT_A2_BATCH];
};
struct Workspace {
    Group act[512];
    int ids[256];
    float prob[NAVISALT_A2_BATCH * 9];
    // Verification needs one contiguous logits array after the last layer.
    // Earlier kernels use disjoint slices of that same array.
    static constexpr size_t DownOffset = 256 * 1024;
    static constexpr size_t ScoresOffset = DownOffset + 256 * 2048;
    static constexpr size_t QueryOffset = ScoresOffset + NAVISALT_A2_BATCH * 16 * A2Scores;
    static constexpr size_t Capacity = QueryOffset + NAVISALT_A2_BATCH * 16 * 256;
    float gu[Capacity];
    ExpertGroups groups;
    float *down() { return gu + DownOffset; }
    float *sparse() { return gu + ScoresOffset; }
    float *sparse_q() { return gu + QueryOffset; }
};
struct TopKWorkspace {
    float vals[256 * 64];
    int32_t ids[256 * 64];
};
static_assert(sizeof(A2KV) == 808);
constexpr int kMaxStagingBlocks = 4096;
constexpr int kTailBase = 4 * kMaxStagingBlocks;
struct KvStage {
    A2KV slots[kTailBase + NAVISALT_A2_BATCH];
    int unique_blocks[kMaxStagingBlocks];
    int remapped_selected[NAVISALT_A2_BATCH * 512];
    int tails[NAVISALT_A2_BATCH];
    int count;
};
struct NavisaltHipA2Ctx {
    KvStage *stage{};
    bool stage_attempted{};
    hipStream_t stream{};
    hipEvent_t start{}, end{};
    Workspace *w{};
    TopKWorkspace *topk{};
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
    if (c->stage)
        (void)hipFree(c->stage);
    if (c->topk)
        (void)hipFree(c->topk);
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
    if (!err)
        err = hipMalloc(&c->topk, sizeof(TopKWorkspace));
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
__device__ int decode_w_8l(unsigned p, unsigned hi) {
    unsigned codes = 2 * spread(p) + 4 * spread(p >> 4) + 8 * spread(hi);
    return int((codes + 0x79797979u) ^ 0x80808080u);
}
__device__ int decode_w_4l(unsigned p) {
    unsigned codes = 2 * spread(p) + 4 * spread(p >> 4);
    return int((codes + 0x7d7d7d7du) ^ 0x80808080u);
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
    constexpr int kTileBytes = eight ? 1568 : 1056;
    __shared__ __align__(16) uint8_t cold_tile[kTileBytes];
    const int lane = threadIdx.x % 32, r = threadIdx.x / 32 * 4, rb = blockIdx.x;
    int b = blockIdx.y;
    bool cold = false;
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
            cold = id >= e.resident;
            m = cold ? e.cold + size_t(id - e.resident) * stride : e.hot + size_t(id) * stride;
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
        const uint8_t *t = m + (size_t(rb) * ng + g) * kTileBytes;
        if (cold) {
            // Cold experts live in mapped host RAM. Fetch each contiguous tile
            // with full-width coalesced loads instead of scattered lane reads.
            constexpr int vectors = kTileBytes / 16;
            auto dst = reinterpret_cast<uint4 *>(cold_tile);
            auto src = reinterpret_cast<const uint4 *>(t);
            for (int i = threadIdx.x; i < vectors; i += blockDim.x)
                dst[i] = src[i];
            __syncthreads();
            t = cold_tile;
        }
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
        if (cold)
            __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
        float val = wave_sum(acc[j]);
        if (!lane)
            y[rb * 16 + r + j] = val;
    }
}
template <int N>
__global__ void project_dense_batch(const uint8_t *m, const Group *a, float *y, int ng) {
    constexpr int kTileBytes = 1568;
    const int lane = threadIdx.x % 32, r = threadIdx.x / 32 * 4, rb = blockIdx.x;
    const size_t rows = size_t(gridDim.x) * 16;
    float acc[N][4] = {};
    for (int g = 0; g < ng; g++) {
        const uint8_t *t = m + (size_t(rb) * ng + g) * kTileBytes;
        const auto p = t + 32 + lane * 32 + r;
        unsigned lo = *reinterpret_cast<const unsigned *>(p);
        unsigned mid = *reinterpret_cast<const unsigned *>(p + 16);
        unsigned hi = *reinterpret_cast<const unsigned *>(t + 1056 + lane * 16 + r);
        float ws[4];
#pragma unroll
        for (int j = 0; j < 4; j++)
            ws[j] = __half2float(reinterpret_cast<const __half *>(t)[r + j]);
        int x[N], z[N];
        float as[N];
#pragma unroll
        for (int k = 0; k < N; k++) {
            const Group &ag = a[k * ng + g];
            x[k] = ag.q[2 * lane];
            z[k] = ag.q[2 * lane + 1];
            as[k] = ag.scale;
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int w_lo = decode_w_8l(lo, hi);
            int w_mid = decode_w_8l(mid, hi >> 4);
#pragma unroll
            for (int k = 0; k < N; k++) {
                int sum = __builtin_amdgcn_sdot4(w_lo, x[k], 0, false);
                sum = __builtin_amdgcn_sdot4(w_mid, z[k], sum, false);
                acc[k][j] += float(sum) * (ws[j] * as[k]);
            }
            lo >>= 8;
            mid >>= 8;
            hi >>= 8;
        }
    }
#pragma unroll
    for (int k = 0; k < N; k++) {
        float *yk = y + size_t(k) * rows + rb * 16 + r;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float val = wave_sum(acc[k][j]);
            if (!lane)
                yk[j] = val;
        }
    }
}
template <Projection kind, int N>
__global__ void project_shared_batch(const uint8_t *m, const Group *a, float *y) {
    constexpr int kTileBytes = 1568;
    constexpr int ng = kind == Pair ? 8 : 2;
    constexpr size_t a_stride = kind == Pair ? 8 : 18;
    constexpr size_t y_stride = kind == Pair ? 9 * 1024 : 9 * 2048;
    const int lane = threadIdx.x % 32, r = threadIdx.x / 32 * 4, rb = blockIdx.x;
    if constexpr (kind == Pair) {
        m += size_t(blockIdx.z) * 401408;
        y += size_t(blockIdx.z) * 512;
    } else {
        m += 2 * 401408;
    }
    float acc[N][4] = {};
    for (int g = 0; g < ng; g++) {
        const uint8_t *t = m + (size_t(rb) * ng + g) * kTileBytes;
        const auto p = t + 32 + lane * 32 + r;
        unsigned lo = *reinterpret_cast<const unsigned *>(p);
        unsigned mid = *reinterpret_cast<const unsigned *>(p + 16);
        unsigned hi = *reinterpret_cast<const unsigned *>(t + 1056 + lane * 16 + r);
        float ws[4];
#pragma unroll
        for (int j = 0; j < 4; j++)
            ws[j] = __half2float(reinterpret_cast<const __half *>(t)[r + j]);
        int x[N], z[N];
        float as[N];
#pragma unroll
        for (int k = 0; k < N; k++) {
            const Group &ag = a[size_t(k) * a_stride + g];
            x[k] = ag.q[2 * lane];
            z[k] = ag.q[2 * lane + 1];
            as[k] = ag.scale;
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int w_lo = decode_w_8l(lo, hi);
            int w_mid = decode_w_8l(mid, hi >> 4);
#pragma unroll
            for (int k = 0; k < N; k++) {
                int sum = __builtin_amdgcn_sdot4(w_lo, x[k], 0, false);
                sum = __builtin_amdgcn_sdot4(w_mid, z[k], sum, false);
                acc[k][j] += float(sum) * (ws[j] * as[k]);
            }
            lo >>= 8;
            mid >>= 8;
            hi >>= 8;
        }
    }
#pragma unroll
    for (int k = 0; k < N; k++) {
        float *yk = y + size_t(k) * y_stride + rb * 16 + r;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float val = wave_sum(acc[k][j]);
            if (!lane)
                yk[j] = val;
        }
    }
}
template <Projection kind, bool eight, int N>
__global__ void routed_batch(const Group *a, float *y, size_t stride, const int32_t *ids,
                             int gate_bytes, A2Experts e) {
    constexpr int ng = kind == Pair ? 8 : 2;
    constexpr int kTileBytes = eight ? 1568 : 1056;
    __shared__ __align__(16) uint8_t cold_tile[kTileBytes];
    const int lane = threadIdx.x % 32, r = threadIdx.x / 32 * 4, rb = blockIdx.x;
    const int occ = blockIdx.y, t0 = occ / 8;
    const int id = ids[t0 * 9 + occ % 8];
    int slots[N];
    int first = N;
#pragma unroll
    for (int k = 0; k < N; k++) {
        const int32_t *row = ids + k * 9;
        int found = -1;
#pragma unroll
        for (int s = 0; s < 8; s++)
            if (row[s] == id)
                found = s;
        slots[k] = found;
        if (found >= 0 && first == N)
            first = k;
    }
    // Only the earliest token-slot that selected an expert computes it; the
    // block reuses each weight tile across all tokens that picked that expert.
    if (first != t0)
        return;
    const bool cold = id >= e.resident;
    const uint8_t *base = cold ? e.cold + size_t(id - e.resident) * stride : e.hot + size_t(id) * stride;
    if constexpr (kind == Pair)
        base += size_t(blockIdx.z) * gate_bytes;
    else
        base += 2 * gate_bytes;
    float acc[N][4] = {};
    for (int g = 0; g < ng; g++) {
        const uint8_t *t = base + (size_t(rb) * ng + g) * kTileBytes;
        if (cold) {
            constexpr int vectors = kTileBytes / 16;
            auto dst = reinterpret_cast<uint4 *>(cold_tile);
            auto src = reinterpret_cast<const uint4 *>(t);
            for (int i = threadIdx.x; i < vectors; i += blockDim.x)
                dst[i] = src[i];
            __syncthreads();
            t = cold_tile;
        }
        const auto p = t + 32 + lane * 32 + r;
        unsigned lo = *reinterpret_cast<const unsigned *>(p);
        unsigned mid = *reinterpret_cast<const unsigned *>(p + 16);
        unsigned hi = eight ? *reinterpret_cast<const unsigned *>(t + 1056 + lane * 16 + r) : 0;
        float ws[4];
#pragma unroll
        for (int j = 0; j < 4; j++)
            ws[j] = __half2float(reinterpret_cast<const __half *>(t)[r + j]);
        if constexpr (N == 2) {
            int x[2], z[2];
            float as[2];
#pragma unroll
            for (int k = 0; k < 2; k++) {
                if (slots[k] >= 0) {
                    const int slot = k * 9 + slots[k];
                    const Group &ag = kind == Pair ? a[k * ng + g] : a[slot * ng + g];
                    x[k] = ag.q[2 * lane];
                    z[k] = ag.q[2 * lane + 1];
                    as[k] = ag.scale;
                } else {
                    x[k] = 0;
                    z[k] = 0;
                    as[k] = 0.f;
                }
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int w_lo = eight ? decode_w_8l(lo, hi) : decode_w_4l(lo);
                int w_mid = eight ? decode_w_8l(mid, hi >> 4) : decode_w_4l(mid);
#pragma unroll
                for (int k = 0; k < 2; k++) {
                    if (slots[k] >= 0) {
                        int sum = __builtin_amdgcn_sdot4(w_lo, x[k], 0, false);
                        sum = __builtin_amdgcn_sdot4(w_mid, z[k], sum, false);
                        acc[k][j] += float(sum) * (ws[j] * as[k]);
                    }
                }
                lo >>= 8;
                mid >>= 8;
                hi >>= 8;
            }
        } else {
            const unsigned tile_lo = lo, tile_mid = mid, tile_hi = hi;
#pragma unroll
            for (int k = 0; k < N; k++) {
                if (slots[k] >= 0) {
                    const int slot = k * 9 + slots[k];
                    const Group &ag = kind == Pair ? a[k * ng + g] : a[slot * ng + g];
                    const int x = ag.q[2 * lane], z = ag.q[2 * lane + 1];
                    const float as = ag.scale;
                    lo = tile_lo;
                    mid = tile_mid;
                    hi = tile_hi;
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        int w_lo = eight ? decode_w_8l(lo, hi) : decode_w_4l(lo);
                        int w_mid = eight ? decode_w_8l(mid, hi >> 4) : decode_w_4l(mid);
                        int sum = __builtin_amdgcn_sdot4(w_lo, x, 0, false);
                        sum = __builtin_amdgcn_sdot4(w_mid, z, sum, false);
                        acc[k][j] += float(sum) * (ws[j] * as);
                        lo >>= 8;
                        mid >>= 8;
                        hi >>= 8;
                    }
                }
            }
        }
        if (cold)
            __syncthreads();
    }
#pragma unroll
    for (int k = 0; k < N; k++) {
        if (slots[k] >= 0) {
            const int slot = k * 9 + slots[k];
            float *yk;
            if constexpr (kind == Pair)
                yk = y + size_t(slot) * 1024 + size_t(blockIdx.z) * 512 + rb * 16 + r;
            else
                yk = y + size_t(slot) * 2048 + rb * 16 + r;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float val = wave_sum(acc[k][j]);
                if (!lane)
                    yk[j] = val;
            }
        }
    }
}
__global__ void group_experts(const int *ids, ExpertGroups *groups, int n) {
    __shared__ int sizes[256], count;
    int i = threadIdx.x;
    sizes[i] = 0;
    if (!i)
        count = 0;
    __syncthreads();
    if (i < n * 8) {
        int slot = i + i / 8;
        int id = ids[slot];
        int k = atomicAdd(&sizes[id], 1);
        groups->slots[id][k] = slot;
        if (!k)
            groups->ids[atomicAdd(&count, 1)] = id;
    }
    __syncthreads();
    groups->sizes[i] = sizes[i];
    if (!i)
        groups->count = count;
}

template <Projection kind, bool eight>
__global__ __launch_bounds__(128) void routed_prefill(const Group *a, float *y, const ExpertGroups *groups,
                                                      int gate_bytes, A2Experts e) {
    if (int(blockIdx.y) >= groups->count)
        return;
    constexpr int ng = kind == Pair ? 8 : 2;
    constexpr int tile_bytes = eight ? 1568 : 1056;
    const int lane = threadIdx.x % 32, r = threadIdx.x / 32 * 4;
    const int id = groups->ids[blockIdx.y];
    const bool cold = id >= e.resident;
    auto base = cold ? e.cold + size_t(id - e.resident) * e.stride : e.hot + size_t(id) * e.stride;
    base += (kind == Pair ? blockIdx.z : 2) * gate_bytes + blockIdx.x * ng * tile_bytes;
    y += blockIdx.x * 16 + r + blockIdx.z * 512;

    // Keep the packed weights for all input groups in registers. This needs
    // only four accumulators even when all sixteen tokens share an expert.
    __shared__ __align__(16) uint8_t cold_tile[tile_bytes];
    unsigned low[ng], middle[ng], high[ng];
    __half scales[ng][4];
#pragma unroll
    for (int g = 0; g < ng; g++) {
        auto t = base + g * tile_bytes;
        if (cold) {
            if (threadIdx.x < tile_bytes / 16)
                reinterpret_cast<uint4 *>(cold_tile)[threadIdx.x] =
                    reinterpret_cast<const uint4 *>(t)[threadIdx.x];
            __syncthreads();
            t = cold_tile;
        }
        auto p = t + 32 + lane * 32 + r;
        low[g] = *reinterpret_cast<const unsigned *>(p);
        middle[g] = *reinterpret_cast<const unsigned *>(p + 16);
        high[g] = eight ? *reinterpret_cast<const unsigned *>(t + 1056 + lane * 16 + r) : 0;
#pragma unroll
        for (int j = 0; j < 4; j++)
            scales[g][j] = reinterpret_cast<const __half *>(t)[r + j];
        if (cold)
            __syncthreads();
    }
    for (int k = 0; k < groups->sizes[id]; k++) {
        int slot = groups->slots[id][k];
        auto input = a + (kind == Pair ? slot / 9 : slot) * ng;
        float acc[4] = {};
#pragma unroll
        for (int g = 0; g < ng; g++) {
            unsigned lo = low[g], mid = middle[g], hi = high[g];
            int x = input[g].q[2 * lane], z = input[g].q[2 * lane + 1];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int sum = dot<eight>(lo, hi, x, 0);
                sum = dot<eight>(mid, hi >> 4, z, sum);
                acc[j] += float(sum) * (__half2float(scales[g][j]) * input[g].scale);
                lo >>= 8;
                mid >>= 8;
                hi >>= 8;
            }
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float val = wave_sum(acc[j]);
            if (!lane)
                y[slot * (kind == Pair ? 1024 : 2048) + j] = val;
        }
    }
}

void launch_dense_batch(hipStream_t s, const uint8_t *m, const Group *a, float *y, int rows, int ng, int n) {
    if (n == 1) {
        project<true, Dense><<<rows / 16, 128, 0, s>>>(m, a, y, ng);
        return;
    }
    for (int off = 0; off < n;) {
        int chunk = min(4, n - off);
        const Group *ao = a + size_t(off) * ng;
        float *yo = y + size_t(off) * rows;
        if (chunk == 4)
            project_dense_batch<4><<<rows / 16, 128, 0, s>>>(m, ao, yo, ng);
        else if (chunk == 3)
            project_dense_batch<3><<<rows / 16, 128, 0, s>>>(m, ao, yo, ng);
        else if (chunk == 2)
            project_dense_batch<2><<<rows / 16, 128, 0, s>>>(m, ao, yo, ng);
        else
            project<true, Dense><<<rows / 16, 128, 0, s>>>(m, ao, yo, ng);
        off += chunk;
    }
}
template <Projection kind>
void launch_shared_batch(hipStream_t s, const uint8_t *shared, const Group *a, float *y, int n) {
    constexpr dim3 grid = kind == Pair ? dim3(32, 1, 2) : dim3(128, 1);
    constexpr size_t a_step = kind == Pair ? 8 : 18;
    constexpr size_t y_step = kind == Pair ? 9 * 1024 : 9 * 2048;
    for (int off = 0; off < n;) {
        int chunk = min(4, n - off);
        const Group *ao = a + size_t(off) * a_step;
        float *yo = y + size_t(off) * y_step;
        if (chunk == 4)
            project_shared_batch<kind, 4><<<grid, 128, 0, s>>>(shared, ao, yo);
        else if (chunk == 3)
            project_shared_batch<kind, 3><<<grid, 128, 0, s>>>(shared, ao, yo);
        else if (chunk == 2)
            project_shared_batch<kind, 2><<<grid, 128, 0, s>>>(shared, ao, yo);
        else
            project_shared_batch<kind, 1><<<grid, 128, 0, s>>>(shared, ao, yo);
        off += chunk;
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
template <int N>
__global__ void q8_batch(const uint8_t *m, const float *x, float *y, int rows, int blocks) {
    int row = blockIdx.x, lane = threadIdx.x;
    size_t row_floats = size_t(blocks) * 32;
    float sum[N] = {};
#pragma unroll 4
    for (int b = 0; b < blocks; b++) {
        auto p = m + (size_t(row) * blocks + b) * 34;
        float scale = __half2float(*reinterpret_cast<const __half *>(p));
        int quant = int8_t(p[2 + lane]);
        const float *xp = x + 32 * b + lane;
#pragma unroll
        for (int r = 0; r < N; r++)
            sum[r] += scale * quant * xp[r * row_floats];
    }
#pragma unroll
    for (int r = 0; r < N; r++) {
        float v = wave_sum(sum[r]);
        if (!lane)
            y[size_t(r) * rows + row] = v;
    }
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
    project<true, Down><<<dim3(128, k), 128, 0, s>>>(m, t->act, t->down(), 2, stride, ids, bytes);
    TRY(hipGetLastError());
    reduce<<<8, 256, 0, s>>>(t->down(), w, y, k);
    return hipGetLastError();
}
int navisalt_hip_a2_q8_0_gemv_async(Ctx *c, const void *m, const float *x, float *y, int rows, int cols) {
    if (!c || !m || !x || !y || rows <= 0 || cols <= 0 || cols % 32)
        return hipErrorInvalidValue;
    q8<<<rows, 32, 0, c->stream>>>(static_cast<const uint8_t *>(m), x, y, cols / 32, 1.f);
    return hipGetLastError();
}
int navisalt_hip_a2_q8_0_gemv_batch_async(Ctx *c, const void *m, const float *x, float *y, int rows, int cols,
                                          int n) {
    if (!c || !m || !x || !y || rows <= 0 || cols <= 0 || cols % 32 || n < 1 || n > NAVISALT_A2_BATCH)
        return hipErrorInvalidValue;
    auto w = static_cast<const uint8_t *>(m);
    auto s = c->stream;
    int blocks = cols / 32;
    auto launch = [&]<int N>() { q8_batch<N><<<rows, 32, 0, s>>>(w, x, y, rows, blocks); };
    switch (n) {
#define NAVISALT_Q8_BATCH_CASE(N) case N: launch.template operator()<N>(); break;
        NAVISALT_Q8_BATCH_CASE(1) NAVISALT_Q8_BATCH_CASE(2) NAVISALT_Q8_BATCH_CASE(3)
        NAVISALT_Q8_BATCH_CASE(4) NAVISALT_Q8_BATCH_CASE(5) NAVISALT_Q8_BATCH_CASE(6)
        NAVISALT_Q8_BATCH_CASE(7) NAVISALT_Q8_BATCH_CASE(8) NAVISALT_Q8_BATCH_CASE(9)
        NAVISALT_Q8_BATCH_CASE(10) NAVISALT_Q8_BATCH_CASE(11) NAVISALT_Q8_BATCH_CASE(12)
        NAVISALT_Q8_BATCH_CASE(13) NAVISALT_Q8_BATCH_CASE(14) NAVISALT_Q8_BATCH_CASE(15)
        NAVISALT_Q8_BATCH_CASE(16)
#undef NAVISALT_Q8_BATCH_CASE
    }
    return hipGetLastError();
}
float *navisalt_hip_a2_batch_scratch(Ctx *c, size_t *floats) {
    if (floats)
        *floats = c ? Workspace::Capacity : 0;
    return c ? c->w->gu : nullptr;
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
    project<true, Dense><<<512, 128, 0, c->stream>>>(static_cast<const uint8_t *>(up), t->act, t->down(), 1);
    TRY(hipGetLastError());
    mix<<<8, 256, 0, c->stream>>>(x, t->down(), y);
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
    w += size_t(r) * (cols / 32 * 34);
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
template <int cols, int nt, bool low, int N>
__global__ void rows_q8_batch(const uint8_t *w, const float *x, float *y, float *inj = nullptr) {
    int r = blockIdx.x, i = threadIdx.x;
    w += size_t(r) * (cols / 32 * 34);
    float sum[N] = {};
#pragma unroll 4
    for (int j = i; j < cols; j += nt) {
        auto p = w + (j / 32) * 34;
        float wv = __half2float(*reinterpret_cast<const __half *>(p)) * int8_t(p[2 + j % 32]);
#pragma unroll
        for (int k = 0; k < N; k++)
            sum[k] += wv * x[size_t(k) * cols + j];
    }
#pragma unroll
    for (int k = 0; k < N; k++) {
        float v = nt == 32 ? wave_sum(sum[k]) : block_reduce(sum[k]);
        if (!i) {
            if constexpr (low) {
                if (r < 256)
                    y[size_t(k) * 256 + r] = silu(v * .25f);
                else
                    inj[size_t(k) * 4 + r - 256] = 2 * sigmoid(v * .25f);
            } else {
                y[size_t(k) * gridDim.x + r] = v;
            }
        }
    }
}
template <int cols, int nt, bool low = false>
void launch_rows_q8(hipStream_t s, int rows, const uint8_t *w, const float *x, float *y, float *inj, int n) {
    if (n == 1) {
        rows_q8<cols, nt, low><<<rows, nt, 0, s>>>(w, x, y, inj);
        return;
    }
    const size_t y_step = low ? 256 : size_t(rows);
    for (int off = 0; off < n;) {
        int chunk = min(4, n - off);
        const float *xo = x + size_t(off) * cols;
        float *yo = y + size_t(off) * y_step;
        float *io = inj ? inj + size_t(off) * 4 : nullptr;
        if (chunk == 4)
            rows_q8_batch<cols, nt, low, 4><<<rows, nt, 0, s>>>(w, xo, yo, io);
        else if (chunk == 3)
            rows_q8_batch<cols, nt, low, 3><<<rows, nt, 0, s>>>(w, xo, yo, io);
        else if (chunk == 2)
            rows_q8_batch<cols, nt, low, 2><<<rows, nt, 0, s>>>(w, xo, yo, io);
        else
            rows_q8<cols, nt, low><<<rows, nt, 0, s>>>(w, xo, yo, io);
        off += chunk;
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
    launch_rows_q8<H, 256, true>(s, inj ? 260 : 256, h.down, w->gu, w->down(), inj, n);
    auto gate = w->down() + 256 * n;
    launch_rows_q8<256, 32>(s, H, h.up, w->down(), gate, nullptr, n);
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
    launch_dense_batch(c->stream, m, c->w->act, y, rows, cols / 256, n);
    return hipGetLastError();
}
int navisalt_a2_moe(Ctx *c, A2Experts e, const float *x, float *res, const float *inj, uint64_t seed, int n) {
    if (!c || n < 1 || n > NAVISALT_A2_BATCH || unsigned(e.fmt) > 1 || unsigned(e.resident) > 256)
        return hipErrorInvalidValue;
    auto s = c->stream;
    auto w = c->w;
    launch_rows_q8<D, 256>(s, 256, e.router, x, w->gu, nullptr, n);
    route<<<n, 256, 0, s>>>(e, x, w->gu, w->ids, w->prob);
    if (n > 4)
        group_experts<<<1, 256, 0, s>>>(w->ids, &w->groups, n);
    prepare<Batch><<<dim3(8, n), 256, 0, s>>>(x, e.inv, w->act, seed);
    int bytes = e.fmt ? 401408 : 270336;
    if (n == 1) {
        if (!e.fmt)
            project<false, Pair, true>
                <<<dim3(32, 8, 2), 128, 0, s>>>(e.hot, w->act, w->gu, 8, e.stride, w->ids, bytes, e);
        project<true, Pair, true>
            <<<dim3(32, e.fmt ? 9 : 1, 2), 128, 0, s>>>(e.hot, w->act, w->gu, 8, e.stride, w->ids, bytes, e);
        prepare<Routed>
            <<<dim3(2, 9), 256, 0, s>>>(w->gu, e.expert_dn, w->act, seed + 2, true, 0, e.shared_dn);
        project<true, Down, true>
            <<<dim3(128, 9), 128, 0, s>>>(e.hot, w->act, w->down(), 2, e.stride, w->ids, bytes, e);
    } else {
        if (n <= 4) {
            auto pair = [&]<int N>() {
                if (!e.fmt)
                    routed_batch<Pair, false, N>
                        <<<dim3(32, N * 8, 2), 128, 0, s>>>(w->act, w->gu, e.stride, w->ids, bytes, e);
                else
                    routed_batch<Pair, true, N>
                        <<<dim3(32, N * 8, 2), 128, 0, s>>>(w->act, w->gu, e.stride, w->ids, bytes, e);
            };
            switch (n) {
                case 2: pair.template operator()<2>(); break;
                case 3: pair.template operator()<3>(); break;
                default: pair.template operator()<4>(); break;
            }
            launch_shared_batch<Pair>(s, e.shared, w->act, w->gu + 8 * 1024, n);
            prepare<Routed>
                <<<dim3(2, n * 9), 256, 0, s>>>(w->gu, e.expert_dn, w->act, seed + 2, true, 0, e.shared_dn);
            auto down = [&]<int N>() {
                routed_batch<Down, true, N>
                    <<<dim3(128, N * 8), 128, 0, s>>>(w->act, w->down(), e.stride, w->ids, bytes, e);
            };
            switch (n) {
                case 2: down.template operator()<2>(); break;
                case 3: down.template operator()<3>(); break;
                default: down.template operator()<4>(); break;
            }
            launch_shared_batch<Down>(s, e.shared, w->act + 8 * 2, w->down() + 8 * 2048, n);
        } else {
            if (!e.fmt)
                routed_prefill<Pair, false>
                    <<<dim3(32, n * 8, 2), 128, 0, s>>>(w->act, w->gu, &w->groups, bytes, e);
            else
                routed_prefill<Pair, true>
                    <<<dim3(32, n * 8, 2), 128, 0, s>>>(w->act, w->gu, &w->groups, bytes, e);
            launch_shared_batch<Pair>(s, e.shared, w->act, w->gu + 8 * 1024, n);
            prepare<Routed>
                <<<dim3(2, n * 9), 256, 0, s>>>(w->gu, e.expert_dn, w->act, seed + 2, true, 0, e.shared_dn);
            routed_prefill<Down, true>
                <<<dim3(128, n * 8), 128, 0, s>>>(w->act, w->down(), &w->groups, bytes, e);
            launch_shared_batch<Down>(s, e.shared, w->act + 8 * 2, w->down() + 8 * 2048, n);
        }
    }
    add_output<true><<<dim3(8, n), 256, 0, s>>>(res, w->down(), inj, w->prob);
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
    float peak = fabsf(v);
    for (int d = 16; d; d /= 2)
        peak = fmaxf(peak, __shfl_xor(peak, d, 32));
    __half scale = __float2half(peak / 7.f);
    float vs = __half2float(scale);
    auto &slot = kv[pos + b];
    if (!i)
        slot.ks[h] = ks;
    if (!(i % 32))
        slot.vs[h * 8 + i / 32] = __half_as_ushort(scale);
    slot.k[h * 256 + i] = ks ? fmaxf(-127.f, fminf(127.f, rintf(x * (1.f / ks)))) : 0;
    int q = vs ? int(fmaxf(-7.f, fminf(7.f, rintf(v / vs)))) & 15 : 0;
    int other = __shfl_xor(q, 1, 32);
    if (!(i & 1))
        slot.v[h * 128 + i / 2] = q | (other << 4);
}

__device__ float kv_value(const A2KV &slot, int g, int i) {
    int bits = (slot.v[g * 128 + i / 2] >> (4 * (i & 1))) & 15;
    return ((bits ^ 8) - 8) * __half2float(__ushort_as_half(slot.vs[g * 8 + i / 32]));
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
template <bool batch>
__global__ void index_score(A2Index idx, int pos, int n) {
    int i = threadIdx.x % 32, j = blockIdx.x * 8 + threadIdx.x / 32;
    if (pos + n <= 2048 || j >= (pos + n) / 4)
        return;
    auto k = reinterpret_cast<const __half *>(idx.pool) + j * 128;
    float key[4];
#pragma unroll
    for (int d = 0; d < 4; d++)
        key[d] = __half2float(k[i + 32 * d]);
    for (int b = 0; b < (batch ? n : 1); b++) {
        if (batch && (pos + b < 2048 || j >= (pos + b + 1) / 4))
            continue;
        float score = 0;
        for (int h = 0; h < 4; h++) {
            float sum = 0;
#pragma unroll
            for (int d = 0; d < 4; d++)
                sum += idx.query[b * 512 + h * 128 + i + 32 * d] * key[d];
            score += fmaxf(0.f, wave_sum(sum));
        }
        if (!i)
            idx.scores[b * idx.blocks + j] = score;
    }
}
// Positive IEEE floats have unsigned integer order. Find the 512th
// score with three wide radix passes, then compact in time order, breaking
// ties by earliest block. Only completed blocks participate.
__global__ void index_select(A2Index idx, int pos) {
    __shared__ unsigned hist[2048];
    __shared__ int chunk[256];
    __shared__ unsigned sh_prefix;
    __shared__ int sh_need;
    __shared__ int eq_cnt[256], gt_cnt[256], eq_before[256], keep_before[256];
    int b = blockIdx.x, n = (pos + b + 1) / 4, i = threadIdx.x;
    if (pos + b < 2048)
        return;
    auto scores = idx.scores + b * idx.blocks;
    unsigned prefix = 0;
    int need = 512;
    const int shifts[3] = {21, 10, 0};
    const int widths[3] = {11, 11, 10};
    for (int pass = 0; pass < 3; pass++) {
        int shift = shifts[pass], width = widths[pass];
        unsigned bin_mask = (1u << width) - 1;
        for (int k = i; k < 2048; k += 256)
            hist[k] = 0;
        __syncthreads();
        unsigned mask = shift + width >= 32 ? 0u : (~0u << (shift + width));
        for (int j = i; j < n; j += 256) {
            unsigned v = __float_as_uint(scores[j]);
            if ((v & mask) == prefix)
                atomicAdd(&hist[(v >> shift) & bin_mask], 1u);
        }
        __syncthreads();
        int chunks = (width == 11 ? 2048 : 1024) / 8;
        if (i < chunks) {
            unsigned sum = 0;
            for (int k = 0; k < 8; k++)
                sum += hist[i * 8 + k];
            chunk[i] = int(sum);
        }
        __syncthreads();
        if (!i) {
            int rem = need;
            unsigned bin = 0;
            int cidx = 0;
            for (int c = chunks - 1; c >= 0; c--) {
                int count = chunk[c];
                if (count >= rem) {
                    cidx = c;
                    break;
                }
                rem -= count;
            }
            for (int k = 7; k >= 0; k--) {
                int count = int(hist[cidx * 8 + k]);
                if (count >= rem) {
                    bin = unsigned(cidx * 8 + k);
                    break;
                }
                rem -= count;
            }
            sh_prefix = prefix | (bin << shift);
            sh_need = rem;
        }
        __syncthreads();
        prefix = sh_prefix;
        need = sh_need;
    }
    unsigned cut = prefix;
    int start = n * i / 256, end = n * (i + 1) / 256;
    int eq = 0, gt = 0;
    for (int j = start; j < end; j++) {
        unsigned v = __float_as_uint(scores[j]);
        eq += v == cut;
        gt += v > cut;
    }
    eq_cnt[i] = eq;
    gt_cnt[i] = gt;
    int above = int(block_reduce(float(gt)));
    int ties = 512 - above;
    if (!i) {
        int e = 0, k = 0;
        for (int t = 0; t < 256; t++) {
            eq_before[t] = e;
            keep_before[t] = k;
            int take = min(eq_cnt[t], max(0, ties - e));
            k += gt_cnt[t] + take;
            e += eq_cnt[t];
        }
    }
    __syncthreads();
    int out = keep_before[i], rank = eq_before[i];
    for (int j = start; j < end; j++) {
        unsigned v = __float_as_uint(scores[j]);
        bool equal = v == cut;
        bool keep = v > cut || (equal && rank < ties);
        if (equal)
            rank++;
        if (keep)
            idx.selected[b * 512 + out++] = 4 * j;
    }
}
// Split the causal/sparse decode across CUs while preserving the previous
// per-head arithmetic order: dot products keep one warp per key, softmax
// keeps the 256-thread reduction, and values accumulate in causal order.
// One index group shares each loaded K row across its eight query heads.
constexpr int kSparseSplits = 80;
constexpr int kSparseTile = 16;
constexpr int kValU = 64;
__global__ void sparse_query(const float *w, const float *p, float *qbuf, float eps, float theta, int pos) {
    __shared__ float q[256];
    int i = threadIdx.x, h = blockIdx.x, b = blockIdx.y;
    int count0 = pos + b + 1;
    bool sparse = count0 > 2048;
    const float *pp = p + b * 9216 + h * 512;
    float x = pp[i];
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
    qbuf[(size_t(b) * 16 + h) * 256 + i] = x;
}
// One workgroup owns the table. A bucket holds the input index of the
// first occurrence, whose remapped offset is published before the second pass.
constexpr int kHashSize = 8192;
__device__ int stage_bucket(int slot) {
    return (unsigned(slot / 4) * 2654435769u) >> 19;
}
__global__ void stage_remap(KvStage *stage, const int *selected, int pos, int n) {
    __shared__ int owner[kHashSize], count;
    int i = threadIdx.x;
    for (int j = i; j < kHashSize; j += blockDim.x)
        owner[j] = -1;
    if (!i)
        count = 0;
    __syncthreads();
    // Rows before the sparse threshold have no selection and use direct KV.
    int first = max(0, 2048 - pos) * 512;
    for (int j = first + i; j < n * 512; j += blockDim.x) {
        int slot = selected[j];
        for (int h = stage_bucket(slot); ; h = (h + 1) % kHashSize) {
            int prev = atomicCAS(owner + h, -1, j);
            if (prev == -1) {
                int id = atomicAdd(&count, 1);
                if (id < kMaxStagingBlocks) {
                    stage->unique_blocks[id] = slot;
                    stage->remapped_selected[j] = 4 * id;
                }
                break;
            }
            if (selected[prev] == slot)
                break;
        }
        __syncthreads();
        if (count > kMaxStagingBlocks) {
            if (!i)
                stage->count = count;
            return;
        }
        __syncthreads();
    }
    if (!i)
        stage->count = count;
    for (int j = first + i; j < n * 512; j += blockDim.x) {
        int slot = selected[j], h = stage_bucket(slot);
        while (selected[owner[h]] != slot)
            h = (h + 1) % kHashSize;
        if (owner[h] != j)
            stage->remapped_selected[j] = stage->remapped_selected[owner[h]];
    }
    // Up to five partial blocks, each with at most three causal tokens.
    // Reuse a selected block when a later row has already completed it.
    if (i < n) {
        int tail = (pos + i + 1) & ~3;
        int h = stage_bucket(tail);
        while (owner[h] >= 0 && selected[owner[h]] != tail)
            h = (h + 1) % kHashSize;
        stage->tails[i] = owner[h] >= 0 ? stage->remapped_selected[owner[h]]
                                        : kTailBase + 3 * (tail / 4 - pos / 4);
    }
}

__global__ void stage_gather(KvStage *stage, const A2KV *kv, int pos, int n) {
    int id = blockIdx.x, count = stage->count;
    if (count > kMaxStagingBlocks)
        return;
    int src, dst, tokens;
    if (id < count) {
        src = stage->unique_blocks[id];
        dst = 4 * id;
        tokens = 4;
    } else {
        int b = id - count;
        if (b >= n || stage->tails[b] < kTailBase)
            return;
        tokens = (pos + b + 1) % 4;
        if (!tokens || (tokens < 3 && b + 1 < n))
            return;
        src = pos + b + 1 - tokens;
        dst = stage->tails[b];
    }
    auto from = reinterpret_cast<const uint2 *>(kv + src);
    auto to = reinterpret_cast<uint2 *>(stage->slots + dst);
    for (int j = threadIdx.x; j < tokens * int(sizeof(A2KV) / sizeof(uint2)); j += blockDim.x)
        to[j] = from[j];
}

__device__ void staged_row(const KvStage *stage, int b, const A2KV *&kv, const int *&blocks, int &tail) {
    if (stage && stage->count <= kMaxStagingBlocks) {
        kv = stage->slots;
        blocks = stage->remapped_selected + b * 512;
        tail = stage->tails[b];
    }
}

__device__ int sparse_slot(const int *blocks, bool sparse, int tail, int j) {
    return sparse ? (j < 2048 ? blocks[j / 4] + j % 4 : tail + j - 2048) : j;
}
__global__ void sparse_scores(const A2KV *kv, const float *qbuf, float *scores, const int *selected,
                              int pos, const KvStage *stage) {
    __shared__ float qs[8][256];
    __shared__ __align__(8) uint2 kt[kSparseTile][32];
    __shared__ float kscale[kSparseTile];
    int i = threadIdx.x, warp = i / 32, lane = i % 32;
    int group = blockIdx.y, b = blockIdx.z, split = blockIdx.x;
    int h = group * 8 + warp;
    const float *qb = qbuf + size_t(b) * 16 * 256;
    for (int k = 0; k < 8; k++)
        qs[k][i] = qb[(group * 8 + k) * 256 + i];
    int count0 = pos + b + 1;
    bool sparse = count0 > 2048;
    int tail = count0 / 4 * 4;
    int count = sparse ? 2048 + count0 % 4 : count0;
    const int *blocks = selected + b * 512;
    if (sparse)
        staged_row(stage, b, kv, blocks, tail);
    int start = count * split / kSparseSplits;
    int end = count * (split + 1) / kSparseSplits;
    __syncthreads();
    float *dst = scores + (size_t(b) * 16 + h) * A2Scores;
    for (int base = start; base < end; base += kSparseTile) {
        int ntok = min(kSparseTile, end - base);
        int c = i % 32, t0 = i / 32;
        if (t0 < ntok) {
            int slot = sparse_slot(blocks, sparse, tail, base + t0);
            kt[t0][c] = *reinterpret_cast<const uint2 *>(kv[slot].k + group * 256 + c * 8);
        }
        if (t0 + 8 < ntok) {
            int slot = sparse_slot(blocks, sparse, tail, base + t0 + 8);
            kt[t0 + 8][c] = *reinterpret_cast<const uint2 *>(kv[slot].k + group * 256 + c * 8);
        }
        if (i < ntok) {
            int slot = sparse_slot(blocks, sparse, tail, base + i);
            kscale[i] = kv[slot].ks[group];
        }
        __syncthreads();
        for (int t = 0; t < ntok; t++) {
            const int8_t *k = reinterpret_cast<const int8_t *>(kt[t]);
            float dot = 0;
            for (int d = lane; d < 256; d += 32)
                dot += qs[warp][d] * k[d];
            dot = wave_sum(dot);
            if (!lane)
                dst[base + t] = dot * kscale[t] / 16;
        }
        __syncthreads();
    }
}
__global__ void sparse_softmax(float *scores, int pos) {
    int i = threadIdx.x, h = blockIdx.x, b = blockIdx.y;
    int count0 = pos + b + 1;
    bool sparse = count0 > 2048;
    int count = sparse ? 2048 + count0 % 4 : count0;
    float *s = scores + (size_t(b) * 16 + h) * A2Scores;
    float peak = -INFINITY;
    for (int j = i; j < count; j += 256)
        peak = fmaxf(peak, s[j]);
    peak = block_reduce<true>(peak);
    float mass = 0;
    for (int j = i; j < count; j += 256)
        mass += s[j] = expf(s[j] - peak);
    mass = block_reduce(mass);
    for (int j = i; j < count; j += 256)
        s[j] /= mass;
}
__global__ void sparse_values(const A2KV *kv, const float *scores, const float *p, float *out,
                              const int *selected, int pos, const KvStage *stage) {
    int i = blockIdx.x * 64 + threadIdx.x, h = blockIdx.y, b = blockIdx.z;
    int count0 = pos + b + 1;
    bool sparse = count0 > 2048;
    int tail = count0 / 4 * 4;
    int count = sparse ? 2048 + count0 % 4 : count0;
    int g = h / 8;
    const int *blocks = selected + b * 512;
    if (sparse)
        staged_row(stage, b, kv, blocks, tail);
    const float *s = scores + (size_t(b) * 16 + h) * A2Scores;
    float y = 0;
    int j = 0;
    if (sparse) {
        for (; j < 2048; j += kValU) {
            float vv[kValU], pp[kValU];
#pragma unroll
            for (int k = 0; k < kValU; k++) {
                int slot = blocks[(j + k) / 4] + k % 4;
                vv[k] = kv_value(kv[slot], g, i);
                pp[k] = s[j + k];
            }
#pragma unroll
            for (int k = 0; k < kValU; k++)
                y += pp[k] * vv[k];
        }
    }
    for (; j < count; j++) {
        int slot = sparse ? tail + j - 2048 : j;
        y += s[j] * kv_value(kv[slot], g, i);
    }
    out[b * 4096 + h * 256 + i] = y * sigmoid(p[b * 9216 + h * 512 + 256 + i]);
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
        scores[j] /= mass;
    __syncthreads();
    float y = 0;
    // Fetch multiple scattered micro-blocks before accumulating the
    // values in causal order. Preserve the single-token reduction order.
    int j = 0;
    if (sparse) {
        for (; j < 2048; j += 16) {
#pragma unroll
            for (int k = 0; k < 16; k++)
                y += scores[j + k] * kv_value(kv[blocks[(j + k) / 4] + k % 4], g, i);
        }
    }
    for (; j < count; j++)
        y += scores[j] * kv_value(kv[slot(j)], g, i);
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
constexpr int kTopkMaxK = 64;
constexpr int kTopkMaxBlocks = 256;
constexpr int kTopkVocabPerBlock = 4096;
constexpr int kTopkThreads = 256;
__device__ inline bool topk_better(float av, int ai, float bv, int bi) {
    const bool an = av != av, bn = bv != bv;
    if (an != bn)
        return !an;
    if (!an && av != bv)
        return av > bv;
    return ai < bi;
}
__global__ void penalty_apply(float *logits, int vocab, const int32_t *ids, int n, float penalty) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const int32_t id = ids[i];
    if (id >= 0 && id < vocab)
        logits[id] -= penalty;
}
__global__ void penalty_apply_vec(float *logits, int vocab, const int32_t *ids,
                                  const float *penalties, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const int32_t id = ids[i];
    if (id >= 0 && id < vocab)
        logits[id] -= penalties[i];
}
__global__ void topk_stage1(const float *logits, int vocab, int k, TopKWorkspace *ws) {
    __shared__ float sval[kTopkThreads];
    __shared__ int sid[kTopkThreads];
    __shared__ int svalid[kTopkThreads];
    __shared__ float last_val;
    __shared__ int last_id;
    __shared__ int has_last;
    __shared__ int round_ok;
    const int tid = threadIdx.x;
    if (tid == 0) {
        has_last = 0;
        last_val = 0.0f;
        last_id = 0;
    }
    __syncthreads();
    const int base = blockIdx.x * kTopkMaxK;
    for (int r = 0; r < k; ++r) {
        const int hl = has_last;
        const float lv = last_val;
        const int li = last_id;
        float best_v = 0.0f;
        int best_i = 0;
        bool found = false;
        for (int i = blockIdx.x * blockDim.x + tid; i < vocab; i += gridDim.x * blockDim.x) {
            const float v = logits[i];
            if (hl && !topk_better(lv, li, v, i))
                continue;
            if (!found || topk_better(v, i, best_v, best_i)) {
                found = true;
                best_v = v;
                best_i = i;
            }
        }
        sval[tid] = best_v;
        sid[tid] = best_i;
        svalid[tid] = found ? 1 : 0;
        __syncthreads();
        for (int s = kTopkThreads / 2; s > 0; s >>= 1) {
            if (tid < s && svalid[tid + s] &&
                (!svalid[tid] || topk_better(sval[tid + s], sid[tid + s], sval[tid], sid[tid]))) {
                sval[tid] = sval[tid + s];
                sid[tid] = sid[tid + s];
                svalid[tid] = 1;
            }
            __syncthreads();
        }
        if (tid == 0) {
            if (svalid[0]) {
                ws->vals[base + r] = sval[0];
                ws->ids[base + r] = sid[0];
                last_val = sval[0];
                last_id = sid[0];
                has_last = 1;
                round_ok = 1;
            } else {
                ws->vals[base + r] = -INFINITY;
                ws->ids[base + r] = -1;
                round_ok = 0;
            }
        }
        __syncthreads();
        if (!round_ok) {
            for (int rr = r + 1 + tid; rr < k; rr += blockDim.x) {
                ws->vals[base + rr] = -INFINITY;
                ws->ids[base + rr] = -1;
            }
            break;
        }
    }
}
__global__ void topk_stage2(const TopKWorkspace *ws, int blocks, int k, int32_t *out_ids,
                            float *out_vals) {
    __shared__ float sval[kTopkThreads];
    __shared__ int sid[kTopkThreads];
    __shared__ int svalid[kTopkThreads];
    __shared__ int ssrc[kTopkThreads];
    const int tid = threadIdx.x;
    int ptr = 0;
    bool active = false;
    float cv = 0.0f;
    int ci = 0;
    auto load = [&]() {
        active = false;
        if (tid >= blocks)
            return;
        const int off = tid * kTopkMaxK;
        while (ptr < k && ws->ids[off + ptr] < 0)
            ++ptr;
        if (ptr < k) {
            active = true;
            cv = ws->vals[off + ptr];
            ci = ws->ids[off + ptr];
        }
    };
    load();
    for (int r = 0; r < k; ++r) {
        sval[tid] = cv;
        sid[tid] = ci;
        svalid[tid] = active ? 1 : 0;
        ssrc[tid] = tid;
        __syncthreads();
        for (int s = kTopkThreads / 2; s > 0; s >>= 1) {
            if (tid < s && svalid[tid + s] &&
                (!svalid[tid] || topk_better(sval[tid + s], sid[tid + s], sval[tid], sid[tid]))) {
                sval[tid] = sval[tid + s];
                sid[tid] = sid[tid + s];
                ssrc[tid] = ssrc[tid + s];
                svalid[tid] = 1;
            }
            __syncthreads();
        }
        const int win = ssrc[0];
        const bool ok = svalid[0] != 0;
        const float wv = sval[0];
        const int wi = sid[0];
        if (tid == 0) {
            out_ids[r] = ok ? wi : -1;
            out_vals[r] = ok ? wv : -INFINITY;
        }
        __syncthreads();
        if (ok && win == tid) {
            ++ptr;
            load();
        }
        __syncthreads();
    }
}
} // namespace
int navisalt_a2_delta(Ctx *c, A2Delta l, const float *mixed, float *p, float *out, float eps, int n) {
    if (!c || n < 1 || n > NAVISALT_A2_BATCH)
        return hipErrorInvalidValue;
    auto s = c->stream;
    launch_rows_q8<D, 256>(s, 64, l.ba, mixed, c->w->gu, nullptr, n);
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
    launch_rows_q8<D, 32>(c->stream, H, l.key, emb, w->gu, nullptr, n);
    launch_rows_q8<D, 32>(c->stream, D, l.value, emb, w->down(), nullptr, n);
    ple_gate<<<4, 256, 0, c->stream>>>(l, res, w->gu, w->down(), eps, pos, n);
    return hipGetLastError();
}
int navisalt_a2_argmax(Ctx *c, const float *scores, int *token) {
    if (!c || !scores || !token)
        return hipErrorInvalidValue;
    best_token<false><<<256, 256, 0, c->stream>>>(scores, c->w->ids, token);
    best_token<true><<<1, 256, 0, c->stream>>>(scores, c->w->ids, token);
    return hipGetLastError();
}
int navisalt_a2_apply_penalties_async(Ctx *c, float *logits, int vocab, const int32_t *d_ids,
                                      const float *d_penalties, int n) {
    if (!c || !logits || vocab <= 0 || n < 0 || (n > 0 && (!d_ids || !d_penalties)))
        return hipErrorInvalidValue;
    if (n == 0)
        return hipSuccess;
    const int blocks = (n + kTopkThreads - 1) / kTopkThreads;
    penalty_apply_vec<<<blocks, kTopkThreads, 0, c->stream>>>(logits, vocab, d_ids, d_penalties, n);
    return hipGetLastError();
}
int navisalt_a2_penalty_topk_async(Ctx *c, float *logits, int vocab, const int32_t *d_penalty_ids,
                                   int n_penalty, float penalty, int k, int32_t *d_out_ids,
                                   float *d_out_vals) {
    if (!c || !logits || !d_out_ids || !d_out_vals || vocab <= 0 || k < 1 || k > kTopkMaxK ||
        n_penalty < 0 || (n_penalty > 0 && penalty > 0.0f && !d_penalty_ids))
        return hipErrorInvalidValue;
    auto s = c->stream;
    if (n_penalty > 0 && penalty > 0.0f) {
        const int penalty_blocks = (n_penalty + kTopkThreads - 1) / kTopkThreads;
        penalty_apply<<<penalty_blocks, kTopkThreads, 0, s>>>(logits, vocab, d_penalty_ids, n_penalty,
                                                              penalty);
    }
    int blocks = (vocab + kTopkVocabPerBlock - 1) / kTopkVocabPerBlock;
    if (blocks < 1)
        blocks = 1;
    if (blocks > kTopkMaxBlocks)
        blocks = kTopkMaxBlocks;
    topk_stage1<<<blocks, kTopkThreads, 0, s>>>(logits, vocab, k, c->topk);
    topk_stage2<<<1, kTopkThreads, 0, s>>>(c->topk, blocks, k, d_out_ids, d_out_vals);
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
    dim3 grid((pos + n + 31) / 32, 1);
    if (n == 1)
        index_score<false><<<grid, 256, 0, s>>>(idx, pos, 1);
    else
        index_score<true><<<grid, 256, 0, s>>>(idx, pos, n);
    index_select<<<n, 256, 0, s>>>(idx, pos);
    kv_pack<<<dim3(2, n), 256, 0, s>>>(kv, kn, p, eps, theta, pos);
    KvStage *stage = nullptr;
    if (idx.kv_is_host) {
        if (!c->stage_attempted) {
            c->stage_attempted = true;
            TRY(hipGetLastError());
            void *ptr = nullptr;
            if (hipMallocAsync(&ptr, sizeof(KvStage), s) == hipSuccess)
                c->stage = static_cast<KvStage *>(ptr);
            else
                (void)hipGetLastError(); // Optional staging, retain direct access.
        }
        stage = c->stage;
        if (stage) {
            stage_remap<<<1, 256, 0, s>>>(stage, idx.selected, pos, n);
            stage_gather<<<min(n * 512, kMaxStagingBlocks) + n, 128, 0, s>>>(stage, kv, pos, n);
        }
    }
    auto scores = c->w->sparse();
    auto qbuf = c->w->sparse_q();
    sparse_query<<<dim3(16, n), 256, 0, s>>>(qn, p, qbuf, eps, theta, pos);
    sparse_scores<<<dim3(kSparseSplits, 2, n), 256, 0, s>>>(kv, qbuf, scores, idx.selected, pos, stage);
    sparse_softmax<<<dim3(16, n), 256, 0, s>>>(scores, pos);
    sparse_values<<<dim3(4, 16, n), 64, 0, s>>>(kv, scores, p, out, idx.selected, pos, stage);
    return hipGetLastError();
}
