#include "navisalt/plugin_abi.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <new>

namespace {

constexpr int threads = 256;

template<bool Max>
__device__ float combine(float a, float b) {
    return Max ? fmaxf(a, b) : a + b;
}

template<bool Max = false>
__device__ float wave_reduce(float x) {
    for (int offset = 16; offset; offset >>= 1)
        x = combine<Max>(x, __shfl_down(x, offset, 32));
    return x;
}

template<bool Max = false>
__device__ float block_reduce(float x) {
    __shared__ float partial[threads / 32];
    const int t = threadIdx.x;
    x = wave_reduce<Max>(x);
    if (t % 32 == 0) partial[t / 32] = x;
    __syncthreads();
    if (t < 32) {
        x = wave_reduce<Max>(t < threads / 32 ? partial[t] : (Max ? -INFINITY : 0.f));
        if (!t) partial[0] = x;
    }
    __syncthreads();
    return partial[0];
}

__global__ void rms_kernel(const float* in, const float* w, float* out, int n, float eps) {
    float sum = 0;
    for (size_t i = threadIdx.x; i < size_t(n); i += threads) sum += in[i] * in[i];
    const float scale = rsqrtf(block_reduce(sum) / n + eps);
    for (size_t i = threadIdx.x; i < size_t(n); i += threads) out[i] = in[i] * scale * w[i];
}

__global__ void mix_kernel(const float* x, const float* a, float* out, int count, size_t dim) {
    const size_t i = blockIdx.x * threads + threadIdx.x;
    if (i >= dim) return;
    float sum = 0;
    if (count == 4) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) sum += a[s] * x[s * dim + i];
    } else {
        for (int s = 0; s < count; ++s) sum += a[s] * x[s * dim + i];
    }
    out[i] = sum;
}

// One wave owns 32 adjacent value columns. Keep decayed state in LDS
// between readout and update for a single global load/store per element.
__global__ void delta_kernel(const float* q, const float* k, const float* v,
                             const float* beta, const float* decay, float* state,
                             float* out, int dim) {
    extern __shared__ float tile[];
    __shared__ float keys[256], queries[256];
    const int h = blockIdx.x, lane = threadIdx.x, c = blockIdx.y * 32 + lane;
    const size_t base = size_t(h) * dim;
    for (int r = lane; r < dim; r += 32) {
        keys[r] = k[base + r];
        queries[r] = q[base + r];
    }
    __syncthreads();
    if (c >= dim) return;
    float* column = state + base * dim + c;
    float kv = 0;
    for (int r = 0; r < dim; ++r) {
        const float s = column[r * dim] * decay[h];
        tile[r * 32 + lane] = s;
        kv += s * keys[r];
    }
    const float delta = (v[base + c] - kv) * beta[h];
    float sum = 0;
    for (int r = 0; r < dim; ++r) {
        const float s = tile[r * 32 + lane] + keys[r] * delta;
        column[r * dim] = s;
        sum += s * queries[r];
    }
    out[base + c] = sum;
}

// Eight waves per query head partition tokens, then cooperate on the
// max-subtracted softmax. Normalization uses unscaled probabilities.
__global__ void attention_kernel(const float* q, const int8_t* k, const float* ks,
                                 const int8_t* v, const float* vs, float* out,
                                 float* scores, int group, size_t dim, size_t len, float scale) {
    const size_t h = blockIdx.x, base = (h / group) * len;
    const int t = threadIdx.x, lane = t % 32;
    scores += h * len;
    float peak = -INFINITY;
    for (size_t i = t / 32; i < len; i += threads / 32) {
        float dot = 0;
        for (size_t d = lane; d < dim; d += 32)
            dot += q[h * dim + d] * k[(base + i) * dim + d];
        dot = wave_reduce(dot);
        if (!lane) {
            float score = dot * ks[base + i] * scale;
            scores[i] = score;
            peak = fmaxf(peak, score);
        }
    }
    peak = block_reduce<true>(peak);
    float sum = 0;
    for (size_t i = t; i < len; i += threads) {
        float p = expf(scores[i] - peak);
        sum += p;
        scores[i] = p * vs[base + i];
    }
    const float norm = block_reduce(sum);
    for (size_t d = t; d < dim; d += threads) {
        float acc = 0;
        for (size_t i = 0; i < len; ++i)
            acc += scores[i] * v[(base + i) * dim + d];
        out[h * dim + d] = acc / norm;
    }
}

struct __attribute__((packed)) BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34);

__device__ float weight(const BlockQ8_0& block, int lane) {
    __half scale;
    __builtin_memcpy(&scale, &block.d, sizeof(scale));
    return __half2float(scale) * block.qs[lane];
}

template<bool Gate>
__global__ void gemv_kernel(const BlockQ8_0* w, const BlockQ8_0* up, const float* x,
                            float* out, int blocks) {
    const int lane = threadIdx.x;
    const size_t base = size_t(blockIdx.x) * blocks;
    float a = 0, b = 0;
    for (int i = 0; i < blocks; ++i) {
        const float xi = x[i * 32 + lane];
        a += weight(w[base + i], lane) * xi;
        if constexpr (Gate) b += weight(up[base + i], lane) * xi;
    }
    a = wave_reduce(a);
    if constexpr (Gate) b = wave_reduce(b);
    if (!lane) out[blockIdx.x] = Gate ? (a / (1.f + expf(-a))) * b : a;
}

// Reuse one allocation per argument position across synchronous calls.
struct Buffer {
    void* ptr = nullptr;
    size_t capacity = 0;
};

struct Context {
    hipStream_t stream{};
    Buffer buffers[7];
    int next = 0;

    template<class T>
    T* reserve(size_t count) {
        if (count > SIZE_MAX / sizeof(T)) return nullptr;
        Buffer& buf = buffers[next++];
        const size_t bytes = count * sizeof(T);
        if (bytes > buf.capacity) {
            if (buf.ptr && hipFree(buf.ptr) != hipSuccess) return nullptr;
            buf = {};
            if (hipMalloc(&buf.ptr, bytes) != hipSuccess) return nullptr;
            buf.capacity = bytes;
        }
        return static_cast<T*>(buf.ptr);
    }

    template<class T>
    T* upload(const T* src, size_t count) {
        T* dst = reserve<T>(count);
        if (!src || !dst || hipMemcpyAsync(dst, src, count * sizeof(T), hipMemcpyHostToDevice,
                                           stream) != hipSuccess) return nullptr;
        return dst;
    }

    bool download(float* dst, const float* src, size_t count) {
        return dst && hipMemcpyAsync(dst, src, count * sizeof(float), hipMemcpyDeviceToHost,
                                     stream) == hipSuccess;
    }
};

template<class F>
int run(void* ctx, F enqueue) {
    if (!ctx || hipSetDevice(0) != hipSuccess) return -1;
    auto& c = *static_cast<Context*>(ctx);
    c.next = 0;
    const bool ok = enqueue(c);
    // Drain even on failure before returning ownership of host arrays.
    return hipStreamSynchronize(c.stream) == hipSuccess && ok ? 0 : -1;
}

int init(void** ctx, const char*) {
    if (!ctx) return -1;
    *ctx = nullptr;
    if (hipSetDevice(0) != hipSuccess) return -1;
    auto* c = new (std::nothrow) Context;
    if (!c || hipStreamCreateWithFlags(&c->stream, hipStreamNonBlocking) != hipSuccess) {
        delete c;
        return -1;
    }
    *ctx = c;
    return 0;
}

void shutdown(void* ctx) {
    auto* c = static_cast<Context*>(ctx);
    if (!c) return;
    (void)hipSetDevice(0);
    (void)hipStreamDestroy(c->stream);
    for (auto& buf : c->buffers) if (buf.ptr) (void)hipFree(buf.ptr);
    delete c;
}

int rms(void* ctx, const float* in, const float* w, float* out, int n, float eps) {
    if (n <= 0 || eps < 0) return -1;
    return run(ctx, [&](Context& c) {
        auto x = c.upload(in, n);
        auto weights = c.upload(w, n);
        auto y = c.reserve<float>(n);
        if (!x || !weights || !y) return false;
        rms_kernel<<<1, threads, 0, c.stream>>>(x, weights, y, n, eps);
        return hipGetLastError() == hipSuccess && c.download(out, y, n);
    });
}

int mix(void* ctx, const float* streams, const float* alpha, float* out, int count, int dim) {
    if (count <= 0 || dim <= 0) return -1;
    return run(ctx, [&](Context& c) {
        auto x = c.upload(streams, size_t(count) * dim);
        auto a = c.upload(alpha, count);
        auto y = c.reserve<float>(dim);
        if (!x || !a || !y) return false;
        mix_kernel<<<1 + (dim - 1) / threads, threads, 0, c.stream>>>(x, a, y, count, dim);
        return hipGetLastError() == hipSuccess && c.download(out, y, dim);
    });
}

int delta(void* ctx, const float* q, const float* k, const float* v, const float* beta,
          const float* decay, float* state, float* out, int heads, int dim) {
    if (heads <= 0 || dim <= 0 || dim > 256 || !out) return -1;
    return run(ctx, [&](Context& c) {
        const size_t n = size_t(heads) * dim;
        auto dq = c.upload(q, n);
        auto dk = c.upload(k, n);
        auto dv = c.upload(v, n);
        auto b = c.upload(beta, heads);
        auto g = c.upload(decay, heads);
        auto s = c.upload(state, n * dim);
        auto y = c.reserve<float>(n);
        if (!dq || !dk || !dv || !b || !g || !s || !y) return false;
        dim3 grid(heads, (dim + 31) / 32);
        delta_kernel<<<grid, 32, dim * 32 * sizeof(float), c.stream>>>(dq, dk, dv, b, g, s, y, dim);
        return hipGetLastError() == hipSuccess && c.download(state, s, n * dim) && c.download(out, y, n);
    });
}

int attention(void* ctx, const float* q, const int8_t* k, const float* ks, const int8_t* v,
              const float* vs, float* out, int heads, int kv_heads, int dim, int len, float scale) {
    if (heads <= 0 || kv_heads <= 0 || heads % kv_heads || dim <= 0 || len <= 0) return -1;
    const size_t tokens = size_t(kv_heads) * len;
    if (tokens > SIZE_MAX / dim) return -1;
    return run(ctx, [&](Context& c) {
        const size_t n = size_t(heads) * dim;
        auto dq = c.upload(q, n);
        auto dk = c.upload(k, tokens * dim);
        auto dks = c.upload(ks, tokens);
        auto dv = c.upload(v, tokens * dim);
        auto dvs = c.upload(vs, tokens);
        auto scores = c.reserve<float>(size_t(heads) * len);
        auto y = c.reserve<float>(n);
        if (!dq || !dk || !dks || !dv || !dvs || !scores || !y) return false;
        attention_kernel<<<heads, threads, 0, c.stream>>>(dq, dk, dks, dv, dvs, y, scores,
                                                          heads / kv_heads, dim, len, scale);
        return hipGetLastError() == hipSuccess && c.download(out, y, n);
    });
}

int moe(void* ctx, const void* gate, const void* up, const void* down, const float* x,
        float* out, int hidden, int inter) {
    if (hidden <= 0 || inter <= 0 || hidden % 32 || inter % 32) return -1;
    return run(ctx, [&](Context& c) {
        const size_t blocks = size_t(hidden) * inter / 32;
        auto g = c.upload(static_cast<const BlockQ8_0*>(gate), blocks);
        auto u = c.upload(static_cast<const BlockQ8_0*>(up), blocks);
        auto d = c.upload(static_cast<const BlockQ8_0*>(down), blocks);
        auto input = c.upload(x, hidden);
        auto h = c.reserve<float>(inter);
        auto y = c.reserve<float>(hidden);
        if (!g || !u || !d || !input || !h || !y) return false;
        gemv_kernel<true><<<inter, 32, 0, c.stream>>>(g, u, input, h, hidden / 32);
        if (hipGetLastError() != hipSuccess) return false;
        gemv_kernel<false><<<hidden, 32, 0, c.stream>>>(d, nullptr, h, y, inter / 32);
        return hipGetLastError() == hipSuccess && c.download(out, y, hidden);
    });
}

const NavisaltModelVTable kQwen4HipVTable{
    init, shutdown, [](void*) { return "qwen4exp"; }, rms, mix, delta, attention, moe
};

} // namespace

extern "C" const NavisaltPluginDesc* navisalt_plugin_register() {
    static const NavisaltPluginDesc desc{
        NAVISALT_PLUGIN_ABI_VERSION, NAVISALT_PLUGIN_MODEL, "qwen4_hip", "0.1.0", &kQwen4HipVTable
    };
    return &desc;
}
