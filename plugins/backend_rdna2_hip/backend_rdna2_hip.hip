#include "navisalt/plugin_abi.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

struct __attribute__((packed)) BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "Q8_0 block must be 34 bytes");

struct HipCtx {
    int device_id = 0;
    hipDeviceProp_t props{};
    hipStream_t stream = nullptr;
    size_t total_vram = 0;
};

__device__ __forceinline__ int32_t warp_reduce_sum_i32(int32_t val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down(val, offset, 32);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum_f32(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down(val, offset, 32);
    }
    return val;
}

// Exact signed x signed 4x8bit DP4A dot product using RDNA2 hardware v_dot4_i32_i8.
__global__ void kernel_dp4a_dot_i8(const int32_t* __restrict__ a,
                                   const int32_t* __restrict__ b,
                                   int32_t* __restrict__ out,
                                   uint32_t n_words) {
    constexpr uint32_t kNumWaves = 8; // 256 threads / 32
    __shared__ int32_t wave_sums[kNumWaves];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;

    int32_t acc = 0;
    for (uint32_t i = tid; i < n_words; i += blockDim.x) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || defined(__gfx1100__)
        acc = __builtin_amdgcn_sdot4(a[i], b[i], acc, false);
#else
        const uint32_t va = static_cast<uint32_t>(a[i]);
        const uint32_t vb = static_cast<uint32_t>(b[i]);
        for (int k = 0; k < 4; ++k) {
            const int8_t sa = static_cast<int8_t>((va >> (k * 8)) & 0xffu);
            const int8_t sb = static_cast<int8_t>((vb >> (k * 8)) & 0xffu);
            acc += static_cast<int32_t>(sa) * static_cast<int32_t>(sb);
        }
#endif
    }

    acc = warp_reduce_sum_i32(acc);
    if (lane == 0) {
        wave_sums[wave] = acc;
    }
    __syncthreads();

    if (wave == 0) {
        int32_t v = (lane < kNumWaves) ? wave_sums[lane] : 0;
        v = warp_reduce_sum_i32(v);
        if (lane == 0) {
            out[0] = v;
        }
    }
}

// 1 block of 128 threads (4 Wave32s) per output row.
__global__ void kernel_gemv_f32(const float* __restrict__ w,
                                const float* __restrict__ x,
                                float* __restrict__ y,
                                uint32_t cols) {
    constexpr uint32_t kNumWaves = 4; // 128 threads / 32
    __shared__ float wave_sums[kNumWaves];

    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;

    const float* row_ptr = w + static_cast<size_t>(row) * static_cast<size_t>(cols);
    float acc = 0.0f;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        acc += row_ptr[c] * x[c];
    }

    acc = warp_reduce_sum_f32(acc);
    if (lane == 0) {
        wave_sums[wave] = acc;
    }
    __syncthreads();

    if (wave == 0) {
        float v = (lane < kNumWaves) ? wave_sums[lane] : 0.0f;
        v = warp_reduce_sum_f32(v);
        if (lane == 0) {
            y[row] = v;
        }
    }
}

// Exact GGML Q8_0 GEMV: 1 block of 128 threads (4 Wave32s) per output row.
// Each Wave32 handles one 34-byte BlockQ8_0 per step (alignment-safe 1-byte load per lane).
__global__ void kernel_gemv_q8_0(const BlockQ8_0* __restrict__ w,
                                 const float* __restrict__ x,
                                 float* __restrict__ y,
                                 uint32_t n_blocks) {
    constexpr uint32_t kNumWaves = 4;
    __shared__ float wave_sums[kNumWaves];

    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;

    const BlockQ8_0* row_ptr = w + static_cast<size_t>(row) * static_cast<size_t>(n_blocks);
    float acc = 0.0f;
    for (uint32_t b = wave; b < n_blocks; b += kNumWaves) {
        const BlockQ8_0* blk = row_ptr + b;
        uint16_t d_bits = blk->d;
        __half dh{};
        __builtin_memcpy(&dh, &d_bits, sizeof(dh));
        const float d = __half2float(dh);
        const float qv = static_cast<float>(blk->qs[lane]);
        acc += (qv * x[b * 32u + lane]) * d;
    }

    acc = warp_reduce_sum_f32(acc);
    if (lane == 0) {
        wave_sums[wave] = acc;
    }
    __syncthreads();

    if (wave == 0) {
        float v = (lane < kNumWaves) ? wave_sums[lane] : 0.0f;
        v = warp_reduce_sum_f32(v);
        if (lane == 0) {
            y[row] = v;
        }
    }
}

int rdna2_hip_init(void** out_ctx, const char* /*options_json*/) {
    if (!out_ctx) return -1;
    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count <= 0) {
        return -1;
    }
    auto* c = new HipCtx();
    c->device_id = 0;
    if (hipSetDevice(c->device_id) != hipSuccess) {
        delete c;
        return -1;
    }
    if (hipGetDeviceProperties(&c->props, c->device_id) != hipSuccess) {
        delete c;
        return -1;
    }
    size_t free_b = 0;
    size_t total_b = 0;
    if (hipMemGetInfo(&free_b, &total_b) == hipSuccess) {
        c->total_vram = total_b;
    } else {
        c->total_vram = c->props.totalGlobalMem;
    }
    if (hipStreamCreateWithFlags(&c->stream, hipStreamNonBlocking) != hipSuccess) {
        delete c;
        return -1;
    }
    *out_ctx = c;
    return 0;
}

void rdna2_hip_shutdown(void* ctx) {
    if (!ctx) return;
    auto* c = static_cast<HipCtx*>(ctx);
    if (c->stream) {
        (void)hipStreamSynchronize(c->stream);
        (void)hipStreamDestroy(c->stream);
        c->stream = nullptr;
    }
    delete c;
}

int rdna2_hip_get_caps(void* ctx, NavisaltBackendCaps* out) {
    if (!ctx || !out) return -1;
    const auto* c = static_cast<const HipCtx*>(ctx);
    std::memset(out, 0, sizeof(*out));
    std::memcpy(out->name, "rdna2_hip", 9);
    out->name[9] = '\0';
    out->is_gpu = 1;
    out->vendor_id = 0x1002;
    const size_t name_len = std::strlen(c->props.name);
    const size_t copy_len = name_len < (sizeof(out->device_name) - 1)
        ? name_len
        : (sizeof(out->device_name) - 1);
    std::memcpy(out->device_name, c->props.name, copy_len);
    out->device_name[copy_len] = '\0';
    out->vram_bytes = static_cast<uint64_t>(c->total_vram);
    // Flat 64-bit VRAM addressing under ROCm/HIP (no 4 GiB Vulkan storage buffer cap).
    out->max_buffer_bytes = static_cast<uint64_t>(c->total_vram);
    out->supports_dp4a = 1;
    out->num_threads = 0;
    return 0;
}

int rdna2_hip_dp4a_dot_i8(void* ctx, const int8_t* a, const int8_t* b, int32_t* out, int n) {
    if (!ctx || !a || !b || !out || n < 0) return -1;
    if (n == 0) {
        *out = 0;
        return 0;
    }
    auto* c = static_cast<HipCtx*>(ctx);
    const uint32_t n_words = static_cast<uint32_t>((n + 3) / 4);
    const size_t vec_bytes = static_cast<size_t>(n_words) * sizeof(int32_t);

    std::vector<int32_t> ha(n_words, 0);
    std::vector<int32_t> hb(n_words, 0);
    std::memcpy(ha.data(), a, static_cast<size_t>(n));
    std::memcpy(hb.data(), b, static_cast<size_t>(n));

    int32_t* da = nullptr;
    int32_t* db = nullptr;
    int32_t* dout = nullptr;
    if (hipMalloc(&da, vec_bytes) != hipSuccess ||
        hipMalloc(&db, vec_bytes) != hipSuccess ||
        hipMalloc(&dout, sizeof(int32_t)) != hipSuccess) {
        if (da) (void)hipFree(da);
        if (db) (void)hipFree(db);
        if (dout) (void)hipFree(dout);
        return -1;
    }

    int rc = 0;
    if (hipMemcpyAsync(da, ha.data(), vec_bytes, hipMemcpyHostToDevice, c->stream) != hipSuccess ||
        hipMemcpyAsync(db, hb.data(), vec_bytes, hipMemcpyHostToDevice, c->stream) != hipSuccess) {
        rc = -1;
    } else {
        hipLaunchKernelGGL(kernel_dp4a_dot_i8, dim3(1), dim3(256), 0, c->stream, da, db, dout, n_words);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(out, dout, sizeof(int32_t), hipMemcpyDeviceToHost, c->stream) != hipSuccess ||
            hipStreamSynchronize(c->stream) != hipSuccess) {
            rc = -1;
        }
    }

    (void)hipFree(da);
    (void)hipFree(db);
    (void)hipFree(dout);
    return rc;
}

int rdna2_hip_gemv_f32(void* ctx, const float* weights, const float* x, float* y, int rows, int cols) {
    if (!ctx || !weights || !x || !y || rows <= 0 || cols <= 0) return -1;
    auto* c = static_cast<HipCtx*>(ctx);
    const size_t w_bytes = static_cast<size_t>(rows) * static_cast<size_t>(cols) * sizeof(float);
    const size_t x_bytes = static_cast<size_t>(cols) * sizeof(float);
    const size_t y_bytes = static_cast<size_t>(rows) * sizeof(float);

    float* dw = nullptr;
    float* dx = nullptr;
    float* dy = nullptr;
    if (hipMalloc(&dw, w_bytes) != hipSuccess ||
        hipMalloc(&dx, x_bytes) != hipSuccess ||
        hipMalloc(&dy, y_bytes) != hipSuccess) {
        if (dw) (void)hipFree(dw);
        if (dx) (void)hipFree(dx);
        if (dy) (void)hipFree(dy);
        return -1;
    }

    int rc = 0;
    if (hipMemcpyAsync(dw, weights, w_bytes, hipMemcpyHostToDevice, c->stream) != hipSuccess ||
        hipMemcpyAsync(dx, x, x_bytes, hipMemcpyHostToDevice, c->stream) != hipSuccess) {
        rc = -1;
    } else {
        hipLaunchKernelGGL(kernel_gemv_f32, dim3(static_cast<uint32_t>(rows)), dim3(128), 0, c->stream,
                           dw, dx, dy, static_cast<uint32_t>(cols));
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(y, dy, y_bytes, hipMemcpyDeviceToHost, c->stream) != hipSuccess ||
            hipStreamSynchronize(c->stream) != hipSuccess) {
            rc = -1;
        }
    }

    (void)hipFree(dw);
    (void)hipFree(dx);
    (void)hipFree(dy);
    return rc;
}

int rdna2_hip_gemv_q8_0(void* ctx, const void* weights_q8_0, const float* x, float* y, int rows, int cols) {
    if (!ctx || !weights_q8_0 || !x || !y || rows <= 0 || cols <= 0 || (cols % 32) != 0) {
        return -1;
    }
    auto* c = static_cast<HipCtx*>(ctx);
    const uint32_t n_blocks = static_cast<uint32_t>(cols / 32);
    const size_t w_bytes = static_cast<size_t>(rows) * static_cast<size_t>(n_blocks) * sizeof(BlockQ8_0);
    const size_t x_bytes = static_cast<size_t>(cols) * sizeof(float);
    const size_t y_bytes = static_cast<size_t>(rows) * sizeof(float);

    BlockQ8_0* dw = nullptr;
    float* dx = nullptr;
    float* dy = nullptr;
    if (hipMalloc(&dw, w_bytes) != hipSuccess ||
        hipMalloc(&dx, x_bytes) != hipSuccess ||
        hipMalloc(&dy, y_bytes) != hipSuccess) {
        if (dw) (void)hipFree(dw);
        if (dx) (void)hipFree(dx);
        if (dy) (void)hipFree(dy);
        return -1;
    }

    int rc = 0;
    if (hipMemcpyAsync(dw, weights_q8_0, w_bytes, hipMemcpyHostToDevice, c->stream) != hipSuccess ||
        hipMemcpyAsync(dx, x, x_bytes, hipMemcpyHostToDevice, c->stream) != hipSuccess) {
        rc = -1;
    } else {
        hipLaunchKernelGGL(kernel_gemv_q8_0, dim3(static_cast<uint32_t>(rows)), dim3(128), 0, c->stream,
                           dw, dx, dy, n_blocks);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(y, dy, y_bytes, hipMemcpyDeviceToHost, c->stream) != hipSuccess ||
            hipStreamSynchronize(c->stream) != hipSuccess) {
            rc = -1;
        }
    }

    (void)hipFree(dw);
    (void)hipFree(dx);
    (void)hipFree(dy);
    return rc;
}

int rdna2_hip_transfer_bench(void* ctx, size_t bytes, double* h2d_gbps, double* d2h_gbps) {
    if (!ctx || !h2d_gbps || !d2h_gbps || bytes == 0) return -1;
    auto* c = static_cast<HipCtx*>(ctx);

    void* h_pinned = nullptr;
    void* d_buf = nullptr;
    if (hipHostMalloc(&h_pinned, bytes, hipHostMallocDefault) != hipSuccess) {
        return -1;
    }
    if (hipMalloc(&d_buf, bytes) != hipSuccess) {
        (void)hipHostFree(h_pinned);
        return -1;
    }
    std::memset(h_pinned, 0x5A, bytes);

    hipEvent_t ev_start = nullptr;
    hipEvent_t ev_stop = nullptr;
    if (hipEventCreate(&ev_start) != hipSuccess || hipEventCreate(&ev_stop) != hipSuccess) {
        if (ev_start) (void)hipEventDestroy(ev_start);
        if (ev_stop) (void)hipEventDestroy(ev_stop);
        (void)hipFree(d_buf);
        (void)hipHostFree(h_pinned);
        return -1;
    }

    // Warmup
    int rc = 0;
    if (hipMemcpyAsync(d_buf, h_pinned, bytes, hipMemcpyHostToDevice, c->stream) != hipSuccess ||
        hipMemcpyAsync(h_pinned, d_buf, bytes, hipMemcpyDeviceToHost, c->stream) != hipSuccess ||
        hipStreamSynchronize(c->stream) != hipSuccess) {
        rc = -1;
    } else {
        constexpr int kIters = 4;
        float h2d_ms = 0.0f;
        float d2h_ms = 0.0f;

        (void)hipEventRecord(ev_start, c->stream);
        for (int i = 0; i < kIters; ++i) {
            (void)hipMemcpyAsync(d_buf, h_pinned, bytes, hipMemcpyHostToDevice, c->stream);
        }
        (void)hipEventRecord(ev_stop, c->stream);
        (void)hipEventSynchronize(ev_stop);
        (void)hipEventElapsedTime(&h2d_ms, ev_start, ev_stop);

        (void)hipEventRecord(ev_start, c->stream);
        for (int i = 0; i < kIters; ++i) {
            (void)hipMemcpyAsync(h_pinned, d_buf, bytes, hipMemcpyDeviceToHost, c->stream);
        }
        (void)hipEventRecord(ev_stop, c->stream);
        (void)hipEventSynchronize(ev_stop);
        (void)hipEventElapsedTime(&d2h_ms, ev_start, ev_stop);

        const double total_b = static_cast<double>(bytes) * kIters;
        *h2d_gbps = h2d_ms > 0.0f ? total_b / (static_cast<double>(h2d_ms) * 1e6) : 0.0;
        *d2h_gbps = d2h_ms > 0.0f ? total_b / (static_cast<double>(d2h_ms) * 1e6) : 0.0;
    }

    (void)hipEventDestroy(ev_stop);
    (void)hipEventDestroy(ev_start);
    (void)hipFree(d_buf);
    (void)hipHostFree(h_pinned);
    return rc;
}

const NavisaltBackendVTable kRdna2HipVTable = {
    rdna2_hip_init,
    rdna2_hip_shutdown,
    rdna2_hip_get_caps,
    rdna2_hip_gemv_q8_0,
    rdna2_hip_gemv_f32,
    rdna2_hip_dp4a_dot_i8,
    rdna2_hip_transfer_bench
};

const NavisaltPluginDesc kRdna2HipDesc = {
    NAVISALT_PLUGIN_ABI_VERSION,
    NAVISALT_PLUGIN_BACKEND,
    "rdna2_hip",
    "0.1.0",
    &kRdna2HipVTable
};

} // namespace

extern "C" const NavisaltPluginDesc* navisalt_plugin_register(void) {
    return &kRdna2HipDesc;
}
