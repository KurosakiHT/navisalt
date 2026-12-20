#ifndef NAVISALT_PLUGIN_ABI_H
#define NAVISALT_PLUGIN_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NAVISALT_PLUGIN_ABI_VERSION 1u

typedef enum NavisaltPluginKind {
    NAVISALT_PLUGIN_BACKEND = 1,
    NAVISALT_PLUGIN_QUANT = 2,
    NAVISALT_PLUGIN_MODEL = 3
} NavisaltPluginKind;

typedef enum NavisaltDType {
    NAVISALT_DTYPE_F32 = 0,
    NAVISALT_DTYPE_F16 = 1,
    NAVISALT_DTYPE_BF16 = 2,
    NAVISALT_DTYPE_Q8_0 = 3,
    NAVISALT_DTYPE_Q4_0 = 4,
    NAVISALT_DTYPE_Q4_K = 5,
    NAVISALT_DTYPE_A2_8L = 6,
    NAVISALT_DTYPE_H25 = 7,
    NAVISALT_DTYPE_Q5_K = 8,
    NAVISALT_DTYPE_Q6_K = 9
} NavisaltDType;

typedef struct NavisaltBackendCaps {
    char name[64];
    uint32_t is_gpu;
    uint32_t vendor_id;
    char device_name[256];
    uint64_t vram_bytes;
    uint64_t max_buffer_bytes;
    uint32_t supports_dp4a;
    uint32_t supports_avx2;
    uint32_t supports_fma;
    uint32_t supports_f16c;
    uint32_t num_threads;
    uint32_t reserved;
} NavisaltBackendCaps;

typedef struct NavisaltBackendVTable {
    int (*init)(void** ctx, const char* options_json);
    void (*shutdown)(void* ctx);
    int (*get_caps)(void* ctx, NavisaltBackendCaps* out_caps);
    int (*gemv_q8_0)(void* ctx, const void* weights_q8_0, const float* x, float* y, int rows, int cols);
    int (*gemv_f32)(void* ctx, const float* weights, const float* x, float* y, int rows, int cols);
    int (*dp4a_dot_i8)(void* ctx, const int8_t* a, const int8_t* b, int32_t* out, int n);
    int (*transfer_bench)(void* ctx, size_t bytes, double* h2d_gbps, double* d2h_gbps);
} NavisaltBackendVTable;

typedef struct NavisaltQuantVTable {
    int (*supports_dtype)(NavisaltDType dtype);
    size_t (*row_bytes)(NavisaltDType dtype, int cols);
    int (*dequant_row_f32)(NavisaltDType dtype, const void* src, float* dst, int cols);
    int (*gemv_f32)(NavisaltDType dtype, const void* weights, const float* x, float* y, int rows, int cols, int threads);
} NavisaltQuantVTable;

typedef struct NavisaltModelVTable {
    int (*init)(void** ctx, const char* options_json);
    void (*shutdown)(void* ctx);
    const char* (*arch_name)(void* ctx);
    int (*rmsnorm_f32)(void* ctx, const float* in, const float* w, float* out, int n, float eps);
    int (*hc_mix_f32)(void* ctx, const float* streams, const float* alpha, float* mixed, int n_streams, int dim);
    int (*deltanet_step_f32)(void* ctx, const float* q, const float* k, const float* v, const float* beta, const float* decay, float* state, float* out, int n_heads, int head_dim);
    int (*qsa_int8_decode_f32)(void* ctx, const float* q, const int8_t* k_cache, const float* k_scales, const int8_t* v_cache, const float* v_scales, float* out, int n_heads, int n_kv_heads, int head_dim, int seq_len, float inv_sqrt_d);
    int (*moe_swiglu_gemv_q8_0)(void* ctx, const void* w_gate, const void* w_up, const void* w_down, const float* x, float* out, int hidden_dim, int inter_dim);
} NavisaltModelVTable;

typedef struct NavisaltPluginDesc {
    uint32_t abi_version;
    NavisaltPluginKind kind;
    const char* name;
    const char* version;
    const void* vtable;
} NavisaltPluginDesc;

typedef const NavisaltPluginDesc* (*NavisaltPluginRegisterFn)(void);

#define NAVISALT_PLUGIN_REGISTER_SYMBOL "navisalt_plugin_register"

#ifdef __cplusplus
}
#endif

#endif /* NAVISALT_PLUGIN_ABI_H */
