#ifndef NAVISALT_QWEN4_WEIGHTS_HPP
#define NAVISALT_QWEN4_WEIGHTS_HPP

#include "engram_reader.hpp"
#include "navisalt/gguf_reader.hpp"
#include "tiered_cache.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace navisalt::qwen4 {

struct TensorRef {
    std::string name;
    uint32_t ggml_type = 0;
    std::vector<uint64_t> dims;
    uint64_t abs_offset = 0;
    uint64_t byte_size = 0;
    const uint8_t* ptr = nullptr;

    bool valid() const noexcept { return ptr != nullptr && byte_size > 0 && !dims.empty(); }
};

struct SmoothScalesOut {
    float inv_s_attn[2048];
    float inv_s_out[4096];
    float inv_s_moe[2048];
    float inv_s_shexp_dn[512];
    float inv_s_exp_dn[512];
};
static_assert(sizeof(SmoothScalesOut) == (2048ULL + 4096ULL + 2048ULL + 512ULL + 512ULL) * sizeof(float),
              "SmoothScalesOut must match Qwen35LayerSmoothScales layout");

struct LayerWeightManifest {
    int layer = 0;
    bool is_full_attn = false;
    bool is_ple = false;

    // Hyper-Connections (all 40 layers)
    TensorRef hc_attn_norm;
    TensorRef hc_ffn_norm;
    TensorRef hc_attn_down_inj;
    TensorRef hc_attn_up;
    TensorRef hc_ffn_down_inj;
    TensorRef hc_ffn_up;

    // DeltaNet (30 layers: !is_full_attn)
    TensorRef attn_qkv_gate;
    TensorRef ssm_ba;
    TensorRef ssm_out;
    TensorRef ssm_conv1d;
    TensorRef ssm_a;
    TensorRef ssm_dt_bias;
    TensorRef ssm_norm;

    // QSA attention (10 layers: is_full_attn)
    TensorRef attn_q;
    TensorRef attn_k;
    TensorRef attn_v;
    TensorRef attn_o;
    TensorRef attn_q_norm;
    TensorRef attn_k_norm;
    TensorRef idx_q_proj;
    TensorRef idx_k_proj;
    TensorRef idx_q_norm;
    TensorRef idx_k_norm;

    // PLE / Engram projections (Layer 1 only)
    TensorRef ple_key;
    TensorRef ple_value;
    TensorRef ple_norm_key;
    TensorRef ple_norm_query;
    TensorRef ple_norm_conv;
    TensorRef ple_conv1d;

    // MoE router + shared expert
    TensorRef router;
    TensorRef shexp_gate_w;
    TensorRef sh_g;
    TensorRef sh_u;
    TensorRef sh_d;

    // Cache offsets from .tiered_v2.n100cache
    uint64_t dense_cache_off = 0;
    uint32_t exp_fmt = 0;
    uint64_t exp_bytes = 0;
    uint64_t exp_layer_off = 0;
};

struct Qwen4WeightManifest {
    std::string model_dir;
    std::string gguf_path;
    std::string cache_path;
    std::string engram_path;

    std::string architecture;
    int n_layers = 40;
    int n_experts = 256;
    int top_k = 8;
    int hidden_dim = 2048;
    int vocab_size = 248320;
    float rms_eps = 1e-6f;
    float rope_theta = 10000000.0f;

    int hc_mult = 4;
    int hc_low_rank = 256;
    int n_heads = 16;
    int n_kv_heads = 2;
    int attn_head_dim = 256;
    int moe_inter = 512;
    int moe_shared_inter = 512;
    int ssm_conv_kernel = 4;
    int ssm_state_size = 128;
    int ssm_group_count = 16;
    int ssm_time_step_rank = 32;
    int ssm_inner_size = 4096;
    int full_attention_interval = 4;
    int rope_dim = 64;
    int qsa_index_heads = 4;
    int qsa_index_dim = 128;
    int qsa_top_k = 2048;
    int ple_head_dim = 128;
    int nextn_predict_layers = 1;

    TensorRef token_embd;
    TensorRef output_norm;
    TensorRef output;
    TensorRef output_hc_norm;
    TensorRef output_hc_down;
    TensorRef output_hc_up;
    bool output_tied = false;

    std::vector<LayerWeightManifest> layers;

    int resolved_tensors = 0;
    int missing_tensors = 0;
    std::vector<std::string> missing_names;

    PleConfig ple_config;

    GgufReader gguf;
    TieredV2Cache cache;
    EngramReader engram;
    bool engram_verified = false;
    uint64_t engram_n_rows = 0;
    uint64_t engram_tensor_file_off = 0;
    uint64_t engram_row_bytes = 0;
    uint32_t engram_ggml_type = 0;
    uint32_t engram_head_dim = 0;

    Qwen4WeightManifest() = default;
    ~Qwen4WeightManifest() { close(); }
    Qwen4WeightManifest(const Qwen4WeightManifest&) = delete;
    Qwen4WeightManifest& operator=(const Qwen4WeightManifest&) = delete;

    bool open(const std::string& model_dir_path, std::string* err = nullptr);
    void close();

    bool read_smooth_scales(int layer, SmoothScalesOut* out) const;
    void summarize(std::FILE* out = stdout) const;

private:
    int smooth_fd_ = -1;
};

bool read_ple_config(const GgufReader& gguf, PleConfig* out);

} // namespace navisalt::qwen4

#endif // NAVISALT_QWEN4_WEIGHTS_HPP
