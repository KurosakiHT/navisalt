#pragma once
#include <cstdint>
#include <memory>
#include <string>

namespace navisalt::qwen4 {
struct EngineConfig {
  std::string model_dir;
  int n_layers = 40, n_deltanet_layers = 30, n_qsa_layers = 10, n_streams = 4,
      n_heads = 16, n_kv_heads = 4, head_dim = 128, hidden_dim = 2048,
      inter_dim = 512, n_experts = 256, top_k = 8, vram_reserve_mib = 512,
      prefill_chunk = 256, max_seq = 4096;
  bool use_mtp = false, use_sam = true;
};
struct LayerBucketProfile {
  double hc_deltanet_ms = 0, qsa_ms = 0, engram_ple_ms = 0, moe_gpu_ms = 0,
         moe_cpu_ms = 0, moe_wall_ms = 0, lm_head_ms = 0, total_ms = 0,
         tok_per_s = 0;
  uint64_t vm_rss_kb = 0, vm_swap_kb = 0, amd_evicted_vram_kib = 0;
  bool real_model_opened = false, eviction_readable = false;
  int cache_a2_8l_layers = 0, cache_hybrid_25b_layers = 0,
      resident_per_layer = 0;
  size_t vocab_size = 0;
};
struct PrefillBenchResult {
  int tokens = 0;
  double wall_ms = 0, tok_per_s = 0, hipblas_tflops = 0, q8_gemm_gflops = 0;
};
struct SpecBenchResult {
  int steps = 0, proposed = 0, accepted = 0;
  double tok_per_s = 0;
};
class Qwen4Engine {
  struct Impl;
  std::unique_ptr<Impl> impl;

public:
  explicit Qwen4Engine(const EngineConfig &);
  ~Qwen4Engine();
  // Optional override supplies eight IDs reused at every layer. Errors throw.
  void run_decode_step(int token_id, int pos, int32_t *active_experts,
                       LayerBucketProfile *prof);
  void run_decode_bench(int n_tokens, LayerBucketProfile *avg_prof,
                        double *best_tok_s);
  void run_prefill_bench(int n_tokens, PrefillBenchResult *out);
  void run_spec_sim_bench(int n_tokens, bool enable_mtp, SpecBenchResult *out);
  LayerBucketProfile status() const;
};
} // namespace navisalt::qwen4
