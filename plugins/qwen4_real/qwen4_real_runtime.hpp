#pragma once
#include <cstdint>
#include <memory>
#include <string>
namespace navisalt::qwen4 {
struct RealRunConfig {
    std::string model_dir;
    int max_seq = 2048, vram_reserve_mib = 512, threads = 6;
    bool use_sieve_lm_head = false, no_think = false;
};
struct RealRunStats {
    int prefill_tokens = 0, decode_tokens = 0, vram_experts_per_layer = 0;
    double prefill_ms = 0, prefill_tok_s = 0, decode_ms = 0, decode_tok_s = 0;
    // Accumulated decode times, excluding prefill (which predicts the first token).
    double hc_dn_ms = 0, qsa_ms = 0, ple_ms = 0, moe_ms = 0, lm_head_ms = 0;
    uint64_t cpu_overflow_hits = 0, vm_rss_kb = 0, vm_swap_kb = 0, amd_evicted_vram_kib = 0;
    bool eviction_readable = false;
};
class Qwen4RealRuntime {
  public:
    explicit Qwen4RealRuntime(const RealRunConfig &);
    ~Qwen4RealRuntime();
    void generate(const std::string &prompt, int max_new_tokens, float temp, bool raw_prompt,
                  std::string *out_text, RealRunStats *stats, bool stream_stdout);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
} // namespace navisalt::qwen4
