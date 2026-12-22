#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
namespace navisalt::qwen4 {
enum class SpecMode { NONE, SAM_ONLY, MTP };
struct RealRunConfig {
    std::string model_dir;
    int max_seq = 2048, vram_reserve_mib = 512, threads = 6, top_k = 20;
    float top_p = 0.95f;
    float presence_penalty = 0.0f;
    uint64_t seed = 0;
    bool use_sieve_lm_head = false, no_think = false;
    SpecMode spec_mode = SpecMode::NONE;
    // Record per-layer HIP timing events for the RealRunStats decode breakdown.
    bool profile = false;
};
struct RealRunStats {
    int prefix_cached_tokens = 0;
    int prefill_tokens = 0, decode_tokens = 0, vram_experts_per_layer = 0;
    double prefill_ms = 0, prefill_tok_s = 0, decode_ms = 0, decode_tok_s = 0;
    // Accumulated decode times, excluding prefill (which predicts the first token).
    double hc_dn_ms = 0, qsa_ms = 0, ple_ms = 0, moe_ms = 0, lm_head_ms = 0;
    uint64_t vm_rss_kb = 0, vm_swap_kb = 0, amd_evicted_vram_kib = 0;
    uint64_t spec_steps = 0, d1_proposed = 0, d1_accepted = 0, d2_proposed = 0, d2_accepted = 0,
             d3_proposed = 0, d3_accepted = 0, suf_proposed = 0, suf_accepted = 0;
    double mtp_ms = 0, verify_ms = 0, best_tok_s = 0, mean_accept_len = 0;
    bool eviction_readable = false;
    std::vector<int32_t> generated_ids;
};
struct LiveProgress {
    int phase = 0; // 0=idle, 1=prefill, 2=decode
    int prefill_done = 0;
    int prefill_total = 0;
    int prefill_cached = 0;
    int decode_done = 0;
    int decode_limit = 0;
    int context_used = 0;
    int kv_vram_cap = 0;
    bool kv_spilled = false;
    int vram_experts = 0;
    float tok_s = 0.0f;
};
class Qwen4RealRuntime {
  public:
    explicit Qwen4RealRuntime(const RealRunConfig &);
    ~Qwen4RealRuntime();
    void generate(const std::string &prompt, int max_new_tokens, float temp, bool raw_prompt,
                  std::string *out_text, RealRunStats *stats, bool stream_stdout);
    // Calls on_piece after each decoded token. Returning false aborts generation.
    void generate(const std::string &prompt, int max_new_tokens, float temp, bool raw_prompt,
                  std::string *out_text, RealRunStats *stats, bool stream_stdout,
                  const std::function<bool(const std::string &)> &on_piece,
                  int no_think_override = -1);
    void update_runtime_config(float top_p, int top_k, float presence_penalty, bool no_think);
    LiveProgress live_progress() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
} // namespace navisalt::qwen4
