#include "qwen4_engine.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
using namespace navisalt::qwen4;
void expect(bool ok, const char *why) {
  if (!ok)
    throw std::runtime_error(why);
}
void memory(const LayerBucketProfile &p) {
  expect(p.vm_rss_kb > 0 && !p.vm_swap_kb, "missing RSS or swap detected");
  expect(!p.eviction_readable || !p.amd_evicted_vram_kib, "VRAM eviction");
}
int main() try {
  EngineConfig c;
  std::filesystem::path dir;
  if (const char *override_dir = std::getenv("NAVISALT_MODEL_DIR");
      override_dir && *override_dir) {
    dir = override_dir;
  } else if (auto home = std::getenv("HOME"); home && *home) {
    dir = std::filesystem::path(home) / "models/Qwen4-35B-A3B";
  }
  std::error_code ec;
  if (!dir.empty() &&
      std::filesystem::exists(dir / "AD-Q4_K_M/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf", ec) &&
      std::filesystem::exists(dir / "AD-Q4_K_M/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf.tiered_v2.n100cache", ec) &&
      std::filesystem::exists(dir / "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file", ec))
    c.model_dir = dir.string();
  Qwen4Engine engine(c);
  LayerBucketProfile p;
  double best;
  engine.run_decode_bench(32, &p, &best);
  if (!c.model_dir.empty()) {
    expect(p.real_model_opened && p.vocab_size == 248320 &&
               p.cache_a2_8l_layers + p.cache_hybrid_25b_layers == 40,
           "real model metadata or direct I/O");
    expect(p.engram_ple_ms > 0, "missing gather");
  }
  memory(p);
  PrefillBenchResult f;
  engine.run_prefill_bench(256, &f);
  printf("40-layer synthetic prefill %.3f tok/s | %.3f TFLOP/s %.3f GFLOP/s\n",
         f.tok_per_s, f.hipblas_tflops, f.q8_gemm_gflops);
  memory(engine.status());
  for (double v : {p.total_ms, p.tok_per_s, best, p.hc_deltanet_ms, p.qsa_ms,
                   p.moe_wall_ms, p.moe_gpu_ms, p.lm_head_ms, f.wall_ms,
                   f.tok_per_s, f.hipblas_tflops, f.q8_gemm_gflops})
    expect(std::isfinite(v) && v > 0, "invalid timing");
  expect(std::isfinite(p.engram_ple_ms) && std::isfinite(p.moe_cpu_ms) &&
             (p.resident_per_layer == 256 || p.moe_cpu_ms > 0),
         "invalid I/O or overflow timing");
  int32_t hot[] = {0, 1, 2, 3, 4, 5, 6, 7},
          cold[] = {248, 249, 250, 251, 252, 253, 254, 255};
  LayerBucketProfile step;
  engine.run_decode_step(0, 0, hot, &step);
  expect(step.moe_cpu_ms == 0 && step.moe_gpu_ms > 0, "resident routing");
  engine.run_decode_step(1, 1, cold, &step);
  expect(p.resident_per_layer == 256 || step.moe_cpu_ms > 0,
         "forced CPU overflow");
  memory(engine.status());
  for (bool mtp : {false, true}) {
    SpecBenchResult s;
    engine.run_spec_sim_bench(32, mtp, &s);
    expect(s.steps + s.accepted == 32 && s.accepted <= s.proposed &&
               std::isfinite(s.tok_per_s) && s.tok_per_s > 0,
           "invalid replay");
  }
  return 0;
} catch (const std::exception &e) {
  fprintf(stderr, "%s\n", e.what());
  return 1;
}
