#include "qwen4_engine.hpp"
#include <charconv>
#include <cstdio>
#include <stdexcept>
using namespace navisalt::qwen4;
int main(int argc, char **argv) try {
  EngineConfig c;
  int gen = 64, prefill = 256;
  bool replay = false;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--mtp" || arg == "--sam-only") {
      replay = true;
      c.use_mtp = arg == "--mtp";
    } else if (arg == "--model" && i + 1 < argc)
      c.model_dir = argv[++i];
    else if ((arg == "--gen" || arg == "--prefill") && i + 1 < argc) {
      std::string val = argv[++i];
      int n = 0;
      auto end = val.data() + val.size();
      auto r = std::from_chars(val.data(), end, n);
      if (r.ec != std::errc{} || r.ptr != end || n <= 0 || n > c.max_seq)
        throw std::invalid_argument("expected count in 1..4096");
      (arg == "--gen" ? gen : prefill) = n;
    } else
      throw std::invalid_argument("usage: navisalt_bench [--model DIR] [--gen "
                                  "N] [--prefill N] [--mtp | --sam-only]");
  }
  puts("Qwen4-35B-A3B | 40-layer ROCm/HIP pipeline | synthetic weights, routes "
       "and KV | no trained text or perplexity");
  Qwen4Engine engine(c);
  auto info = engine.status();
  printf("%s | vocab %zu | A2_8L %d HYBRID_25B %d | %d/256 Q8_0 experts "
         "resident per layer\n",
         info.real_model_opened ? "Real O_DIRECT Engram + tiered v2 metadata"
                                : "No model files or Engram I/O",
         info.vocab_size, info.cache_a2_8l_layers, info.cache_hybrid_25b_layers,
         info.resident_per_layer);
  LayerBucketProfile p;
  double best;
  engine.run_decode_bench(gen, &p, &best);
  PrefillBenchResult f;
  engine.run_prefill_bench(prefill, &f);
  printf(
      "Prefill %d tokens %.3f ms | hipBLAS %.3f TFLOP/s | Q8_0 %.3f GFLOP/s\n",
      prefill, f.wall_ms, f.hipblas_tflops, f.q8_gemm_gflops);
  auto mem = engine.status();
  printf("Metric                  pipeline   dynamic-engine-engram-rnda2 "
         "(reference)\n"
         "PURE_AR tok/s         %10.3f   32.60\nPrefill tok/s         %10.3f   "
         "92-105.5\n"
         "VmSwap kB             %10lu   0\namd-evicted-vram KiB  %10s   0\n",
         p.tok_per_s, f.tok_per_s, mem.vm_swap_kb,
         mem.eviction_readable
             ? std::to_string(mem.amd_evicted_vram_kib).c_str()
             : "n/a");
  if (replay) {
    SpecBenchResult s;
    engine.run_spec_sim_bench(gen, c.use_mtp, &s);
    printf("%s synthetic replay | %d/%d accepted in %d steps | optimistic %.3f "
           "tok/s assuming one measured AR step per batch, no draft overhead\n",
           c.use_mtp ? "MTP + SAM" : "SAM", s.accepted, s.proposed, s.steps,
           s.tok_per_s);
  }
  return (p.vm_swap_kb || p.amd_evicted_vram_kib || mem.vm_swap_kb ||
          mem.amd_evicted_vram_kib)
             ? 1
             : 0;
} catch (const std::exception &e) {
  fprintf(stderr, "%s\n", e.what());
  return 1;
}
