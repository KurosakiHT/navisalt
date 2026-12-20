#include "qwen4_real_runtime.hpp"
#include <charconv>
#include <cstdio>
#include <iostream>
using namespace navisalt::qwen4;
int main(int argc, char **argv) try {
    RealRunConfig cfg;
    std::string prompt;
    int gen = 32;
    float temp = 0;
    bool raw = false;
    for (int i = 1; i < argc; i++) {
        std::string flag = argv[i];
        auto value = [&]() {
            if (++i >= argc)
                throw std::invalid_argument("Missing value for " + flag);
            return std::string_view(argv[i]);
        };
        auto number = [&](auto &dst) {
            auto v = value();
            auto end = v.data() + v.size();
            auto result = std::from_chars(v.data(), end, dst);
            if (result.ec != std::errc{} || result.ptr != end)
                throw std::invalid_argument("Bad value for " + flag);
        };
        if (flag == "--model")
            cfg.model_dir = value();
        else if (flag == "--prompt")
            prompt = value();
        else if (flag == "--gen")
            number(gen);
        else if (flag == "--temp")
            number(temp);
        else if (flag == "--max-seq")
            number(cfg.max_seq);
        else if (flag == "--reserve-mib")
            number(cfg.vram_reserve_mib);
        else if (flag == "--threads")
            number(cfg.threads);
        else if (flag == "--raw")
            raw = true;
        else if (flag == "--no-think")
            cfg.no_think = true;
        else if (flag == "--sieve")
            cfg.use_sieve_lm_head = true;
        else
            throw std::invalid_argument("Unknown flag " + flag);
    }
    if (cfg.model_dir.empty() || prompt.empty())
        throw std::invalid_argument(
            "Usage: navisalt_run --model DIR --prompt TEXT [--gen N] [--temp T] [--raw] [--no-think] [--sieve] "
            "[--threads N] [--max-seq N] [--reserve-mib N]");
    Qwen4RealRuntime rt(cfg);
    RealRunStats s;
    rt.generate(prompt, gen, temp, raw, nullptr, &s, true);
    std::cout << std::endl;
    double n = std::max(1, s.decode_tokens);
    fprintf(stderr,
            "prefill   %.3f tok/s (%d tokens, %.3f ms)\nPURE_AR   %.3f tok/s (%d steps, %.3f ms)\n"
            "ms/t      HC+DN %.3f   QSA %.3f   PLE %.3f   MoE %.3f   lm_head %.3f\n"
            "VRAM experts %d/256 per layer   CPU overflow hits %lu\nVmRSS %lu kB   VmSwap %lu kB   "
            "amd-evicted-vram %s\n",
            s.prefill_tok_s, s.prefill_tokens, s.prefill_ms, s.decode_tok_s, s.decode_tokens, s.decode_ms,
            s.hc_dn_ms / n, s.qsa_ms / n, s.ple_ms / n, s.moe_ms / n, s.lm_head_ms / n,
            s.vram_experts_per_layer, s.cpu_overflow_hits, s.vm_rss_kb, s.vm_swap_kb,
            s.eviction_readable ? (std::to_string(s.amd_evicted_vram_kib) + " KiB").c_str() : "unavailable");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
