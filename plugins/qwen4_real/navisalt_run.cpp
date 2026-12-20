#include <fstream>
#include "qwen4_real_runtime.hpp"
#include <charconv>
#include <cstdio>
#include <iostream>
using namespace navisalt::qwen4;
int main(int argc, char **argv) try {
    RealRunConfig cfg;
    std::string prompt, ids_path;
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
        else if (flag == "--prompt-file") {
            std::ifstream file{std::string(value())};
            if (!file)
                throw std::runtime_error("Cannot open prompt file");
            prompt.assign(std::istreambuf_iterator<char>(file), {});
        } else if (flag == "--mtp")
            cfg.spec_mode = SpecMode::MTP;
        else if (flag == "--sam-only")
            cfg.spec_mode = SpecMode::SAM_ONLY;
        else if (flag == "--no-spec")
            cfg.spec_mode = SpecMode::NONE;
        else if (flag == "--token-ids")
            ids_path = value();
        else if (flag == "--gen")
            number(gen);
        else if (flag == "--temp")
            number(temp);
        else if (flag == "--top-p")
            number(cfg.top_p);
        else if (flag == "--top-k")
            number(cfg.top_k);
        else if (flag == "--presence-penalty")
            number(cfg.presence_penalty);
        else if (flag == "--seed")
            number(cfg.seed);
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
            "Usage: navisalt_run --model DIR (--prompt TEXT | --prompt-file PATH) [--mtp | --sam-only | "
            "--no-spec] [--token-ids FILE] [--gen N] [--temp T] [--top-p P] [--top-k K] "
            "[--presence-penalty F] [--seed S] "
            "[--raw] [--no-think] [--sieve] [--threads N] [--max-seq N] [--reserve-mib N]");
    // Benchmark output includes the per-component decode timing breakdown.
    cfg.profile = true;
    Qwen4RealRuntime rt(cfg);
    RealRunStats s;
    rt.generate(prompt, gen, temp, raw, nullptr, &s, true);
    std::cout << std::endl;
    if (!ids_path.empty()) {
        std::ofstream ids(ids_path);
        for (auto id : s.generated_ids)
            ids << id << '\n';
        if (!ids.flush())
            throw std::runtime_error("Cannot write token IDs");
    }
    double n = std::max(1, s.decode_tokens);
    const char *mode = cfg.spec_mode == SpecMode::NONE       ? "PURE_AR"
                       : cfg.spec_mode == SpecMode::SAM_ONLY ? "SAM_ONLY"
                                                             : "MTP";
    fprintf(stderr, "spec_mode=%s steps=%lu mean_accept_len=%.3f mtp_ms=%.3f verify_ms=%.3f best_tok_s=%.3f",
            mode, s.spec_steps, s.mean_accept_len, s.mtp_ms, s.verify_ms, s.best_tok_s);
    auto rate = [](const char *name, uint64_t a, uint64_t p) {
        fprintf(stderr, " %s=%lu/%lu(%.2f%%)", name, a, p, p ? 100. * a / p : 0.);
    };
    rate("d1", s.d1_accepted, s.d1_proposed);
    rate("d2", s.d2_accepted, s.d2_proposed);
    rate("d3", s.d3_accepted, s.d3_proposed);
    rate("suf", s.suf_accepted, s.suf_proposed);
    fprintf(stderr, "\n");
    fprintf(stderr,
            "prefill   %.3f tok/s (%d tokens, %.3f ms)\ndecode    %.3f tok/s (%d steps, %.3f ms)\n"
            "ms/t      HC+DN %.3f   QSA %.3f   PLE %.3f   MoE %.3f   lm_head %.3f\n"
            "VRAM experts %d/256 per layer\nVmRSS %lu kB   VmSwap %lu kB   "
            "amd-evicted-vram %s\n",
            s.prefill_tok_s, s.prefill_tokens, s.prefill_ms, s.decode_tok_s, s.decode_tokens, s.decode_ms,
            s.hc_dn_ms / n, s.qsa_ms / n, s.ple_ms / n, s.moe_ms / n, s.lm_head_ms / n,
            s.vram_experts_per_layer, s.vm_rss_kb, s.vm_swap_kb,
            s.eviction_readable ? (std::to_string(s.amd_evicted_vram_kib) + " KiB").c_str() : "unavailable");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
