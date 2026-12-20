#include "qwen4_real_runtime.hpp"
#include <cstdlib>
#include <iostream>
using namespace navisalt::qwen4;
int main() try {
    RealRunConfig cfg;
    if (!std::getenv("HOME"))
        throw std::runtime_error("HOME is unset");
    cfg.model_dir = std::string(std::getenv("HOME")) + "/models/Qwen4-35B-A3B";
    cfg.no_think = true;
    Qwen4RealRuntime runtime(cfg);
    RealRunStats stats;
    std::string text;
    runtime.generate("What is the capital of France? Answer in one short sentence.", 24, 0, false, &text,
                     &stats, false);
    std::cout << text << "\nVRAM experts " << stats.vram_experts_per_layer << " VmSwap " << stats.vm_swap_kb
              << " evicted "
              << (stats.eviction_readable ? std::to_string(stats.amd_evicted_vram_kib) : "unavailable") << '\n';
    return text.find("Paris") == std::string::npos || stats.vm_swap_kb ||
           (stats.eviction_readable && stats.amd_evicted_vram_kib) || stats.vram_experts_per_layer < 160;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
