#include "qwen4_real_runtime.hpp"
#include "../plugins/hip_a2/hip_a2_api.h"
#include <cstdlib>
#include <iostream>
#include <vector>
using namespace navisalt::qwen4;
// Cover the ragged final reduction group and the first-index tie rule.
static void test_argmax() {
    NavisaltHipA2Ctx *ctx = nullptr;
    void *scores = nullptr, *id = nullptr;
    auto check = [](int status) {
        if (status)
            throw std::runtime_error("HIP argmax test failed");
    };
    check(navisalt_hip_a2_create(&ctx));
    std::vector<float> logits(248320, -9.f);
    size_t bytes = logits.size() * sizeof(float);
    check(navisalt_hip_a2_malloc(ctx, &scores, bytes));
    check(navisalt_hip_a2_malloc(ctx, &id, sizeof(int)));
    for (int expected : {248319, 65537, 0}) {
        logits[expected] = -1;
        check(navisalt_hip_a2_h2d(ctx, scores, logits.data(), bytes));
        check(navisalt_a2_argmax(ctx, static_cast<float *>(scores), static_cast<int *>(id)));
        int got;
        check(navisalt_hip_a2_d2h(ctx, &got, id, sizeof got));
        if (got != expected)
            throw std::runtime_error("Wrong greedy token");
    }
    check(navisalt_hip_a2_free(ctx, id));
    check(navisalt_hip_a2_free(ctx, scores));
    navisalt_hip_a2_destroy(ctx);
}
int main() try {
    test_argmax();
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
              << (stats.eviction_readable ? std::to_string(stats.amd_evicted_vram_kib) : "unavailable")
              << '\n';
    if (text.find("Paris") == std::string::npos || stats.vm_swap_kb ||
        (stats.eviction_readable && stats.amd_evicted_vram_kib))
        return 1;
    // Rebuild the prefix in a batch, including the first five generated
    // tokens. The continuation must agree with streaming greedy decode.
    std::string prefix = "The capital of France is", suffix;
    runtime.generate(
        "<|im_start|>user\nWhat is the capital of France? Answer in one short sentence.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n" +
            prefix,
        12, 0, true, &suffix, nullptr, false);
    if (prefix + suffix != text)
        throw std::runtime_error("Batched continuation differs: " + suffix);
    std::string cache;
    runtime.generate("Explain how a CPU L1 cache works.", 128, 0, false, &cache, &stats, false);
    std::cout << cache << '\n';
    return cache.find("L1") == std::string::npos ||
           (cache.find("cache") == std::string::npos && cache.find("Cache") == std::string::npos) ||
           stats.vm_swap_kb || (stats.eviction_readable && stats.amd_evicted_vram_kib) ||
           stats.vram_experts_per_layer < 160;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
