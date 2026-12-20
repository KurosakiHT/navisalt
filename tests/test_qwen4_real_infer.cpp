#include "qwen4_real_runtime.hpp"
#include "../plugins/hip_a2/hip_a2_api.h"
#include <cstdlib>
#include <cmath>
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
// The final token completes a higher-scoring block. Earlier queries must
// see only its unpooled causal prefix, even in a single four-row launch.
static void test_sparse_qsa() {
    NavisaltHipA2Ctx *ctx = nullptr;
    auto check = [](int status) {
        if (status)
            throw std::runtime_error("HIP sparse QSA test failed");
    };
    check(navisalt_hip_a2_create(&ctx));
    std::vector<void *> buffers;
    auto upload = [&]<class T>(const std::vector<T> &v) {
        void *p = nullptr;
        size_t bytes = v.size() * sizeof(T);
        check(navisalt_hip_a2_malloc(ctx, &p, bytes));
        buffers.push_back(p);
        check(navisalt_hip_a2_h2d(ctx, p, v.data(), bytes));
        return static_cast<T *>(p);
    };
    auto zeros = [&](int n) { return upload(std::vector<float>(n)); };
    std::vector<uint16_t> w(512 * 2048);
    w[64 * 2048] = 0x3f80; // 1 BF16 in a non-rotated dimension
    auto weight = upload(w);
    auto norm = upload(std::vector<float>(256, 1.f));
    A2Index idx{weight,
                weight,
                norm,
                norm,
                upload(std::vector<uint16_t>(513 * 128)),
                zeros(32 * 128),
                zeros(4 * 512),
                zeros(4 * 513),
                upload(std::vector<int>(4 * 512, -1)),
                513};
    std::vector<float> p(4 * 9216);
    for (int b = 0; b < 4; b++)
        p[b * 9216 + 8192 + 512] = 127;
    auto out = zeros(4 * 4096);
    check(navisalt_a2_indexed_attention(ctx, idx, upload(std::vector<float>(4 * 2048, 1.f)),
                                        upload(std::vector<A2KV>(2052)), norm, norm, upload(p), out, 1e-6f,
                                        10000, 2048, 4));
    int selected[4][512];
    float values[4][4096];
    check(navisalt_hip_a2_d2h(ctx, selected, idx.selected, sizeof selected));
    check(navisalt_hip_a2_d2h(ctx, values, out, sizeof values));
    for (int b = 0; b < 4; b++) {
        for (int j = 0; j < 512; j++)
            if (selected[b][j] != 4 * (j + (b == 3 && j == 511)))
                throw std::runtime_error("Incorrect QSA top blocks");
        float expected = .5f * 127 * (b + 1) / (2048 + (b + 1) % 4);
        if (!(std::abs(values[b][0] - expected) < 1e-6f))
            throw std::runtime_error("Incorrect sparse attention tail");
    }
    for (auto p : buffers)
        check(navisalt_hip_a2_free(ctx, p));
    navisalt_hip_a2_destroy(ctx);
}
int main() try {
    test_argmax();
    test_sparse_qsa();
    RealRunConfig cfg;
    if (!std::getenv("HOME"))
        throw std::runtime_error("HOME is unset");
    cfg.model_dir = std::string(std::getenv("HOME")) + "/models/Qwen4-35B-A3B";
    cfg.no_think = true;
    const std::string question = "What is the capital of France? Answer in one short sentence.";
    std::vector<int32_t> expected;
    {
        Qwen4RealRuntime runtime(cfg);
        RealRunStats stats;
        std::string text;
        runtime.generate(question, 32, 0, false, &text, &stats, false);
        std::cout << text << "\nVRAM experts " << stats.vram_experts_per_layer << " VmSwap "
                  << stats.vm_swap_kb << " evicted "
                  << (stats.eviction_readable ? std::to_string(stats.amd_evicted_vram_kib) : "unavailable")
                  << '\n';
        if (text.find("Paris") == std::string::npos || stats.vm_swap_kb ||
            (stats.eviction_readable && stats.amd_evicted_vram_kib))
            return 1;
        expected = stats.generated_ids;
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
        if (cache.find("L1") == std::string::npos ||
            (cache.find("cache") == std::string::npos && cache.find("Cache") == std::string::npos) ||
            stats.vm_swap_kb || (stats.eviction_readable && stats.amd_evicted_vram_kib) ||
            stats.vram_experts_per_layer < 160)
            return 1;
    }
    for (auto mode : {SpecMode::SAM_ONLY, SpecMode::MTP}) {
        cfg.spec_mode = mode;
        cfg.seed = 0x123456789ABCDEFULL;
        cfg.top_k = 8;
        cfg.top_p = 0.9f;
        Qwen4RealRuntime runtime(cfg);
        RealRunStats stats;
        std::string text;
        runtime.generate(question, 32, 0, false, &text, &stats, false);
        if (stats.generated_ids != expected || text.find("Paris") == std::string::npos || stats.vm_swap_kb ||
            (stats.eviction_readable && stats.amd_evicted_vram_kib) || !stats.spec_steps ||
            (mode == SpecMode::MTP && !stats.mtp_ms))
            throw std::runtime_error("Speculation parity or memory check failed: " + text);
        for (float temp : {1.0f, 0.7f}) {
            RealRunStats first, second;
            std::string first_text, second_text;
            runtime.generate(question, 12, temp, false, &first_text, &first, false);
            runtime.generate(question, 12, temp, false, &second_text, &second, false);
            if (first.generated_ids.empty() || first.generated_ids != second.generated_ids ||
                first_text != second_text || first.vm_swap_kb || second.vm_swap_kb ||
                (first.eviction_readable && first.amd_evicted_vram_kib) ||
                (second.eviction_readable && second.amd_evicted_vram_kib) ||
                first.generated_ids.size() > 12 || !first.spec_steps || !second.spec_steps)
                throw std::runtime_error("Stochastic speculative seed/rollback check failed");
        }
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
