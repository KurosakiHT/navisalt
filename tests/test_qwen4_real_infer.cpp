#include "qwen4_real_runtime.hpp"
#include "../plugins/hip_a2/hip_a2_api.h"
#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <filesystem>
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

static uint16_t f16_bits(float x) {
    _Float16 h = _Float16(x);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}
static float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

// Sparse QSA rules and parity at a context that crosses a four-token block:
// ties pick the earliest blocks, top-512 selection respects the boundary tie,
// causal batch rows never read an incomplete future block, and the split HIP
// kernels match the prior single-head arithmetic described by the scalar
// reference. Batch n=4 is also checked against four n=1 launches.
static void test_sparse_qsa_rules() {
    constexpr int D = 2048, H128 = 128, B = 4, pos = 4094, blocks = 1024;
    constexpr float eps = 1e-6f, theta = 10000.f;
    NavisaltHipA2Ctx *ctx = nullptr;
    auto check = [](int status) {
        if (status)
            throw std::runtime_error("HIP sparse QSA rules test failed");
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

    // Indexer weights: every query head and key row projects the first mixed
    // coordinate to one. Only dims >= 64 survive index rope, so pool keys
    // built there have position-independent scores across the batch.
    std::vector<uint16_t> kweight(H128 * D, 0), qweight(512 * D, 0);
    for (int r = 0; r < H128; r++)
        kweight[r * D] = 0x3f80;
    for (int r = 0; r < 512; r++)
        qweight[r * D] = 0x3f80;
    std::vector<float> mixed(B * D, 0);
    for (int b = 0; b < B; b++)
        mixed[b * D] = 1.f;
    std::vector<float> norm128(128, 1.f), norm256(256, 1.f);
    std::vector<uint16_t> pool(blocks * 128, 0);
    std::vector<float> raw(32 * 128, 0), query(B * 512, 0), scores(B * blocks, 0);
    std::vector<int> selected(B * 512, -1);
    std::vector<A2KV> kv(blocks * 4);
    std::memset(kv.data(), 0, kv.size() * sizeof(A2KV));
    std::vector<float> p(B * 9216, 0), out(B * 4096, 0);

    auto dk = upload(kweight), dq = upload(qweight);
    auto dkn = upload(norm128), dqn = upload(norm128);
    auto dpool = upload(pool);
    auto draw = upload(raw), dquery = upload(query), dscores = upload(scores);
    auto dselected = upload(selected);
    auto dmixed = upload(mixed);
    auto dkv = upload(kv);
    auto dkn256 = upload(norm256), dqn256 = upload(norm256);
    auto dp = upload(p), dout = upload(out);
    A2Index idx{dk, dq, dkn, dqn, dpool, draw, dquery, dscores, dselected, blocks};

    auto set_pool = [&](int kind) {
        for (int j = 0; j < blocks; j++) {
            float factor = 1.f;
            if (kind == 1)
                factor = (j >= 511 && j <= 766) ? 10.f : 1.f;
            else if (kind == 2)
                factor = (j + 1) * 0.0005f;
            for (int d = 64; d < 128; d++)
                pool[j * 128 + d] = f16_bits(factor);
        }
        check(navisalt_hip_a2_h2d(ctx, dpool, pool.data(), pool.size() * 2));
        std::fill(selected.begin(), selected.end(), -1);
        check(navisalt_hip_a2_h2d(ctx, dselected, selected.data(), selected.size() * 4));
        check(navisalt_hip_a2_h2d(ctx, draw, raw.data(), raw.size() * 4));
    };
    auto run = [&](int position, int n) {
        check(navisalt_a2_indexed_attention(ctx, idx, dmixed, dkv, dqn256, dkn256, dp, dout, eps, theta,
                                            position, n));
    };
    auto get_selected = [&]() {
        check(navisalt_hip_a2_d2h(ctx, selected.data(), dselected, selected.size() * 4));
    };
    auto expect = [&](const char *why, int b, int k, int got) {
        if (got != 4 * k)
            throw std::runtime_error(std::string("QSA selection ") + why + " b=" + std::to_string(b) +
                                     " j=" + std::to_string(k) + " got=" + std::to_string(got));
    };

    // All scores tie: earliest 512 completed blocks win.
    set_pool(0);
    run(pos, 1);
    get_selected();
    for (int k = 0; k < 512; k++)
        expect("ties", 0, k, selected[k]);

    // 256 high blocks plus the earliest 256 of the cutoff tie.
    set_pool(1);
    run(pos, 1);
    get_selected();
    for (int k = 0; k < 512; k++)
        expect("cutoff tie", 0, k < 256 ? k : k + 255, selected[k]);

    // Strictly increasing scores: highest 512 blocks, emitted in time order.
    set_pool(2);
    run(pos, 1);
    get_selected();
    for (int k = 0; k < 512; k++)
        expect("top-k", 0, k + 511, selected[k]);

    // Batch rows b=0..2 must stop before block 1023; row b=3 completes it.
    run(4092, 4);
    get_selected();
    for (int b = 0; b < 3; b++)
        for (int k = 0; k < 512; k++)
            if (selected[b * 512 + k] != 4 * (511 + k))
                throw std::runtime_error("Future block leaked into causal row");
    for (int k = 0; k < 512; k++)
        if (selected[3 * 512 + k] != 4 * (512 + k))
            throw std::runtime_error("Completed block missing from causal row");

    // Attention parity with the prior scalar order on real values, including
    // the unpooled tail and the four new KV slots packed by this batch.
    for (int i = 0; i < B * 9216; i++)
        p[i] = float((i * 37 + 101) % 1001 - 500) / 500.f;
    for (int t = 0; t < blocks * 4; t++)
        for (int h = 0; h < 2; h++) {
            kv[t].ks[h] = .01f + .0005f * (t % 11);
            kv[t].vs[h] = .02f + .0003f * (t % 7);
            for (int d = 0; d < 256; d++) {
                kv[t].k[h * 256 + d] = int8_t((t * 13 + h * 29 + d * 7) % 251 - 125);
                kv[t].v[h * 256 + d] = int8_t((t * 17 + h * 23 + d * 11) % 253 - 126);
            }
        }
    set_pool(2);
    check(navisalt_hip_a2_h2d(ctx, dp, p.data(), p.size() * 4));
    check(navisalt_hip_a2_h2d(ctx, dkv, kv.data(), kv.size() * sizeof(A2KV)));
    run(4092, 4);
    std::vector<int> batch_sel(B * 512);
    std::vector<float> batch_out(B * 4096);
    std::vector<A2KV> new_slots(B);
    check(navisalt_hip_a2_d2h(ctx, batch_sel.data(), dselected, batch_sel.size() * 4));
    check(navisalt_hip_a2_d2h(ctx, batch_out.data(), dout, batch_out.size() * 4));
    check(navisalt_hip_a2_d2h(ctx, new_slots.data(), dkv + 4092, new_slots.size() * sizeof(A2KV)));
    for (int b = 0; b < 4; b++)
        for (int k = 0; k < 512; k++) {
            int expected = 4 * (b == 3 ? 512 + k : 511 + k);
            if (batch_sel[b * 512 + k] != expected)
                throw std::runtime_error("Causal attention selected mismatch");
        }
    // Put the batch-packed slots into the host KV view for the scalar check.
    std::copy(new_slots.begin(), new_slots.end(), kv.begin() + 4092);

    double err = 0, base = 0, peak_err = 0;
    for (int b = 0; b < B; b++) {
        int count0 = 4092 + b + 1;
        int tail = count0 / 4 * 4;
        int count = 2048 + count0 % 4;
        for (int h = 0; h < 16; h++) {
            float qn[256], base_q[256];
            const float *pp = p.data() + b * 9216 + h * 512;
            double sq = 0;
            for (int i = 0; i < 256; i++)
                sq += double(pp[i]) * pp[i];
            float scale = float(1.0 / std::sqrt(sq / 256 + eps));
            for (int i = 0; i < 256; i++)
                base_q[i] = pp[i] * scale * norm256[i];
            for (int i = 0; i < 256; i++) {
                float x = base_q[i];
                if (i < 64) {
                    float a = (4092 + b) * std::pow(theta, -float(i % 32) / 32);
                    x = base_q[i] * std::cos(a) +
                        (i < 32 ? -1.f : 1.f) * base_q[i ^ 32] * std::sin(a);
                }
                qn[i] = x;
            }
            float pe = 0;
            for (int i = 0; i < 256; i++)
                pe = std::max(pe, std::abs(qn[i]));
            if (pe > 1e-12f)
                for (int i = 0; i < 256; i++)
                    qn[i] = std::nearbyint(qn[i] * (127.f / pe)) * (pe / 127.f);
            std::vector<float> sc(count);
            int g = h / 8;
            for (int j = 0; j < count; j++) {
                int slot = j < 2048 ? batch_sel[b * 512 + j / 4] + j % 4 : tail + j - 2048;
                float dot = 0;
                for (int d = 0; d < 256; d++)
                    dot += qn[d] * float(kv[slot].k[g * 256 + d]);
                sc[j] = dot * kv[slot].ks[g] / 16;
            }
            float peak = *std::max_element(sc.begin(), sc.end()), mass = 0;
            for (float &x : sc) {
                x = std::exp(x - peak);
                mass += x;
            }
            for (int j = 0; j < count; j++) {
                int slot = j < 2048 ? batch_sel[b * 512 + j / 4] + j % 4 : tail + j - 2048;
                sc[j] = sc[j] / mass * kv[slot].vs[g];
            }
            for (int d = 0; d < 256; d++) {
                float y = 0;
                for (int j = 0; j < count; j++) {
                    int slot = j < 2048 ? batch_sel[b * 512 + j / 4] + j % 4 : tail + j - 2048;
                    y += sc[j] * float(kv[slot].v[g * 256 + d]);
                }
                float value = y * sigmoid(pp[256 + d]);
                int off = b * 4096 + h * 256 + d;
                double e = std::abs(double(batch_out[off]) - value);
                err += e * e;
                base += double(value) * value;
                peak_err = std::max(peak_err, e);
            }
        }
    }
    double rel = std::sqrt(err / std::max(base, 1e-30));
    if (!(rel < 1e-3 && peak_err < 2e-3))
        throw std::runtime_error("Sparse QSA attention parity failed: rel=" + std::to_string(rel) +
                                 " max=" + std::to_string(peak_err));

    // The same four tokens decoded one at a time must match the verify batch.
    set_pool(2);
    for (int t = 0; t < blocks * 4; t++)
        for (int h = 0; h < 2; h++) {
            kv[t].ks[h] = .01f + .0005f * (t % 11);
            kv[t].vs[h] = .02f + .0003f * (t % 7);
            for (int d = 0; d < 256; d++) {
                kv[t].k[h * 256 + d] = int8_t((t * 13 + h * 29 + d * 7) % 251 - 125);
                kv[t].v[h * 256 + d] = int8_t((t * 17 + h * 23 + d * 11) % 253 - 126);
            }
        }
    check(navisalt_hip_a2_h2d(ctx, dkv, kv.data(), kv.size() * sizeof(A2KV)));
    float seq_peak = 0;
    double seq_err = 0, seq_base = 0;
    for (int b = 0; b < B; b++) {
        check(navisalt_a2_indexed_attention(ctx, idx, dmixed + b * D, dkv, dqn256, dkn256, dp + b * 9216,
                                            dout + b * 4096, eps, theta, 4092 + b, 1));
        std::vector<int> sel(512);
        std::vector<float> got(4096);
        check(navisalt_hip_a2_d2h(ctx, sel.data(), dselected, sel.size() * 4));
        check(navisalt_hip_a2_d2h(ctx, got.data(), dout + b * 4096, got.size() * 4));
        for (int k = 0; k < 512; k++) {
            if (sel[k] != batch_sel[b * 512 + k])
                throw std::runtime_error("Batch/sequential sparse selection mismatch");
        }
        for (int i = 0; i < 4096; i++) {
            double e = std::abs(double(got[i]) - batch_out[b * 4096 + i]);
            seq_peak = std::max(seq_peak, float(e));
            seq_err += e * e;
            seq_base += double(batch_out[b * 4096 + i]) * batch_out[b * 4096 + i];
        }
    }
    double seq_rel = std::sqrt(seq_err / std::max(seq_base, 1e-30));
    if (!(seq_rel < 1e-5 && seq_peak < 1e-4))
        throw std::runtime_error("Batch/sequential sparse parity failed: rel=" + std::to_string(seq_rel) +
                                 " max=" + std::to_string(seq_peak));
    for (void *ptr : buffers)
        check(navisalt_hip_a2_free(ctx, ptr));
    navisalt_hip_a2_destroy(ctx);
}

int main() try {
    test_argmax();
    test_sparse_qsa();
    test_sparse_qsa_rules();
    RealRunConfig cfg;
    std::filesystem::path model_dir;
    if (const char *override_dir = std::getenv("NAVISALT_MODEL_DIR");
        override_dir && *override_dir) {
        model_dir = override_dir;
    } else if (const char *home = std::getenv("HOME"); home && *home) {
        model_dir = std::filesystem::path(home) / "models/Qwen4-35B-A3B";
    }
    if (model_dir.empty() || !std::filesystem::exists(model_dir)) {
        std::printf("SKIP: model directory not present: %s\n", model_dir.string().c_str());
        return 77;
    }
    const std::filesystem::path gguf_path = model_dir / "AD-Q4_K_M" /
        "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf";
    const std::filesystem::path cache_path = model_dir / "AD-Q4_K_M" /
        "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf.tiered_v2.n100cache";
    const std::filesystem::path engram_path = model_dir / "engram" /
        "Qwen4-35B-A3B-engram-Q8_0.gguf_file";
    std::error_code ec;
    if (!std::filesystem::exists(gguf_path, ec) || !std::filesystem::exists(cache_path, ec) ||
        !std::filesystem::exists(engram_path, ec)) {
        std::printf("SKIP: model files not present under: %s\n", model_dir.string().c_str());
        return 77;
    }
    cfg.model_dir = model_dir.string();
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
        const std::string first_prompt = "<|im_start|>user\n" + question +
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        const std::string followup = first_prompt + text +
            "<|im_end|>\n<|im_start|>user\nWhich river flows through that city?<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n";
        RealRunStats cached, cold;
        runtime.generate(followup, 12, 0, true, nullptr, &cached, false);
        if (cached.prefix_cached_tokens <= 0 ||
            cached.prefix_cached_tokens != stats.prefill_tokens + stats.decode_tokens)
            throw std::runtime_error("Failed to reuse the full verified prefix");
        // Overwrite live KV while leaving the host checkpoints in the LRU.
        runtime.generate("Unrelated", 1, 0, true, nullptr, nullptr, false);
        runtime.generate(followup, 12, 0, true, nullptr, &cold, false);
        if (cold.prefix_cached_tokens || cold.generated_ids.empty() || cold.generated_ids != cached.generated_ids)
            throw std::runtime_error("Cached and cold greedy continuations differ");
        // Rebuild the prefix in a batch, including the first five generated
        // tokens. The continuation must agree with streaming greedy decode.
        std::string prefix = "The capital of France is", suffix;
        runtime.generate(first_prompt + prefix, 12, 0, true, &suffix, nullptr, false);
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
        if (stats.hc_dn_ms || stats.qsa_ms || stats.ple_ms || stats.moe_ms || stats.lm_head_ms)
            throw std::runtime_error("Timing breakdown populated without profiling");
        // A tool stop aborts mid-stream; keep the stepped KV prefix reusable.
        int pieces = 0;
        std::string partial;
        RealRunStats early;
        runtime.generate(first_prompt, 8, 0, true, &partial, &early, false,
                         [&](const std::string &) { return ++pieces < 2; });
        if (pieces != 2 || early.generated_ids.size() != 2)
            throw std::runtime_error("Early stop did not emit two tokens");
        const std::string extended = first_prompt + partial +
            followup.substr(first_prompt.size() + text.size());
        RealRunStats stopped_cached, stopped_cold;
        std::string stopped_text, stopped_cold_text;
        runtime.generate(extended, 12, 0, true, &stopped_text, &stopped_cached, false);
        if (stopped_cached.prefix_cached_tokens <= early.prefill_tokens)
            throw std::runtime_error("Early stop lost the stepped KV prefix");
        runtime.generate("Unrelated", 1, 0, true, nullptr, nullptr, false);
        runtime.generate(extended, 12, 0, true, &stopped_cold_text, &stopped_cold, false);
        if (stopped_cold.prefix_cached_tokens || stopped_cached.generated_ids.empty() ||
            stopped_cached.generated_ids != stopped_cold.generated_ids ||
            stopped_text != stopped_cold_text)
            throw std::runtime_error("Early stop cached continuation differs from cold run");
    }
    for (auto mode : {SpecMode::SAM_ONLY, SpecMode::MTP}) {
        cfg.spec_mode = mode;
        cfg.profile = mode == SpecMode::MTP;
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
        const bool profiled = mode == SpecMode::MTP;
        if (profiled ? !(stats.hc_dn_ms > 0 && stats.qsa_ms > 0 && stats.ple_ms > 0 && stats.moe_ms > 0 &&
                         stats.lm_head_ms > 0)
                     : (stats.hc_dn_ms || stats.qsa_ms || stats.ple_ms || stats.moe_ms ||
                        stats.lm_head_ms))
            throw std::runtime_error("Decode timing breakdown does not follow profile switch");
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
