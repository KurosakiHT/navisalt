#include "moe_scheduler.hpp"

#include "navisalt/hardware_probe.hpp"
#include "navisalt/plugin_registry.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    return 1;
}

bool test_tracker_and_profile() {
    using namespace navisalt::moe;

    ExpertFrequencyTracker tracker(40, 256, 0.0f);
    const int32_t routed[] = {5, 17, 42, 99};
    for (int i = 0; i < 7; ++i) {
        tracker.record_routing(2, routed, 4);
    }
    if (tracker.hit_count(2, 5) != 7 || tracker.hit_count(2, 17) != 7 ||
        tracker.hit_count(2, 42) != 7 || tracker.hit_count(2, 99) != 7) {
        return fail("hit counters incorrect after record_routing");
    }
    const int32_t invalid_ids[] = {-1, 256, 7, 1000};
    tracker.record_routing(2, invalid_ids, 4);
    if (tracker.hit_count(2, 7) != 1 || tracker.hit_count(2, 5) != 7) {
        return fail("record_routing invalid-id handling incorrect");
    }
    tracker.record_routing(40, routed, 4); // invalid layer ignored
    tracker.record_routing(2, nullptr, 4);
    tracker.record_routing(2, routed, 0);

    const std::string path =
        (std::filesystem::path("/tmp/opencode") /
         ("navisalt_moe_profile_" + std::to_string(static_cast<long>(::getpid())) + ".q4hp"))
            .string();
    if (!tracker.save_profile(path)) return fail("save_profile failed");

    {
        std::ifstream in(path, std::ios::binary);
        uint32_t hdr[4]{};
        in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        const uintmax_t file_bytes = std::filesystem::file_size(path);
        if (!in || hdr[0] != 0x50483451U || hdr[1] != 2U || hdr[2] != 40U || hdr[3] != 256U) {
            return fail("Q4HP header mismatch");
        }
        if (file_bytes != sizeof(hdr) + 40ULL * 256ULL *
                                          (sizeof(uint32_t) + sizeof(float) + sizeof(uint8_t))) {
            return fail("Q4HP file size mismatch");
        }
    }

    ExpertFrequencyTracker loaded(40, 256, 0.0f);
    if (!loaded.load_profile(path)) return fail("load_profile failed");
    if (loaded.hit_count(2, 5) != 7 || loaded.hit_count(2, 7) != 1 ||
        loaded.hit_count(2, 42) != 7 || loaded.hit_count(0, 0) != 0) {
        return fail("profile round-trip hit mismatch");
    }
    if (loaded.recent_score(2, 5) != tracker.recent_score(2, 5)) {
        return fail("profile round-trip EMA mismatch for default tracker");
    }

    ExpertFrequencyTracker wrong_shape(40, 128, 0.0f);
    if (wrong_shape.load_profile(path)) return fail("load_profile accepted wrong dimensions");
    {
        std::ofstream corrupt(path, std::ios::binary | std::ios::trunc);
        const uint32_t bad[4] = {0x12345678U, 2U, 40U, 256U};
        corrupt.write(reinterpret_cast<const char*>(bad), sizeof(bad));
    }
    ExpertFrequencyTracker corrupt_load(40, 256, 0.0f);
    if (corrupt_load.load_profile(path)) return fail("load_profile accepted corrupt magic");
    {
        std::ofstream old_format(path, std::ios::binary | std::ios::trunc);
        const uint32_t v1[4] = {0x50483451U, 1U, 40U, 256U};
        old_format.write(reinterpret_cast<const char*>(v1), sizeof(v1));
        std::vector<uint32_t> old_hits(40U * 256U, 0U);
        old_hits[2U * 256U + 5U] = 7U;
        old_format.write(reinterpret_cast<const char*>(old_hits.data()),
                         static_cast<std::streamsize>(old_hits.size() * sizeof(uint32_t)));
    }
    ExpertFrequencyTracker old_load(40, 256, 0.0f);
    if (!old_load.load_profile(path) || old_load.hit_count(2, 5) != 7) {
        return fail("default tracker failed to load old v1 profile");
    }
    ExpertFrequencyTracker old_ema_load(40, 256, 0.25f);
    if (old_ema_load.load_profile(path)) {
        return fail("EMA tracker accepted old v1 profile");
    }
    {
        std::ofstream unknown_version(path, std::ios::binary | std::ios::trunc);
        const uint32_t v9[4] = {0x50483451U, 9U, 40U, 256U};
        unknown_version.write(reinterpret_cast<const char*>(v9), sizeof(v9));
    }
    ExpertFrequencyTracker unknown_load(40, 256, 0.0f);
    if (unknown_load.load_profile(path)) return fail("load_profile accepted unknown version");
    if (!tracker.save_profile(path)) return fail("second save_profile failed");
    {
        std::ofstream truncate(path, std::ios::binary | std::ios::app);
        truncate.write("x", 1);
    }
    ExpertFrequencyTracker trailing_load(40, 256, 0.0f);
    if (trailing_load.load_profile(path)) return fail("load_profile accepted trailing corruption");
    std::filesystem::resize_file(path, 64);
    ExpertFrequencyTracker truncated_load(40, 256, 0.0f);
    if (truncated_load.load_profile(path)) return fail("load_profile accepted truncated profile");

    // Persist EMA and VRAM residency independently of cumulative hit counts.
    ExpertFrequencyTracker ema_tracker(8, 16, 0.5f);
    const int32_t old_hot[] = {1};
    for (int i = 0; i < 8; ++i) ema_tracker.record_routing(1, old_hot, 1);
    const int32_t new_hot[] = {2};
    for (int i = 0; i < 4; ++i) ema_tracker.record_routing(1, new_hot, 1);
    if (!(ema_tracker.recent_score(1, 2) > ema_tracker.recent_score(1, 1)) ||
        ema_tracker.hit_count(1, 1) <= ema_tracker.hit_count(1, 2)) {
        return fail("EMA test setup did not separate hits from recent score");
    }
    ema_tracker.set_vram_resident(1, {2, 3});
    if (!ema_tracker.save_profile(path)) return fail("EMA save_profile failed");
    ExpertFrequencyTracker ema_loaded(8, 16, 0.5f);
    if (!ema_loaded.load_profile(path)) return fail("EMA load_profile failed");
    if (ema_loaded.hit_count(1, 1) != 8 || ema_loaded.hit_count(1, 2) != 4 ||
        std::fabs(ema_loaded.recent_score(1, 1) - ema_tracker.recent_score(1, 1)) > 1e-6f ||
        std::fabs(ema_loaded.recent_score(1, 2) - ema_tracker.recent_score(1, 2)) > 1e-6f) {
        return fail("profile round-trip EMA/hit mismatch");
    }
    if (!ema_loaded.is_vram_resident(1, 2) || !ema_loaded.is_vram_resident(1, 3) ||
        ema_loaded.is_vram_resident(1, 1)) {
        return fail("profile round-trip residency mismatch");
    }
    const ExpertPlacementPlan ema_plan = ema_loaded.plan_tiering(1, 1, 0);
    if (!ema_plan.is_vram[2] || ema_plan.pending_swaps.size() != 1 ||
        ema_plan.pending_swaps[0].evict_eid != 3 ||
        ema_plan.pending_swaps[0].promote_eid != ExpertPlacementPlan::kNoExpert) {
        return fail("loaded EMA/residency did not drive tiering plan");
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);

    // Core pinning protection against a sudden topic shift.
    ExpertFrequencyTracker pin_tracker(40, 256, 0.1f);
    std::vector<int32_t> core_ids(32);
    std::iota(core_ids.begin(), core_ids.end(), 0);
    for (int i = 0; i < 100; ++i) {
        pin_tracker.record_routing(5, core_ids.data(), 32);
    }
    std::vector<int32_t> shift_ids(32);
    std::iota(shift_ids.begin(), shift_ids.end(), 100);
    for (int i = 0; i < 20; ++i) {
        pin_tracker.record_routing(5, shift_ids.data(), 32);
    }

    const ExpertPlacementPlan pinned = pin_tracker.plan_tiering(5, 48, 32);
    if (pinned.is_vram.size() != 256 || pinned.vram_experts.size() != 48 ||
        pinned.cpu_experts.size() != 208) {
        return fail("plan_tiering vram_budget sizing incorrect");
    }
    for (int e = 0; e < 32; ++e) {
        if (!pinned.is_vram[static_cast<size_t>(e)]) {
            return fail("core expert not pinned against topic shift");
        }
    }
    for (int e = 100; e < 116; ++e) {
        if (!pinned.is_vram[static_cast<size_t>(e)]) {
            return fail("hot shifted-topic expert not promoted by EMA score");
        }
    }

    const ExpertPlacementPlan unpinned = pin_tracker.plan_tiering(5, 48, 0);
    int unpinned_core = 0;
    for (int e = 0; e < 32; ++e) {
        if (unpinned.is_vram[static_cast<size_t>(e)]) ++unpinned_core;
    }
    if (unpinned_core >= 32) {
        return fail("topic shift did not displace unpinned core experts");
    }

    // Exact pending swaps are only the delta between residency and desired plan.
    ExpertFrequencyTracker swap_tracker(40, 256, 0.0f);
    std::vector<int32_t> hot_ids(10);
    std::iota(hot_ids.begin(), hot_ids.end(), 10);
    for (int i = 0; i < 10; ++i) {
        swap_tracker.record_routing(1, hot_ids.data(), 10);
    }
    std::vector<uint16_t> resident;
    for (uint16_t e = 5; e <= 12; ++e) resident.push_back(e);
    swap_tracker.set_vram_resident(1, resident);
    if (!swap_tracker.is_vram_resident(1, 5) || swap_tracker.is_vram_resident(1, 13)) {
        return fail("set_vram_resident/is_vram_resident incorrect");
    }
    const ExpertPlacementPlan plan = swap_tracker.plan_tiering(1, 8, 0);
    if (plan.vram_experts.size() != 8 || plan.cpu_experts.size() != 248) {
        return fail("swap plan sizing incorrect");
    }
    for (int e = 10; e <= 17; ++e) {
        if (!plan.is_vram[static_cast<size_t>(e)]) return fail("expected hot expert not selected");
    }
    for (int e = 5; e <= 9; ++e) {
        if (plan.is_vram[static_cast<size_t>(e)]) return fail("expected cold expert still selected");
    }
    if (plan.pending_swaps.size() != 5) return fail("pending_swaps delta size incorrect");
    for (size_t i = 0; i < plan.pending_swaps.size(); ++i) {
        const auto op = plan.pending_swaps[i];
        if (op.evict_eid != static_cast<uint16_t>(5 + i) ||
            op.promote_eid != static_cast<uint16_t>(13 + i)) {
            return fail("pending_swaps delta pairing incorrect");
        }
    }
    if (!swap_tracker.is_vram_resident(1, 5) ||
        swap_tracker.is_vram_resident(1, 13)) {
        return fail("plan_tiering mutated residency state");
    }

    std::printf("PASS: tracker hits/Q4HP round-trip, core pinning 32/32 protected (unpinned kept %d/32), pending_swaps=%zu\n",
                unpinned_core, plan.pending_swaps.size());
    return true;
}

void expert_output(int expert_id, int hidden_dim, float* out) {
    const float base = static_cast<float>(expert_id % 19 - 9) * 0.0625f;
    for (int i = 0; i < hidden_dim; ++i) {
        const int v = (expert_id * 37 + i * 29) % 41 - 20;
        out[i] = base + static_cast<float>(v) * 0.03125f +
                 static_cast<float>(i % 7 - 3) * 0.015625f;
    }
}

bool run_parity_case(const char* label,
                     const std::vector<uint16_t>& resident,
                     size_t want_gpu,
                     size_t want_cpu,
                     double* max_err_out) {
    using namespace navisalt::moe;
    constexpr int kHidden = 64;
    constexpr int kExperts = 8;
    const int32_t ids[kExperts] = {11, 22, 33, 44, 55, 66, 77, 88};
    const float weights[kExperts] = {0.20f, 0.15f, 0.10f, 0.18f,
                                     0.07f, 0.12f, 0.09f, 0.09f};

    ExpertFrequencyTracker tracker(40, 256, 0.0f);
    tracker.set_vram_resident(0, resident);

    HybridMoeDispatcher dispatcher;
    const GpuBatchFn gpu_fn = [&](const int32_t* batch_ids, int count, float* out_batch) {
        for (int b = 0; b < count; ++b) {
            expert_output(batch_ids[b], kHidden,
                          out_batch + static_cast<size_t>(b) * kHidden);
        }
    };
    const CpuExpertFn cpu_fn = [&](int expert_id, float* out) {
        expert_output(expert_id, kHidden, out);
    };

    std::vector<float> got(kHidden, 0.0f);
    const HybridMoeResult res = dispatcher.dispatch_layer(
        0, tracker, ids, weights, kExperts, kHidden, gpu_fn, cpu_fn, got.data());

    if (res.gpu_count != want_gpu || res.cpu_count != want_cpu) {
        std::fprintf(stderr, "FAIL: %s split mismatch gpu=%zu cpu=%zu\n",
                     label, res.gpu_count, res.cpu_count);
        return false;
    }

    std::vector<float> ref(kHidden, 0.0f);
    std::vector<float> tmp(kHidden, 0.0f);
    for (int j = 0; j < kExperts; ++j) {
        expert_output(ids[j], kHidden, tmp.data());
        for (int i = 0; i < kHidden; ++i) {
            ref[static_cast<size_t>(i)] += weights[j] * tmp[static_cast<size_t>(i)];
        }
    }

    double max_err = 0.0;
    for (int i = 0; i < kHidden; ++i) {
        max_err = std::max(max_err, std::fabs(static_cast<double>(got[i]) -
                                              static_cast<double>(ref[i])));
    }
    if (max_err_out) *max_err_out = max_err;
    if (!(max_err < 1e-5)) {
        std::fprintf(stderr, "FAIL: %s max_abs_err=%.3e\n", label, max_err);
        return false;
    }
    return true;
}

bool test_hybrid_parity(double* max_err_out) {
    using namespace navisalt::moe;

    const std::vector<uint16_t> mixed = {11, 22, 33, 44, 55, 66};
    const std::vector<uint16_t> all8 = {11, 22, 33, 44, 55, 66, 77, 88};
    const std::vector<uint16_t> none;

    double mixed_err = 0.0;
    double gpu_err = 0.0;
    double cpu_err = 0.0;
    if (!run_parity_case("mixed 6GPU+2CPU", mixed, 6, 2, &mixed_err)) return false;
    if (!run_parity_case("pure 8GPU", all8, 8, 0, &gpu_err)) return false;
    if (!run_parity_case("pure 8CPU", none, 0, 8, &cpu_err)) return false;

    const double overall = std::max(mixed_err, std::max(gpu_err, cpu_err));
    if (max_err_out) *max_err_out = overall;
    std::printf("PASS: hybrid parity mixed_6gpu_2cpu_err=%.3e pure_8gpu_err=%.3e pure_8cpu_err=%.3e\n",
                mixed_err, gpu_err, cpu_err);
    return true;
}

bool test_overlap(double* overlap_ratio_out) {
    using namespace navisalt::moe;

    navisalt::PluginRegistry reg;
    std::vector<std::string> errors;
    reg.load_directory(NAVISALT_PLUGIN_DIR, &errors);
    const auto* avx2_p = reg.find(NAVISALT_PLUGIN_BACKEND, "avx2");
    if (!avx2_p || !avx2_p->as_backend()) return fail("avx2 backend plugin not loaded");
    const auto* avx2 = avx2_p->as_backend();
    void* cctx = nullptr;
    if (avx2->init(&cctx, nullptr) != 0) return fail("avx2 init failed");

    const auto* hip_p = reg.find(NAVISALT_PLUGIN_BACKEND, "rdna2_hip");
    const NavisaltBackendVTable* hip = nullptr;
    void* hctx = nullptr;
    if (hip_p && hip_p->as_backend()) {
        const auto* cand = hip_p->as_backend();
        void* maybe_ctx = nullptr;
        if (cand->init(&maybe_ctx, nullptr) == 0) {
            NavisaltBackendCaps caps{};
            if (cand->get_caps(maybe_ctx, &caps) == 0 && caps.is_gpu) {
                hip = cand;
                hctx = maybe_ctx;
            } else if (cand->shutdown) {
                cand->shutdown(maybe_ctx);
            }
        }
    }
    const bool use_hip = hip != nullptr;

    constexpr int kRows = 32;
    constexpr int kCols = 1024;
    constexpr int kHidden = 64;
    constexpr int kK = 8;
    std::vector<float> wg(static_cast<size_t>(kRows) * kCols);
    std::vector<float> wc(static_cast<size_t>(kRows) * kCols);
    std::vector<float> xg(kCols), xc(kCols);
    std::vector<float> yg(kRows, 0.0f), yc(kRows, 0.0f);
    for (size_t i = 0; i < wg.size(); ++i) {
        wg[i] = static_cast<float>((i % 17) - 8) * 0.03125f;
        wc[i] = static_cast<float>((i % 13) - 6) * 0.03125f;
    }
    for (int i = 0; i < kCols; ++i) {
        xg[static_cast<size_t>(i)] = static_cast<float>((i % 11) - 5) * 0.0625f;
        xc[static_cast<size_t>(i)] = static_cast<float>((i % 7) - 3) * 0.0625f;
    }

    const int32_t ids[kK] = {0, 1, 2, 3, 4, 5, 6, 7};
    const float weights[kK] = {0.125f, 0.125f, 0.125f, 0.125f,
                               0.125f, 0.125f, 0.125f, 0.125f};
    ExpertFrequencyTracker tracker(40, 256, 0.0f);
    tracker.set_vram_resident(0, {0, 1, 2, 3});

    const auto per_expert = std::chrono::milliseconds(15);
    bool gpu_work_ok = true;
    bool cpu_work_ok = true;

    const GpuBatchFn gpu_fn = [&](const int32_t* batch_ids, int count, float* out_batch) {
        const auto deadline =
            std::chrono::steady_clock::now() + per_expert * std::max(count, 1);
        while (std::chrono::steady_clock::now() < deadline) {
            if (use_hip) {
                if (hip->gemv_f32(hctx, wg.data(), xg.data(), yg.data(), kRows, kCols) != 0) {
                    gpu_work_ok = false;
                    break;
                }
            } else {
                if (avx2->gemv_f32(cctx, wg.data(), xg.data(), yg.data(), kRows, kCols) != 0) {
                    gpu_work_ok = false;
                    break;
                }
            }
        }
        for (int b = 0; b < count; ++b) {
            expert_output(batch_ids[b], kHidden,
                          out_batch + static_cast<size_t>(b) * kHidden);
        }
    };
    const CpuExpertFn cpu_fn = [&](int expert_id, float* out) {
        const auto deadline = std::chrono::steady_clock::now() + per_expert;
        while (std::chrono::steady_clock::now() < deadline) {
            if (avx2->gemv_f32(cctx, wc.data(), xc.data(), yc.data(), kRows, kCols) != 0) {
                cpu_work_ok = false;
                break;
            }
        }
        expert_output(expert_id, kHidden, out);
    };

    HybridMoeDispatcher dispatcher;
    std::vector<float> out(kHidden, 0.0f);
    const HybridMoeResult res = dispatcher.dispatch_layer(
        0, tracker, ids, weights, kK, kHidden, gpu_fn, cpu_fn, out.data());

    if (!gpu_work_ok || !cpu_work_ok) return fail("backend gemv_f32 failed during overlap test");
    if (res.gpu_count != 4 || res.cpu_count != 4) {
        return fail("overlap split expected 4 GPU + 4 CPU");
    }
    if (!(res.gpu_ms > 0.0 && res.cpu_ms > 0.0 && res.wall_ms > 0.0)) {
        return fail("overlap timings must be positive");
    }
    const double threshold = (res.gpu_ms + res.cpu_ms) * 0.85;
    if (!(res.wall_ms < threshold)) {
        std::fprintf(stderr,
                     "FAIL: no overlap gpu_ms=%.3f cpu_ms=%.3f wall_ms=%.3f threshold=%.3f\n",
                     res.gpu_ms, res.cpu_ms, res.wall_ms, threshold);
        return false;
    }

    if (overlap_ratio_out) *overlap_ratio_out = res.overlap_ratio;
    std::printf("PASS: overlap mode=%s gpu_ms=%.3f cpu_ms=%.3f wall_ms=%.3f overlap_ratio=%.3f\n",
                use_hip ? "rdna2_hip_gemv_f32" : "simulated_async+avx2_gemv_f32",
                res.gpu_ms, res.cpu_ms, res.wall_ms, res.overlap_ratio);

    if (avx2->shutdown) avx2->shutdown(cctx);
    if (hip && hip->shutdown) hip->shutdown(hctx);
    return true;
}

} // namespace

int main() {
    if (!test_tracker_and_profile()) return 1;
    double parity_err = 0.0;
    if (!test_hybrid_parity(&parity_err)) return 1;
    double overlap_ratio = 0.0;
    if (!test_overlap(&overlap_ratio)) return 1;

    const navisalt::ProcessMemStats mem = navisalt::probe_process_mem();
    std::printf("VmRSS=%llu kB VmSwap=%llu kB\n",
                static_cast<unsigned long long>(mem.vm_rss_kb),
                static_cast<unsigned long long>(mem.vm_swap_kb));
    if (mem.vm_swap_kb != 0) return fail("VmSwap must be 0 kB");

    std::printf("PASS: test_moe_scheduler (max_parity_err=%.3e, overlap_ratio=%.3f, VmRSS=%llu kB, VmSwap=%llu kB)\n",
                parity_err,
                overlap_ratio,
                static_cast<unsigned long long>(mem.vm_rss_kb),
                static_cast<unsigned long long>(mem.vm_swap_kb));
    return 0;
}
