#include "moe_scheduler.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <numeric>
#include <system_error>

namespace navisalt::moe {
namespace {

double elapsed_ms(std::chrono::steady_clock::time_point start,
                  std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

} // namespace

ExpertFrequencyTracker::ExpertFrequencyTracker(int n_layers, int n_experts, float ema_alpha)
    : n_layers_(std::max(n_layers, 0)),
      n_experts_(std::max(n_experts, 0)),
      ema_alpha_(std::isfinite(ema_alpha) ? std::clamp(ema_alpha, 0.0f, 1.0f) : 0.0f) {
    const size_t total = static_cast<size_t>(n_layers_) * static_cast<size_t>(n_experts_);
    hits_.assign(total, 0U);
    ema_.assign(total, 0.0f);
    resident_.assign(total, 0U);
}

float ExpertFrequencyTracker::score_for(int layer, int expert_id) const {
    const size_t i = index(layer, expert_id);
    return ema_alpha_ > 0.0f ? ema_[i] : static_cast<float>(hits_[i]);
}

void ExpertFrequencyTracker::record_routing(int layer, const int32_t* expert_ids, int k) {
    if (!expert_ids || k <= 0 || !valid_layer(layer)) return;

    const size_t base = static_cast<size_t>(layer) * static_cast<size_t>(n_experts_);
    if (ema_alpha_ > 0.0f) {
        const float keep = 1.0f - ema_alpha_;
        for (int e = 0; e < n_experts_; ++e) {
            ema_[base + static_cast<size_t>(e)] *= keep;
        }
    }

    for (int j = 0; j < k; ++j) {
        const int eid = expert_ids[j];
        if (!valid_expert(eid)) continue;
        const size_t i = base + static_cast<size_t>(eid);
        if (hits_[i] != std::numeric_limits<uint32_t>::max()) ++hits_[i];
        if (ema_alpha_ > 0.0f) ema_[i] += 1.0f;
    }
}

void ExpertFrequencyTracker::set_vram_resident(int layer, const std::vector<uint16_t>& resident) {
    if (!valid_layer(layer)) return;
    const size_t base = static_cast<size_t>(layer) * static_cast<size_t>(n_experts_);
    std::fill(resident_.begin() + static_cast<std::ptrdiff_t>(base),
              resident_.begin() + static_cast<std::ptrdiff_t>(base + static_cast<size_t>(n_experts_)),
              0U);
    for (uint16_t eid : resident) {
        if (static_cast<int>(eid) < n_experts_) {
            resident_[base + static_cast<size_t>(eid)] = 1U;
        }
    }
}

bool ExpertFrequencyTracker::is_vram_resident(int layer, int expert_id) const {
    if (!valid_layer(layer) || !valid_expert(expert_id)) return false;
    return resident_[index(layer, expert_id)] != 0U;
}

ExpertPlacementPlan ExpertFrequencyTracker::plan_tiering(int layer,
                                                          int vram_budget,
                                                          int pin_core) const {
    ExpertPlacementPlan plan;
    plan.is_vram.assign(static_cast<size_t>(n_experts_), 0U);
    if (!valid_layer(layer)) return plan;

    const int budget = std::clamp(vram_budget, 0, n_experts_);
    const int pin_count = std::clamp(pin_core, 0, budget);

    std::vector<int> order_hits(static_cast<size_t>(n_experts_));
    std::iota(order_hits.begin(), order_hits.end(), 0);
    std::stable_sort(order_hits.begin(), order_hits.end(), [&](int a, int b) {
        return hits_[index(layer, a)] > hits_[index(layer, b)];
    });

    int selected_count = 0;
    for (int i = 0; i < pin_count; ++i) {
        const int eid = order_hits[static_cast<size_t>(i)];
        if (!plan.is_vram[static_cast<size_t>(eid)]) {
            plan.is_vram[static_cast<size_t>(eid)] = 1U;
            ++selected_count;
        }
    }

    std::vector<int> order_score(static_cast<size_t>(n_experts_));
    std::iota(order_score.begin(), order_score.end(), 0);
    std::stable_sort(order_score.begin(), order_score.end(), [&](int a, int b) {
        return score_for(layer, a) > score_for(layer, b);
    });

    for (int eid : order_score) {
        if (selected_count >= budget) break;
        if (plan.is_vram[static_cast<size_t>(eid)]) continue;
        plan.is_vram[static_cast<size_t>(eid)] = 1U;
        ++selected_count;
    }

    for (int eid = 0; eid < n_experts_; ++eid) {
        const uint16_t ueid = static_cast<uint16_t>(eid);
        if (plan.is_vram[static_cast<size_t>(eid)]) {
            plan.vram_experts.push_back(ueid);
        } else {
            plan.cpu_experts.push_back(ueid);
        }
    }

    std::vector<int> evict;
    std::vector<int> promote;
    for (int eid = 0; eid < n_experts_; ++eid) {
        const bool resident = is_vram_resident(layer, eid);
        const bool desired = plan.is_vram[static_cast<size_t>(eid)] != 0U;
        if (resident && !desired) evict.push_back(eid);
        if (!resident && desired) promote.push_back(eid);
    }

    std::stable_sort(evict.begin(), evict.end(), [&](int a, int b) {
        return score_for(layer, a) < score_for(layer, b);
    });
    std::stable_sort(promote.begin(), promote.end(), [&](int a, int b) {
        return score_for(layer, a) > score_for(layer, b);
    });

    const size_t n_swaps = std::max(evict.size(), promote.size());
    plan.pending_swaps.reserve(n_swaps);
    for (size_t i = 0; i < n_swaps; ++i) {
        const uint16_t ev = i < evict.size()
                                ? static_cast<uint16_t>(evict[i])
                                : ExpertPlacementPlan::kNoExpert;
        const uint16_t pr = i < promote.size()
                                ? static_cast<uint16_t>(promote[i])
                                : ExpertPlacementPlan::kNoExpert;
        plan.pending_swaps.push_back({ev, pr});
    }
    return plan;
}

bool ExpertFrequencyTracker::save_profile(const std::string& path) const {
    if (path.empty()) return false;
    const std::filesystem::path dst(path);
    const std::filesystem::path parent = dst.parent_path();
    if (!parent.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(parent, ec);
        if (ec) return false;
    }

    const std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) return false;
        HotProfileHeader hdr;
        hdr.n_layers = static_cast<uint32_t>(n_layers_);
        hdr.n_experts = static_cast<uint32_t>(n_experts_);
        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        if (!hits_.empty()) {
            out.write(reinterpret_cast<const char*>(hits_.data()),
                      static_cast<std::streamsize>(hits_.size() * sizeof(uint32_t)));
        }
        if (!ema_.empty()) {
            out.write(reinterpret_cast<const char*>(ema_.data()),
                      static_cast<std::streamsize>(ema_.size() * sizeof(float)));
        }
        if (!resident_.empty()) {
            out.write(reinterpret_cast<const char*>(resident_.data()),
                      static_cast<std::streamsize>(resident_.size() * sizeof(uint8_t)));
        }
        out.flush();
        if (!out) {
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            return false;
        }
    }

    std::error_code ec;
    std::filesystem::rename(tmp, dst, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        return false;
    }
    return true;
}

bool ExpertFrequencyTracker::load_profile(const std::string& path) {
    if (path.empty()) return false;
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;

    HotProfileHeader hdr;
    in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!in || hdr.magic != 0x50483451U ||
        (hdr.version != 1U && hdr.version != 2U) ||
        hdr.n_layers != static_cast<uint32_t>(n_layers_) ||
        hdr.n_experts != static_cast<uint32_t>(n_experts_)) {
        return false;
    }
    if (hdr.version == 1U && ema_alpha_ > 0.0f) {
        return false;
    }

    const size_t total = static_cast<size_t>(n_layers_) * static_cast<size_t>(n_experts_);
    std::vector<uint32_t> loaded_hits(total, 0U);
    std::vector<float> loaded_ema(total, 0.0f);
    std::vector<uint8_t> loaded_resident(total, 0U);
    if (total > 0) {
        in.read(reinterpret_cast<char*>(loaded_hits.data()),
                static_cast<std::streamsize>(total * sizeof(uint32_t)));
        if (!in || in.gcount() != static_cast<std::streamsize>(total * sizeof(uint32_t))) {
            return false;
        }
        if (hdr.version == 2U) {
            in.read(reinterpret_cast<char*>(loaded_ema.data()),
                    static_cast<std::streamsize>(total * sizeof(float)));
            if (!in || in.gcount() != static_cast<std::streamsize>(total * sizeof(float))) {
                return false;
            }
            in.read(reinterpret_cast<char*>(loaded_resident.data()),
                    static_cast<std::streamsize>(total * sizeof(uint8_t)));
            if (!in || in.gcount() != static_cast<std::streamsize>(total * sizeof(uint8_t))) {
                return false;
            }
            for (size_t i = 0; i < total; ++i) {
                if (!std::isfinite(loaded_ema[i]) || loaded_resident[i] > 1U) return false;
            }
        } else {
            for (size_t i = 0; i < total; ++i) {
                loaded_ema[i] = static_cast<float>(loaded_hits[i]);
            }
        }
    }
    if (hdr.version == 2U && in.peek() != std::char_traits<char>::eof()) return false;

    hits_ = std::move(loaded_hits);
    ema_ = std::move(loaded_ema);
    resident_ = std::move(loaded_resident);
    return true;
}

uint32_t ExpertFrequencyTracker::hit_count(int layer, int expert_id) const {
    if (!valid_layer(layer) || !valid_expert(expert_id)) return 0U;
    return hits_[index(layer, expert_id)];
}

float ExpertFrequencyTracker::recent_score(int layer, int expert_id) const {
    if (!valid_layer(layer) || !valid_expert(expert_id)) return 0.0f;
    return ema_[index(layer, expert_id)];
}

HybridMoeResult HybridMoeDispatcher::dispatch_layer(int layer,
                                                    const ExpertFrequencyTracker& tracker,
                                                    const int32_t* expert_ids,
                                                    const float* weights,
                                                    int k,
                                                    int hidden_dim,
                                                    const GpuBatchFn& gpu_fn,
                                                    const CpuExpertFn& cpu_fn,
                                                    float* out_hidden) const {
    HybridMoeResult res;
    const auto wall_start = std::chrono::steady_clock::now();
    if (!expert_ids || !weights || !out_hidden || k <= 0 || hidden_dim <= 0) {
        res.wall_ms = elapsed_ms(wall_start, std::chrono::steady_clock::now());
        return res;
    }

    std::vector<int32_t> gpu_ids;
    std::vector<int32_t> cpu_ids;
    std::vector<uint8_t> on_gpu(static_cast<size_t>(k), 0U);
    std::vector<int> batch_pos(static_cast<size_t>(k), 0);

    for (int j = 0; j < k; ++j) {
        const int eid = expert_ids[j];
        if (tracker.is_vram_resident(layer, eid)) {
            on_gpu[static_cast<size_t>(j)] = 1U;
            batch_pos[static_cast<size_t>(j)] = static_cast<int>(gpu_ids.size());
            gpu_ids.push_back(eid);
        } else {
            batch_pos[static_cast<size_t>(j)] = static_cast<int>(cpu_ids.size());
            cpu_ids.push_back(eid);
        }
    }

    res.gpu_count = gpu_ids.size();
    res.cpu_count = cpu_ids.size();

    const size_t hdim = static_cast<size_t>(hidden_dim);
    std::vector<float> gpu_out(gpu_ids.size() * hdim, 0.0f);
    std::vector<float> cpu_out(cpu_ids.size() * hdim, 0.0f);

    if (!gpu_ids.empty() && !cpu_ids.empty()) {
        auto gpu_future = std::async(std::launch::async, [&]() {
            const auto t0 = std::chrono::steady_clock::now();
            gpu_fn(gpu_ids.data(), static_cast<int>(gpu_ids.size()), gpu_out.data());
            res.gpu_ms = elapsed_ms(t0, std::chrono::steady_clock::now());
        });

        const auto c0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < cpu_ids.size(); ++i) {
            cpu_fn(cpu_ids[i], cpu_out.data() + i * hdim);
        }
        res.cpu_ms = elapsed_ms(c0, std::chrono::steady_clock::now());

        gpu_future.get();
    } else if (!gpu_ids.empty()) {
        const auto t0 = std::chrono::steady_clock::now();
        gpu_fn(gpu_ids.data(), static_cast<int>(gpu_ids.size()), gpu_out.data());
        res.gpu_ms = elapsed_ms(t0, std::chrono::steady_clock::now());
    } else if (!cpu_ids.empty()) {
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < cpu_ids.size(); ++i) {
            cpu_fn(cpu_ids[i], cpu_out.data() + i * hdim);
        }
        res.cpu_ms = elapsed_ms(t0, std::chrono::steady_clock::now());
    }

    std::fill(out_hidden, out_hidden + hdim, 0.0f);
    for (int j = 0; j < k; ++j) {
        const size_t pos = static_cast<size_t>(batch_pos[static_cast<size_t>(j)]);
        const float* src = on_gpu[static_cast<size_t>(j)]
                               ? gpu_out.data() + pos * hdim
                               : cpu_out.data() + pos * hdim;
        const float w = weights[j];
        for (size_t i = 0; i < hdim; ++i) {
            out_hidden[i] += w * src[i];
        }
    }

    const auto wall_end = std::chrono::steady_clock::now();
    res.wall_ms = elapsed_ms(wall_start, wall_end);
    res.overlap_ratio = res.wall_ms > 0.0
                            ? (res.gpu_ms + res.cpu_ms) / res.wall_ms
                            : 0.0;
    return res;
}

} // namespace navisalt::moe
