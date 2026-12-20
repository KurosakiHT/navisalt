#ifndef NAVISALT_RUNTIME_MOE_SCHEDULER_HPP
#define NAVISALT_RUNTIME_MOE_SCHEDULER_HPP

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace navisalt::moe {

struct HotProfileHeader {
    uint32_t magic = 0x50483451U; // "Q4HP"
    uint32_t version = 2U;
    uint32_t n_layers = 0;
    uint32_t n_experts = 0;
};
static_assert(sizeof(HotProfileHeader) == 16, "HotProfileHeader must be 16 bytes");

struct ExpertPlacementPlan {
    static constexpr uint16_t kNoExpert = 0xFFFFu;

    struct SwapOp {
        uint16_t evict_eid;
        uint16_t promote_eid;
    };

    std::vector<uint8_t> is_vram;       // size n_experts
    std::vector<uint16_t> vram_experts;
    std::vector<uint16_t> cpu_experts;
    std::vector<SwapOp> pending_swaps;
};

class ExpertFrequencyTracker {
public:
    explicit ExpertFrequencyTracker(int n_layers = 40,
                                    int n_experts = 256,
                                    float ema_alpha = 0.0f);

    int n_layers() const { return n_layers_; }
    int n_experts() const { return n_experts_; }
    float ema_alpha() const { return ema_alpha_; }

    void record_routing(int layer, const int32_t* expert_ids, int k);
    void set_vram_resident(int layer, const std::vector<uint16_t>& resident);
    bool is_vram_resident(int layer, int expert_id) const;

    ExpertPlacementPlan plan_tiering(int layer, int vram_budget, int pin_core = 32) const;

    bool save_profile(const std::string& path) const;
    bool load_profile(const std::string& path);

    uint32_t hit_count(int layer, int expert_id) const;
    float recent_score(int layer, int expert_id) const;

private:
    bool valid_layer(int layer) const {
        return layer >= 0 && layer < n_layers_;
    }
    bool valid_expert(int expert_id) const {
        return expert_id >= 0 && expert_id < n_experts_;
    }
    size_t index(int layer, int expert_id) const {
        return static_cast<size_t>(layer) * static_cast<size_t>(n_experts_) +
               static_cast<size_t>(expert_id);
    }
    float score_for(int layer, int expert_id) const;

    int n_layers_ = 0;
    int n_experts_ = 0;
    float ema_alpha_ = 0.0f;
    std::vector<uint32_t> hits_;
    std::vector<float> ema_;
    std::vector<uint8_t> resident_;
};

// GPU callback processes a batch of experts and writes count * hidden_dim rows.
using GpuBatchFn = std::function<void(const int32_t* expert_ids, int count, float* out_batch)>;
// CPU callback processes one overflow expert and writes hidden_dim outputs.
using CpuExpertFn = std::function<void(int expert_id, float* out)>;

struct HybridMoeResult {
    size_t gpu_count = 0;
    size_t cpu_count = 0;
    double gpu_ms = 0.0;
    double cpu_ms = 0.0;
    double wall_ms = 0.0;
    double overlap_ratio = 0.0;
};

class HybridMoeDispatcher {
public:
    HybridMoeResult dispatch_layer(int layer,
                                   const ExpertFrequencyTracker& tracker,
                                   const int32_t* expert_ids,
                                   const float* weights,
                                   int k,
                                   int hidden_dim,
                                   const GpuBatchFn& gpu_fn,
                                   const CpuExpertFn& cpu_fn,
                                   float* out_hidden) const;
};

} // namespace navisalt::moe

namespace navisalt {
using moe::ExpertFrequencyTracker;
using moe::ExpertPlacementPlan;
using moe::HotProfileHeader;
using moe::HybridMoeDispatcher;
using moe::HybridMoeResult;
using moe::CpuExpertFn;
using moe::GpuBatchFn;
} // namespace navisalt

#endif // NAVISALT_RUNTIME_MOE_SCHEDULER_HPP
