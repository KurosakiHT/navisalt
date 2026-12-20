#ifndef NAVISALT_SERVING_SLOT_SCHEDULER_HPP
#define NAVISALT_SERVING_SLOT_SCHEDULER_HPP

#include "kv_pool.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace navisalt::serving {

struct AdmissionRequest {
    uint64_t req_id = 0;
    std::string prompt;
    int max_new_tokens = 0;
    int prompt_tokens = 0;
    uint64_t enqueued_tick = 0;
    uint64_t prefix_hash = 0;
};

struct RunningSlot {
    int slot_id = 0;
    bool busy = false;
    uint64_t req_id = 0;
    int generated_tokens = 0;
    int max_new_tokens = 0;
    int prompt_tokens = 0;
    uint64_t started_tick = 0;
    uint64_t prefix_hash = 0;
};

struct SchedulerStats {
    int max_running = 0;
    int active_slots = 0;
    size_t queued_requests = 0;
    uint64_t total_admitted = 0;
    uint64_t total_completed = 0;
    uint64_t total_cancelled = 0;
    uint64_t total_rejected = 0;
};

// Strict FIFO admission queue over a fixed set of running slots.
class SlotScheduler {
public:
    SlotScheduler(int max_running, size_t max_queue_depth, Int8KvPool* kv_pool = nullptr)
        : max_running_(max_running > 0 ? max_running : 0),
          max_queue_depth_(max_queue_depth),
          kv_pool_(kv_pool) {
        slots_.resize(static_cast<size_t>(max_running_));
        for (int i = 0; i < max_running_; ++i) {
            slots_[static_cast<size_t>(i)].slot_id = i;
        }
        stats_.max_running = max_running_;
    }

    bool submit(const AdmissionRequest& req) {
        std::lock_guard<std::mutex> lock(mu_);
        if (queue_.size() >= max_queue_depth_) {
            ++stats_.total_rejected;
            return false;
        }
        if (active_slot_.find(req.req_id) != active_slot_.end()) {
            ++stats_.total_rejected;
            return false;
        }
        for (const AdmissionRequest& queued : queue_) {
            if (queued.req_id == req.req_id) {
                ++stats_.total_rejected;
                return false;
            }
        }
        queue_.push_back(req);
        return true;
    }

    bool cancel(uint64_t req_id) {
        std::lock_guard<std::mutex> lock(mu_);
        for (auto it = queue_.begin(); it != queue_.end(); ++it) {
            if (it->req_id == req_id) {
                queue_.erase(it);
                ++stats_.total_cancelled;
                return true;
            }
        }
        auto it = active_slot_.find(req_id);
        if (it == active_slot_.end()) return false;
        const int slot_id = it->second;
        active_slot_.erase(it);
        if (kv_pool_) kv_pool_->release_slot(slot_id);
        reset_slot_locked(slot_id);
        ++stats_.total_cancelled;
        return true;
    }

    bool admit_next(uint64_t tick, RunningSlot* out_slot) {
        if (!out_slot) return false;
        std::lock_guard<std::mutex> lock(mu_);
        int free_idx = -1;
        for (int i = 0; i < max_running_; ++i) {
            if (!slots_[static_cast<size_t>(i)].busy) {
                free_idx = i;
                break;
            }
        }
        if (free_idx < 0 || queue_.empty()) return false;

        const AdmissionRequest req = queue_.front();
        queue_.pop_front();

        const int slot_id = free_idx;
        if (kv_pool_) {
            int needed_blocks = 0;
            if (req.prompt_tokens > 0) {
                const int bt = kv_pool_->block_tokens();
                needed_blocks = (req.prompt_tokens + bt - 1) / bt;
            }
            const int reused = kv_pool_->try_reuse_prefix(req.prefix_hash, slot_id, tick);
            for (int i = reused; i < needed_blocks; ++i) {
                if (kv_pool_->allocate_block(slot_id, tick) < 0) break;
            }
        }

        RunningSlot& slot = slots_[static_cast<size_t>(slot_id)];
        slot.slot_id = slot_id;
        slot.busy = true;
        slot.req_id = req.req_id;
        slot.generated_tokens = 0;
        slot.max_new_tokens = req.max_new_tokens;
        slot.prompt_tokens = req.prompt_tokens;
        slot.started_tick = tick;
        slot.prefix_hash = req.prefix_hash;
        active_slot_[req.req_id] = slot_id;
        ++stats_.total_admitted;
        *out_slot = slot;
        return true;
    }

    bool complete_slot(int slot_id, uint64_t tick, bool cache_prefix) {
        std::lock_guard<std::mutex> lock(mu_);
        if (slot_id < 0 || slot_id >= max_running_) return false;
        RunningSlot& slot = slots_[static_cast<size_t>(slot_id)];
        if (!slot.busy) return false;
        if (kv_pool_) {
            if (cache_prefix) {
                kv_pool_->mark_slot_idle(slot_id, slot.prefix_hash, tick);
            } else {
                kv_pool_->release_slot(slot_id);
            }
        }
        active_slot_.erase(slot.req_id);
        reset_slot_locked(slot_id);
        ++stats_.total_completed;
        return true;
    }

    SchedulerStats stats() const {
        std::lock_guard<std::mutex> lock(mu_);
        SchedulerStats out = stats_;
        out.max_running = max_running_;
        out.queued_requests = queue_.size();
        int active = 0;
        for (const RunningSlot& slot : slots_) {
            if (slot.busy) ++active;
        }
        out.active_slots = active;
        return out;
    }

private:
    static void reset_slot_locked(RunningSlot& slot) {
        const int id = slot.slot_id;
        slot = RunningSlot{};
        slot.slot_id = id;
    }

    void reset_slot_locked(int slot_id) {
        reset_slot_locked(slots_[static_cast<size_t>(slot_id)]);
    }

    int max_running_ = 0;
    size_t max_queue_depth_ = 0;
    Int8KvPool* kv_pool_ = nullptr;
    mutable std::mutex mu_;
    std::deque<AdmissionRequest> queue_;
    std::vector<RunningSlot> slots_;
    std::unordered_map<uint64_t, int> active_slot_;
    SchedulerStats stats_;
};

} // namespace navisalt::serving

#endif // NAVISALT_SERVING_SLOT_SCHEDULER_HPP
