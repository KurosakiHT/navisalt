#ifndef NAVISALT_SERVING_KV_POOL_HPP
#define NAVISALT_SERVING_KV_POOL_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>

namespace navisalt::serving {

struct KvPoolConfig {
    int n_kv_layers = 10;
    int n_kv_heads = 4;
    int head_dim = 128;
    int block_tokens = 16;
    int total_blocks = 256;
    int sink_tokens = 16;
};

struct KvPoolStats {
    int total_blocks = 0;
    int free_blocks = 0;
    int active_blocks = 0;
    int cached_prefix_blocks = 0;
    uint64_t stage1_reclaims = 0;
    uint64_t stage2_evictions = 0;
    uint64_t stage3_window_evictions = 0;
    size_t bytes_allocated = 0;
};

// Bounded INT8 paged KV pool shared by all request slots.
// Eviction order: free list -> idle/finished slot blocks (stage 1) ->
// LRU cached prefix blocks (stage 2) -> attention-sink sliding window (stage 3).
class Int8KvPool {
public:
    explicit Int8KvPool(const KvPoolConfig& cfg = KvPoolConfig{})
        : config_(cfg) {
        if (config_.n_kv_layers <= 0) config_.n_kv_layers = 1;
        if (config_.n_kv_heads <= 0) config_.n_kv_heads = 1;
        if (config_.head_dim <= 0) config_.head_dim = 1;
        if (config_.block_tokens <= 0) config_.block_tokens = 1;
        if (config_.total_blocks <= 0) config_.total_blocks = 1;
        if (config_.sink_tokens < 0) config_.sink_tokens = 0;

        n_layers_ = static_cast<size_t>(config_.n_kv_layers);
        n_heads_ = static_cast<size_t>(config_.n_kv_heads);
        head_dim_ = static_cast<size_t>(config_.head_dim);
        block_tokens_ = static_cast<size_t>(config_.block_tokens);
        total_blocks_ = static_cast<size_t>(config_.total_blocks);
        sink_blocks_ = config_.sink_tokens <= 0
                           ? 0
                           : (config_.sink_tokens + config_.block_tokens - 1) /
                                 config_.block_tokens;

        const size_t tokens_total = total_blocks_ * n_layers_ * n_heads_ * block_tokens_;
        data_bytes_ = tokens_total * head_dim_ * sizeof(int8_t);
        scale_bytes_ = tokens_total * sizeof(float);
        bytes_allocated_ = 2 * data_bytes_ + 2 * scale_bytes_;

        k_data_.assign(tokens_total * head_dim_, 0);
        v_data_.assign(tokens_total * head_dim_, 0);
        k_scales_.assign(tokens_total, 0.0f);
        v_scales_.assign(tokens_total, 0.0f);

        blocks_.resize(total_blocks_);
        free_list_.reserve(total_blocks_);
        idle_blocks_.reserve(total_blocks_);
        for (size_t b = 0; b < total_blocks_; ++b) {
            blocks_[b].state = BlockState::Free;
            free_list_.push_back(static_cast<int>(b));
        }
    }

    Int8KvPool(const Int8KvPool&) = delete;
    Int8KvPool& operator=(const Int8KvPool&) = delete;

    int total_blocks() const { return config_.total_blocks; }
    int block_tokens() const { return config_.block_tokens; }
    size_t bytes_allocated() const { return bytes_allocated_; }

    void quantize_append(int block_id, int offset_in_block, int layer, int kv_head,
                         const float* k_f32, const float* v_f32) {
        if (!k_f32 || !v_f32 || !valid_coords(block_id, offset_in_block, layer, kv_head)) {
            return;
        }
        std::lock_guard<std::mutex> lock(mu_);
        const size_t tok = token_index(block_id, layer, kv_head, offset_in_block);
        quantize_vector(k_f32, &k_data_[tok * head_dim_], &k_scales_[tok]);
        quantize_vector(v_f32, &v_data_[tok * head_dim_], &v_scales_[tok]);
    }

    void dequant_read(int block_id, int offset_in_block, int layer, int kv_head,
                      float* k_out, float* v_out) const {
        if (!k_out || !v_out || !valid_coords(block_id, offset_in_block, layer, kv_head)) {
            return;
        }
        std::lock_guard<std::mutex> lock(mu_);
        const size_t tok = token_index(block_id, layer, kv_head, offset_in_block);
        dequantize_vector(&k_data_[tok * head_dim_], k_scales_[tok], k_out);
        dequantize_vector(&v_data_[tok * head_dim_], v_scales_[tok], v_out);
    }

    // Returns the allocated block id, or -1 when no stage can legally reclaim one.
    int allocate_block(int slot_id, uint64_t tick) {
        if (slot_id < 0) return -1;
        std::lock_guard<std::mutex> lock(mu_);
        return allocate_block_locked(slot_id, tick);
    }

    // Moves a slot's blocks into the reusable prefix cache with an LRU timestamp.
    int mark_slot_idle(int slot_id, uint64_t prefix_hash, uint64_t tick) {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = slot_blocks_.find(slot_id);
        if (it == slot_blocks_.end()) return 0;
        int moved = 0;
        for (int block_id : it->second) {
            BlockMeta& meta = blocks_[static_cast<size_t>(block_id)];
            meta.state = BlockState::Cached;
            meta.owner_slot = -1;
            meta.prefix_hash = prefix_hash;
            meta.lru_tick = tick;
            meta.order = ++order_counter_;
            ++moved;
        }
        slot_blocks_.erase(it);
        return moved;
    }

    // Re-attaches cached blocks matching prefix_hash to new_slot_id. Returns blocks reused.
    // When max_blocks >= 0, reuse is capped so extra cached blocks stay in the cache.
    int try_reuse_prefix(uint64_t prefix_hash, int new_slot_id, uint64_t tick,
                         int max_blocks = -1) {
        if (new_slot_id < 0 || max_blocks == 0) return 0;
        std::lock_guard<std::mutex> lock(mu_);
        std::vector<int> matches;
        for (size_t b = 0; b < total_blocks_; ++b) {
            if (blocks_[b].state == BlockState::Cached && blocks_[b].prefix_hash == prefix_hash) {
                matches.push_back(static_cast<int>(b));
            }
        }
        if (matches.empty()) return 0;
        std::sort(matches.begin(), matches.end(), [&](int a, int b) {
            const BlockMeta& ma = blocks_[static_cast<size_t>(a)];
            const BlockMeta& mb = blocks_[static_cast<size_t>(b)];
            if (ma.order != mb.order) return ma.order < mb.order;
            return a < b;
        });
        if (max_blocks > 0 && matches.size() > static_cast<size_t>(max_blocks)) {
            matches.resize(static_cast<size_t>(max_blocks));
        }
        std::vector<int>& dst = slot_blocks_[new_slot_id];
        for (int block_id : matches) {
            BlockMeta& meta = blocks_[static_cast<size_t>(block_id)];
            meta.state = BlockState::Active;
            meta.owner_slot = new_slot_id;
            meta.prefix_hash = 0;
            meta.lru_tick = tick;
            dst.push_back(block_id);
        }
        return static_cast<int>(matches.size());
    }

    // Releases a finished slot without caching its prefix; blocks become stage-1 idle.
    int release_slot(int slot_id) {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = slot_blocks_.find(slot_id);
        if (it == slot_blocks_.end()) return 0;
        int released = 0;
        for (int block_id : it->second) {
            BlockMeta& meta = blocks_[static_cast<size_t>(block_id)];
            meta.state = BlockState::Idle;
            meta.owner_slot = -1;
            meta.prefix_hash = 0;
            meta.lru_tick = 0;
            idle_blocks_.push_back(block_id);
            ++released;
        }
        slot_blocks_.erase(it);
        return released;
    }

    // Reclaims up to needed_blocks through stages 1 -> 2 -> 3 into the free list.
    int evict_for_pressure(int needed_blocks, uint64_t tick) {
        if (needed_blocks <= 0) return 0;
        std::lock_guard<std::mutex> lock(mu_);
        int reclaimed = 0;
        while (reclaimed < needed_blocks) {
            if (!idle_blocks_.empty()) {
                const int block_id = idle_blocks_.back();
                idle_blocks_.pop_back();
                BlockMeta& meta = blocks_[static_cast<size_t>(block_id)];
                meta.state = BlockState::Free;
                meta.owner_slot = -1;
                meta.lru_tick = tick;
                free_list_.push_back(block_id);
                ++stage1_reclaims_;
                ++reclaimed;
                continue;
            }
            int block_id = select_lru_cached_locked();
            if (block_id >= 0) {
                BlockMeta& meta = blocks_[static_cast<size_t>(block_id)];
                meta.state = BlockState::Free;
                meta.owner_slot = -1;
                meta.prefix_hash = 0;
                meta.lru_tick = tick;
                free_list_.push_back(block_id);
                ++stage2_evictions_;
                ++reclaimed;
                continue;
            }
            if (reclaim_window_block_locked(-1, &block_id)) {
                BlockMeta& meta = blocks_[static_cast<size_t>(block_id)];
                meta.state = BlockState::Free;
                meta.owner_slot = -1;
                meta.prefix_hash = 0;
                meta.lru_tick = tick;
                free_list_.push_back(block_id);
                ++stage3_window_evictions_;
                ++reclaimed;
                continue;
            }
            break;
        }
        return reclaimed;
    }

    KvPoolStats stats() const {
        std::lock_guard<std::mutex> lock(mu_);
        KvPoolStats out;
        out.total_blocks = config_.total_blocks;
        for (const BlockMeta& meta : blocks_) {
            switch (meta.state) {
                case BlockState::Free:
                case BlockState::Idle:
                    ++out.free_blocks;
                    break;
                case BlockState::Active:
                    ++out.active_blocks;
                    break;
                case BlockState::Cached:
                    ++out.cached_prefix_blocks;
                    break;
            }
        }
        out.stage1_reclaims = stage1_reclaims_;
        out.stage2_evictions = stage2_evictions_;
        out.stage3_window_evictions = stage3_window_evictions_;
        out.bytes_allocated = bytes_allocated_;
        return out;
    }

private:
    enum class BlockState { Free, Active, Idle, Cached };

    struct BlockMeta {
        BlockState state = BlockState::Free;
        int owner_slot = -1;
        uint64_t prefix_hash = 0;
        uint64_t lru_tick = 0;
        uint64_t order = 0;
    };

    bool valid_coords(int block_id, int offset_in_block, int layer, int kv_head) const {
        return block_id >= 0 && static_cast<size_t>(block_id) < total_blocks_ &&
               offset_in_block >= 0 && static_cast<size_t>(offset_in_block) < block_tokens_ &&
               layer >= 0 && static_cast<size_t>(layer) < n_layers_ &&
               kv_head >= 0 && static_cast<size_t>(kv_head) < n_heads_;
    }

    size_t token_index(int block_id, int layer, int kv_head, int offset_in_block) const {
        return (((static_cast<size_t>(block_id) * n_layers_ + static_cast<size_t>(layer)) *
                 n_heads_ + static_cast<size_t>(kv_head)) * block_tokens_ +
                static_cast<size_t>(offset_in_block));
    }

    void quantize_vector(const float* src, int8_t* dst, float* scale_out) const {
        float max_abs = 0.0f;
        for (size_t d = 0; d < head_dim_; ++d) {
            max_abs = std::max(max_abs, std::fabs(src[d]));
        }
        if (max_abs <= 0.0f) {
            *scale_out = 0.0f;
            std::memset(dst, 0, head_dim_ * sizeof(int8_t));
            return;
        }
        const float scale = max_abs / 127.0f;
        *scale_out = scale;
        for (size_t d = 0; d < head_dim_; ++d) {
            long q = std::lrintf(src[d] / scale);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            dst[d] = static_cast<int8_t>(q);
        }
    }

    void dequantize_vector(const int8_t* src, float scale, float* dst) const {
        if (scale == 0.0f) {
            for (size_t d = 0; d < head_dim_; ++d) dst[d] = 0.0f;
            return;
        }
        for (size_t d = 0; d < head_dim_; ++d) {
            dst[d] = static_cast<float>(src[d]) * scale;
        }
    }

    int select_lru_cached_locked() const {
        int best = -1;
        uint64_t best_tick = 0;
        uint64_t best_order = 0;
        for (size_t b = 0; b < total_blocks_; ++b) {
            const BlockMeta& meta = blocks_[b];
            if (meta.state != BlockState::Cached) continue;
            if (best < 0 || meta.lru_tick < best_tick ||
                (meta.lru_tick == best_tick && meta.order < best_order)) {
                best = static_cast<int>(b);
                best_tick = meta.lru_tick;
                best_order = meta.order;
            }
        }
        return best;
    }

    bool reclaim_window_block_locked(int requesting_slot, int* out_block) {
        auto take_middle = [&](std::map<int, std::vector<int>>::iterator it) -> bool {
            if (it == slot_blocks_.end()) return false;
            std::vector<int>& vec = it->second;
            const size_t idx = static_cast<size_t>(sink_blocks_);
            if (vec.size() <= idx) return false;
            const int block_id = vec[idx];
            vec.erase(vec.begin() + static_cast<std::ptrdiff_t>(idx));
            if (vec.empty()) slot_blocks_.erase(it);
            *out_block = block_id;
            return true;
        };

        if (take_middle(slot_blocks_.find(requesting_slot))) return true;

        int victim = -1;
        size_t victim_blocks = static_cast<size_t>(sink_blocks_);
        for (auto& entry : slot_blocks_) {
            if (entry.first == requesting_slot) continue;
            if (entry.second.size() > victim_blocks) {
                victim = entry.first;
                victim_blocks = entry.second.size();
            }
        }
        if (victim < 0) return false;
        return take_middle(slot_blocks_.find(victim));
    }

    int allocate_block_locked(int slot_id, uint64_t tick) {
        int block_id = -1;
        if (!free_list_.empty()) {
            block_id = free_list_.back();
            free_list_.pop_back();
        } else if (!idle_blocks_.empty()) {
            block_id = idle_blocks_.back();
            idle_blocks_.pop_back();
            ++stage1_reclaims_;
        } else {
            block_id = select_lru_cached_locked();
            if (block_id >= 0) {
                ++stage2_evictions_;
            } else if (!reclaim_window_block_locked(slot_id, &block_id)) {
                return -1;
            } else {
                ++stage3_window_evictions_;
            }
        }
        BlockMeta& meta = blocks_[static_cast<size_t>(block_id)];
        meta.state = BlockState::Active;
        meta.owner_slot = slot_id;
        meta.prefix_hash = 0;
        meta.lru_tick = tick;
        meta.order = 0;
        slot_blocks_[slot_id].push_back(block_id);
        return block_id;
    }

    KvPoolConfig config_;
    size_t n_layers_ = 0;
    size_t n_heads_ = 0;
    size_t head_dim_ = 0;
    size_t block_tokens_ = 0;
    size_t total_blocks_ = 0;
    int sink_blocks_ = 0;
    size_t data_bytes_ = 0;
    size_t scale_bytes_ = 0;
    size_t bytes_allocated_ = 0;

    std::vector<int8_t> k_data_;
    std::vector<int8_t> v_data_;
    std::vector<float> k_scales_;
    std::vector<float> v_scales_;
    std::vector<BlockMeta> blocks_;
    std::vector<int> free_list_;
    std::vector<int> idle_blocks_;
    std::map<int, std::vector<int>> slot_blocks_;
    uint64_t order_counter_ = 0;
    uint64_t stage1_reclaims_ = 0;
    uint64_t stage2_evictions_ = 0;
    uint64_t stage3_window_evictions_ = 0;

    mutable std::mutex mu_;
};

} // namespace navisalt::serving

#endif // NAVISALT_SERVING_KV_POOL_HPP
