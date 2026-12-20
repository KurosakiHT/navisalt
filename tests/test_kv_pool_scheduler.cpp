#include "kv_pool.hpp"
#include "slot_scheduler.hpp"

#include "navisalt/hardware_probe.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

using navisalt::serving::AdmitStatus;
using navisalt::serving::AdmissionRequest;
using navisalt::serving::Int8KvPool;
using navisalt::serving::KvPoolConfig;
using navisalt::serving::KvPoolStats;
using navisalt::serving::RunningSlot;
using navisalt::serving::SchedulerStats;
using navisalt::serving::SlotScheduler;

int g_failures = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

KvPoolConfig small_config(int total_blocks) {
    KvPoolConfig cfg;
    cfg.n_kv_layers = 1;
    cfg.n_kv_heads = 1;
    cfg.head_dim = 8;
    cfg.block_tokens = 4;
    cfg.total_blocks = total_blocks;
    cfg.sink_tokens = 4;
    return cfg;
}

bool test_quant_round_trip() {
    KvPoolConfig cfg; // default 10 layers, 4 heads, dim 128, 16 tokens, 256 blocks
    Int8KvPool pool(cfg);
    const size_t expected_bytes =
        2ULL * static_cast<size_t>(cfg.total_blocks) * cfg.n_kv_layers * cfg.n_kv_heads *
            cfg.block_tokens * cfg.head_dim * sizeof(int8_t) +
        2ULL * static_cast<size_t>(cfg.total_blocks) * cfg.n_kv_layers * cfg.n_kv_heads *
            cfg.block_tokens * sizeof(float);
    const KvPoolStats initial = pool.stats();
    if (initial.bytes_allocated != expected_bytes) {
        std::fprintf(stderr, "FAIL: bytes_allocated=%zu expected=%zu\n",
                     initial.bytes_allocated, expected_bytes);
        return false;
    }
    expect(initial.total_blocks == cfg.total_blocks, "total_blocks matches config");
    expect(initial.free_blocks == cfg.total_blocks, "all blocks free at construction");
    expect(initial.active_blocks == 0 && initial.cached_prefix_blocks == 0,
           "no active/cached blocks at construction");

    std::mt19937 rng(0xC0FFEEu);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
    const int dim = cfg.head_dim;
    std::vector<float> k(dim), v(dim), k_out(dim), v_out(dim);
    float max_abs_err = 0.0f;
    bool bounds_ok = true;

    const int block = 0;
    for (int layer = 0; layer < cfg.n_kv_layers; ++layer) {
        for (int head = 0; head < cfg.n_kv_heads; ++head) {
            for (int off = 0; off < cfg.block_tokens; ++off) {
                const float amp = 0.25f + 0.05f * static_cast<float>((layer + head + off) % 17);
                for (int d = 0; d < dim; ++d) {
                    k[d] = dist(rng) * amp;
                    v[d] = dist(rng) * amp;
                }
                if ((off % 7) == 0) std::fill(k.begin(), k.end(), 0.0f);
                if ((off % 5) == 0) std::fill(v.begin(), v.end(), 0.0f);

                float max_k = 0.0f;
                float max_v = 0.0f;
                for (int d = 0; d < dim; ++d) {
                    max_k = std::max(max_k, std::fabs(k[static_cast<size_t>(d)]));
                    max_v = std::max(max_v, std::fabs(v[static_cast<size_t>(d)]));
                }

                pool.quantize_append(block, off, layer, head, k.data(), v.data());
                pool.dequant_read(block, off, layer, head, k_out.data(), v_out.data());

                const float bound_k = (max_k / 127.0f) * 0.5f + 1e-4f;
                const float bound_v = (max_v / 127.0f) * 0.5f + 1e-4f;
                for (int d = 0; d < dim; ++d) {
                    const float ek = std::fabs(k_out[static_cast<size_t>(d)] -
                                               k[static_cast<size_t>(d)]);
                    const float ev = std::fabs(v_out[static_cast<size_t>(d)] -
                                               v[static_cast<size_t>(d)]);
                    max_abs_err = std::max(max_abs_err, std::max(ek, ev));
                    if (ek > bound_k || ev > bound_v) bounds_ok = false;
                }
            }
        }
    }
    expect(bounds_ok, "INT8 symmetric per-token round-trip error within half-scale");

    const KvPoolStats after = pool.stats();
    std::printf("PASS: test1 INT8 round-trip max_abs_err=%.6f bytes_allocated=%zu "
                "(total_blocks=%d free=%d active=%d cached=%d)\n",
                max_abs_err, after.bytes_allocated, after.total_blocks, after.free_blocks,
                after.active_blocks, after.cached_prefix_blocks);
    return bounds_ok;
}

bool test_three_stage_eviction() {
    const KvPoolConfig cfg = small_config(8);
    Int8KvPool pool(cfg);

    std::vector<int> slot0;
    for (int i = 0; i < 6; ++i) slot0.push_back(pool.allocate_block(0, static_cast<uint64_t>(i)));
    std::vector<int> slot1;
    for (int i = 0; i < 2; ++i) slot1.push_back(pool.allocate_block(1, static_cast<uint64_t>(10 + i)));
    for (int b : slot0) expect(b >= 0, "slot0 block allocated");
    for (int b : slot1) expect(b >= 0, "slot1 block allocated");

    KvPoolStats st = pool.stats();
    expect(st.free_blocks == 0 && st.active_blocks == 8, "pool exhausted with 8 active blocks");

    // Put a marker in slot0's attention sink block; it must survive stage 3.
    const float marker[8] = {0.5f, -0.25f, 0.75f, -0.125f, 1.0f, -0.5f, 0.25f, 0.0f};
    pool.quantize_append(slot0[0], 0, 0, 0, marker, marker);

    // Stage 1: released/finished slot blocks reclaimed before cached prefixes.
    expect(pool.release_slot(1) == 2, "release_slot moves 2 blocks to idle");
    st = pool.stats();
    expect(st.free_blocks == 2 && st.active_blocks == 6, "released blocks are usable free blocks");
    int s2a = pool.allocate_block(2, 20);
    int s2b = pool.allocate_block(2, 21);
    if (s2a < 0 || s2b < 0) return false;
    st = pool.stats();
    expect(st.stage1_reclaims == 2, "stage1 reclaimed 2 idle blocks");
    expect(st.stage2_evictions == 0 && st.stage3_window_evictions == 0,
           "stages 2/3 not triggered before stage1 exhausted");

    // Stage 2: LRU cached prefix blocks evicted only after free/idle empty.
    expect(pool.mark_slot_idle(2, 0xCAFEBABEULL, 100) == 2, "slot2 blocks cached as prefix");
    st = pool.stats();
    expect(st.cached_prefix_blocks == 2 && st.active_blocks == 6 && st.free_blocks == 0,
           "cached prefix accounting");
    int s3a = pool.allocate_block(3, 110);
    int s3b = pool.allocate_block(3, 111);
    if (s3a < 0 || s3b < 0) return false;
    st = pool.stats();
    expect(st.stage2_evictions == 2, "stage2 evicted 2 cached prefix blocks");
    expect(st.stage1_reclaims == 2 && st.stage3_window_evictions == 0,
           "stage2 did not disturb stage1/stage3 counters");
    expect(st.cached_prefix_blocks == 0 && st.active_blocks == 8 && st.free_blocks == 0,
           "pool full again after stage2");

    // Stage 3: sink-preserving sliding window reclaims oldest middle block.
    int reclaimed = pool.allocate_block(0, 120);
    expect(reclaimed == slot0[1], "stage3 reclaimed oldest middle block of long slot");
    int reclaimed2 = pool.allocate_block(0, 121);
    expect(reclaimed2 == slot0[2], "stage3 advances oldest middle block");
    expect(reclaimed != slot0[0] && reclaimed2 != slot0[0],
           "stage3 never reclaims attention sink block");
    st = pool.stats();
    expect(st.stage3_window_evictions == 2, "stage3 window evictions counted");
    expect(st.active_blocks == 8 && st.free_blocks == 0, "reclaimed block reused in-place");
    expect(st.stage1_reclaims == 2 && st.stage2_evictions == 2,
           "earlier stage counters unchanged by stage3");

    float k_out[8];
    float v_out[8];
    pool.dequant_read(slot0[0], 0, 0, 0, k_out, v_out);
    bool sink_ok = true;
    for (int d = 0; d < 8; ++d) {
        if (std::fabs(k_out[d] - marker[d]) > 0.01f ||
            std::fabs(v_out[d] - marker[d]) > 0.01f) {
            sink_ok = false;
        }
    }
    expect(sink_ok, "attention sink block contents preserved through stage3");

    // Explicit pressure API drains stage3 when no idle/cached blocks exist.
    const int pressure = pool.evict_for_pressure(1, 200);
    st = pool.stats();
    expect(pressure == 1 && st.free_blocks == 1 && st.stage3_window_evictions == 3,
           "evict_for_pressure reclaimed via stage3");

    std::printf("PASS: test2 eviction stages stage1=%llu stage2=%llu stage3=%llu "
                "(sink_block=%d preserved)\n",
                static_cast<unsigned long long>(st.stage1_reclaims),
                static_cast<unsigned long long>(st.stage2_evictions),
                static_cast<unsigned long long>(st.stage3_window_evictions), slot0[0]);
    return true;
}

bool test_prefix_cache_reuse() {
    const KvPoolConfig cfg = small_config(16);
    {
        Int8KvPool pool(cfg);
        const float marker[8] = {0.5f, 0.5f, -0.5f, 0.25f, -0.25f, 0.125f, -0.125f, 0.75f};
        int b0 = pool.allocate_block(1, 5);
        int b1 = pool.allocate_block(1, 6);
        if (b0 < 0 || b1 < 0) return false;
        pool.quantize_append(b0, 2, 0, 0, marker, marker);

        expect(pool.mark_slot_idle(1, 0x1111ULL, 20) == 2, "prefix cached 2 blocks");
        KvPoolStats st = pool.stats();
        expect(st.cached_prefix_blocks == 2 && st.active_blocks == 0, "cache occupancy");

        expect(pool.try_reuse_prefix(0x9999ULL, 2, 25) == 0, "prefix cache miss returns 0");
        st = pool.stats();
        expect(st.cached_prefix_blocks == 2 && st.active_blocks == 0,
               "miss leaves cache unchanged");

        const int hit = pool.try_reuse_prefix(0x1111ULL, 2, 30);
        expect(hit == 2, "prefix cache hit reuses 2 blocks");
        st = pool.stats();
        expect(st.cached_prefix_blocks == 0 && st.active_blocks == 2,
               "hit moves blocks to active slot");

        float k_out[8];
        float v_out[8];
        pool.dequant_read(b0, 2, 0, 0, k_out, v_out);
        bool data_ok = true;
        for (int d = 0; d < 8; ++d) {
            if (std::fabs(k_out[d] - marker[d]) > 0.01f) data_ok = false;
        }
        expect(data_ok, "reused prefix retains quantized KV data");
    }

    // LRU order: older cached prefix loses blocks before newer cached prefix.
    {
        Int8KvPool pool(cfg);
        for (int i = 0; i < 2; ++i) expect(pool.allocate_block(1, 1) >= 0, "alloc A");
        expect(pool.mark_slot_idle(1, 0xAAAAULL, 50) == 2, "cache prefix A at tick 50");
        for (int i = 0; i < 2; ++i) expect(pool.allocate_block(2, 2) >= 0, "alloc B");
        expect(pool.mark_slot_idle(2, 0xBBBBULL, 10) == 2, "cache prefix B at tick 10");
        for (int i = 0; i < 12; ++i) expect(pool.allocate_block(3, 3) >= 0, "alloc filler");

        KvPoolStats st = pool.stats();
        expect(st.cached_prefix_blocks == 4 && st.active_blocks == 12 && st.free_blocks == 0,
               "LRU setup full");

        expect(pool.allocate_block(4, 100) >= 0, "allocation triggers stage2 LRU eviction");
        st = pool.stats();
        expect(st.stage2_evictions == 1 && st.cached_prefix_blocks == 3,
               "exactly one LRU cached block evicted");
        expect(pool.try_reuse_prefix(0xBBBBULL, 5, 101) == 1,
               "older prefix B partially evicted first");
        expect(pool.try_reuse_prefix(0xAAAAULL, 6, 102) == 2,
               "newer prefix A fully intact");
        expect(pool.try_reuse_prefix(0xBBBBULL, 7, 103) == 0,
               "evicted prefix B is a miss");

        const int pressure = pool.evict_for_pressure(1, 200);
        st = pool.stats();
        expect(pressure == 1 && st.free_blocks == 1, "evict_for_pressure frees active window block");
        std::printf("PASS: test3 prefix reuse hit=2 hit_lru=1 hit_newer=2 miss=0 "
                    "stage2=%llu\n",
                    static_cast<unsigned long long>(st.stage2_evictions));
    }
    return true;
}

bool test_prefix_reuse_cap_and_allocation_failure() {
    {
        const KvPoolConfig cfg = small_config(8);
        Int8KvPool pool(cfg);
        for (int i = 0; i < 3; ++i) expect(pool.allocate_block(1, 1) >= 0, "alloc cache blocks");
        expect(pool.mark_slot_idle(1, 0xC0DEULL, 2) == 3, "cache 3 prefix blocks");
        expect(pool.try_reuse_prefix(0xC0DEULL, 2, 3, 1) == 1,
               "prefix reuse capped to needed blocks");
        KvPoolStats st = pool.stats();
        expect(st.active_blocks == 1 && st.cached_prefix_blocks == 2,
               "extra cached blocks remain cached after capped reuse");
        expect(pool.try_reuse_prefix(0xC0DEULL, 2, 4, 8) == 2,
               "remaining cached prefix blocks can be reused later");
        st = pool.stats();
        expect(st.active_blocks == 3 && st.cached_prefix_blocks == 0,
               "uncached remainder moved to active slot");
        expect(pool.release_slot(2) == 3, "release capped reuse slot");
        expect(pool.try_reuse_prefix(0xC0DEULL, 3, 5, 0) == 0,
               "zero block cap disables reuse");
    }

    {
        KvPoolConfig cfg = small_config(3);
        cfg.sink_tokens = 8; // protect all active blocks from stage-3 reclamation
        Int8KvPool pool(cfg);
        SlotScheduler sched(2, 4, &pool);

        AdmissionRequest r1;
        r1.req_id = 1;
        r1.prompt_tokens = 8; // 2 blocks
        r1.max_new_tokens = 2;
        r1.prefix_hash = 0x1111ULL;
        expect(sched.submit(r1), "submit holder request");
        RunningSlot out;
        expect(sched.admit_next(10, &out), "admit holder request");
        KvPoolStats st = pool.stats();
        expect(st.active_blocks == 2 && st.free_blocks == 1, "holder occupies 2 blocks");

        AdmissionRequest r2;
        r2.req_id = 2;
        r2.prompt_tokens = 8; // needs 2 blocks; only 1 free and none reclaimable
        r2.max_new_tokens = 2;
        r2.prefix_hash = 0x2222ULL;
        expect(sched.submit(r2), "submit allocation-failure request");
        expect(!sched.admit_next(11, &out), "admit fails on partial block shortfall");
        st = pool.stats();
        expect(st.active_blocks == 2 && st.free_blocks == 1,
               "partial allocation released on admission failure");
        SchedulerStats ss = sched.stats();
        expect(ss.active_slots == 1 && ss.queued_requests == 1 && ss.total_admitted == 1,
               "failed admission does not mark slot busy or pop queue");
        expect(sched.complete_slot(0, 12, false), "complete holder request");
        expect(sched.admit_next(13, &out), "request admits after capacity returns");
        expect(out.req_id == 2 && out.slot_id == 0, "retry admits queued request into free slot");
        st = pool.stats();
        expect(st.active_blocks == 2 && st.cached_prefix_blocks == 0,
               "retry allocates full two blocks without leak");
        expect(sched.complete_slot(0, 14, false), "complete retried request");

        AdmissionRequest too_big;
        too_big.req_id = 3;
        too_big.prompt_tokens = 13; // needs 4 blocks > 3 total
        expect(!sched.submit(too_big), "impossible KV request rejected at submit");
    }

    {
        SlotScheduler sched(2, 4, nullptr);
        AdmissionRequest r1;
        r1.req_id = 10;
        r1.max_new_tokens = 2;
        AdmissionRequest r2 = r1;
        r2.req_id = 11;
        AdmissionRequest r3 = r1;
        r3.req_id = 12;
        RunningSlot out;
        expect(sched.submit(r1) && sched.submit(r2) && sched.submit(r3),
               "submit three queued requests");
        expect(sched.admit_request(11, 1, &out) == AdmitStatus::NotFront,
               "non-front admit_request waits");
        expect(sched.admit_request(10, 2, &out) == AdmitStatus::Admitted,
               "front admit_request admitted slot 0");
        expect(sched.admit_request(11, 3, &out) == AdmitStatus::Admitted,
               "second request admitted concurrently into slot 1");
        expect(sched.admit_request(12, 4, &out) == AdmitStatus::NoFreeSlot,
               "queued request waits while all slots busy");
        expect(sched.admit_request(999, 5, &out) == AdmitStatus::NotFound,
               "unknown admit_request returns NotFound");
        expect(sched.complete_slot(0, 6, false), "free slot 0 for queued request");
        expect(sched.admit_request(12, 7, &out) == AdmitStatus::Admitted,
               "queued request admitted after slot frees");
        expect(out.slot_id == 0 && out.req_id == 12, "queued request used freed slot 0");
        expect(sched.complete_slot(1, 8, false) && sched.complete_slot(0, 9, false),
               "complete admission test slots");
    }

    std::printf("PASS: prefix reuse cap, partial allocation release/requeue, concurrent admit_request\n");
    return true;
}

bool test_scheduler_fifo_and_cancel() {
    SlotScheduler sched(2, 3, nullptr);

    auto make_req = [](uint64_t id, uint64_t tick, uint64_t hash) {
        AdmissionRequest req;
        req.req_id = id;
        req.prompt = "prompt-" + std::to_string(id);
        req.max_new_tokens = 8;
        req.prompt_tokens = static_cast<int>(id * 4);
        req.enqueued_tick = tick;
        req.prefix_hash = hash;
        return req;
    };

    expect(sched.submit(make_req(1, 1, 0x101)), "submit req1");
    expect(sched.submit(make_req(2, 2, 0x102)), "submit req2");
    expect(sched.submit(make_req(3, 3, 0x103)), "submit req3");
    expect(!sched.submit(make_req(99, 4, 0x199)), "queue-full rejects req99");
    SchedulerStats st = sched.stats();
    expect(st.max_running == 2 && st.active_slots == 0 && st.queued_requests == 3,
           "initial scheduler stats");
    expect(st.total_rejected == 1 && st.total_admitted == 0, "rejection accounting");

    RunningSlot out;
    expect(sched.admit_next(10, &out), "admit req1");
    expect(out.busy && out.req_id == 1 && out.slot_id == 0 && out.started_tick == 10 &&
               out.generated_tokens == 0 && out.prompt_tokens == 4,
           "req1 admitted into slot 0");
    expect(sched.admit_next(11, &out), "admit req2");
    expect(out.busy && out.req_id == 2 && out.slot_id == 1, "req2 admitted into slot 1");
    expect(!sched.admit_next(12, &out), "no admission while max_running slots busy");
    st = sched.stats();
    expect(st.active_slots == 2 && st.queued_requests == 1 && st.total_admitted == 2,
           "stats after idling");

    expect(sched.complete_slot(0, 20, false), "complete req1 slot");
    expect(!sched.complete_slot(0, 20, false), "double complete rejected");
    expect(sched.admit_next(21, &out), "admit next after free");
    expect(out.req_id == 3 && out.slot_id == 0, "strict FIFO admits req3 before later reqs");

    expect(sched.submit(make_req(4, 22, 0x104)), "submit req4");
    expect(sched.submit(make_req(5, 23, 0x105)), "submit req5");
    expect(sched.submit(make_req(6, 24, 0x106)), "submit req6");
    expect(!sched.submit(make_req(100, 25, 0x200)), "queue-full rejects req100");
    expect(sched.cancel(5), "cancel queued req5");
    expect(!sched.cancel(999), "cancel unknown req fails");
    expect(sched.submit(make_req(7, 26, 0x107)), "submit req7 into freed queue slot");

    expect(sched.cancel(2), "cancel active req2");
    expect(sched.admit_next(30, &out), "admit into slot freed by active cancel");
    expect(out.req_id == 4 && out.slot_id == 1, "FIFO resumes with req4 in slot1");
    expect(!sched.admit_next(31, &out), "no free slot for remaining queue");
    expect(sched.complete_slot(0, 40, false), "complete req3");
    expect(sched.admit_next(41, &out), "admit req6");
    expect(out.req_id == 6 && out.slot_id == 0, "FIFO order req6");
    expect(sched.complete_slot(1, 50, true), "complete req4");
    expect(sched.admit_next(51, &out), "admit req7");
    expect(out.req_id == 7 && out.slot_id == 1, "FIFO order req7");
    expect(sched.complete_slot(0, 60, false), "complete req6");
    expect(sched.complete_slot(1, 61, false), "complete req7");

    st = sched.stats();
    expect(st.active_slots == 0 && st.queued_requests == 0, "scheduler drained");
    expect(st.total_admitted == 6 && st.total_completed == 5, "admitted/completed counts");
    expect(st.total_cancelled == 2, "queued + active cancellation counts");
    expect(st.total_rejected == 2, "queue-full rejection counts");

    // Scheduler + KV pool integration: prompt allocation, prefix cache, release.
    KvPoolConfig pc = small_config(8);
    Int8KvPool pool(pc);
    SlotScheduler pooled(1, 4, &pool);
    AdmissionRequest r1;
    r1.req_id = 11;
    r1.prompt_tokens = 8; // 2 blocks
    r1.max_new_tokens = 4;
    r1.enqueued_tick = 70;
    r1.prefix_hash = 0xBEEFULL;
    expect(pooled.submit(r1), "pooled submit r1");
    expect(pooled.admit_next(71, &out), "pooled admit r1");
    KvPoolStats pst = pool.stats();
    expect(pst.active_blocks == 2 && pst.cached_prefix_blocks == 0,
           "admit allocated prompt KV blocks");
    expect(pooled.complete_slot(0, 75, true), "pooled complete with prefix cache");
    pst = pool.stats();
    expect(pst.active_blocks == 0 && pst.cached_prefix_blocks == 2,
           "complete cached prefix blocks");

    AdmissionRequest r2 = r1;
    r2.req_id = 12;
    r2.enqueued_tick = 76;
    expect(pooled.submit(r2), "pooled submit r2");
    expect(pooled.admit_next(77, &out), "pooled admit r2");
    pst = pool.stats();
    expect(pst.active_blocks == 2 && pst.cached_prefix_blocks == 0,
           "admit reused cached prefix blocks");
    expect(pooled.complete_slot(0, 80, false), "pooled complete without cache");
    pst = pool.stats();
    expect(pst.active_blocks == 0 && pst.free_blocks == 8, "release returns blocks to pool");

    AdmissionRequest r3;
    r3.req_id = 13;
    r3.prompt_tokens = 4; // 1 block
    r3.max_new_tokens = 2;
    r3.enqueued_tick = 81;
    r3.prefix_hash = 0x1234ULL;
    expect(pooled.submit(r3), "pooled submit r3");
    expect(pooled.admit_next(82, &out), "pooled admit r3");
    pst = pool.stats();
    expect(pst.active_blocks == 1, "r3 allocated one block");
    expect(pooled.cancel(13), "pooled cancel active r3");
    pst = pool.stats();
    expect(pst.active_blocks == 0 && pst.free_blocks == 8,
           "active cancel releases slot blocks");
    SchedulerStats pss = pooled.stats();
    expect(pss.total_admitted == 3 && pss.total_completed == 2 && pss.total_cancelled == 1,
           "pooled scheduler accounting");

    std::printf("PASS: test4 FIFO/cancel/reuse admitted=%llu completed=%llu cancelled=%llu "
                "rejected=%llu\n",
                static_cast<unsigned long long>(st.total_admitted),
                static_cast<unsigned long long>(st.total_completed),
                static_cast<unsigned long long>(st.total_cancelled),
                static_cast<unsigned long long>(st.total_rejected));
    return true;
}

bool test_scheduler_stress() {
    constexpr int kProducerThreads = 4;
    constexpr int kWorkerThreads = 4;
    constexpr int kRequestsPerProducer = 250;
    constexpr int kTotalRequests = kProducerThreads * kRequestsPerProducer;

    SlotScheduler sched(4, 4096, nullptr);
    std::atomic<int> submitted{0};
    std::atomic<int> processed{0};
    std::atomic<int> errors{0};
    std::atomic<uint64_t> next_id{1};
    std::atomic<uint64_t> clock{1};

    std::vector<std::thread> producers;
    producers.reserve(kProducerThreads);
    for (int p = 0; p < kProducerThreads; ++p) {
        producers.emplace_back([&]() {
            for (int i = 0; i < kRequestsPerProducer; ++i) {
                AdmissionRequest req;
                req.req_id = next_id.fetch_add(1, std::memory_order_relaxed);
                req.prompt = "stress";
                req.max_new_tokens = 4;
                req.prompt_tokens = 8;
                req.enqueued_tick = clock.fetch_add(1, std::memory_order_relaxed);
                req.prefix_hash = req.req_id * 0x9E3779B97F4A7C15ULL;
                bool accepted = false;
                while (!accepted) {
                    accepted = sched.submit(req);
                    if (!accepted) std::this_thread::yield();
                }
                submitted.fetch_add(1, std::memory_order_release);
                if ((i & 7) == 0) std::this_thread::yield();
            }
        });
    }

    std::vector<std::thread> workers;
    workers.reserve(kWorkerThreads);
    for (int w = 0; w < kWorkerThreads; ++w) {
        workers.emplace_back([&]() {
            RunningSlot slot;
            for (;;) {
                const uint64_t tick = clock.fetch_add(1, std::memory_order_relaxed);
                if (sched.admit_next(tick, &slot)) {
                    if ((slot.req_id % 7) == 0) {
                        if (!sched.cancel(slot.req_id)) {
                            errors.fetch_add(1, std::memory_order_relaxed);
                        }
                    } else {
                        if (!sched.complete_slot(slot.slot_id, tick, false)) {
                            errors.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    processed.fetch_add(1, std::memory_order_relaxed);
                    std::this_thread::yield();
                    continue;
                }
                const SchedulerStats st = sched.stats();
                if (submitted.load(std::memory_order_acquire) >= kTotalRequests &&
                    st.queued_requests == 0 && st.active_slots == 0) {
                    break;
                }
                std::this_thread::yield();
            }
        });
    }

    for (std::thread& t : producers) t.join();
    for (std::thread& t : workers) t.join();

    const SchedulerStats st = sched.stats();
    expect(errors.load() == 0, "stress worker operations all succeeded");
    expect(submitted.load() == kTotalRequests, "stress all requests submitted");
    expect(processed.load() == kTotalRequests, "stress all requests processed");
    expect(st.max_running == 4, "stress max_running tracked");
    expect(st.active_slots == 0 && st.queued_requests == 0, "stress scheduler drained");
    expect(st.total_rejected == 0, "stress no rejections");
    expect(st.total_admitted == static_cast<uint64_t>(kTotalRequests),
           "stress admitted == submitted");
    expect(st.total_admitted == st.total_completed + st.total_cancelled,
           "stress conservation admitted == completed + cancelled");

    std::printf("PASS: test5 stress submitted=%d admitted=%llu completed=%llu cancelled=%llu "
                "rejected=%llu active=%d queued=%zu\n",
                kTotalRequests,
                static_cast<unsigned long long>(st.total_admitted),
                static_cast<unsigned long long>(st.total_completed),
                static_cast<unsigned long long>(st.total_cancelled),
                static_cast<unsigned long long>(st.total_rejected),
                st.active_slots, st.queued_requests);
    return st.total_admitted == st.total_completed + st.total_cancelled;
}

} // namespace

int main() {
    if (!test_quant_round_trip()) return 1;
    if (!test_three_stage_eviction()) return 1;
    if (!test_prefix_cache_reuse()) return 1;
    if (!test_prefix_reuse_cap_and_allocation_failure()) return 1;
    if (!test_scheduler_fifo_and_cancel()) return 1;
    if (!test_scheduler_stress()) return 1;

    const navisalt::ProcessMemStats mem = navisalt::probe_process_mem();
    std::printf("final VmRSS=%llu kB VmSwap=%llu kB\n",
                static_cast<unsigned long long>(mem.vm_rss_kb),
                static_cast<unsigned long long>(mem.vm_swap_kb));
    if (mem.vm_swap_kb != 0) {
        std::fprintf(stderr, "FAIL: VmSwap must be 0 kB\n");
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: %d assertion(s) failed\n", g_failures);
        return 1;
    }
    std::printf("PASS: test_kv_pool_scheduler (VmRSS=%llu kB, VmSwap=%llu kB)\n",
                static_cast<unsigned long long>(mem.vm_rss_kb),
                static_cast<unsigned long long>(mem.vm_swap_kb));
    return 0;
}
