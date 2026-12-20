#include "mtp_speculator.hpp"
#include "sam_speculator.hpp"

#include "navisalt/hardware_probe.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {

using navisalt::spec::DraftBatch;
using navisalt::spec::SuffixAutomaton;
using navisalt::spec::TurboMtpConfig;
using navisalt::spec::TurboMtpController;
using navisalt::spec::suffix_lookup_avx2;
using navisalt::spec::verify_greedy;
using navisalt::spec::verify_stochastic;

int g_failures = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

// Scalar oracle matching suffix_lookup_avx2 semantics (most recent wins ties).
int suffix_lookup_scalar(const int32_t* history, int hist_len,
                         const int32_t* query_tail, int query_len,
                         int max_out, int32_t* out_toks,
                         int min_match, int max_ngram,
                         int* out_match_len) {
    if (out_match_len) *out_match_len = 0;
    if (!history || !query_tail || !out_toks || max_out <= 0) return 0;
    if (min_match <= 0 || max_ngram <= 0) return 0;
    const int max_n = std::min(max_ngram, query_len);
    if (hist_len < min_match + 1 || max_n < min_match) return 0;
    const int scan_start = std::max(0, hist_len - 16384);
    const int min_i = scan_start + min_match - 1;
    const int32_t last_q = query_tail[query_len - 1];

    int best_len = 0;
    int best_end = -1;
    for (int idx = hist_len - 2; idx >= min_i; --idx) {
        if (history[idx] != last_q) continue;
        int m = 1;
        const int lim = std::min(max_n, idx - scan_start + 1);
        while (m < lim && history[idx - m] == query_tail[query_len - 1 - m]) ++m;
        if (m >= min_match && m > best_len) {
            best_len = m;
            best_end = idx;
            if (best_len == max_n) break;
        }
    }
    if (best_end < 0) return 0;
    if (out_match_len) *out_match_len = best_len;
    const int avail = std::min(max_out, hist_len - 1 - best_end);
    for (int k = 0; k < avail; ++k) out_toks[k] = history[best_end + 1 + k];
    return avail;
}

bool same_lookup(const int32_t* history, int hist_len,
                 const int32_t* query, int query_len,
                 int max_out, int min_match, int max_ngram) {
    int32_t got[16]{};
    int32_t want[16]{};
    int got_match = -1;
    int want_match = -1;
    const int gn = suffix_lookup_avx2(history, hist_len, query, query_len,
                                      max_out, got, min_match, max_ngram, &got_match);
    const int wn = suffix_lookup_scalar(history, hist_len, query, query_len,
                                        max_out, want, min_match, max_ngram, &want_match);
    if (gn != wn || got_match != want_match) {
        std::fprintf(stderr, "  lookup mismatch: got n=%d match=%d want n=%d match=%d\n",
                     gn, got_match, wn, want_match);
        return false;
    }
    for (int i = 0; i < gn; ++i) {
        if (got[i] != want[i]) {
            std::fprintf(stderr, "  lookup token mismatch at %d: got %d want %d\n",
                         i, got[i], want[i]);
            return false;
        }
    }
    return true;
}

void test_suffix_lookup() {
    // Tie-breaking: two occurrences with different continuations; most recent wins.
    const int32_t tie_hist[] = {1, 2, 3, 10, 11, 4, 4, 1, 2, 3, 20, 21, 99};
    const int32_t tie_query[] = {7, 1, 2, 3};
    int32_t out[8]{};
    int match_len = -1;
    int n = suffix_lookup_avx2(tie_hist, static_cast<int>(std::size(tie_hist)),
                               tie_query, static_cast<int>(std::size(tie_query)),
                               2, out, 3, 4, &match_len);
    expect(n == 2 && match_len == 3, "tie-break match length/count");
    expect(out[0] == 20 && out[1] == 21, "tie-break most recent occurrence wins");

    // Longest match wins even if older, up to max_ngram.
    const int32_t hist[] = {0, 1, 2, 3, 90, 91, 0, 1, 2, 3, 4, 90,
                            0, 1, 2, 3, 4, 5, 90, 7, 8, 9};
    const int32_t q3[] = {99, 1, 2, 3};
    const int32_t q4[] = {99, 1, 2, 3, 4};
    const int32_t q5[] = {99, 1, 2, 3, 4, 5};
    n = suffix_lookup_avx2(hist, static_cast<int>(std::size(hist)), q3, 4, 3, out, 3, 12, &match_len);
    expect(n == 3 && match_len == 3 && out[0] == 4 && out[1] == 5 && out[2] == 90,
           "match length 3 continuation");
    n = suffix_lookup_avx2(hist, static_cast<int>(std::size(hist)), q4, 5, 3, out, 3, 12, &match_len);
    expect(n == 3 && match_len == 4 && out[0] == 5 && out[1] == 90 && out[2] == 7,
           "match length 4 continuation");
    n = suffix_lookup_avx2(hist, static_cast<int>(std::size(hist)), q5, 6, 2, out, 3, 12, &match_len);
    expect(n == 2 && match_len == 5 && out[0] == 90 && out[1] == 7, "match length 5 continuation clipping");
    n = suffix_lookup_avx2(hist, static_cast<int>(std::size(hist)), q5, 6, 4, out, 3, 4, &match_len);
    expect(n == 4 && match_len == 4, "max_ngram caps match length");

    // Exact parity vs scalar oracle across random histories, long window edges, and parameters.
    std::mt19937_64 rng(0x5EED1234ULL);
    for (int trial = 0; trial < 200; ++trial) {
        const int hist_len = 8 + static_cast<int>(rng() % 300);
        std::vector<int32_t> h(static_cast<std::size_t>(hist_len));
        for (int i = 0; i < hist_len; ++i) {
            h[static_cast<std::size_t>(i)] = static_cast<int32_t>(rng() % 12);
        }
        const int qlen = 3 + static_cast<int>(rng() % 9);
        std::vector<int32_t> q(static_cast<std::size_t>(qlen));
        if (trial % 2 == 0) {
            // Copy a slice tail so matches of varied lengths exist.
            const int src = static_cast<int>(rng() % static_cast<uint64_t>(hist_len));
            for (int i = 0; i < qlen; ++i) {
                q[static_cast<std::size_t>(i)] =
                    h[static_cast<std::size_t>(std::min(src + i, hist_len - 1))];
                if (i == 0) q[0] = 77; // unrelated leading token
            }
        } else {
            for (int i = 0; i < qlen; ++i) q[static_cast<std::size_t>(i)] = static_cast<int32_t>(rng() % 12);
        }
        const int max_out = 1 + static_cast<int>(rng() % 8);
        const int min_match = 1 + static_cast<int>(rng() % 5);
        const int max_ngram = 1 + static_cast<int>(rng() % 12);
        if (!same_lookup(h.data(), hist_len, q.data(), qlen, max_out, min_match, max_ngram)) {
            std::fprintf(stderr, "  random lookup parity trial=%d failed\n", trial);
            expect(false, "random suffix lookup parity");
            break;
        }
    }

    // Window boundary tests around 16K scan cap.
    for (int extra : {0, 1, 2, 7, 8, 9, 64}) {
        const int hist_len = 16384 + extra;
        std::vector<int32_t> h(static_cast<std::size_t>(hist_len));
        for (int i = 0; i < hist_len; ++i) h[static_cast<std::size_t>(i)] = 500000 + i;
        const int pat = hist_len - 16384 + 2;
        if (pat + 5 < hist_len) {
            const int32_t vals[] = {41, 42, 43, 44, 45, 46};
            for (int j = 0; j < 6; ++j) h[static_cast<std::size_t>(pat + j)] = vals[j];
        }
        // Old occurrence outside scan window should be ignored.
        if (hist_len > 20) {
            const int early = std::max(0, hist_len - 16384 - 12);
            h[static_cast<std::size_t>(early)] = 41;
            h[static_cast<std::size_t>(early + 1)] = 42;
            h[static_cast<std::size_t>(early + 2)] = 43;
            h[static_cast<std::size_t>(early + 3)] = 99;
        }
        const int32_t q[] = {41, 42, 43};
        expect(same_lookup(h.data(), hist_len, q, 3, 4, 3, 12),
               "16K window boundary parity");
    }

    // Defensive edge cases.
    int32_t dummy[4]{};
    int32_t small_hist[] = {1, 2, 3};
    int32_t small_q[] = {1, 2, 3};
    int ml = 99;
    expect(suffix_lookup_avx2(nullptr, 10, small_q, 3, 4, dummy, 3, 12, &ml) == 0 && ml == 0,
           "null history returns 0");
    expect(suffix_lookup_avx2(small_hist, 3, small_q, 3, 4, dummy, 3, 12, &ml) == 0 && ml == 0,
           "short history returns 0");
    int32_t only3_hist[16] = {1, 2, 3, 4};
    int32_t only3_q[] = {1, 2, 3};
    n = suffix_lookup_avx2(only3_hist, 4, only3_q, 3, 4, dummy, 3, 12, &ml);
    // scan excludes last history token, so [1,2,3] at idx 0..2 is not reachable at anchor 2?
    // Anchor idx 2 == hist_len-2 is searched; match length 3 requires idx-scan_start+1 >= 3 -> idx 2 yes.
    expect(n == 1 && ml == 3 && dummy[0] == 4, "minimal 4-token history match");

    // Benchmark on 16,384-token history: worst-case mostly-missing reverse scans.
    const int bench_len = 16384;
    std::vector<int32_t> bench_hist(static_cast<std::size_t>(bench_len));
    for (int i = 0; i < bench_len; ++i) {
        bench_hist[static_cast<std::size_t>(i)] = static_cast<int32_t>(rng() % 200000);
    }
    const int kQueries = 512;
    std::vector<int32_t> queries(static_cast<std::size_t>(kQueries) * 6);
    for (int32_t& v : queries) v = static_cast<int32_t>(rng() % 2000000) + 10000000;
    int32_t bench_out[8]{};
    int bench_match = 0;

    auto run_bench = [&](int iters) -> double {
        volatile int64_t sink = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            const int qi = it % kQueries;
            const int32_t* q = queries.data() + static_cast<std::size_t>(qi) * 6;
            const int got = suffix_lookup_avx2(bench_hist.data(), bench_len, q, 6, 6,
                                               bench_out, 3, 12, &bench_match);
            sink += got + bench_out[0] + bench_match;
        }
        const auto t1 = std::chrono::steady_clock::now();
        (void)sink;
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        return us / static_cast<double>(iters);
    };
    (void)run_bench(64); // warmup
    const double avg_us = run_bench(2048);
    std::printf("[speculation] AVX2 suffix lookup 16K history: %.3f us/query (< 50 us required)\n", avg_us);
    expect(avg_us < 50.0, "AVX2 suffix lookup latency < 50 us/query");
}

void test_suffix_automaton() {
    // B=3..6 SAM proposals over a seeded document.
    {
        SuffixAutomaton sam;
        const int32_t doc[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        sam.seed_document(doc, static_cast<int>(std::size(doc)));
        const int32_t query[] = {1, 2, 3};
        for (int max_out = 3; max_out <= 6; ++max_out) {
            int32_t out[8]{};
            const int n = sam.propose(query, 3, max_out, out, 3);
            if (n != max_out) {
                std::fprintf(stderr, "  SAM B=%d got n=%d\n", max_out, n);
            }
            expect(n == max_out, "SAM returns B=3..6 proposals");
            for (int i = 0; i < n; ++i) {
                expect(out[i] == 4 + i, "SAM proposed continuation token");
            }
        }
    }

    // Cross-document boundary guard: end of doc1 must not continue into doc2.
    {
        SuffixAutomaton sam;
        const int32_t doc1[] = {10, 20, 30};
        const int32_t doc2[] = {40, 50, 60};
        sam.seed_document(doc1, 3);
        sam.seed_document(doc2, 3);
        int32_t out[8]{};
        const int32_t q1[] = {10, 20, 30};
        expect(sam.propose(q1, 3, 4, out, 3) == 0, "SAM blocks cross-document continuation");
        const int32_t q2[] = {40, 50, 60};
        expect(sam.propose(q2, 3, 4, out, 3) == 0, "SAM blocks continuation at last doc end");

        // Interior occurrence in doc2 remains proposable.
        SuffixAutomaton sam2;
        const int32_t a[] = {1, 2, 3};
        const int32_t b[] = {8, 9, 1, 2, 3, 70, 71, 72};
        sam2.seed_document(a, 3);
        sam2.seed_document(b, 8);
        const int32_t q3[] = {1, 2, 3};
        int32_t out2[8]{};
        const int n = sam2.propose(q3, 3, 4, out2, 3);
        // First inserted transition from state for [1,2,3] is doc2's 70 (doc1 occurrence
        // only transitions to the separator), so continuation comes from within doc2.
        expect(n == 3 && out2[0] == 70 && out2[1] == 71 && out2[2] == 72,
               "SAM skips separator and follows valid in-doc continuation");
    }

    // Online extend and min_match enforcement.
    {
        SuffixAutomaton sam;
        const int32_t seq[] = {100, 101, 102, 103, 104, 105};
        for (int32_t t : seq) sam.extend(t);
        int32_t out[8]{};
        const int32_t q[] = {100, 101, 102};
        expect(sam.propose(q, 3, 2, out, 3) == 2 && out[0] == 103 && out[1] == 104,
               "SAM online extend proposal");
        expect(sam.propose(q, 2, 2, out, 3) == 0, "SAM min_match rejects short suffix");
        const int32_t q2[] = {101, 102};
        expect(sam.propose(q2, 2, 2, out, 2) == 2 && out[0] == 103 && out[1] == 104,
               "SAM custom min_match accepts length 2");
    }

    // Bounded memory via max_states cap.
    {
        SuffixAutomaton bounded(64);
        std::mt19937_64 rng(7);
        std::vector<int32_t> doc(2000);
        for (int32_t& v : doc) v = static_cast<int32_t>(rng() % 50);
        bounded.seed_document(doc.data(), static_cast<int>(doc.size()));
        expect(bounded.state_count() <= 64, "SAM state count respects max_states cap");
        expect(bounded.saturated(), "SAM reports saturation when capped");
        int32_t out[8]{};
        std::vector<int32_t> q(doc.begin() + 1900, doc.end());
        const int n = bounded.propose(q.data(), static_cast<int>(q.size()), 4, out, 3);
        expect(n >= 0 && n <= 4, "capped SAM remains queryable");
    }

    std::printf("[speculation] SAM document seeding, boundary guard, and B=3..6 proposals passed\n");
}

void test_controller() {
    TurboMtpConfig cfg;
    expect(cfg.k_max == 3 && cfg.conf_k1 == 0.35f && cfg.conf_k2 == 0.65f &&
           cfg.conf_k3 == 0.65f && cfg.sam_first_batch == 4 &&
           cfg.sam_enabled && cfg.mtp_enabled,
           "TurboMtpConfig defaults");

    const int32_t mtp_tokens[] = {501, 502, 503};

    // Confidence gates 0.35 / 0.65 / 0.65, stopping at first miss.
    {
        TurboMtpController ctrl;
        const float confs_full[] = {0.35f, 0.65f, 0.65f};
        DraftBatch b = ctrl.propose(nullptr, 0, mtp_tokens, confs_full, 3, nullptr);
        expect(b.source == DraftBatch::MTP && b.count == 3, "MTP exact threshold pass yields K=3");
        expect(b.tokens[0] == 501 && b.tokens[1] == 502 && b.tokens[2] == 503,
               "MTP tokens forwarded");
        expect(b.probs[0] == 0.35f && b.probs[1] == 0.65f && b.probs[2] == 0.65f,
               "MTP probs forwarded");

        const float confs_miss1[] = {0.349f, 0.99f, 0.99f};
        b = ctrl.propose(nullptr, 0, mtp_tokens, confs_miss1, 3, nullptr);
        expect(b.count == 0 && b.source == DraftBatch::NONE, "MTP gate k1 miss yields 0 tokens");

        const float confs_miss2[] = {0.70f, 0.649f, 0.99f};
        b = ctrl.propose(nullptr, 0, mtp_tokens, confs_miss2, 3, nullptr);
        expect(b.count == 1 && b.source == DraftBatch::MTP, "MTP gate k2 miss stops at 1 token");

        const float confs_miss3[] = {0.70f, 0.80f, 0.649f};
        b = ctrl.propose(nullptr, 0, mtp_tokens, confs_miss3, 3, nullptr);
        expect(b.count == 2 && b.source == DraftBatch::MTP, "MTP gate k3 miss stops at 2 tokens");

        const float confs_partial[] = {0.70f, 0.80f, 0.90f};
        b = ctrl.propose(nullptr, 0, mtp_tokens, confs_partial, 2, nullptr);
        expect(b.count == 2 && b.source == DraftBatch::MTP, "MTP respects candidate count");
    }

    // k_max limits chaining and MTP fallback to suffix/SAM.
    {
        TurboMtpConfig cfg2;
        cfg2.k_max = 2;
        TurboMtpController ctrl(cfg2);
        const float confs[] = {0.8f, 0.8f, 0.8f};
        DraftBatch b = ctrl.propose(nullptr, 0, mtp_tokens, confs, 3, nullptr);
        expect(b.count == 2, "MTP k_max caps batch size");
    }

    // MTP gate miss falls back to active-history suffix lookup.
    {
        TurboMtpConfig cfg2;
        cfg2.sam_first_batch = 2;
        TurboMtpController ctrl(cfg2);
        const int32_t history[] = {1, 2, 3, 4, 5, 1, 2, 3};
        const float confs_miss[] = {0.20f, 0.9f, 0.9f};
        DraftBatch b = ctrl.propose(history, static_cast<int>(std::size(history)),
                                    mtp_tokens, confs_miss, 3, nullptr);
        expect(b.source == DraftBatch::SAM && b.count == 2, "MTP miss falls back to suffix lookup");
        expect(b.tokens[0] == 4 && b.tokens[1] == 5, "suffix fallback tokens");
        expect(b.probs[0] == 1.0f && b.probs[1] == 1.0f, "SAM fallback probs");
    }

    // MTP gate miss falls back to SAM when active history has no matching suffix.
    {
        TurboMtpController ctrl;
        SuffixAutomaton sam;
        const int32_t doc[] = {7, 8, 9, 9, 9, 4, 5, 6, 10, 11};
        sam.seed_document(doc, static_cast<int>(std::size(doc)));
        const int32_t history[] = {9, 9, 9};
        const float confs_miss[] = {0.10f, 0.9f, 0.9f};
        DraftBatch b = ctrl.propose(history, 3, mtp_tokens, confs_miss, 3, &sam);
        expect(b.source == DraftBatch::SAM && b.count == 4, "MTP miss falls back to SAM");
        expect(b.tokens[0] == 4 && b.tokens[1] == 5 && b.tokens[2] == 6 && b.tokens[3] == 10,
               "SAM fallback continuation tokens");
        const DraftBatch strict = ctrl.propose(history, 3, mtp_tokens, confs_miss, 3, &sam, 4);
        expect(strict.source == DraftBatch::NONE && strict.count == 0,
               "MTP fallback min_match filters short SAM matches");
    }

    // SAM-only mode ignores MTP candidates and uses suffix/SAM proposals.
    {
        TurboMtpConfig cfg2;
        cfg2.mtp_enabled = false;
        TurboMtpController ctrl(cfg2);
        const int32_t history[] = {1, 2, 3, 4, 5, 1, 2, 3};
        const float confs_ok[] = {0.99f, 0.99f, 0.99f};
        DraftBatch b = ctrl.propose(history, static_cast<int>(std::size(history)),
                                    mtp_tokens, confs_ok, 3, nullptr);
        expect(b.source == DraftBatch::SAM && b.count == 4, "SAM-only mode ignores MTP");

        cfg2.sam_enabled = false;
        TurboMtpController ctrl2(cfg2);
        b = ctrl2.propose(history, static_cast<int>(std::size(history)),
                          mtp_tokens, confs_ok, 3, nullptr);
        expect(b.source == DraftBatch::NONE && b.count == 0,
               "mtp_enabled=false and sam_enabled=false yields empty batch");
    }

    // Telemetry accounting across MTP and SAM steps.
    {
        TurboMtpConfig cfg2;
        cfg2.sam_first_batch = 4;
        TurboMtpController ctrl(cfg2);
        const int32_t history[] = {1, 2, 3, 4, 5, 1, 2, 3};

        const float confs_ok[] = {0.80f, 0.70f, 0.70f};
        DraftBatch m1 = ctrl.propose(history, static_cast<int>(std::size(history)),
                                     mtp_tokens, confs_ok, 3, nullptr);
        expect(m1.source == DraftBatch::MTP && m1.count == 3, "telemetry MTP batch");
        ctrl.record_accept(m1, 2);
        expect(ctrl.telemetry.d1_proposed == 1 && ctrl.telemetry.d1_accepted == 1,
               "d1 telemetry");
        expect(ctrl.telemetry.d2_proposed == 1 && ctrl.telemetry.d2_accepted == 1,
               "d2 telemetry");
        expect(ctrl.telemetry.d3_proposed == 1 && ctrl.telemetry.d3_accepted == 0,
               "d3 telemetry");
        expect(ctrl.telemetry.accept_rate(1) == 1.0 && ctrl.telemetry.accept_rate(2) == 1.0 &&
               ctrl.telemetry.accept_rate(3) == 0.0,
               "accept_rate helpers");
        expect(ctrl.telemetry.total_steps == 1 && ctrl.telemetry.total_emitted_tokens == 3 &&
               ctrl.telemetry.tokens_per_step() == 3.0,
               "MTP step emitted token accounting");

        const float confs_miss[] = {0.1f, 0.9f, 0.9f};
        DraftBatch s1 = ctrl.propose(history, static_cast<int>(std::size(history)),
                                     mtp_tokens, confs_miss, 3, nullptr);
        expect(s1.source == DraftBatch::SAM && s1.count == 4, "telemetry SAM fallback batch");
        ctrl.record_accept(s1, 2);
        expect(ctrl.telemetry.suf_proposed == 4 && ctrl.telemetry.suf_accepted == 2,
               "suffix telemetry");
        expect(ctrl.telemetry.total_steps == 2 && ctrl.telemetry.total_emitted_tokens == 6 &&
               ctrl.telemetry.tokens_per_step() == 3.0,
               "mixed step tokens per step");

        DraftBatch m2 = ctrl.propose(history, static_cast<int>(std::size(history)),
                                     mtp_tokens, confs_ok, 3, nullptr);
        ctrl.record_accept(m2, 0);
        expect(ctrl.telemetry.d1_proposed == 2 && ctrl.telemetry.d1_accepted == 1,
               "d1 proposal/accept ratio");
        expect(ctrl.telemetry.accept_rate(1) == 0.5 && ctrl.telemetry.accept_rate(2) == 0.5 &&
               ctrl.telemetry.accept_rate(3) == 0.0,
               "telemetry rates after rejection");

        std::printf("[speculation] telemetry: d1 %.2f d2 %.2f d3 %.2f suf %.2f tps %.2f\n",
                    ctrl.telemetry.accept_rate(1), ctrl.telemetry.accept_rate(2),
                    ctrl.telemetry.accept_rate(3),
                    ctrl.telemetry.suf_proposed
                        ? static_cast<double>(ctrl.telemetry.suf_accepted) /
                              static_cast<double>(ctrl.telemetry.suf_proposed)
                        : 0.0,
                    ctrl.telemetry.tokens_per_step());
    }
}

void test_greedy_verifier() {
    // Direct cases.
    {
        const int32_t draft[] = {1, 2, 3};
        const int32_t target[] = {1, 2, 3, 4};
        int32_t emitted[8]{};
        int accepted = -1;
        int n = verify_greedy(draft, 3, target, 4, emitted, &accepted);
        expect(n == 4 && accepted == 3 && emitted[0] == 1 && emitted[3] == 4,
               "greedy full accept emits accepted+1");

        const int32_t draft_bad[] = {1, 9, 3};
        const int32_t target2[] = {1, 2, 3, 4};
        n = verify_greedy(draft_bad, 3, target2, 4, emitted, &accepted);
        expect(n == 2 && accepted == 1 && emitted[0] == 1 && emitted[1] == 2,
               "greedy first mismatch emits bonus target token");

        const int32_t draft_bad0[] = {9, 2, 3};
        n = verify_greedy(draft_bad0, 3, target2, 4, emitted, &accepted);
        expect(n == 1 && accepted == 0 && emitted[0] == 1,
               "greedy immediate reject emits target first token");

        const int32_t target3[] = {7, 8};
        n = verify_greedy(nullptr, 0, target3, 2, emitted, &accepted);
        expect(n == 1 && accepted == 0 && emitted[0] == 7,
               "greedy zero drafts still emits one target token");

        expect(verify_greedy(draft, 3, nullptr, 0, emitted, &accepted) == 0 && accepted == 0,
               "greedy null target emits nothing");
    }

    // 256-token equivalence vs pure autoregressive target sequence.
    constexpr int kTotal = 256;
    std::vector<int32_t> target(static_cast<std::size_t>(kTotal));
    for (int i = 0; i < kTotal; ++i) {
        target[static_cast<std::size_t>(i)] = static_cast<int32_t>((i * 37 + 11) % 97);
    }

    auto run_spec_loop = [&](bool adversarial, int* out_steps) {
        std::vector<int32_t> emitted_all;
        emitted_all.reserve(static_cast<std::size_t>(kTotal));
        int pos = 0;
        int steps = 0;
        while (pos < kTotal) {
            const int remaining = kTotal - pos;
            const int n = std::min(3, remaining - 1); // reserve room for bonus token
            int32_t draft[3]{};
            for (int i = 0; i < n; ++i) {
                int32_t d = target[static_cast<std::size_t>(pos + i)];
                if (adversarial) {
                    d = d + 1; // guaranteed mismatch
                } else if (n > 0 && (steps % 5 == 4) && i == n - 1) {
                    d = d + 1; // occasional tail mismatch on the last draft
                }
                draft[i] = d;
            }
            int32_t target_slice[4]{};
            for (int i = 0; i <= n; ++i) target_slice[i] = target[static_cast<std::size_t>(pos + i)];
            int32_t emitted[4]{};
            int accepted = -1;
            const int en = verify_greedy(n > 0 ? draft : nullptr, n,
                                         target_slice, n + 1, emitted, &accepted);
            expect(en == accepted + 1, "verify_greedy emitted == accepted + 1");
            expect(en >= 1 && en <= n + 1, "verify_greedy progress bound");
            for (int i = 0; i < en; ++i) emitted_all.push_back(emitted[i]);
            pos += en;
            ++steps;
        }
        *out_steps = steps;
        return emitted_all;
    };

    int high_steps = 0;
    int adv_steps = 0;
    const std::vector<int32_t> high_out = run_spec_loop(false, &high_steps);
    const std::vector<int32_t> adv_out = run_spec_loop(true, &adv_steps);

    // Pure AR loop emits target[0..kTotal) one token per step.
    expect(high_out.size() == static_cast<std::size_t>(kTotal) &&
           std::equal(high_out.begin(), high_out.end(), target.begin()),
           "greedy high-accept speculative output equals pure AR");
    expect(adv_out.size() == static_cast<std::size_t>(kTotal) &&
           std::equal(adv_out.begin(), adv_out.end(), target.begin()),
           "greedy adversarial-reject speculative output equals pure AR");
    expect(high_steps < adv_steps && adv_steps == kTotal,
           "greedy high-accept reduces steps while reject matches AR steps");
    std::printf("[speculation] greedy verify 256 tokens: high-accept %d steps, adversarial %d steps\n",
                high_steps, adv_steps);
}

void test_stochastic_verifier() {
    constexpr int kVocab = 4;
    constexpr int kTrials = 10000;
    const float p_target[kVocab] = {0.10f, 0.20f, 0.30f, 0.40f};
    const float p_draft[kVocab] = {0.40f, 0.30f, 0.20f, 0.10f};

    std::mt19937_64 rng(0xC0FFEE123456789ULL);
    std::vector<int> counts(kVocab, 0);
    auto sample = [](const float* p, int n, std::mt19937_64& r) {
        const double u = navisalt::spec::uniform01(r);
        double acc = 0.0;
        int last = 0;
        for (int i = 0; i < n; ++i) {
            if (p[i] <= 0.0f) continue;
            last = i;
            acc += static_cast<double>(p[i]);
            if (u < acc) return i;
        }
        return last;
    };

    for (int t = 0; t < kTrials; ++t) {
        const int drafted = sample(p_draft, kVocab, rng);
        const int32_t out = verify_stochastic(drafted, p_target, p_draft, kVocab, rng);
        if (out < 0 || out >= kVocab) {
            expect(false, "stochastic output token in vocab");
            return;
        }
        ++counts[static_cast<std::size_t>(out)];
    }

    double max_err = 0.0;
    for (int v = 0; v < kVocab; ++v) {
        const double emp = static_cast<double>(counts[static_cast<std::size_t>(v)]) /
                           static_cast<double>(kTrials);
        const double err = std::abs(emp - static_cast<double>(p_target[v]));
        max_err = std::max(max_err, err);
        expect(err < 0.02, "stochastic empirical distribution within tolerance");
    }

    // Equal target/draft distributions: every drafted token is accepted.
    bool equal_ok = true;
    for (int t = 0; t < 1000; ++t) {
        const int drafted = sample(p_target, kVocab, rng);
        const int32_t out = verify_stochastic(drafted, p_target, p_target, kVocab, rng);
        if (out != drafted) equal_ok = false;
    }
    expect(equal_ok, "stochastic equal distributions accept draft token");

    // Deterministic given same RNG seed.
    std::mt19937_64 rng_a(42), rng_b(42);
    bool det_ok = true;
    for (int t = 0; t < 500; ++t) {
        const int d = sample(p_draft, kVocab, rng_a);
        const int32_t out_a = verify_stochastic(d, p_target, p_draft, kVocab, rng_a);
        // Consume matching draft sample RNG state in rng_b.
        const int db = sample(p_draft, kVocab, rng_b);
        (void)db;
        const int32_t out_b = verify_stochastic(d, p_target, p_draft, kVocab, rng_b);
        if (out_a != out_b) det_ok = false;
    }
    expect(det_ok, "stochastic verifier deterministic for fixed seed");

    std::printf("[speculation] stochastic verify 4-token vocab: max distribution error %.5f\n",
                max_err);
}

} // namespace

int main() {
    test_suffix_lookup();
    test_suffix_automaton();
    test_controller();
    test_greedy_verifier();
    test_stochastic_verifier();

    const navisalt::ProcessMemStats mem = navisalt::probe_process_mem();
    std::printf("[speculation] final VmRSS=%llu kB VmSwap=%llu kB\n",
                static_cast<unsigned long long>(mem.vm_rss_kb),
                static_cast<unsigned long long>(mem.vm_swap_kb));
    expect(mem.vm_swap_kb == 0, "VmSwap == 0");

    if (g_failures > 0) {
        std::fprintf(stderr, "%d speculation test failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ALL SPECULATION TESTS PASSED\n");
    return 0;
}
