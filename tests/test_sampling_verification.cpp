#include "mtp_speculator.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

namespace {

using navisalt::spec::apply_dry_penalty;
using navisalt::spec::apply_presence_penalty;
using navisalt::spec::collect_dry_penalties;
using navisalt::spec::DryPenaltyEntry;
using navisalt::spec::SamplingDistribution;
using navisalt::spec::build_sampling_distribution;
using navisalt::spec::sample_distribution;
using navisalt::spec::verify_deterministic;
using navisalt::spec::verify_deterministic_batch;
using navisalt::spec::verify_stochastic;

int g_failures = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

double sum_probs(const SamplingDistribution& d) {
    double sum = 0.0;
    for (double p : d.probs) sum += p;
    return sum;
}

SamplingDistribution reference_full_sort(const float* logits, int logits_count,
                                         const int32_t* token_ids, float temp, int top_k,
                                         float top_p) {
    SamplingDistribution dist;
    if (!logits || logits_count <= 0 || !(temp > 0.f) || !std::isfinite(temp)) return dist;
    const float peak = *std::max_element(logits, logits + logits_count);
    if (!std::isfinite(peak)) return dist;
    std::vector<int> idx(static_cast<std::size_t>(logits_count));
    std::iota(idx.begin(), idx.end(), 0);
    int k = logits_count;
    if (top_k > 0 && top_k < k) k = top_k;
    if (k < 1) return dist;
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        if (logits[a] != logits[b]) return logits[a] > logits[b];
        return a < b;
    });
    idx.resize(static_cast<std::size_t>(k));
    std::vector<float> weights(static_cast<std::size_t>(k));
    double sum = 0.0;
    for (int i = 0; i < k; ++i) {
        const float p = std::exp((logits[idx[static_cast<std::size_t>(i)]] - peak) / temp);
        weights[static_cast<std::size_t>(i)] = p;
        sum += static_cast<double>(p);
    }
    if (!(sum > 0.0)) return dist;
    int keep = k;
    if (top_p > 0.f && top_p < 1.f) {
        double cum = 0.0;
        for (int i = 0; i < k; ++i) {
            cum += static_cast<double>(weights[static_cast<std::size_t>(i)]) / sum;
            if (cum >= static_cast<double>(top_p)) {
                keep = i + 1;
                break;
            }
        }
    }
    double kept_sum = 0.0;
    for (int i = 0; i < keep; ++i)
        kept_sum += static_cast<double>(weights[static_cast<std::size_t>(i)]);
    if (!(kept_sum > 0.0)) return dist;
    for (int i = 0; i < keep; ++i) {
        const float w = weights[static_cast<std::size_t>(i)];
        if (!(w > 0.f) || !std::isfinite(w)) continue;
        const int index = idx[static_cast<std::size_t>(i)];
        dist.tokens.push_back(token_ids ? token_ids[index] : static_cast<int32_t>(index));
        dist.probs.push_back(static_cast<double>(w) / kept_sum);
    }
    return dist;
}

void test_distribution_builder() {
    const float logits[] = {3.f, 2.f, 1.f, 0.f};
    const int32_t ids[] = {100, 200, 300, 400};

    auto full = build_sampling_distribution(logits, 4, ids, 1.f, 4, 1.f);
    expect(full.tokens.size() == 4, "full distribution keeps all tokens");
    expect(full.tokens[0] == 100 && full.tokens[1] == 200 && full.tokens[2] == 300 &&
               full.tokens[3] == 400,
           "distribution maps sorted indices to token ids");
    expect(std::abs(sum_probs(full) - 1.0) < 1e-12, "distribution normalized");
    const double denom = 1.0 + std::exp(-1.0) + std::exp(-2.0) + std::exp(-3.0);
    expect(std::abs(full.probability(100) - 1.0 / denom) < 1e-6 &&
               std::abs(full.probability(400) - std::exp(-3.0) / denom) < 1e-6,
           "distribution matches softmax with temperature");

    auto topk = build_sampling_distribution(logits, 4, ids, 1.f, 2, 1.f);
    expect(topk.tokens.size() == 2 && topk.probability(100) > 0.0 &&
               topk.probability(200) > 0.0 && topk.probability(300) == 0.0,
           "top-k restricts support to highest logits");
    expect(std::abs(sum_probs(topk) - 1.0) < 1e-12, "top-k renormalized");

    auto topp = build_sampling_distribution(logits, 4, ids, 1.f, 4, 0.7f);
    expect(topp.tokens.size() == 2 && topp.tokens[0] == 100 && topp.tokens[1] == 200,
           "top-p keeps prefix crossing mass threshold");
    const double kept = 1.0 + std::exp(-1.0);
    expect(std::abs(topp.probability(100) - 1.0 / kept) < 1e-6 &&
               std::abs(topp.probability(200) - std::exp(-1.0) / kept) < 1e-6,
           "top-p renormalizes kept mass");

    auto one = build_sampling_distribution(logits, 4, ids, 1.f, 1, 1.f);
    expect(one.tokens.size() == 1 && one.tokens[0] == 100 &&
               std::abs(one.probs[0] - 1.0) < 1e-12,
           "top-k=1 yields point mass");

    auto no_trunc = build_sampling_distribution(logits, 4, ids, 1.f, 0, 1.f);
    expect(no_trunc.tokens.size() == 4, "top-k=0 and top-p=1 keep all tokens");

    auto sharp = build_sampling_distribution(logits, 4, ids, 0.25f, 4, 1.f);
    auto flat = build_sampling_distribution(logits, 4, ids, 2.f, 4, 1.f);
    expect(sharp.probability(100) > full.probability(100) &&
               flat.probability(100) < full.probability(100) &&
               std::abs(sum_probs(flat) - 1.0) < 1e-12,
           "temperature changes distribution shape");

    expect(build_sampling_distribution(logits, 4, ids, 0.f, 4, 1.f).empty(),
           "nonpositive temperature yields empty distribution");
}

void test_rejection_distribution() {
    const SamplingDistribution target{{1, 2, 3, 4}, {0.1, 0.2, 0.3, 0.4}};
    const int32_t drafts[] = {1, 4, 99};
    constexpr int kTrials = 30000;
    for (int32_t draft : drafts) {
        std::mt19937_64 rng(0x123456789ABCDEFULL ^ static_cast<uint64_t>(draft));
        std::vector<int> counts(5, 0);
        for (int t = 0; t < kTrials; ++t) {
            const int32_t out = verify_deterministic(draft, target, rng);
            if (out < 1 || out > 4) {
                expect(false, "rejection output stays in target support");
                return;
            }
            ++counts[static_cast<std::size_t>(out)];
        }
        for (int tok = 1; tok <= 4; ++tok) {
            const double emp = static_cast<double>(counts[static_cast<std::size_t>(tok)]) / kTrials;
            const double want = target.probability(tok);
            if (std::abs(emp - want) > 0.015) {
                std::fprintf(stderr, "  draft=%d token=%d emp=%.5f want=%.5f\n", draft, tok,
                             emp, want);
            }
            expect(std::abs(emp - want) < 0.015,
                   "deterministic proposal rejection sampling matches target distribution");
        }
    }

    // Point-mass dense verifier keeps the same deterministic-proposal semantics.
    const float p_target[] = {0.1f, 0.2f, 0.3f, 0.4f};
    const float q_point[] = {1.0f, 0.0f, 0.0f, 0.0f};
    std::mt19937_64 dense_rng(777);
    std::vector<int> dense_counts(4, 0);
    for (int t = 0; t < kTrials; ++t) {
        const int32_t out = verify_stochastic(0, p_target, q_point, 4, dense_rng);
        if (out < 0 || out >= 4) {
            expect(false, "dense deterministic proposal output in vocab");
            return;
        }
        ++dense_counts[static_cast<std::size_t>(out)];
    }
    for (int tok = 0; tok < 4; ++tok) {
        const double emp = static_cast<double>(dense_counts[static_cast<std::size_t>(tok)]) /
                           kTrials;
        expect(std::abs(emp - p_target[tok]) < 0.015,
               "dense point-mass rejection sampling matches target distribution");
    }

    // Filtered target distribution: proposals inside and outside kept support.
    const float logits[] = {2.f, 1.f, 0.f, -1.f};
    auto filtered = build_sampling_distribution(logits, 4, nullptr, 1.f, 3, 0.8f);
    expect(filtered.tokens.size() == 2, "filtered target has two kept tokens");
    for (int32_t draft : {0, 3}) {
        std::mt19937_64 rng(99 + draft);
        std::vector<int> counts(2, 0);
        for (int t = 0; t < kTrials; ++t) {
            const int32_t out = verify_deterministic(draft, filtered, rng);
            const auto it = std::find(filtered.tokens.begin(), filtered.tokens.end(), out);
            if (it == filtered.tokens.end()) {
                expect(false, "filtered rejection output stays in support");
                return;
            }
            ++counts[static_cast<std::size_t>(it - filtered.tokens.begin())];
        }
        for (std::size_t i = 0; i < filtered.tokens.size(); ++i) {
            const double emp = static_cast<double>(counts[i]) / kTrials;
            expect(std::abs(emp - filtered.probs[i]) < 0.015,
                   "filtered rejection sampling matches filtered target");
        }
    }

    // Deterministic seed reproducibility for sampling and rejection.
    std::mt19937_64 rng_a(424242), rng_b(424242);
    bool reproducible = true;
    for (int t = 0; t < 500; ++t) {
        const int32_t draft = drafts[t % 3];
        const int32_t sa = sample_distribution(target, rng_a);
        const int32_t sb = sample_distribution(target, rng_b);
        const int32_t va = verify_deterministic(draft, target, rng_a);
        const int32_t vb = verify_deterministic(draft, target, rng_b);
        if (sa != sb || va != vb) reproducible = false;
    }
    expect(reproducible, "fixed seed reproduces sampling and rejection draws");
}

void test_batch_verification() {
    const SamplingDistribution p0{{10, 20, 30}, {0.5, 0.3, 0.2}};
    const SamplingDistribution p1{{10, 20, 30}, {0.2, 0.5, 0.3}};
    const SamplingDistribution p2{{10, 20, 30}, {0.1, 0.1, 0.8}};
    const SamplingDistribution targets[] = {p0, p1, p2};
    const int32_t draft[] = {10, 20};
    constexpr int kTrials = 30000;

    std::mt19937_64 rng(0xABCDEF12345ULL);
    std::vector<int> first_counts(3, 0);
    int accept_ge1 = 0, accept_ge2 = 0;
    for (int t = 0; t < kTrials; ++t) {
        int32_t out[4]{};
        int accepted = -1;
        const int n = verify_deterministic_batch(draft, 2, targets, 3, rng, out, &accepted);
        if (n != accepted + 1 || accepted < 0 || accepted > 2 || out[0] < 10 ||
            out[0] > 30 || (out[0] % 10) != 0) {
            expect(false, "batch verification length/accepted/output bounds");
            return;
        }
        const std::size_t idx = static_cast<std::size_t>((out[0] - 10) / 10);
        ++first_counts[idx];
        if (accepted >= 1) ++accept_ge1;
        if (accepted >= 2) {
            ++accept_ge2;
            if (out[1] != 20 || (out[2] != 10 && out[2] != 20 && out[2] != 30)) {
                expect(false, "all-accepted batch emits drafts then bonus");
                return;
            }
        }
    }
    for (int i = 0; i < 3; ++i) {
        const double emp = static_cast<double>(first_counts[static_cast<std::size_t>(i)]) /
                           kTrials;
        expect(std::abs(emp - p0.probs[static_cast<std::size_t>(i)]) < 0.015,
               "batch first emitted token follows target distribution");
    }
    expect(std::abs(static_cast<double>(accept_ge1) / kTrials - p0.probability(10)) < 0.015,
           "batch accepts first draft with target probability");
    expect(std::abs(static_cast<double>(accept_ge2) / kTrials - p0.probability(10) *
                                                                       p1.probability(20)) <
               0.015,
           "batch accepts chained drafts with product target probability");

    // All drafts accepted with probability one: bonus token comes from target[draft_count].
    const SamplingDistribution sure0{{7}, {1.0}};
    const SamplingDistribution sure1{{8}, {1.0}};
    const SamplingDistribution bonus{{10, 20}, {0.25, 0.75}};
    const SamplingDistribution bonus_targets[] = {sure0, sure1, bonus};
    const int32_t sure_draft[] = {7, 8};
    std::mt19937_64 bonus_rng(555);
    int bonus_counts[2] = {0, 0};
    for (int t = 0; t < 20000; ++t) {
        int32_t out[4]{};
        int accepted = -1;
        const int n = verify_deterministic_batch(sure_draft, 2, bonus_targets, 3, bonus_rng, out,
                                                  &accepted);
        if (n != 3 || accepted != 2 || out[0] != 7 || out[1] != 8 ||
            (out[2] != 10 && out[2] != 20)) {
            expect(false, "guaranteed-accept batch emits bonus");
            return;
        }
        ++bonus_counts[out[2] == 20 ? 1 : 0];
    }
    expect(std::abs(static_cast<double>(bonus_counts[0]) / 20000 - 0.25) < 0.015 &&
               std::abs(static_cast<double>(bonus_counts[1]) / 20000 - 0.75) < 0.015,
           "bonus token sampled from target when all drafts accepted");

    // Draft rejected at first position emits one residual token from target[0].
    std::mt19937_64 reject_rng(31337);
    std::vector<int> reject_counts(3, 0);
    for (int t = 0; t < kTrials; ++t) {
        int32_t out[4]{};
        int accepted = -1;
        const int32_t bad_draft[] = {99, 20};
        const int n = verify_deterministic_batch(bad_draft, 2, targets, 3, reject_rng, out,
                                                  &accepted);
        if (n != 1 || accepted != 0 || out[0] < 10 || out[0] > 30 || (out[0] % 10) != 0) {
            expect(false, "rejected batch emits one replacement token");
            return;
        }
        ++reject_counts[static_cast<std::size_t>((out[0] - 10) / 10)];
    }
    for (int i = 0; i < 3; ++i) {
        const double emp = static_cast<double>(reject_counts[static_cast<std::size_t>(i)]) /
                           kTrials;
        expect(std::abs(emp - p0.probs[static_cast<std::size_t>(i)]) < 0.015,
               "replacement token follows target distribution");
    }

    // Deterministic seed reproducibility across batch calls.
    std::mt19937_64 batch_a(2026), batch_b(2026);
    bool batch_repro = true;
    for (int t = 0; t < 200; ++t) {
        int32_t out_a[4]{}, out_b[4]{};
        int acc_a = -1, acc_b = -1;
        const int n_a = verify_deterministic_batch(draft, 2, targets, 3, batch_a, out_a, &acc_a);
        const int n_b = verify_deterministic_batch(draft, 2, targets, 3, batch_b, out_b, &acc_b);
        if (n_a != n_b || acc_a != acc_b) {
            batch_repro = false;
            break;
        }
        for (int i = 0; i < n_a; ++i)
            if (out_a[i] != out_b[i]) batch_repro = false;
    }
    expect(batch_repro, "fixed seed reproduces batch verification");
}

void test_batch_stochastic_frequencies() {
    // Known four-token target distribution shared by all draft rows.
    const SamplingDistribution target{{10, 20, 30, 40}, {0.4, 0.3, 0.2, 0.1}};
    const SamplingDistribution targets[] = {target, target, target};
    const int32_t draft[] = {10, 20};
    constexpr int kTrials = 60000;
    std::mt19937_64 rng(0xB47C4ULL);
    std::vector<int> accepted_counts(3, 0);
    std::vector<int> first_counts(4, 0);
    std::vector<int> reject_counts(3, 0);
    std::vector<int> second_counts(3, 0);
    std::vector<int> bonus_counts(4, 0);
    for (int t = 0; t < kTrials; ++t) {
        int32_t out[4]{};
        int accepted = -1;
        const int n = verify_deterministic_batch(draft, 2, targets, 3, rng, out, &accepted);
        if (accepted < 0 || accepted > 2 || n != accepted + 1) {
            expect(false, "frequency batch length and accepted count agree");
            return;
        }
        ++accepted_counts[static_cast<std::size_t>(accepted)];
        const auto token_index = [](int32_t tok) {
            return static_cast<std::size_t>((tok - 10) / 10);
        };
        if (out[0] < 10 || out[0] > 40 || (out[0] % 10) != 0) {
            expect(false, "frequency batch first token stays in target support");
            return;
        }
        ++first_counts[token_index(out[0])];
        if (accepted == 0) {
            if (out[0] == 10) {
                expect(false, "rejected first draft never emits the rejected token");
                return;
            }
            ++reject_counts[token_index(out[0]) - 1];
        } else if (accepted == 1) {
            if (out[0] != 10 || out[1] == 20 || out[1] < 10 || out[1] > 40 ||
                (out[1] % 10) != 0) {
                expect(false, "second rejection keeps first draft and replaces second");
                return;
            }
            const auto it = out[1] == 10 ? 0 : (out[1] == 30 ? 1 : 2);
            ++second_counts[static_cast<std::size_t>(it)];
        } else {
            if (out[0] != 10 || out[1] != 20 || out[2] < 10 || out[2] > 40 ||
                (out[2] % 10) != 0) {
                expect(false, "all-accepted batch emits both drafts then bonus");
                return;
            }
            ++bonus_counts[token_index(out[2])];
        }
    }
    const auto check_prob = [&](int count, int total, double want, const char *msg) {
        const double emp = static_cast<double>(count) / total;
        if (std::abs(emp - want) > 0.012) {
            std::fprintf(stderr, "  emp=%.5f want=%.5f\n", emp, want);
        }
        expect(std::abs(emp - want) < 0.012, msg);
    };
    check_prob(accepted_counts[0], kTrials, 0.60, "first draft rejected with target probability");
    check_prob(accepted_counts[1], kTrials, 0.28, "second draft rejected with product probability");
    check_prob(accepted_counts[2], kTrials, 0.12, "both drafts accepted with product probability");
    const double target_probs[] = {0.4, 0.3, 0.2, 0.1};
    for (std::size_t i = 0; i < 4; ++i)
        check_prob(first_counts[i], kTrials, target_probs[i],
                   "first emitted token matches known target distribution");
    const double reject_probs[] = {0.5, 1.0 / 3.0, 1.0 / 6.0};
    for (std::size_t i = 0; i < 3; ++i)
        check_prob(reject_counts[i], accepted_counts[0], reject_probs[i],
                   "first rejection replacement matches residual distribution");
    const double second_probs[] = {4.0 / 7.0, 2.0 / 7.0, 1.0 / 7.0};
    for (std::size_t i = 0; i < 3; ++i)
        check_prob(second_counts[i], accepted_counts[1], second_probs[i],
                   "second rejection replacement matches residual distribution");
    for (std::size_t i = 0; i < 4; ++i)
        check_prob(bonus_counts[i], accepted_counts[2], target_probs[i],
                   "bonus token matches target distribution");

    // Exact all-accepted case: point-mass drafts and bonus emit one fixed sequence.
    const SamplingDistribution sure0{{7}, {1.0}};
    const SamplingDistribution sure1{{8}, {1.0}};
    const SamplingDistribution sure_bonus{{9}, {1.0}};
    const SamplingDistribution sure_targets[] = {sure0, sure1, sure_bonus};
    const int32_t sure_draft[] = {7, 8};
    std::mt19937_64 sure_rng(202601);
    for (int t = 0; t < 1000; ++t) {
        int32_t out[4]{};
        int accepted = -1;
        const int n = verify_deterministic_batch(sure_draft, 2, sure_targets, 3, sure_rng, out,
                                                  &accepted);
        if (n != 3 || accepted != 2 || out[0] != 7 || out[1] != 8 || out[2] != 9) {
            expect(false, "exact all-accepted batch emits drafts and fixed bonus");
            break;
        }
    }

    // Exact all-rejected case: missing drafts force fixed point-mass replacements.
    const SamplingDistribution reject0{{10}, {1.0}};
    const SamplingDistribution reject1{{20}, {1.0}};
    const SamplingDistribution reject_targets[] = {reject0, reject1};
    const int32_t bad_draft[] = {99, 98};
    std::mt19937_64 reject_rng(202602);
    for (int t = 0; t < 1000; ++t) {
        int32_t out[4]{};
        int accepted = -1;
        const int n = verify_deterministic_batch(bad_draft, 2, reject_targets, 2, reject_rng, out,
                                                  &accepted);
        if (n != 1 || accepted != 0 || out[0] != 10) {
            expect(false, "exact all-rejected batch emits fixed first replacement");
            break;
        }
    }
}

void test_heap_topk_parity() {
    constexpr int N = 1024;
    std::vector<float> logits(static_cast<std::size_t>(N));
    for (int i = 0; i < N; ++i)
        logits[static_cast<std::size_t>(i)] =
            static_cast<float>((i * 37 + 11) % 41) * 0.125f - 2.5f;
    logits[3] = 4.0f;
    logits[500] = 4.0f;
    logits[900] = 4.0f;
    logits[77] = 3.75f;
    logits[600] = 3.75f;
    const int32_t history[] = {3, 500, 900, 5, 5, 17, 42, 77, -1, 600, 1000, 2000};
    apply_presence_penalty(logits.data(), N, nullptr, history, 12, 0.4f);
    auto got = build_sampling_distribution(logits.data(), N, nullptr, 1.0f, 20, 0.95f);
    auto want = reference_full_sort(logits.data(), N, nullptr, 1.0f, 20, 0.95f);
    expect(!got.empty() && !want.empty(), "heap top-k produces nonempty distribution");
    expect(got.tokens == want.tokens, "heap top-k matches full-sort token order");
    expect(got.probs.size() == want.probs.size(), "heap top-k matches full-sort support size");
    bool probs_match = got.probs.size() == want.probs.size();
    for (std::size_t i = 0; probs_match && i < got.probs.size(); ++i)
        if (std::abs(got.probs[i] - want.probs[i]) > 1e-12) probs_match = false;
    expect(probs_match, "heap top-k matches full-sort probabilities");

    const float tie_logits[] = {1.f, 2.f, 2.f, 2.f, 0.f};
    auto tie = build_sampling_distribution(tie_logits, 5, nullptr, 1.f, 2, 1.f);
    expect(tie.tokens.size() == 2 && tie.tokens[0] == 1 && tie.tokens[1] == 2,
           "heap top-k breaks logit ties by smaller index");
}

void test_presence_penalty() {
    float logits[] = {2.f, 1.f, 0.f};
    const int32_t history[] = {0, 0, 2};
    apply_presence_penalty(logits, 3, nullptr, history, 3, 0.5f);
    expect(std::abs(logits[0] - 1.5f) < 1e-6f && std::abs(logits[1] - 1.f) < 1e-6f &&
               std::abs(logits[2] + 0.5f) < 1e-6f,
           "presence penalty subtracts once per distinct recent token");

    float window_logits[] = {2.f, 1.f, 0.f};
    const int32_t window_history[] = {0, 1, 2};
    apply_presence_penalty(window_logits, 3, nullptr, window_history, 3, 0.5f, 2);
    expect(std::abs(window_logits[0] - 2.f) < 1e-6f &&
               std::abs(window_logits[1] - 0.5f) < 1e-6f &&
               std::abs(window_logits[2] + 0.5f) < 1e-6f,
           "presence penalty respects the recent-token window");

    float mapped[] = {1.f, 2.f, 3.f};
    const int32_t token_ids[] = {10, 20, 30};
    const int32_t mapped_history[] = {10, 30, 99};
    apply_presence_penalty(mapped, 3, token_ids, mapped_history, 3, 0.25f);
    expect(std::abs(mapped[0] - 0.75f) < 1e-6f && std::abs(mapped[1] - 2.f) < 1e-6f &&
               std::abs(mapped[2] - 2.75f) < 1e-6f,
           "presence penalty maps token ids into shortlist logits");

    float unchanged[] = {4.f, 3.f};
    apply_presence_penalty(unchanged, 2, nullptr, history, 3, 0.f);
    apply_presence_penalty(unchanged, 2, nullptr, nullptr, 0, 1.f);
    expect(unchanged[0] == 4.f && unchanged[1] == 3.f,
           "presence penalty is a no-op for zero penalty or empty history");
}

void test_dry_penalty() {
    // Repeat shorter than default allowed_length=10 (e.g. a file path) must receive zero penalty.
    {
        const int32_t seq[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 99,
                               1, 2, 3, 4, 5, 6, 7, 8, 9};
        DryPenaltyEntry entries[8];
        const int n = collect_dry_penalties(seq, 19, entries, 8);
        expect(n == 0, "DRY ignores matches shorter than default allowed_length=10");
    }
    // 15-token verbatim repeat breaks a +15 logit loop.
    {
        const int32_t seq[] = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 99,
                               10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24};
        float logits[128]{};
        logits[99] = 15.0f;
        logits[42] = 0.0f;
        apply_dry_penalty(logits, 128, nullptr, seq, 31);
        expect(logits[99] < logits[42],
               "DRY exponential penalty breaks +15 logit loop at match length 15");
        expect(logits[42] == 0.0f, "DRY leaves non-repeating token untouched");
    }
    // Dedup keeps the maximum penalty when the same next token appears at multiple match lengths.
    {
        const int32_t seq[] = {1, 2, 3, 4, 5, 6, 77,
                               99, 3, 4, 5, 6, 77,
                               88, 1, 2, 3, 4, 5, 6};
        DryPenaltyEntry entries[8];
        const int n = collect_dry_penalties(seq, 20, entries, 8, 0.8f, 1.75f, 4);
        const float expected = 0.8f * std::pow(1.75f, static_cast<float>(6 - 4 + 1));
        expect(n == 1 && entries[0].token == 77 && std::abs(entries[0].penalty - expected) < 1e-4f,
               "DRY deduplicates by token keeping max penalty");
    }
    // Collapse-gated local loop-breaker catches alternating jitter loops over <= 10 unique tokens.
    {
        const int32_t seq[60] = {
            1, 2, 1, 3, 4, 2, 5, 1, 4, 3, 2, 5,
            5, 1, 3, 2, 4, 5, 2, 1, 5, 3, 4, 1,
            3, 4, 1, 5, 2, 3, 1, 4, 2, 5, 1, 3,
            2, 5, 4, 1, 3, 5, 4, 2, 1, 4, 5, 3,
            4, 3, 5, 2, 1, 4, 3, 5, 2, 1, 4, 2
        };
        float logits[128]{};
        apply_dry_penalty(logits, 128, nullptr, seq, 60);
        expect(logits[1] <= -10.0f && logits[2] <= -10.0f && logits[3] <= -10.0f &&
                   logits[4] <= -10.0f && logits[5] <= -10.0f,
               "local collapse penalty strongly penalizes jitter-looping tokens");
        expect(logits[42] == 0.0f,
               "local collapse penalty leaves non-looping token untouched");
    }
    // Single-token flooding (>= 16 in last 64 tokens) penalizes only the flooded token.
    {
        int32_t seq[64];
        int32_t next_tok = 10;
        for (int i = 0; i < 64; ++i) {
            if (i % 4 == 0 || i == 61 || i == 63) {
                seq[i] = 7; // 16 + 2 = 18 occurrences
            } else {
                seq[i] = next_tok++;
            }
        }
        DryPenaltyEntry entries[8];
        const int n = collect_dry_penalties(seq, 64, entries, 8);
        expect(n == 1 && entries[0].token == 7 && entries[0].penalty >= 4.0f,
               "single-token flood penalty targets only the flooded token");
    }
    // Normal diverse 64-token sequence receives zero penalties.
    {
        int32_t seq[64];
        for (int i = 0; i < 64; ++i) {
            seq[i] = (i % 9 == 0) ? 50 : (100 + i);
        }
        DryPenaltyEntry entries[8];
        const int n = collect_dry_penalties(seq, 64, entries, 8);
        expect(n == 0, "diverse 64-token sequence receives zero DRY/local penalties");
    }
}

} // namespace

int main() {
    test_distribution_builder();
    test_heap_topk_parity();
    test_presence_penalty();
    test_dry_penalty();
    test_rejection_distribution();
    test_batch_verification();
    test_batch_stochastic_frequencies();
    if (g_failures > 0) {
        std::fprintf(stderr, "%d sampling verification test failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ALL SAMPLING VERIFICATION TESTS PASSED\n");
    return 0;
}
