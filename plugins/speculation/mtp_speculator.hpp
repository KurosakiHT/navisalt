#pragma once
// Turbo MTP (K=3) confidence-gated drafting controller, SAM fallback, telemetry,
// and lossless greedy / stochastic speculative verifiers.

#include "sam_speculator.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>

namespace navisalt::spec {

struct TurboMtpConfig {
    int k_max = 3;
    float conf_k1 = 0.35f;
    float conf_k2 = 0.65f;
    float conf_k3 = 0.65f;
    int sam_first_batch = 4;
    bool sam_enabled = true;
    bool mtp_enabled = true;
};

struct DraftBatch {
    int32_t tokens[8]{};
    float probs[8]{};
    int count = 0;
    enum Source { NONE = 0, SAM = 1, MTP = 2 };
    Source source = NONE;
};

struct SpecTelemetry {
    uint64_t d1_proposed = 0, d1_accepted = 0;
    uint64_t d2_proposed = 0, d2_accepted = 0;
    uint64_t d3_proposed = 0, d3_accepted = 0;
    uint64_t suf_proposed = 0, suf_accepted = 0;
    uint64_t total_steps = 0;
    uint64_t total_emitted_tokens = 0;

    double accept_rate(int k) const noexcept {
        switch (k) {
            case 1: return d1_proposed ? static_cast<double>(d1_accepted) / static_cast<double>(d1_proposed) : 0.0;
            case 2: return d2_proposed ? static_cast<double>(d2_accepted) / static_cast<double>(d2_proposed) : 0.0;
            case 3: return d3_proposed ? static_cast<double>(d3_accepted) / static_cast<double>(d3_proposed) : 0.0;
            default: return 0.0;
        }
    }

    double tokens_per_step() const noexcept {
        return total_steps ? static_cast<double>(total_emitted_tokens) / static_cast<double>(total_steps) : 0.0;
    }
};

class TurboMtpController {
public:
    TurboMtpConfig config;
    SpecTelemetry telemetry;

    TurboMtpController() = default;
    explicit TurboMtpController(const TurboMtpConfig& cfg) : config(cfg) {}

    // Proposes the best draft batch for the current history. MTP candidates are
    // confidence-gated in order (k1 >= conf_k1, k2 >= conf_k2, k3 >= conf_k3) and
    // chaining stops at the first gate miss. If MTP yields no token and SAM is
    // enabled, falls back to active-history suffix lookup then the optional SAM.
    DraftBatch propose(const int32_t* history, int hist_len,
                       const int32_t* mtp_tokens = nullptr,
                       const float* mtp_confs = nullptr, int mtp_n = 0,
                       const SuffixAutomaton* sam = nullptr, int sam_min_match = 3) {
        DraftBatch batch;
        if (config.mtp_enabled && mtp_tokens && mtp_confs && mtp_n > 0) {
            batch = propose_mtp(mtp_tokens, mtp_confs, mtp_n);
        }
        if (batch.count == 0 && config.sam_enabled) {
            batch = propose_sam(history, hist_len, sam, sam_min_match);
        }

        if (batch.source == DraftBatch::MTP) {
            if (batch.count >= 1) ++telemetry.d1_proposed;
            if (batch.count >= 2) ++telemetry.d2_proposed;
            if (batch.count >= 3) ++telemetry.d3_proposed;
        } else if (batch.source == DraftBatch::SAM) {
            telemetry.suf_proposed += static_cast<uint64_t>(batch.count);
        }
        return batch;
    }

    // Records verification outcome for a proposed batch: accepted draft tokens plus
    // the guaranteed bonus token emitted from the target model.
    void record_accept(const DraftBatch& batch, int accepted_tokens) {
        int accepted = accepted_tokens;
        if (accepted < 0) accepted = 0;
        if (accepted > batch.count) accepted = batch.count;
        if (batch.source == DraftBatch::MTP) {
            if (accepted >= 1) ++telemetry.d1_accepted;
            if (accepted >= 2) ++telemetry.d2_accepted;
            if (accepted >= 3) ++telemetry.d3_accepted;
        } else if (batch.source == DraftBatch::SAM) {
            telemetry.suf_accepted += static_cast<uint64_t>(accepted);
        }
        ++telemetry.total_steps;
        telemetry.total_emitted_tokens += static_cast<uint64_t>(accepted + 1);
    }

    void reset_telemetry() noexcept { telemetry = SpecTelemetry{}; }

private:
    DraftBatch propose_mtp(const int32_t* tokens, const float* confs, int n) const {
        DraftBatch b;
        const int limit = std::min(std::min(n, config.k_max), 3);
        for (int i = 0; i < limit && i < 8; ++i) {
            const float gate = (i == 0) ? config.conf_k1
                              : (i == 1) ? config.conf_k2
                                         : config.conf_k3;
            const float p = confs[i];
            if (!(p >= gate)) break; // stop at first gate miss
            b.tokens[i] = tokens[i];
            b.probs[i] = p;
            ++b.count;
        }
        if (b.count > 0) b.source = DraftBatch::MTP;
        return b;
    }

    DraftBatch propose_sam(const int32_t* history, int hist_len,
                           const SuffixAutomaton* sam, int min_match) const {
        DraftBatch b;
        if (!history || hist_len <= 0) return b;
        const int max_out = std::clamp(config.sam_first_batch, 1, 8);
        const int qlen = std::min(12, hist_len);
        const int32_t* qtail = history + (hist_len - qlen);
        const int need = std::max(1, min_match);
        int n = suffix_lookup_avx2(history, hist_len, qtail, qlen, max_out, b.tokens,
                                    need, 12);
        if (n <= 0 && sam) {
            n = sam->propose(qtail, qlen, max_out, b.tokens, need);
        }
        if (n > 0) {
            b.count = n;
            for (int i = 0; i < n; ++i) b.probs[i] = 1.0f;
            b.source = DraftBatch::SAM;
        }
        return b;
    }
};

// Greedy speculative verification. draft[0..draft_count) is compared against
// target_greedy[0..target_count). Returns emitted token count (accepted + 1),
// writes the guaranteed emitted tokens to out_tokens when non-null, and the
// accepted draft prefix length to out_accepted when non-null.
inline int verify_greedy(const int32_t* draft, int draft_count,
                         const int32_t* target_greedy, int target_count,
                         int32_t* out_tokens = nullptr,
                         int* out_accepted = nullptr) noexcept {
    if (out_accepted) *out_accepted = 0;
    if (!target_greedy || target_count <= 0) return 0;
    int max_draft = std::min(draft_count, target_count - 1);
    if (max_draft < 0) max_draft = 0;
    int accepted = 0;
    if (draft) {
        while (accepted < max_draft && draft[accepted] == target_greedy[accepted]) {
            ++accepted;
        }
    }
    if (out_accepted) *out_accepted = accepted;
    if (out_tokens) {
        for (int i = 0; i <= accepted; ++i) out_tokens[i] = target_greedy[i];
    }
    return accepted + 1;
}

inline double uniform01(std::mt19937_64& rng) noexcept {
    return static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0);
}

// Subtract a presence penalty once for each distinct token in the recent
// history window. token_ids maps logits indices to vocabulary ids; null means
// index == token id. Applied before top-k/top-p truncation and temperature.
inline void apply_presence_penalty(float* logits, int logits_count,
                                   const int32_t* token_ids, const int32_t* history,
                                   int history_len, float penalty, int window = 2048) {
    if (!logits || logits_count <= 0 || !history || history_len <= 0 ||
        !(penalty > 0.0f) || !std::isfinite(penalty))
        return;
    if (window <= 0) window = history_len;
    const int start = history_len > window ? history_len - window : 0;
    const int span = history_len - start;
    auto apply = [&](int32_t token) {
        if (!token_ids) {
            if (token < logits_count) logits[token] -= penalty;
            return;
        }
        for (int j = 0; j < logits_count; ++j) {
            if (token_ids[j] == token) {
                logits[j] -= penalty;
                break;
            }
        }
    };
    if (span <= 2048) {
        constexpr int kTableSize = 4096;
        constexpr uint32_t kTableMask = kTableSize - 1;
        int32_t seen_tab[kTableSize];
        std::fill_n(seen_tab, kTableSize, -1);
        for (int i = history_len - 1; i >= start; --i) {
            const int32_t token = history[i];
            if (token < 0) continue;
            uint32_t slot = (static_cast<uint32_t>(token) * 2654435761u) & kTableMask;
            while (seen_tab[slot] != -1 && seen_tab[slot] != token) {
                slot = (slot + 1u) & kTableMask;
            }
            if (seen_tab[slot] == token) continue;
            seen_tab[slot] = token;
            apply(token);
        }
        return;
    }
    std::vector<int32_t> seen;
    seen.reserve(static_cast<std::size_t>(span));
    for (int i = history_len - 1; i >= start; --i) {
        const int32_t token = history[i];
        if (token < 0) continue;
        if (std::find(seen.begin(), seen.end(), token) != seen.end()) continue;
        seen.push_back(token);
        apply(token);
    }
}

struct DryPenaltyEntry {
    int32_t token = -1;
    float penalty = 0.0f;
};

inline void upsert_dry_entry(DryPenaltyEntry* out, int& count, int max_out,
                             int32_t token, float pen) noexcept {
    if (token < 0 || !(pen > 0.0f)) return;
    for (int k = 0; k < count; ++k) {
        if (out[k].token == token) {
            if (pen > out[k].penalty) out[k].penalty = pen;
            return;
        }
    }
    if (count < max_out) {
        out[count++] = DryPenaltyEntry{token, pen};
        return;
    }
    int min_idx = 0;
    for (int k = 1; k < count; ++k) {
        if (out[k].penalty < out[min_idx].penalty) min_idx = k;
    }
    if (pen > out[min_idx].penalty) {
        out[min_idx] = DryPenaltyEntry{token, pen};
    }
}

// Collect exponential DRY (Don't Repeat Yourself) penalties for tokens that
// would extend a verbatim n-gram suffix match of length >= allowed_length in
// the recent sequence window, plus a collapse-gated local frequency penalty
// over the last 64 tokens to break non-verbatim jitter/flood loops.
// Keeps the max penalty per distinct token.
inline int collect_dry_penalties(const int32_t* tokens, int len,
                                 DryPenaltyEntry* out, int max_out,
                                 float multiplier = 0.8f, float base = 1.75f,
                                 int allowed_length = 10, int range = 4096) noexcept {
    if (!tokens || !out || max_out <= 0 || len <= allowed_length ||
        !(multiplier > 0.0f) || !std::isfinite(multiplier) ||
        !(base >= 1.0f) || !std::isfinite(base) || allowed_length < 2) {
        return 0;
    }
    const int eff_range = std::max(range, allowed_length + 1);
    const int min_i = std::max(allowed_length - 1, len - eff_range);
    const int32_t last0 = tokens[len - 1];
    const int32_t last1 = tokens[len - 2];
    int count = 0;
    for (int i = len - 2; i >= min_i; --i) {
        if (tokens[i] != last0 || tokens[i - 1] != last1) continue;
        const int max_m = std::min(i + 1, 64);
        int m = 2;
        while (m < max_m && tokens[i - m] == tokens[len - 1 - m]) {
            ++m;
        }
        if (m < allowed_length) continue;
        const int32_t next_tok = tokens[i + 1];
        if (next_tok < 0) continue;
        const float pen = std::min(
            50.0f, multiplier * std::pow(base, static_cast<float>(m - allowed_length + 1)));
        upsert_dry_entry(out, count, max_out, next_tok, pen);
    }
    // Collapse-gated local frequency penalty on the last 64 tokens.
    const int w = std::min(len, 64);
    int32_t uniq_tok[64];
    int uniq_cnt[64];
    int uniq_n = 0;
    for (int i = len - w; i < len; ++i) {
        const int32_t tok = tokens[i];
        if (tok < 0) continue;
        int found = -1;
        for (int u = 0; u < uniq_n; ++u) {
            if (uniq_tok[u] == tok) {
                found = u;
                break;
            }
        }
        if (found >= 0) {
            ++uniq_cnt[found];
        } else if (uniq_n < 64) {
            uniq_tok[uniq_n] = tok;
            uniq_cnt[uniq_n] = 1;
            ++uniq_n;
        }
    }
    const bool collapsed = (w >= 48 && uniq_n <= 10);
    for (int u = 0; u < uniq_n; ++u) {
        if (uniq_tok[u] < 0) continue;
        float pen = 0.0f;
        if (uniq_cnt[u] >= 16) {
            pen = std::max(pen,
                           std::min(30.0f, 1.5f * static_cast<float>(uniq_cnt[u] - 15)));
        }
        if (collapsed && uniq_cnt[u] >= 4) {
            pen = std::max(pen,
                           std::min(30.0f, 2.0f * static_cast<float>(uniq_cnt[u] - 3)));
        }
        if (pen > 0.0f) {
            upsert_dry_entry(out, count, max_out, uniq_tok[u], pen);
        }
    }
    return count;
}

inline void apply_dry_penalty(float* logits, int logits_count,
                              const int32_t* token_ids, const int32_t* tokens, int len,
                              float multiplier = 0.8f, float base = 1.75f,
                              int allowed_length = 10, int range = 4096) noexcept {
    if (!logits || logits_count <= 0) return;
    DryPenaltyEntry entries[64];
    const int n = collect_dry_penalties(tokens, len, entries, 64, multiplier, base,
                                        allowed_length, range);
    for (int k = 0; k < n; ++k) {
        const int32_t token = entries[k].token;
        const float pen = entries[k].penalty;
        if (!token_ids) {
            if (token < logits_count) logits[token] -= pen;
            continue;
        }
        for (int j = 0; j < logits_count; ++j) {
            if (token_ids[j] == token) {
                logits[j] -= pen;
                break;
            }
        }
    }
}

// Normalized target distribution over the kept top-k/top-p support. token_ids maps
// logits indices to vocabulary ids; null means index == token id.
struct SamplingDistribution {
    std::vector<int32_t> tokens;
    std::vector<double> probs;

    bool empty() const noexcept { return tokens.empty(); }

    double probability(int32_t token) const noexcept {
        for (std::size_t i = 0; i < tokens.size(); ++i)
            if (tokens[i] == token) return probs[i];
        return 0.0;
    }
};

inline SamplingDistribution build_sampling_distribution(
    const float* logits, int logits_count, const int32_t* token_ids,
    float temp, int top_k, float top_p) {
    SamplingDistribution dist;
    if (!logits || logits_count <= 0 || !(temp > 0.f) || !std::isfinite(temp)) return dist;
    const float peak = *std::max_element(logits, logits + logits_count);
    if (!std::isfinite(peak)) return dist;
    if (top_k > 0 && top_k <= 256) {
        struct Candidate {
            float logit;
            int idx;
        };
        auto better = [](const Candidate& a, const Candidate& b) {
            return a.logit > b.logit || (a.logit == b.logit && a.idx < b.idx);
        };
        const int k = top_k < logits_count ? top_k : logits_count;
        Candidate heap[256];
        int heap_count = 0;
        for (int i = 0; i < logits_count; ++i) {
            const Candidate c{logits[i], i};
            if (heap_count < k) {
                heap[heap_count++] = c;
                std::push_heap(heap, heap + heap_count, better);
            } else if (better(c, heap[0])) {
                std::pop_heap(heap, heap + heap_count, better);
                heap[heap_count - 1] = c;
                std::push_heap(heap, heap + heap_count, better);
            }
        }
        std::sort(heap, heap + heap_count, better);
        float weights[256];
        double sum = 0.0;
        for (int i = 0; i < heap_count; ++i) {
            const float p = std::exp((heap[i].logit - peak) / temp);
            weights[i] = p;
            sum += static_cast<double>(p);
        }
        if (!(sum > 0.0)) return dist;
        int keep = heap_count;
        if (top_p > 0.f && top_p < 1.f) {
            double cum = 0.0;
            for (int i = 0; i < heap_count; ++i) {
                cum += static_cast<double>(weights[i]) / sum;
                if (cum >= static_cast<double>(top_p)) {
                    keep = i + 1;
                    break;
                }
            }
        }
        double kept_sum = 0.0;
        for (int i = 0; i < keep; ++i)
            kept_sum += static_cast<double>(weights[i]);
        if (!(kept_sum > 0.0)) return dist;
        for (int i = 0; i < keep; ++i) {
            const float w = weights[i];
            if (!(w > 0.f) || !std::isfinite(w)) continue;
            const int index = heap[i].idx;
            dist.tokens.push_back(token_ids ? token_ids[index] : static_cast<int32_t>(index));
            dist.probs.push_back(static_cast<double>(w) / kept_sum);
        }
        return dist;
    }
    std::vector<int> idx(static_cast<std::size_t>(logits_count));
    std::iota(idx.begin(), idx.end(), 0);
    int k = logits_count;
    if (top_k > 0 && top_k < k) k = top_k;
    if (k < 1) return dist;
    auto better = [&](int a, int b) { return logits[a] > logits[b]; };
    if (k < logits_count)
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), better);
    else
        std::sort(idx.begin(), idx.end(), better);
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

inline int32_t sample_distribution(const SamplingDistribution& dist,
                                   std::mt19937_64& rng) noexcept {
    if (dist.tokens.empty()) return 0;
    const double u = uniform01(rng);
    double acc = 0.0;
    for (std::size_t i = 0; i < dist.tokens.size(); ++i) {
        acc += dist.probs[i];
        if (u < acc) return dist.tokens[i];
    }
    return dist.tokens.back();
}

// Exact rejection sampling for a deterministic proposal (point mass q at
// draft_token). Accept with probability p[draft], otherwise sample from the
// normalized residual max(p - q, 0); q has mass one only at draft_token.
inline int32_t verify_deterministic(int32_t draft_token,
                                    const SamplingDistribution& target,
                                    std::mt19937_64& rng) noexcept {
    if (target.tokens.empty()) return 0;
    constexpr double q = 1.0;
    const double p_draft = target.probability(draft_token);
    const double accept_prob = std::min(1.0, p_draft / q);
    if (uniform01(rng) < accept_prob) return draft_token;
    double residual_sum = 0.0;
    for (std::size_t i = 0; i < target.tokens.size(); ++i) {
        const double q_v = target.tokens[i] == draft_token ? q : 0.0;
        const double diff = target.probs[i] - q_v;
        if (diff > 0.0) residual_sum += diff;
    }
    if (residual_sum > 0.0) {
        const double r = uniform01(rng) * residual_sum;
        double acc = 0.0;
        int32_t last = 0;
        for (std::size_t i = 0; i < target.tokens.size(); ++i) {
            const double q_v = target.tokens[i] == draft_token ? q : 0.0;
            const double diff = target.probs[i] - q_v;
            if (!(diff > 0.0)) continue;
            last = target.tokens[i];
            acc += diff;
            if (r < acc) return target.tokens[i];
        }
        return last;
    }
    // Degenerate residual fallback: draw directly from the target distribution.
    return sample_distribution(target, rng);
}

// Verifies a deterministic draft sequence against per-row target distributions.
// On first rejection emits the residual replacement token; when every draft is
// accepted emits a bonus token sampled from target[draft_count].
inline int verify_deterministic_batch(const int32_t* draft, int draft_count,
                                      const SamplingDistribution* target, int target_count,
                                      std::mt19937_64& rng,
                                      int32_t* out_tokens = nullptr,
                                      int* out_accepted = nullptr) noexcept {
    if (out_accepted) *out_accepted = 0;
    if (!target || target_count <= 0) return 0;
    if (!draft || draft_count < 0) draft_count = 0;
    int max_draft = std::min(draft_count, target_count - 1);
    if (max_draft < 0) max_draft = 0;
    int accepted = 0;
    int32_t final_token = 0;
    bool rejected = false;
    for (; accepted < max_draft; ++accepted) {
        const int32_t tok = verify_deterministic(draft[accepted], target[accepted], rng);
        if (tok != draft[accepted]) {
            final_token = tok;
            rejected = true;
            break;
        }
    }
    if (!rejected) final_token = sample_distribution(target[accepted], rng);
    if (out_tokens) {
        for (int i = 0; i < accepted; ++i) out_tokens[i] = draft[i];
        out_tokens[accepted] = final_token;
    }
    if (out_accepted) *out_accepted = accepted;
    return accepted + 1;
}

// Exact speculative rejection sampling for one drafted token. Accepts with
// probability min(1, p_target[d] / p_draft[d]); on rejection resamples from
// normalized max(0, p_target - p_draft). Preserves the target distribution.
inline int32_t verify_stochastic(int32_t draft_token,
                                 const float* p_target,
                                 const float* p_draft,
                                 int vocab,
                                 std::mt19937_64& rng) noexcept {
    if (!p_target || !p_draft || vocab <= 0) return 0;

    const bool valid_draft = draft_token >= 0 && draft_token < vocab;
    const double q = valid_draft ? static_cast<double>(p_draft[draft_token]) : 0.0;
    const double p = valid_draft ? static_cast<double>(p_target[draft_token]) : 0.0;
    if (q > 0.0) {
        const double accept_prob = std::min(1.0, p / q);
        if (uniform01(rng) < accept_prob) return draft_token;
    }

    double residual_sum = 0.0;
    for (int v = 0; v < vocab; ++v) {
        const double diff = static_cast<double>(p_target[v]) -
                            static_cast<double>(p_draft[v]);
        if (diff > 0.0) residual_sum += diff;
    }
    if (residual_sum > 0.0) {
        const double r = uniform01(rng) * residual_sum;
        double acc = 0.0;
        int last_positive = -1;
        for (int v = 0; v < vocab; ++v) {
            const double diff = static_cast<double>(p_target[v]) -
                                static_cast<double>(p_draft[v]);
            if (diff <= 0.0) continue;
            last_positive = v;
            acc += diff;
            if (r < acc) return static_cast<int32_t>(v);
        }
        if (last_positive >= 0) return static_cast<int32_t>(last_positive);
    }

    // Fallback (equal distributions): sample directly from p_target.
    double total = 0.0;
    for (int v = 0; v < vocab; ++v) {
        if (p_target[v] > 0.0f) total += static_cast<double>(p_target[v]);
    }
    if (total <= 0.0) return 0;
    const double r = uniform01(rng) * total;
    double acc = 0.0;
    int last_positive = 0;
    for (int v = 0; v < vocab; ++v) {
        if (p_target[v] <= 0.0f) continue;
        last_positive = v;
        acc += static_cast<double>(p_target[v]);
        if (r < acc) return static_cast<int32_t>(v);
    }
    return static_cast<int32_t>(last_positive);
}

} // namespace navisalt::spec
