#pragma once
// Standalone speculative drafting primitives:
//   1) AVX2 reverse suffix lookup over the last 16K history tokens (zero-RAM n-gram speculator).
//   2) Online O(N) Suffix Automaton (SAM) with document-boundary separators for B=3..6 SAM-First drafting.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <immintrin.h>

namespace navisalt::spec {

// Finds the longest suffix of query_tail (length >= min_match, <= max_ngram) that occurred
// earlier in history, scanning backwards over at most the last 16384 history tokens.
// Ties go to the most recent occurrence. Returns up to max_out continuation tokens copied
// from history after the matched occurrence, and writes the matched suffix length to out_match_len.
inline int suffix_lookup_avx2(
    const int32_t* history, int hist_len,
    const int32_t* query_tail, int query_len,
    int max_out, int32_t* out_toks,
    int min_match = 3, int max_ngram = 12,
    int* out_match_len = nullptr) noexcept {
    if (out_match_len) *out_match_len = 0;
    if (!history || !query_tail || !out_toks || max_out <= 0) return 0;
    if (min_match <= 0 || max_ngram <= 0) return 0;
    const int max_n = std::min(max_ngram, query_len);
    if (hist_len < min_match + 1 || max_n < min_match) return 0;

    // Limit scan window to the last 16K tokens so lookup stays bounded at long context.
    const int scan_start = std::max(0, hist_len - 16384);
    const int32_t last_q = query_tail[query_len - 1];

    int best_len = 0;
    int best_end = -1; // index in history matching query_tail[query_len - 1]
    const int min_i = scan_start + min_match - 1;
    auto consider_match = [&](int idx) -> bool {
        int m = 1;
        const int lim = std::min(max_n, idx - scan_start + 1);
        while (m < lim && history[idx - m] == query_tail[query_len - 1 - m]) {
            ++m;
        }
        if (m >= min_match && m > best_len) {
            best_len = m;
            best_end = idx;
            if (best_len == max_n) return true; // longest possible match found
        }
        return false;
    };

    // Search backwards so the most recent match wins ties.
    int i = hist_len - 2;
    bool done = false;
    const __m256i qv = _mm256_set1_epi32(last_q);
    while (i >= min_i && !done) {
        if (i >= 7 && i - 7 >= min_i) {
            __m256i hv;
            std::memcpy(&hv, history + i - 7, sizeof(hv));
            const uint32_t mask = static_cast<uint32_t>(_mm256_movemask_ps(
                _mm256_castsi256_ps(_mm256_cmpeq_epi32(hv, qv))));
            if (mask) {
                for (int bit = 7; bit >= 0; --bit) {
                    if ((mask & (1u << bit)) && consider_match((i - 7) + bit)) {
                        done = true;
                        break;
                    }
                }
            }
            i -= 8;
        } else {
            if (history[i] == last_q && consider_match(i)) done = true;
            --i;
        }
    }

    if (best_end < 0) return 0;
    if (out_match_len) *out_match_len = best_len;
    const int avail = std::min(max_out, hist_len - 1 - best_end);
    for (int k = 0; k < avail; ++k) {
        out_toks[k] = history[best_end + 1 + k];
    }
    return avail;
}

// Online suffix automaton over int32 token IDs. Documents are separated by a reserved
// separator token that is never proposed and cannot match a normal query suffix, so
// cross-document continuations are not fabricated.
class SuffixAutomaton {
public:
    static constexpr int32_t kDocSeparator = std::numeric_limits<int32_t>::min();

    explicit SuffixAutomaton(std::size_t max_states = 262144,
                             int32_t separator = kDocSeparator)
        : max_states_(max_states == 0 ? 1 : max_states), separator_(separator) {
        reset();
    }

    void reset() {
        states_.clear();
        edges_.clear();
        trans_.clear();
        states_.push_back(State{0, -1, -1});
        last_ = 0;
        has_content_ = false;
        saturated_ = false;
    }

    // Streaming single-token extension (online SAM construction).
    void extend(int32_t tok) {
        extend_raw(tok);
        has_content_ = true;
    }

    // Seeds one document, inserting a separator before it when prior content exists.
    void seed_document(const int32_t* toks, int len) {
        if (!toks || len <= 0 || saturated_) return;
        if (has_content_) {
            extend_raw(separator_);
            if (saturated_) return;
        }
        has_content_ = true;
        for (int i = 0; i < len; ++i) {
            extend_raw(toks[i]);
            if (saturated_) break;
        }
    }

    // Proposes up to max_out continuation tokens after the longest suffix of query_tail
    // (length >= min_match) that exists in the automaton.
    int propose(const int32_t* query_tail, int query_len, int max_out,
                int32_t* out_toks, int min_match = 3) const {
        if (!query_tail || !out_toks || query_len <= 0 || max_out <= 0 || min_match <= 0) {
            return 0;
        }

        int v = 0;
        int l = 0;
        for (int i = 0; i < query_len; ++i) {
            const int32_t c = query_tail[i];
            if (c == separator_) {
                v = 0;
                l = 0;
                continue;
            }
            while (v != 0 && find_edge(v, c) < 0) {
                v = states_[static_cast<std::size_t>(v)].link;
                l = states_[static_cast<std::size_t>(v)].len;
            }
            const int e = find_edge(v, c);
            if (e >= 0) {
                v = edges_[static_cast<std::size_t>(e)].to;
                ++l;
            } else {
                v = 0;
                l = 0;
            }
        }
        if (l < min_match) return 0;

        int cur = v;
        int count = 0;
        while (count < max_out) {
            int chosen = -1;
            for (int e = states_[static_cast<std::size_t>(cur)].head; e >= 0;
                 e = edges_[static_cast<std::size_t>(e)].next) {
                if (edges_[static_cast<std::size_t>(e)].tok == separator_) continue;
                chosen = e;
                break;
            }
            if (chosen < 0) break;
            out_toks[count++] = edges_[static_cast<std::size_t>(chosen)].tok;
            cur = edges_[static_cast<std::size_t>(chosen)].to;
        }
        return count;
    }

    std::size_t state_count() const noexcept { return states_.size(); }
    std::size_t max_states() const noexcept { return max_states_; }
    bool saturated() const noexcept { return saturated_; }
    int32_t separator() const noexcept { return separator_; }

private:
    struct State {
        int32_t len;
        int32_t link;
        int32_t head;
    };
    struct Edge {
        int32_t tok;
        int32_t to;
        int32_t next;
    };

    static uint64_t edge_key(int state, int32_t tok) noexcept {
        return (static_cast<uint64_t>(static_cast<uint32_t>(state)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(tok));
    }

    int find_edge(int state, int32_t tok) const noexcept {
        const auto it = trans_.find(edge_key(state, tok));
        return it == trans_.end() ? -1 : it->second;
    }

    void add_edge(int state, int32_t tok, int to) {
        const int idx = static_cast<int>(edges_.size());
        edges_.push_back(Edge{tok, to, states_[static_cast<std::size_t>(state)].head});
        states_[static_cast<std::size_t>(state)].head = idx;
        trans_.emplace(edge_key(state, tok), idx);
    }

    void extend_raw(int32_t tok) {
        if (saturated_) return;
        // Worst case inserts cur + clone; freeze before exceeding the bounded state cap.
        if (states_.size() + 2 > max_states_) {
            saturated_ = true;
            return;
        }

        const int cur = static_cast<int>(states_.size());
        states_.push_back(State{states_[static_cast<std::size_t>(last_)].len + 1, 0, -1});
        int p = last_;
        while (p != -1 && find_edge(p, tok) < 0) {
            add_edge(p, tok, cur);
            p = states_[static_cast<std::size_t>(p)].link;
        }

        if (p == -1) {
            states_[static_cast<std::size_t>(cur)].link = 0;
        } else {
            const int e = find_edge(p, tok);
            const int q = edges_[static_cast<std::size_t>(e)].to;
            if (states_[static_cast<std::size_t>(p)].len + 1 ==
                states_[static_cast<std::size_t>(q)].len) {
                states_[static_cast<std::size_t>(cur)].link = q;
            } else {
                const int clone = static_cast<int>(states_.size());
                states_.push_back(State{states_[static_cast<std::size_t>(p)].len + 1,
                                        states_[static_cast<std::size_t>(q)].link, -1});
                // Copy q's outgoing transitions into clone.
                std::vector<std::pair<int32_t, int32_t>> q_edges;
                for (int eq = states_[static_cast<std::size_t>(q)].head; eq >= 0;
                     eq = edges_[static_cast<std::size_t>(eq)].next) {
                    q_edges.emplace_back(edges_[static_cast<std::size_t>(eq)].tok,
                                         edges_[static_cast<std::size_t>(eq)].to);
                }
                for (const auto& [t, to] : q_edges) {
                    add_edge(clone, t, to);
                }
                while (p != -1) {
                    const int ep = find_edge(p, tok);
                    if (ep < 0 || edges_[static_cast<std::size_t>(ep)].to != q) break;
                    edges_[static_cast<std::size_t>(ep)].to = clone;
                    p = states_[static_cast<std::size_t>(p)].link;
                }
                states_[static_cast<std::size_t>(q)].link = clone;
                states_[static_cast<std::size_t>(cur)].link = clone;
            }
        }
        last_ = cur;
    }

    std::size_t max_states_ = 262144;
    int32_t separator_ = kDocSeparator;
    std::vector<State> states_;
    std::vector<Edge> edges_;
    std::unordered_map<uint64_t, int32_t> trans_;
    int last_ = 0;
    bool has_content_ = false;
    bool saturated_ = false;
};

} // namespace navisalt::spec
