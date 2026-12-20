#ifndef NAVISALT_MODEL_QWEN4_BPE_TOKENIZER_HPP
#define NAVISALT_MODEL_QWEN4_BPE_TOKENIZER_HPP

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace navisalt::qwen4 {

class BpeTokenizer {
public:
    std::vector<std::string> vocab;
    std::vector<int32_t> token_types;
    std::unordered_map<std::string, int32_t> token_to_id;
    std::unordered_map<std::string, int32_t> merge_ranks;
    int32_t bos_id = -1;
    int32_t eos_id = -1;
    int32_t pad_id = -1;

    BpeTokenizer() { init_byte_tables(); }

    size_t vocab_size() const { return vocab.size(); }

    bool open(const std::string& path, std::string* err = nullptr) {
        vocab.clear();
        token_types.clear();
        token_to_id.clear();
        merge_ranks.clear();
        bos_id = eos_id = pad_id = -1;
        try {
            parse_gguf(path);
        } catch (const std::exception& e) {
            vocab.clear();
            token_types.clear();
            token_to_id.clear();
            merge_ranks.clear();
            if (err != nullptr) *err = std::string("BpeTokenizer: ") + e.what();
            return false;
        }
        if (vocab.empty()) {
            if (err != nullptr) *err = "BpeTokenizer: tokenizer.ggml.tokens is missing or empty";
            return false;
        }
        return true;
    }

    std::vector<int32_t> encode(const std::string& text) const {
        return encode_range(text, 0, text.size());
    }

    std::vector<int32_t> encode_range(const std::string& text, size_t begin, size_t end) const {
        std::vector<int32_t> ids;
        begin = std::min(begin, text.size());
        end = std::min(std::max(end, begin), text.size());
        if (begin == end) return ids;
        const std::string_view view(text.data() + begin, end - begin);
        static const char* const kSpecials[5] = {
            "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"
        };
        struct ValidSpecial {
            std::string_view text;
            int32_t id;
        };
        std::array<ValidSpecial, 5> specials{};
        size_t special_count = 0;
        for (const char* sp : kSpecials) {
            auto it = token_to_id.find(sp);
            if (it != token_to_id.end()) {
                specials[special_count++] = {sp, it->second};
            }
        }
        EncodeScratch ws;
        size_t pos = 0;
        while (pos < view.size()) {
            bool matched_special = false;
            for (size_t i = 0; i < special_count; ++i) {
                const ValidSpecial& sp = specials[i];
                if (view.compare(pos, sp.text.size(), sp.text) == 0) {
                    ids.push_back(sp.id);
                    pos += sp.text.size();
                    matched_special = true;
                    break;
                }
            }
            if (matched_special) continue;

            size_t next_sp = view.size();
            for (size_t i = 0; i < special_count; ++i) {
                const size_t found = view.find(specials[i].text, pos);
                if (found != std::string_view::npos && found < next_sp) next_sp = found;
            }
            pretokenize_qwen_segment(view, pos, next_sp, ws.pieces);
            for (const auto& piece : ws.pieces) {
                encode_piece(piece, ids, ws);
            }
            pos = next_sp;
        }
        return ids;
    }

    std::string decode_token(int32_t id) const {
        if (id < 0 || static_cast<size_t>(id) >= vocab.size()) return {};
        const std::string& tok = vocab[static_cast<size_t>(id)];
        const bool control = static_cast<size_t>(id) < token_types.size() && token_types[static_cast<size_t>(id)] == 3;
        if (control || (tok.size() >= 2 && tok.front() == '<' && tok.back() == '>')) return tok;
        std::string out;
        out.reserve(tok.size());
        size_t i = 0;
        while (i < tok.size()) {
            uint32_t cp = 0;
            const size_t start = i;
            const uint8_t c0 = static_cast<uint8_t>(tok[i]);
            if (c0 < 0x80U) {
                cp = c0;
                i += 1;
            } else if ((c0 & 0xE0U) == 0xC0U && i + 1 < tok.size()) {
                cp = ((c0 & 0x1FU) << 6) | (static_cast<uint8_t>(tok[i + 1]) & 0x3FU);
                i += 2;
            } else if ((c0 & 0xF0U) == 0xE0U && i + 2 < tok.size()) {
                cp = ((c0 & 0x0FU) << 12) |
                     ((static_cast<uint8_t>(tok[i + 1]) & 0x3FU) << 6) |
                     (static_cast<uint8_t>(tok[i + 2]) & 0x3FU);
                i += 3;
            } else if ((c0 & 0xF8U) == 0xF0U && i + 3 < tok.size()) {
                cp = ((c0 & 0x07U) << 18) |
                     ((static_cast<uint8_t>(tok[i + 1]) & 0x3FU) << 12) |
                     ((static_cast<uint8_t>(tok[i + 2]) & 0x3FU) << 6) |
                     (static_cast<uint8_t>(tok[i + 3]) & 0x3FU);
                i += 4;
            } else {
                out.push_back(tok[i++]);
                continue;
            }
            auto it = unicode_to_byte_.find(cp);
            if (it != unicode_to_byte_.end()) {
                out.push_back(static_cast<char>(it->second));
            } else {
                out.append(tok, start, i - start);
            }
        }
        return out;
    }

    std::string decode(const std::vector<int32_t>& ids) const {
        std::string out;
        for (int32_t id : ids) out += decode_token(id);
        return out;
    }

private:
    std::array<std::string, 256> byte_to_utf8_{};
    std::unordered_map<uint32_t, uint8_t> unicode_to_byte_;

    struct EncodeScratch {
        struct Sym {
            uint32_t off;
            uint32_t len;
        };
        struct HeapEntry {
            int32_t rank;
            uint32_t node;
            uint32_t next;
            uint32_t version;
        };
        struct HeapCmp {
            bool operator()(const HeapEntry& a, const HeapEntry& b) const noexcept {
                if (a.rank != b.rank) return a.rank > b.rank;
                return a.node > b.node;
            }
        };
        std::string enc;
        std::string pair;
        std::string token;
        std::vector<Sym> syms;
        std::vector<std::string_view> pieces;
        std::vector<int32_t> prev;
        std::vector<int32_t> next;
        std::vector<uint32_t> version;
        std::vector<int32_t> pair_rank;
        std::vector<uint8_t> alive;
        std::vector<HeapEntry> heap;
    };

    static std::string utf8_encode(uint32_t cp) {
        std::string s;
        if (cp < 0x80U) {
            s.push_back(static_cast<char>(cp));
        } else if (cp < 0x800U) {
            s.push_back(static_cast<char>(0xC0U | (cp >> 6)));
            s.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        } else if (cp < 0x10000U) {
            s.push_back(static_cast<char>(0xE0U | (cp >> 12)));
            s.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
            s.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        } else {
            s.push_back(static_cast<char>(0xF0U | (cp >> 18)));
            s.push_back(static_cast<char>(0x80U | ((cp >> 12) & 0x3FU)));
            s.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
            s.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        }
        return s;
    }

    void init_byte_tables() {
        bool direct[256]{};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        uint32_t extra = 256;
        for (int b = 0; b < 256; ++b) {
            const uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : extra++;
            byte_to_utf8_[static_cast<size_t>(b)] = utf8_encode(cp);
            unicode_to_byte_[cp] = static_cast<uint8_t>(b);
        }
    }

    static size_t utf8_decode_cp(std::string_view s, size_t pos, size_t end, uint32_t& cp) noexcept {
        if (pos >= end) {
            cp = 0;
            return 0;
        }
        const uint8_t c0 = static_cast<uint8_t>(s[pos]);
        if (c0 < 0x80U) {
            cp = c0;
            return 1;
        }
        if ((c0 & 0xE0U) == 0xC0U && pos + 1 < end &&
            (static_cast<uint8_t>(s[pos + 1]) & 0xC0U) == 0x80U) {
            cp = ((c0 & 0x1FU) << 6) | (static_cast<uint8_t>(s[pos + 1]) & 0x3FU);
            return 2;
        }
        if ((c0 & 0xF0U) == 0xE0U && pos + 2 < end &&
            (static_cast<uint8_t>(s[pos + 1]) & 0xC0U) == 0x80U &&
            (static_cast<uint8_t>(s[pos + 2]) & 0xC0U) == 0x80U) {
            cp = ((c0 & 0x0FU) << 12) |
                 ((static_cast<uint8_t>(s[pos + 1]) & 0x3FU) << 6) |
                 (static_cast<uint8_t>(s[pos + 2]) & 0x3FU);
            return 3;
        }
        if ((c0 & 0xF8U) == 0xF0U && pos + 3 < end &&
            (static_cast<uint8_t>(s[pos + 1]) & 0xC0U) == 0x80U &&
            (static_cast<uint8_t>(s[pos + 2]) & 0xC0U) == 0x80U &&
            (static_cast<uint8_t>(s[pos + 3]) & 0xC0U) == 0x80U) {
            cp = ((c0 & 0x07U) << 18) |
                 ((static_cast<uint8_t>(s[pos + 1]) & 0x3FU) << 12) |
                 ((static_cast<uint8_t>(s[pos + 2]) & 0x3FU) << 6) |
                 (static_cast<uint8_t>(s[pos + 3]) & 0x3FU);
            return 4;
        }
        cp = c0;
        return 1;
    }

    static bool is_unicode_letter(uint32_t cp) noexcept {
        if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return true;
        if (cp >= 0xC0U && cp <= 0xFFU) return cp != 0xD7U && cp != 0xF7U;
        if (cp >= 0x0100U && cp <= 0x024FU) return true;
        if (cp >= 0x0370U && cp <= 0x052FU) return true;
        if (cp >= 0x1E00U && cp <= 0x1EFFU) return true;
        if (cp >= 0x3040U && cp <= 0x30FFU) return true;
        if (cp >= 0x4E00U && cp <= 0x9FFFU) return true;
        if (cp >= 0xAC00U && cp <= 0xD7AFU) return true;
        return false;
    }

    static bool is_unicode_digit(uint32_t cp) noexcept { return cp >= '0' && cp <= '9'; }

    static bool is_unicode_space(uint32_t cp) noexcept {
        return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' ||
               cp == '\v' || cp == '\f' || cp == 0xA0U;
    }

    static size_t match_en_contraction(std::string_view s, size_t p, size_t end) noexcept {
        if (p + 1 >= end || s[p] != '\'') return 0;
        auto low = [](char c) -> char {
            return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
        };
        const char c1 = low(s[p + 1]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
        if (p + 2 < end) {
            const char c2 = low(s[p + 2]);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') ||
                (c1 == 'l' && c2 == 'l')) {
                return 3;
            }
        }
        return 0;
    }

    static void pretokenize_qwen_segment(std::string_view text, size_t pos, size_t next_sp,
                                         std::vector<std::string_view>& pieces) {
        pieces.clear();
        size_t p = pos;
        while (p < next_sp) {
            if (const size_t clen = match_en_contraction(text, p, next_sp)) {
                pieces.push_back(text.substr(p, clen));
                p += clen;
                continue;
            }
            uint32_t cp0 = 0;
            const size_t len0 = utf8_decode_cp(text, p, next_sp, cp0);

            if (is_unicode_letter(cp0)) {
                size_t q = p + len0;
                while (q < next_sp) {
                    uint32_t cpn = 0;
                    const size_t ln = utf8_decode_cp(text, q, next_sp, cpn);
                    if (!is_unicode_letter(cpn)) break;
                    q += ln;
                }
                pieces.push_back(text.substr(p, q - p));
                p = q;
                continue;
            }
            if (cp0 != '\r' && cp0 != '\n' && !is_unicode_digit(cp0) && p + len0 < next_sp) {
                uint32_t cp1 = 0;
                const size_t len1 = utf8_decode_cp(text, p + len0, next_sp, cp1);
                if (is_unicode_letter(cp1)) {
                    size_t q = p + len0 + len1;
                    while (q < next_sp) {
                        uint32_t cpn = 0;
                        const size_t ln = utf8_decode_cp(text, q, next_sp, cpn);
                        if (!is_unicode_letter(cpn)) break;
                        q += ln;
                    }
                    pieces.push_back(text.substr(p, q - p));
                    p = q;
                    continue;
                }
            }

            if (is_unicode_digit(cp0)) {
                pieces.push_back(text.substr(p, len0));
                p += len0;
                continue;
            }

            {
                size_t q = p;
                if (cp0 == ' ' && p + 1 < next_sp) q = p + 1;
                uint32_t cpq = 0;
                const size_t lq = utf8_decode_cp(text, q, next_sp, cpq);
                if (q < next_sp && !is_unicode_space(cpq) &&
                    !is_unicode_letter(cpq) && !is_unicode_digit(cpq)) {
                    q += lq;
                    while (q < next_sp) {
                        uint32_t cpn = 0;
                        const size_t ln = utf8_decode_cp(text, q, next_sp, cpn);
                        if (is_unicode_space(cpn) || is_unicode_letter(cpn) || is_unicode_digit(cpn)) break;
                        q += ln;
                    }
                    while (q < next_sp && (text[q] == '\r' || text[q] == '\n')) ++q;
                    pieces.push_back(text.substr(p, q - p));
                    p = q;
                    continue;
                }
            }

            if (is_unicode_space(cp0)) {
                size_t q = p + len0;
                size_t last_nl = (cp0 == '\r' || cp0 == '\n') ? q : std::string::npos;
                while (q < next_sp) {
                    uint32_t cpn = 0;
                    const size_t ln = utf8_decode_cp(text, q, next_sp, cpn);
                    if (!is_unicode_space(cpn)) break;
                    q += ln;
                    if (cpn == '\r' || cpn == '\n') last_nl = q;
                }
                if (last_nl != std::string::npos) {
                    pieces.push_back(text.substr(p, last_nl - p));
                    p = last_nl;
                } else if (q < next_sp && q > p + len0) {
                    pieces.push_back(text.substr(p, q - p - 1));
                    p = q - 1;
                } else {
                    pieces.push_back(text.substr(p, q - p));
                    p = q;
                }
                continue;
            }

            pieces.push_back(text.substr(p, len0));
            p += len0;
        }
    }

    int32_t lookup_pair_rank(EncodeScratch& ws, const EncodeScratch::Sym& a,
                             const EncodeScratch::Sym& b) const {
        ws.pair.clear();
        ws.pair.append(ws.enc.data() + a.off, a.len);
        ws.pair.push_back(' ');
        ws.pair.append(ws.enc.data() + b.off, b.len);
        auto it = merge_ranks.find(ws.pair);
        return it == merge_ranks.end() ? std::numeric_limits<int32_t>::max() : it->second;
    }

    void encode_piece(std::string_view piece, std::vector<int32_t>& out, EncodeScratch& ws) const {
        if (piece.empty()) return;
        ws.enc.clear();
        ws.enc.reserve(piece.size() * 3);
        ws.syms.clear();
        ws.syms.reserve(piece.size());
        for (unsigned char ch : piece) {
            const std::string& u = byte_to_utf8_[ch];
            const uint32_t off = static_cast<uint32_t>(ws.enc.size());
            ws.enc.append(u);
            ws.syms.push_back({off, static_cast<uint32_t>(u.size())});
        }

        constexpr size_t kHeapThreshold = 64;
        constexpr int32_t kMaxRank = std::numeric_limits<int32_t>::max();
        if (ws.syms.size() <= kHeapThreshold) {
            while (ws.syms.size() >= 2) {
                int32_t best_rank = kMaxRank;
                size_t best_idx = ws.syms.size();
                for (size_t i = 0; i + 1 < ws.syms.size(); ++i) {
                    const int32_t rank = lookup_pair_rank(ws, ws.syms[i], ws.syms[i + 1]);
                    if (rank < best_rank) {
                        best_rank = rank;
                        best_idx = i;
                    }
                }
                if (best_idx == ws.syms.size()) break;
                ws.syms[best_idx].len += ws.syms[best_idx + 1].len;
                ws.syms.erase(ws.syms.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
            }
            for (const auto& s : ws.syms) {
                ws.token.assign(ws.enc.data() + s.off, s.len);
                auto it = token_to_id.find(ws.token);
                if (it != token_to_id.end()) out.push_back(it->second);
            }
            return;
        }

        const uint32_t n = static_cast<uint32_t>(ws.syms.size());
        ws.prev.resize(n);
        ws.next.resize(n);
        ws.version.assign(n, 0);
        ws.pair_rank.assign(n, kMaxRank);
        ws.alive.assign(n, 1);
        ws.heap.clear();
        using Entry = EncodeScratch::HeapEntry;
        using Cmp = EncodeScratch::HeapCmp;
        for (uint32_t i = 0; i < n; ++i) {
            ws.prev[i] = (i == 0) ? -1 : static_cast<int32_t>(i - 1);
            ws.next[i] = (i + 1 == n) ? -1 : static_cast<int32_t>(i + 1);
        }
        for (uint32_t i = 0; i + 1 < n; ++i) {
            ws.pair_rank[i] = lookup_pair_rank(ws, ws.syms[i], ws.syms[i + 1]);
            if (ws.pair_rank[i] != kMaxRank) {
                ws.heap.push_back({ws.pair_rank[i], i, i + 1, 0});
                std::push_heap(ws.heap.begin(), ws.heap.end(), Cmp{});
            }
        }
        auto repush = [&](uint32_t i) {
            if (i >= n || !ws.alive[i]) return;
            ++ws.version[i];
            const int32_t nx = ws.next[i];
            if (nx < 0) {
                ws.pair_rank[i] = kMaxRank;
                return;
            }
            ws.pair_rank[i] = lookup_pair_rank(ws, ws.syms[i], ws.syms[static_cast<uint32_t>(nx)]);
            if (ws.pair_rank[i] != kMaxRank) {
                ws.heap.push_back({ws.pair_rank[i], i, static_cast<uint32_t>(nx), ws.version[i]});
                std::push_heap(ws.heap.begin(), ws.heap.end(), Cmp{});
            }
        };
        while (!ws.heap.empty()) {
            std::pop_heap(ws.heap.begin(), ws.heap.end(), Cmp{});
            const Entry e = ws.heap.back();
            ws.heap.pop_back();
            if (!ws.alive[e.node] || ws.version[e.node] != e.version ||
                ws.next[e.node] != static_cast<int32_t>(e.next) ||
                ws.pair_rank[e.node] != e.rank) {
                continue;
            }
            const uint32_t l = e.node;
            const uint32_t r = e.next;
            ws.syms[l].len += ws.syms[r].len;
            ws.alive[r] = 0;
            const int32_t nx = ws.next[r];
            ws.next[l] = nx;
            if (nx >= 0) ws.prev[static_cast<uint32_t>(nx)] = static_cast<int32_t>(l);
            const int32_t pv = ws.prev[l];
            if (pv >= 0) repush(static_cast<uint32_t>(pv));
            repush(l);
        }
        for (int32_t idx = 0; idx >= 0; idx = ws.next[static_cast<uint32_t>(idx)]) {
            const auto& s = ws.syms[static_cast<size_t>(idx)];
            ws.token.assign(ws.enc.data() + s.off, s.len);
            auto it = token_to_id.find(ws.token);
            if (it != token_to_id.end()) out.push_back(it->second);
        }
    }

    template <typename T>
    static void read_pod(std::ifstream& f, T& v) {
        if (!f.read(reinterpret_cast<char*>(&v), sizeof(T))) {
            throw std::runtime_error("unexpected EOF in GGUF");
        }
    }

    static std::string read_str(std::ifstream& f) {
        uint64_t len = 0;
        read_pod(f, len);
        if (len > (1ULL << 32)) throw std::runtime_error("oversized GGUF string");
        std::string s(static_cast<size_t>(len), '\0');
        if (len > 0 && !f.read(s.data(), static_cast<std::streamsize>(len))) {
            throw std::runtime_error("EOF reading GGUF string");
        }
        return s;
    }

    static void skip_string(std::ifstream& f) {
        uint64_t len = 0;
        read_pod(f, len);
        f.seekg(static_cast<std::streamoff>(len), std::ios::cur);
        if (!f) throw std::runtime_error("EOF skipping GGUF string");
    }

    static void skip_val(std::ifstream& f, uint32_t vt, int depth = 0) {
        if (depth > 8) throw std::runtime_error("GGUF metadata nesting too deep");
        switch (vt) {
            case 0: case 1: case 7: f.seekg(1, std::ios::cur); break;
            case 2: case 3: f.seekg(2, std::ios::cur); break;
            case 4: case 5: case 6: f.seekg(4, std::ios::cur); break;
            case 10: case 11: case 12: f.seekg(8, std::ios::cur); break;
            case 8: skip_string(f); return;
            case 9: {
                uint32_t et = 0;
                uint64_t cnt = 0;
                read_pod(f, et);
                read_pod(f, cnt);
                uint64_t fixed = 0;
                switch (et) {
                    case 0: case 1: case 7: fixed = 1; break;
                    case 2: case 3: fixed = 2; break;
                    case 4: case 5: case 6: fixed = 4; break;
                    case 10: case 11: case 12: fixed = 8; break;
                    default: fixed = 0; break;
                }
                if (fixed > 0) {
                    if (cnt > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max()) / fixed) {
                        throw std::runtime_error("oversized GGUF array");
                    }
                    f.seekg(static_cast<std::streamoff>(cnt * fixed), std::ios::cur);
                    break;
                }
                if (et == 8) {
                    for (uint64_t i = 0; i < cnt; ++i) skip_string(f);
                    return;
                }
                for (uint64_t i = 0; i < cnt; ++i) skip_val(f, et, depth + 1);
                return;
            }
            default:
                throw std::runtime_error("unsupported GGUF metadata value type");
        }
        if (!f) throw std::runtime_error("EOF skipping GGUF metadata value");
    }

    static int64_t read_int_scalar(std::ifstream& f, uint32_t vt) {
        switch (vt) {
            case 0: { uint8_t v = 0; read_pod(f, v); return static_cast<int64_t>(v); }
            case 1: { int8_t v = 0; read_pod(f, v); return static_cast<int64_t>(v); }
            case 2: { uint16_t v = 0; read_pod(f, v); return static_cast<int64_t>(v); }
            case 3: { int16_t v = 0; read_pod(f, v); return static_cast<int64_t>(v); }
            case 4: { uint32_t v = 0; read_pod(f, v); return static_cast<int64_t>(v); }
            case 5: { int32_t v = 0; read_pod(f, v); return static_cast<int64_t>(v); }
            case 10: { uint64_t v = 0; read_pod(f, v); return static_cast<int64_t>(v); }
            case 11: { int64_t v = 0; read_pod(f, v); return v; }
            default:
                throw std::runtime_error("tokenizer special token id is not an integer");
        }
    }

    void parse_gguf(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open GGUF file: " + path);
        char magic[4]{};
        if (!f.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
            throw std::runtime_error("invalid GGUF magic");
        }
        uint32_t version = 0;
        uint64_t n_tensors = 0;
        uint64_t n_kv = 0;
        read_pod(f, version);
        read_pod(f, n_tensors);
        read_pod(f, n_kv);
        (void)n_tensors;
        if (version != 2 && version != 3) {
            throw std::runtime_error("unsupported GGUF version: " + std::to_string(version));
        }

        for (uint64_t i = 0; i < n_kv; ++i) {
            const std::string key = read_str(f);
            uint32_t vt = 0;
            read_pod(f, vt);

            if (key == "tokenizer.ggml.tokens") {
                if (vt != 9) throw std::runtime_error("tokenizer.ggml.tokens is not an array");
                uint32_t et = 0;
                uint64_t cnt = 0;
                read_pod(f, et);
                read_pod(f, cnt);
                if (et != 8) throw std::runtime_error("tokenizer.ggml.tokens is not a string array");
                if (cnt > 20000000ULL) throw std::runtime_error("tokenizer vocabulary too large");
                vocab.resize(static_cast<size_t>(cnt));
                token_to_id.reserve(static_cast<size_t>(cnt * 4ULL / 3ULL + 16ULL));
                for (uint64_t t = 0; t < cnt; ++t) {
                    vocab[static_cast<size_t>(t)] = read_str(f);
                    token_to_id[vocab[static_cast<size_t>(t)]] = static_cast<int32_t>(t);
                }
            } else if (key == "tokenizer.ggml.merges") {
                if (vt != 9) throw std::runtime_error("tokenizer.ggml.merges is not an array");
                uint32_t et = 0;
                uint64_t cnt = 0;
                read_pod(f, et);
                read_pod(f, cnt);
                if (et != 8) throw std::runtime_error("tokenizer.ggml.merges is not a string array");
                if (cnt > 20000000ULL) throw std::runtime_error("tokenizer merges too large");
                merge_ranks.reserve(static_cast<size_t>(cnt * 4ULL / 3ULL + 16ULL));
                for (uint64_t m = 0; m < cnt; ++m) {
                    merge_ranks[read_str(f)] = static_cast<int32_t>(m);
                }
            } else if (key == "tokenizer.ggml.token_type") {
                if (vt != 9) throw std::runtime_error("tokenizer.ggml.token_type is not an array");
                uint32_t et = 0;
                uint64_t cnt = 0;
                read_pod(f, et);
                read_pod(f, cnt);
                if (cnt > 20000000ULL) throw std::runtime_error("tokenizer token_type array too large");
                token_types.resize(static_cast<size_t>(cnt), 0);
                for (uint64_t t = 0; t < cnt; ++t) {
                    token_types[static_cast<size_t>(t)] = static_cast<int32_t>(read_int_scalar(f, et));
                }
            } else if (key == "tokenizer.ggml.bos_token_id") {
                if (vt == 9) { skip_val(f, vt); continue; }
                bos_id = static_cast<int32_t>(read_int_scalar(f, vt));
            } else if (key == "tokenizer.ggml.eos_token_id") {
                if (vt == 9) { skip_val(f, vt); continue; }
                eos_id = static_cast<int32_t>(read_int_scalar(f, vt));
            } else if (key == "tokenizer.ggml.padding_token_id" || key == "tokenizer.ggml.pad_token_id") {
                if (vt == 9) { skip_val(f, vt); continue; }
                pad_id = static_cast<int32_t>(read_int_scalar(f, vt));
            } else {
                skip_val(f, vt);
            }
        }
    }
};

} // namespace navisalt::qwen4

#endif // NAVISALT_MODEL_QWEN4_BPE_TOKENIZER_HPP
