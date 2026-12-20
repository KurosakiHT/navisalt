#include "bpe_tokenizer.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using navisalt::qwen4::BpeTokenizer;

int fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    return 1;
}

void add_token(BpeTokenizer& tok, const std::string& token) {
    if (tok.token_to_id.count(token) != 0) return;
    tok.token_to_id.emplace(token, static_cast<int32_t>(tok.vocab.size()));
    tok.vocab.push_back(token);
}

BpeTokenizer make_tokenizer() {
    BpeTokenizer tok;
    for (int c = 33; c <= 126; ++c) {
        add_token(tok, std::string(1, static_cast<char>(c)));
    }
    add_token(tok, "<|im_start|>");
    add_token(tok, "<|im_end|>");
    add_token(tok, "<|endoftext|>");
    return tok;
}

} // namespace

int main() {
    {
        BpeTokenizer tok = make_tokenizer();
        const std::string text = "A<|im_start|>B";
        const std::vector<int32_t> ids = tok.encode(text);
        if (ids.size() != 3) return fail("known special was not encoded as one token");
        if (ids[1] != tok.token_to_id.at("<|im_start|>")) return fail("known special mapped to wrong id");
        if (tok.decode(ids) != text) return fail("known special round-trip mismatch");
    }
    {
        BpeTokenizer tok = make_tokenizer();
        tok.token_to_id.erase("<|im_start|>");
        if (tok.token_to_id.count("<|im_start|>") != 0) return fail("test tokenizer unexpectedly contains special");
        const std::string text = "<|im_start|>A";
        const std::vector<int32_t> ids = tok.encode(text);
        if (ids.empty()) return fail("missing special encoded to no tokens");
        if (tok.decode(ids) != text) return fail("missing special was dropped instead of encoded as text");

        const std::string known = "A<|im_end|>B";
        const std::vector<int32_t> known_ids = tok.encode(known);
        if (known_ids.size() != 3) return fail("remaining known special stopped mapping to one token");
        if (known_ids[1] != tok.token_to_id.at("<|im_end|>")) return fail("remaining known special mapped to wrong id");
    }
    std::printf("PASS: test_bpe_tokenizer\n");
    return 0;
}
