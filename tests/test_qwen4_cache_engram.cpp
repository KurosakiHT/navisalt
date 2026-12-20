#include "bpe_tokenizer.hpp"
#include "engram_reader.hpp"
#include "tiered_cache.hpp"

#include "navisalt/hardware_probe.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

bool test_ple_hash_rows_synthetic() {
    navisalt::qwen4::PleConfig cfg;
    cfg.ngram_size = 3;
    cfg.heads_per_ngram = 8;
    cfg.n_heads = 16;
    cfg.head_dim = 128;
    cfg.eos_token_id = 99;
    cfg.multipliers = {1, 2, 3};
    cfg.head_offsets.resize(cfg.n_heads);
    cfg.head_vocab_sizes.resize(cfg.n_heads);
    for (uint32_t hi = 0; hi < cfg.n_heads; ++hi) {
        cfg.head_offsets[hi] = static_cast<uint64_t>(hi) * 10000ULL;
        cfg.head_vocab_sizes[hi] = 1000;
    }

    const int32_t history[3] = {1, 2, 3};
    int32_t rows[16]{};
    navisalt::qwen4::ple_hash_rows(cfg, history, 2, rows);
    // n=2: (3*1 ^ 2*2) = 7; n=3: (3*1 ^ 2*2 ^ 1*3) = 4.
    for (uint32_t hi = 0; hi < 8; ++hi) {
        const int32_t want = static_cast<int32_t>(7ULL + cfg.head_offsets[hi]);
        if (rows[hi] != want) {
            std::fprintf(stderr, "FAIL: ple_hash_rows n=2 head %u got %d want %d\n", hi, rows[hi], want);
            return false;
        }
    }
    for (uint32_t hi = 8; hi < 16; ++hi) {
        const int32_t want = static_cast<int32_t>(4ULL + cfg.head_offsets[hi]);
        if (rows[hi] != want) {
            std::fprintf(stderr, "FAIL: ple_hash_rows n=3 head %u got %d want %d\n", hi, rows[hi], want);
            return false;
        }
    }

    // EOS in history resets all earlier context positions to eos_token_id.
    const int32_t eos_history[3] = {5, 99, 11};
    int32_t eos_rows[16]{};
    navisalt::qwen4::ple_hash_rows(cfg, eos_history, 2, eos_rows);
    // n=2: (11*1 ^ 99*2) = 205; n=3: (205 ^ 99*3) = 484.
    for (uint32_t hi = 0; hi < 8; ++hi) {
        const int32_t want = static_cast<int32_t>(205ULL + cfg.head_offsets[hi]);
        if (eos_rows[hi] != want) {
            std::fprintf(stderr, "FAIL: ple_hash_rows EOS n=2 head %u got %d want %d\n", hi, eos_rows[hi], want);
            return false;
        }
    }
    for (uint32_t hi = 8; hi < 16; ++hi) {
        const int32_t want = static_cast<int32_t>(484ULL + cfg.head_offsets[hi]);
        if (eos_rows[hi] != want) {
            std::fprintf(stderr, "FAIL: ple_hash_rows EOS n=3 head %u got %d want %d\n", hi, eos_rows[hi], want);
            return false;
        }
    }

    // Negative positions before sequence start also reset to EOS.
    const int32_t start_history[1] = {5};
    int32_t start_rows[16]{};
    navisalt::qwen4::ple_hash_rows(cfg, start_history, 0, start_rows);
    // n=2: (5*1 ^ 99*2) = 195; n=3: (195 ^ 99*3) = 490.
    for (uint32_t hi = 0; hi < 8; ++hi) {
        const int32_t want = static_cast<int32_t>(195ULL + cfg.head_offsets[hi]);
        if (start_rows[hi] != want) {
            std::fprintf(stderr, "FAIL: ple_hash_rows start n=2 head %u got %d want %d\n", hi, start_rows[hi], want);
            return false;
        }
    }
    for (uint32_t hi = 8; hi < 16; ++hi) {
        const int32_t want = static_cast<int32_t>(490ULL + cfg.head_offsets[hi]);
        if (start_rows[hi] != want) {
            std::fprintf(stderr, "FAIL: ple_hash_rows start n=3 head %u got %d want %d\n", hi, start_rows[hi], want);
            return false;
        }
    }

    std::printf("PASS: synthetic ple_hash_rows (n=2, n=3, EOS reset, sequence-start reset)\n");
    return true;
}

bool test_real_cache(const std::string& path) {
    navisalt::qwen4::TieredV2Cache cache;
    std::string err;
    if (!cache.open(path, &err)) {
        std::fprintf(stderr, "FAIL: TieredV2Cache open failed: %s\n", err.c_str());
        return false;
    }
    const auto& hdr = cache.header();
    int n_a2 = 0;
    int n_hybrid = 0;
    for (int l = 0; l < static_cast<int>(navisalt::qwen4::TieredV2Cache::kExpectedLayers); ++l) {
        if (cache.exp_fmt(l) == navisalt::qwen4::TieredV2Cache::kA2_8L) {
            ++n_a2;
        } else {
            ++n_hybrid;
        }
    }
    std::printf("[cache] version=%u n_layers=%u n_experts=%u total=%llu bytes\n",
                hdr.version, hdr.n_layers, hdr.n_experts,
                static_cast<unsigned long long>(hdr.total_file_bytes));
    std::printf("[cache] layers: A2_8L=%d HYBRID_25B=%d\n", n_a2, n_hybrid);

    const int layers[2] = {0, 20};
    for (int layer : layers) {
        const uint64_t bytes64 = cache.exp_bytes(layer);
        if (bytes64 == 0 || bytes64 > (16ULL << 20)) {
            std::fprintf(stderr, "FAIL: cache layer %d has invalid exp_bytes=%llu\n",
                         layer, static_cast<unsigned long long>(bytes64));
            return false;
        }
        void* buf = nullptr;
        if (::posix_memalign(&buf, 4096, static_cast<size_t>(bytes64)) != 0 || buf == nullptr) {
            std::fprintf(stderr, "FAIL: posix_memalign failed\n");
            return false;
        }
        const bool ok = cache.read_expert_direct(layer, 0, buf, static_cast<size_t>(bytes64));
        size_t nonzero = 0;
        const auto* p = static_cast<const uint8_t*>(buf);
        for (size_t i = 0; i < static_cast<size_t>(bytes64); ++i) {
            if (p[i] != 0) ++nonzero;
        }
        const uint32_t fmt = cache.exp_fmt(layer);
        std::printf("[cache] read layer=%d expert=0 fmt=%s bytes=%llu off=%llu nonzero=%zu direct_io=%d ok=%d\n",
                    layer, fmt == navisalt::qwen4::TieredV2Cache::kA2_8L ? "A2_8L" : "HYBRID_25B",
                    static_cast<unsigned long long>(bytes64),
                    static_cast<unsigned long long>(cache.exp_off(layer, 0)),
                    nonzero, cache.direct_io() ? 1 : 0, ok ? 1 : 0);
        const bool hot_ok = cache.hot_order(layer) != nullptr && cache.dense_layer_ptr(layer) != nullptr;
        std::free(buf);
        if (!ok) {
            std::fprintf(stderr, "FAIL: cache read_expert_direct failed for layer %d\n", layer);
            return false;
        }
        if (nonzero == 0) {
            std::fprintf(stderr, "FAIL: cache expert layer %d read all zero bytes\n", layer);
            return false;
        }
        if (!hot_ok) {
            std::fprintf(stderr, "FAIL: cache layer %d hot_order/dense pointer unavailable\n", layer);
            return false;
        }
    }

    const auto mem = navisalt::probe_process_mem();
    std::printf("[cache] after reads: VmRSS=%llu kB VmSwap=%llu kB\n",
                static_cast<unsigned long long>(mem.vm_rss_kb),
                static_cast<unsigned long long>(mem.vm_swap_kb));
    if (mem.vm_swap_kb != 0) {
        std::fprintf(stderr, "FAIL: cache open caused swap (%llu kB)\n",
                     static_cast<unsigned long long>(mem.vm_swap_kb));
        return false;
    }
    if (mem.vm_rss_kb > 256ULL * 1024ULL) {
        std::fprintf(stderr, "FAIL: cache open inflated VmRSS to %llu kB\n",
                     static_cast<unsigned long long>(mem.vm_rss_kb));
        return false;
    }
    return true;
}

bool test_real_engram(const std::string& path) {
    navisalt::qwen4::EngramReader reader;
    std::string err;
    if (!reader.open(path, &err)) {
        std::fprintf(stderr, "FAIL: EngramReader open failed: %s\n", err.c_str());
        return false;
    }
    std::printf("[engram] tensor=%s off=%llu type=%u row_bytes=%zu head_dim=%u n_rows=%llu scale=%.6g\n",
                reader.tensor_name().c_str(),
                static_cast<unsigned long long>(reader.tensor_file_off()),
                reader.ggml_type(), reader.row_bytes(), reader.head_dim(),
                static_cast<unsigned long long>(reader.n_rows()),
                static_cast<double>(reader.tensor_scale()));
    if (reader.ggml_type() != static_cast<uint32_t>(navisalt::GgmlType::Q8_0)) {
        std::fprintf(stderr, "FAIL: expected Q8_0 Engram tensor, got type %u\n", reader.ggml_type());
        return false;
    }
    if (reader.head_dim() != 128) {
        std::fprintf(stderr, "FAIL: expected head_dim 128, got %u\n", reader.head_dim());
        return false;
    }
    if (reader.n_rows() == 0) {
        std::fprintf(stderr, "FAIL: Engram tensor has zero rows\n");
        return false;
    }

    constexpr int kHeads = 16;
    const uint64_t span = reader.n_rows() < 2000000000ULL ? reader.n_rows() : 2000000000ULL;
    int32_t rows[kHeads]{};
    for (int i = 0; i < kHeads; ++i) {
        rows[i] = static_cast<int32_t>((static_cast<uint64_t>(i) * 104729ULL + 17ULL) % span);
    }
    std::vector<float> out(static_cast<size_t>(kHeads) * reader.head_dim(), 0.0f);
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = reader.gather_rows_f32(rows, kHeads, out.data());
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (!ok) {
        std::fprintf(stderr, "FAIL: Engram gather_rows_f32 failed\n");
        return false;
    }
    double norm = 0.0;
    for (float v : out) {
        if (!std::isfinite(v)) {
            std::fprintf(stderr, "FAIL: Engram gather produced non-finite float\n");
            return false;
        }
        norm += static_cast<double>(v) * static_cast<double>(v);
    }
    norm = std::sqrt(norm);
    if (!(norm > 0.0)) {
        std::fprintf(stderr, "FAIL: Engram gather produced zero norm\n");
        return false;
    }
    const auto mem = navisalt::probe_process_mem();
    std::printf("[engram] gather %d rows: %.3f ms norm=%.6f direct_io=%d VmRSS=%llu kB VmSwap=%llu kB\n",
                kHeads, ms, norm, reader.direct_io() ? 1 : 0,
                static_cast<unsigned long long>(mem.vm_rss_kb),
                static_cast<unsigned long long>(mem.vm_swap_kb));
    if (mem.vm_swap_kb != 0) {
        std::fprintf(stderr, "FAIL: Engram gather caused swap (%llu kB)\n",
                     static_cast<unsigned long long>(mem.vm_swap_kb));
        return false;
    }
    return true;
}

bool test_real_tokenizer(const std::string& path) {
    navisalt::qwen4::BpeTokenizer tok;
    std::string err;
    if (!tok.open(path, &err)) {
        std::fprintf(stderr, "FAIL: BpeTokenizer open failed: %s\n", err.c_str());
        return false;
    }
    std::printf("[tokenizer] vocab=%zu token_types=%zu merges=%zu bos=%d eos=%d pad=%d\n",
                tok.vocab_size(), tok.token_types.size(), tok.merge_ranks.size(),
                tok.bos_id, tok.eos_id, tok.pad_id);
    if (tok.vocab_size() != 248320) {
        std::fprintf(stderr, "FAIL: vocab_size=%zu expected 248320\n", tok.vocab_size());
        return false;
    }
    const char* const samples[2] = {
        "Hello, navisalt on Zen 3 + RDNA2!",
        "int main() { return 0; }"
    };
    for (const char* sample : samples) {
        const std::string text(sample);
        const std::vector<int32_t> ids = tok.encode(text);
        if (ids.empty()) {
            std::fprintf(stderr, "FAIL: encode returned no tokens for '%s'\n", sample);
            return false;
        }
        const std::string decoded = tok.decode(ids);
        std::printf("[tokenizer] encode->decode: tokens=%zu roundtrip=%s text=\"%s\"\n",
                    ids.size(), decoded == text ? "OK" : "MISMATCH", decoded.c_str());
        if (decoded != text) {
            std::fprintf(stderr, "FAIL: tokenizer round-trip mismatch: got '%s' want '%s'\n",
                         decoded.c_str(), sample);
            return false;
        }
    }
    const auto mem = navisalt::probe_process_mem();
    std::printf("[tokenizer] loaded: VmRSS=%llu kB VmSwap=%llu kB\n",
                static_cast<unsigned long long>(mem.vm_rss_kb),
                static_cast<unsigned long long>(mem.vm_swap_kb));
    return true;
}

} // namespace

int main() {
    bool ok = true;
    if (!test_ple_hash_rows_synthetic()) ok = false;

    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path root("/home/kurosaki/models/Qwen4-35B-A3B/");
    if (fs::exists(root, ec)) {
        const fs::path cache_path = root / "AD-Q4_K_M" /
            "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf.tiered_v2.n100cache";
        const fs::path engram_path = root / "engram" / "Qwen4-35B-A3B-engram-Q8_0.gguf_file";
        const fs::path gguf_path = root / "AD-Q4_K_M" /
            "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf";

        if (fs::exists(cache_path, ec)) {
            if (!test_real_cache(cache_path.string())) ok = false;
        } else {
            std::printf("SKIP: cache file not present: %s\n", cache_path.c_str());
        }
        if (fs::exists(engram_path, ec)) {
            if (!test_real_engram(engram_path.string())) ok = false;
        } else {
            std::printf("SKIP: engram file not present: %s\n", engram_path.c_str());
        }
        if (fs::exists(gguf_path, ec)) {
            if (!test_real_tokenizer(gguf_path.string())) ok = false;
        } else {
            std::printf("SKIP: GGUF file not present: %s\n", gguf_path.c_str());
        }
    } else {
        std::printf("SKIP: model root not present: %s\n", root.c_str());
    }

    const auto mem = navisalt::probe_process_mem();
    std::printf("[mem] final VmRSS=%llu kB VmSwap=%llu kB\n",
                static_cast<unsigned long long>(mem.vm_rss_kb),
                static_cast<unsigned long long>(mem.vm_swap_kb));
    if (mem.vm_swap_kb != 0) {
        std::fprintf(stderr, "FAIL: final VmSwap=%llu kB (expected 0)\n",
                     static_cast<unsigned long long>(mem.vm_swap_kb));
        ok = false;
    }
    std::printf("%s: test_qwen4_cache_engram\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
