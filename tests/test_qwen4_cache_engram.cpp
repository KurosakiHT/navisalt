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
#include <fstream>
#include <string>
#include <unistd.h>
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

bool test_ple_malformed_boundary() {
    navisalt::qwen4::PleConfig cfg;
    cfg.ngram_size = 3;
    cfg.heads_per_ngram = 8;
    cfg.n_heads = 16;
    cfg.head_dim = 128;
    cfg.eos_token_id = 99;
    cfg.multipliers = {1, 2, 3};
    cfg.head_offsets.assign(cfg.n_heads, 0);
    cfg.head_vocab_sizes.assign(cfg.n_heads, 1000);
    const int32_t history[3] = {1, 2, 3};
    int32_t rows[16]{};
    if (!navisalt::qwen4::ple_hash_rows(cfg, history, 2, rows)) {
        std::fprintf(stderr, "FAIL: valid PLE config rejected by helper\n");
        return false;
    }

    navisalt::qwen4::PleConfig bad = cfg;
    bad.ngram_size = 17;
    if (navisalt::qwen4::ple_hash_rows(bad, history, 2, rows)) {
        std::fprintf(stderr, "FAIL: ngram_size=17 accepted by helper\n");
        return false;
    }
    bad = cfg;
    bad.multipliers.resize(2);
    if (navisalt::qwen4::ple_hash_rows(bad, history, 2, rows)) {
        std::fprintf(stderr, "FAIL: short multipliers accepted by helper\n");
        return false;
    }
    bad = cfg;
    bad.head_offsets.resize(15);
    if (navisalt::qwen4::ple_hash_rows(bad, history, 2, rows)) {
        std::fprintf(stderr, "FAIL: short head_offsets accepted by helper\n");
        return false;
    }
    bad = cfg;
    bad.head_vocab_sizes[7] = 0;
    if (navisalt::qwen4::ple_hash_rows(bad, history, 2, rows)) {
        std::fprintf(stderr, "FAIL: zero head vocab size accepted by helper\n");
        return false;
    }
    if (navisalt::qwen4::ple_hash_rows(cfg, nullptr, 2, rows) ||
        navisalt::qwen4::ple_hash_rows(cfg, history, -1, rows)) {
        std::fprintf(stderr, "FAIL: null/negative helper input accepted\n");
        return false;
    }
    std::printf("PASS: ple_hash_rows rejects malformed ngram/multiplier/offset/vocab inputs\n");
    return true;
}

void write_synthetic_cache(const std::string& path,
                           const navisalt::qwen4::TieredV2CacheHeader& hdr,
                           uint64_t file_size) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(&hdr),
              static_cast<std::streamsize>(sizeof(hdr)));
    ofs.seekp(static_cast<std::streamoff>(file_size - 1));
    const char zero = 0;
    ofs.write(&zero, 1);
}

navisalt::qwen4::TieredV2CacheHeader make_cache_header(uint32_t version,
                                                       uint64_t expert_bytes,
                                                       uint64_t* file_size) {
    navisalt::qwen4::TieredV2CacheHeader hdr{};
    std::memcpy(hdr.magic, "N100Q4EC", 8);
    hdr.version = version;
    hdr.cold_fmt = 0;
    hdr.n_layers = navisalt::qwen4::TieredV2Cache::kExpectedLayers;
    hdr.n_experts = navisalt::qwen4::TieredV2Cache::kExpectedExperts;
    hdr.hc_mult = 4;
    hdr.hc_low_rank = 256;
    hdr.hot_expert_bytes = expert_bytes;
    hdr.cold_expert_bytes = expert_bytes;
    hdr.smooth_table_off = 4096;
    hdr.hot_order_off =
        hdr.smooth_table_off + navisalt::qwen4::TieredV2Cache::kSmoothTableBytes;
    hdr.dense_off =
        hdr.hot_order_off + navisalt::qwen4::TieredV2Cache::kHotOrderBytes;
    for (uint32_t l = 0; l < 40; ++l) {
        hdr.dense_layer_off[l] = static_cast<uint64_t>(l) * 4096ULL;
        hdr.layer_exp_fmt[l] = (l % 4 == 3) ? navisalt::qwen4::TieredV2Cache::kHybrid25B
                                            : navisalt::qwen4::TieredV2Cache::kA2_8L;
        hdr.layer_exp_bytes[l] =
            (version == 1) ? expert_bytes : hdr.hot_expert_bytes;
    }
    hdr.experts_off = hdr.dense_off + 40ULL * 4096ULL;
    if (version == 1) {
        hdr.layer_expert_stride = 256ULL * expert_bytes;
    } else {
        hdr.layer_expert_stride = 0;
        const uint64_t span = 256ULL * expert_bytes;
        for (uint32_t l = 0; l < 40; ++l) {
            hdr.layer_exp_off[l] = hdr.experts_off + static_cast<uint64_t>(l) * span;
        }
    }
    *file_size = hdr.experts_off + 40ULL * 256ULL * expert_bytes;
    hdr.total_file_bytes = *file_size;
    return hdr;
}

bool expect_cache_open_fails(const std::string& base_path,
                             const navisalt::qwen4::TieredV2CacheHeader& hdr,
                             uint64_t file_size, const char* label) {
    const std::string path = base_path + "_" + label + ".cache";
    write_synthetic_cache(path, hdr, file_size);
    navisalt::qwen4::TieredV2Cache cache;
    std::string err;
    const bool opened = cache.open(path, &err);
    cache.close();
    std::remove(path.c_str());
    if (opened) {
        std::fprintf(stderr, "FAIL: corrupt cache accepted: %s\n", label);
        return false;
    }
    return true;
}

bool test_tiered_cache_validation() {
    const std::string base = "/tmp/navisalt_cache_test_" + std::to_string(getpid());
    uint64_t file_size = 0;
    auto hdr = make_cache_header(2, 8, &file_size);
    const std::string valid_path = base + "_valid.cache";
    write_synthetic_cache(valid_path, hdr, file_size);
    {
        navisalt::qwen4::TieredV2Cache cache;
        std::string err;
        if (!cache.open(valid_path, &err)) {
            std::fprintf(stderr, "FAIL: valid synthetic cache rejected: %s\n", err.c_str());
            std::remove(valid_path.c_str());
            return false;
        }
        uint64_t extent = 0;
        const uint8_t* ptr = cache.dense_layer_ptr(0, &extent);
        if (ptr == nullptr || extent != 4096) {
            std::fprintf(stderr, "FAIL: valid dense extent ptr=%p extent=%llu\n",
                         static_cast<const void*>(ptr),
                         static_cast<unsigned long long>(extent));
            cache.close();
            std::remove(valid_path.c_str());
            return false;
        }
        if (cache.dense_layer_ptr(40) != nullptr ||
            cache.exp_off(0, 0) != hdr.layer_exp_off[0]) {
            std::fprintf(stderr, "FAIL: dense/exp accessor bounds mismatch\n");
            cache.close();
            std::remove(valid_path.c_str());
            return false;
        }
        cache.close();
    }
    std::remove(valid_path.c_str());

    bool ok = true;
    {
        auto bad = hdr;
        bad.smooth_table_off = file_size;
        if (!expect_cache_open_fails(base, bad, file_size, "smooth_off")) ok = false;
    }
    {
        auto bad = hdr;
        bad.hot_order_off = file_size - 1;
        if (!expect_cache_open_fails(base, bad, file_size, "hot_order")) ok = false;
    }
    {
        auto bad = hdr;
        bad.dense_off = bad.experts_off + 1;
        if (!expect_cache_open_fails(base, bad, file_size, "dense_range")) ok = false;
    }
    {
        auto bad = hdr;
        bad.dense_layer_off[39] = bad.experts_off - bad.dense_off;
        if (!expect_cache_open_fails(base, bad, file_size, "dense_extent")) ok = false;
    }
    {
        auto bad = hdr;
        bad.layer_exp_bytes[7] = UINT64_MAX;
        if (!expect_cache_open_fails(base, bad, file_size, "expert_bytes_overflow")) ok = false;
    }
    {
        auto bad = hdr;
        bad.layer_exp_off[39] = file_size;
        if (!expect_cache_open_fails(base, bad, file_size, "expert_offset")) ok = false;
    }
    {
        auto bad = hdr;
        bad.layer_expert_stride = UINT64_MAX;
        if (!expect_cache_open_fails(base, bad, file_size, "expert_stride_v2")) ok = false;
    }
    {
        uint64_t v1_size = 0;
        auto v1 = make_cache_header(1, 8, &v1_size);
        const std::string v1_path = base + "_v1.cache";
        write_synthetic_cache(v1_path, v1, v1_size);
        navisalt::qwen4::TieredV2Cache cache;
        std::string err;
        if (!cache.open(v1_path, &err)) {
            std::fprintf(stderr, "FAIL: valid v1 cache rejected: %s\n", err.c_str());
            ok = false;
        }
        cache.close();
        std::remove(v1_path.c_str());
        v1.layer_expert_stride = 0;
        if (!expect_cache_open_fails(base, v1, v1_size, "v1_stride_small")) ok = false;
        v1.layer_expert_stride = UINT64_MAX;
        if (!expect_cache_open_fails(base, v1, v1_size, "v1_stride_overflow")) ok = false;
    }
    if (!ok) return false;
    std::printf("PASS: tiered cache validates fixed/per-layer offsets/extents and accessor bounds\n");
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
    const auto batch_start = std::chrono::steady_clock::now();
    std::vector<float> batch_out(static_cast<size_t>(kHeads) * reader.head_dim(), 0.0f);
    const bool batch_ok = reader.gather_batch_f32(rows, 1, kHeads, batch_out.data(), 4);
    const auto batch_end = std::chrono::steady_clock::now();
    const double batch_ms = std::chrono::duration<double, std::milli>(batch_end - batch_start).count();
    if (!batch_ok) {
        std::fprintf(stderr, "FAIL: Engram gather_batch_f32 failed\n");
        return false;
    }
    if (std::memcmp(out.data(), batch_out.data(), out.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL: Engram gather_batch_f32 differs from serial gather\n");
        return false;
    }
    std::vector<int32_t> dup_rows(static_cast<size_t>(2 * kHeads));
    for (int h = 0; h < kHeads; ++h) {
        dup_rows[static_cast<size_t>(h)] = rows[h];
        dup_rows[static_cast<size_t>(kHeads + h)] = rows[h];
    }
    std::vector<float> dup_out(static_cast<size_t>(2 * kHeads) * reader.head_dim(), 0.0f);
    if (!reader.gather_batch_f32(dup_rows.data(), 2, kHeads, dup_out.data(), 4) ||
        std::memcmp(dup_out.data(), dup_out.data() + out.size(),
                    out.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL: Engram gather_batch_f32 duplicate rows mismatch\n");
        return false;
    }
    const auto mem = navisalt::probe_process_mem();
    std::printf("[engram] gather %d rows: %.3f ms (batch %.3f ms) norm=%.6f direct_io=%d VmRSS=%llu kB VmSwap=%llu kB\n",
                kHeads, ms, batch_ms, norm, reader.direct_io() ? 1 : 0,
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
    if (!test_ple_malformed_boundary()) ok = false;
    if (!test_tiered_cache_validation()) ok = false;

    namespace fs = std::filesystem;
    std::error_code ec;
    bool skipped_model = false;
    fs::path root;
    if (const char* override_dir = std::getenv("NAVISALT_MODEL_DIR");
        override_dir && *override_dir) {
        root = override_dir;
    } else if (const char* home = std::getenv("HOME"); home && *home) {
        root = fs::path(home) / "models/Qwen4-35B-A3B";
    }
    if (!root.empty() && fs::exists(root, ec)) {
        const fs::path cache_path = root / "AD-Q4_K_M" /
            "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf.tiered_v2.n100cache";
        const fs::path engram_path = root / "engram" / "Qwen4-35B-A3B-engram-Q8_0.gguf_file";
        const fs::path gguf_path = root / "AD-Q4_K_M" /
            "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf";

        if (fs::exists(cache_path, ec)) {
            if (!test_real_cache(cache_path.string())) ok = false;
        } else {
            std::printf("SKIP: cache file not present: %s\n", cache_path.string().c_str());
            skipped_model = true;
        }
        if (fs::exists(engram_path, ec)) {
            if (!test_real_engram(engram_path.string())) ok = false;
        } else {
            std::printf("SKIP: engram file not present: %s\n", engram_path.string().c_str());
            skipped_model = true;
        }
        if (fs::exists(gguf_path, ec)) {
            if (!test_real_tokenizer(gguf_path.string())) ok = false;
        } else {
            std::printf("SKIP: GGUF file not present: %s\n", gguf_path.string().c_str());
            skipped_model = true;
        }
    } else {
        std::printf("SKIP: model root not present: %s\n", root.string().c_str());
        skipped_model = true;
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
    if (!ok) {
        std::printf("FAIL: test_qwen4_cache_engram\n");
        return 1;
    }
    if (skipped_model) {
        std::printf("SKIP: test_qwen4_cache_engram (synthetic checks passed; model files missing)\n");
        return 77;
    }
    std::printf("PASS: test_qwen4_cache_engram\n");
    return 0;
}
