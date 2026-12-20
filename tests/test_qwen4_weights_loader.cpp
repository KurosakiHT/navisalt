#include "qwen4_weights.hpp"

#include "navisalt/hardware_probe.hpp"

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

using navisalt::qwen4::LayerWeightManifest;
using navisalt::qwen4::PleConfig;
using navisalt::qwen4::Qwen4WeightManifest;
using navisalt::qwen4::SmoothScalesOut;
using navisalt::qwen4::TensorRef;

template <typename T>
void put_pod(std::vector<uint8_t>& buf, T val) {
    const size_t off = buf.size();
    buf.resize(off + sizeof(T));
    std::memcpy(buf.data() + off, &val, sizeof(T));
}

void put_str(std::vector<uint8_t>& buf, const std::string& s) {
    put_pod<uint64_t>(buf, static_cast<uint64_t>(s.size()));
    buf.insert(buf.end(), s.begin(), s.end());
}

void put_kv_u32(std::vector<uint8_t>& body, const std::string& key, uint32_t value) {
    put_str(body, key);
    put_pod<uint32_t>(body, 4u); // UINT32
    put_pod<uint32_t>(body, value);
}

void put_kv_u32_array(std::vector<uint8_t>& body, const std::string& key,
                      const std::vector<uint32_t>& values) {
    put_str(body, key);
    put_pod<uint32_t>(body, 9u); // ARRAY
    put_pod<uint32_t>(body, 4u); // UINT32 element
    put_pod<uint64_t>(body, static_cast<uint64_t>(values.size()));
    for (const uint32_t v : values) put_pod<uint32_t>(body, v);
}

void put_kv_u64_array(std::vector<uint8_t>& body, const std::string& key,
                      const std::vector<uint64_t>& values) {
    put_str(body, key);
    put_pod<uint32_t>(body, 9u); // ARRAY
    put_pod<uint32_t>(body, 10u); // UINT64 element
    put_pod<uint64_t>(body, static_cast<uint64_t>(values.size()));
    for (const uint64_t v : values) put_pod<uint64_t>(body, v);
}

std::vector<uint8_t> make_ple_metadata_gguf(uint32_t ngram_size, size_t mult_len,
                                            size_t off_len, size_t vocab_len,
                                            bool zero_vocab, bool include_offsets) {
    std::vector<uint8_t> body;
    uint64_t kv_count = 0;
    auto add_str = [&](const std::string& key, const std::string& value) {
        put_str(body, key);
        put_pod<uint32_t>(body, 8u); // STRING
        put_str(body, value);
        ++kv_count;
    };
    auto add_u32 = [&](const std::string& key, uint32_t value) {
        put_kv_u32(body, key, value);
        ++kv_count;
    };
    add_str("general.architecture", "qwen4exp");
    add_u32("qwen4exp.ple.ngram_size", ngram_size);
    add_u32("qwen4exp.ple.heads_per_ngram", 8);
    add_u32("qwen4exp.ple.conv_kernel", 4);
    add_u32("qwen4exp.ple.eos_token_id", 99);
    put_kv_u32_array(body, "qwen4exp.ple.layers", {1});
    ++kv_count;
    std::vector<uint64_t> mult;
    for (size_t i = 0; i < mult_len; ++i) mult.push_back(i + 1);
    put_kv_u64_array(body, "qwen4exp.ple.layer_multipliers", mult);
    ++kv_count;
    if (include_offsets) {
        std::vector<uint64_t> offsets(off_len);
        for (size_t i = 0; i < off_len; ++i) offsets[i] = i * 10000ULL;
        put_kv_u64_array(body, "qwen4exp.ple.head_offsets", offsets);
        ++kv_count;
        std::vector<uint64_t> vocab(vocab_len, 1000ULL);
        if (zero_vocab && !vocab.empty()) vocab[vocab.size() / 2] = 0;
        put_kv_u64_array(body, "qwen4exp.ple.head_vocab_sizes", vocab);
        ++kv_count;
    }
    std::vector<uint8_t> out;
    put_pod<uint32_t>(out, 0x46554747u);
    put_pod<uint32_t>(out, 3u);
    put_pod<uint64_t>(out, 0u); // no tensors
    put_pod<uint64_t>(out, kv_count);
    out.insert(out.end(), body.begin(), body.end());
    return out;
}

bool check_ple_metadata_case(const char* label, const std::vector<uint8_t>& bytes,
                             bool expect_ok) {
    const std::string path =
        "/tmp/navisalt_ple_test_" + std::to_string(getpid()) + "_" + label + ".gguf";
    {
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    navisalt::GgufReader gguf;
    std::string err;
    if (!gguf.open(path, &err)) {
        std::fprintf(stderr, "FAIL: synthetic PLE GGUF open (%s): %s\n", label, err.c_str());
        std::remove(path.c_str());
        return false;
    }
    PleConfig cfg;
    const bool ok = navisalt::qwen4::read_ple_config(gguf, &cfg);
    gguf.close();
    std::remove(path.c_str());
    if (ok != expect_ok) {
        std::fprintf(stderr, "FAIL: PLE metadata case %s got=%d expected=%d\n", label,
                     ok ? 1 : 0, expect_ok ? 1 : 0);
        return false;
    }
    if (ok &&
        (cfg.ngram_size != 3 || cfg.heads_per_ngram != 8 || cfg.n_heads != 16 ||
         cfg.head_offsets.size() != 16 || cfg.head_vocab_sizes.size() != 16 ||
         cfg.multipliers.size() < 3)) {
        std::fprintf(stderr, "FAIL: valid PLE metadata fields mismatch\n");
        return false;
    }
    return true;
}

bool test_ple_metadata_validation() {
    bool ok = true;
    if (!check_ple_metadata_case("valid", make_ple_metadata_gguf(3, 3, 16, 16, false, true),
                                 true)) ok = false;
    if (!check_ple_metadata_case("ngram17", make_ple_metadata_gguf(17, 3, 16, 16, false, true),
                                 false)) ok = false;
    if (!check_ple_metadata_case("ngram0", make_ple_metadata_gguf(0, 3, 16, 16, false, true),
                                 false)) ok = false;
    if (!check_ple_metadata_case("short_mult", make_ple_metadata_gguf(3, 2, 16, 16, false, true),
                                 false)) ok = false;
    if (!check_ple_metadata_case("short_off", make_ple_metadata_gguf(3, 3, 15, 16, false, true),
                                 false)) ok = false;
    if (!check_ple_metadata_case("short_vocab", make_ple_metadata_gguf(3, 3, 16, 15, false, true),
                                 false)) ok = false;
    if (!check_ple_metadata_case("zero_vocab", make_ple_metadata_gguf(3, 3, 16, 16, true, true),
                                 false)) ok = false;
    if (!check_ple_metadata_case("missing_arrays", make_ple_metadata_gguf(3, 3, 16, 16, false, false),
                                 false)) ok = false;
    if (!ok) return false;
    std::printf("PASS: PLE metadata validation rejects bad ngram/arrays/vocab and accepts valid config\n");
    return true;
}

std::string dims_str(const std::vector<uint64_t>& dims) {
    std::string s = "[";
    for (size_t i = 0; i < dims.size(); ++i) {
        if (i != 0) s += ",";
        s += std::to_string(dims[i]);
    }
    s += "]";
    return s;
}

bool check_ref(const TensorRef& r, const char* what,
               const Qwen4WeightManifest& manifest) {
    if (!r.valid()) {
        std::fprintf(stderr, "FAIL: %s unresolved or invalid\n", what);
        return false;
    }
    if (r.byte_size != navisalt::ggml_tensor_nbytes(r.ggml_type, r.dims)) {
        std::fprintf(stderr, "FAIL: %s byte_size=%llu != computed=%llu\n", what,
                     static_cast<unsigned long long>(r.byte_size),
                     static_cast<unsigned long long>(
                         navisalt::ggml_tensor_nbytes(r.ggml_type, r.dims)));
        return false;
    }
    if (r.abs_offset > manifest.gguf.file_size() ||
        r.byte_size > manifest.gguf.file_size() - r.abs_offset) {
        std::fprintf(stderr, "FAIL: %s extends past GGUF end\n", what);
        return false;
    }
    return true;
}

bool check_layer_group(const LayerWeightManifest& L,
                       const Qwen4WeightManifest& manifest) {
    auto ck = [&](const TensorRef& r, const char* suffix) {
        const std::string what = "blk." + std::to_string(L.layer) + "." + suffix;
        return check_ref(r, what.c_str(), manifest);
    };
    if (!ck(L.hc_attn_norm, "hc_attn_norm.weight") ||
        !ck(L.hc_ffn_norm, "hc_ffn_norm.weight") ||
        !ck(L.hc_attn_down_inj, "hc_attn_down_inject.weight") ||
        !ck(L.hc_attn_up, "hc_attn_up.weight") ||
        !ck(L.hc_ffn_down_inj, "hc_ffn_down_inject.weight") ||
        !ck(L.hc_ffn_up, "hc_ffn_up.weight") ||
        !ck(L.router, "ffn_gate_inp.weight") ||
        !ck(L.shexp_gate_w, "ffn_gate_inp_shexp.weight") ||
        !ck(L.sh_g, "ffn_gate_shexp.weight") ||
        !ck(L.sh_u, "ffn_up_shexp.weight") ||
        !ck(L.sh_d, "ffn_down_shexp.weight")) {
        return false;
    }
    if (L.is_full_attn) {
        if (!ck(L.attn_q, "attn_q.weight") ||
            !ck(L.attn_k, "attn_k.weight") ||
            !ck(L.attn_v, "attn_v.weight") ||
            !ck(L.attn_o, "attn_output.weight") ||
            !ck(L.attn_q_norm, "attn_q_norm.weight") ||
            !ck(L.attn_k_norm, "attn_k_norm.weight") ||
            !ck(L.idx_q_proj, "indexer.q_proj.weight") ||
            !ck(L.idx_k_proj, "indexer.k_proj.weight") ||
            !ck(L.idx_q_norm, "indexer.q_norm.weight") ||
            !ck(L.idx_k_norm, "indexer.k_norm.weight")) {
            return false;
        }
        if (L.attn_qkv_gate.valid() || L.ssm_ba.valid() || L.ssm_out.valid() ||
            L.ssm_conv1d.valid() || L.ssm_a.valid() || L.ssm_dt_bias.valid() ||
            L.ssm_norm.valid()) {
            std::fprintf(stderr, "FAIL: layer %d QSA has DeltaNet tensors\n", L.layer);
            return false;
        }
    } else {
        if (!ck(L.attn_qkv_gate, "attn_qkv_gate.weight") ||
            !ck(L.ssm_ba, "ssm_beta_alpha.weight") ||
            !ck(L.ssm_out, "ssm_out.weight") ||
            !ck(L.ssm_conv1d, "ssm_conv1d.weight") ||
            !ck(L.ssm_a, "ssm_a") ||
            !ck(L.ssm_dt_bias, "ssm_dt.bias") ||
            !ck(L.ssm_norm, "ssm_norm.weight")) {
            return false;
        }
        if (L.attn_q.valid() || L.attn_k.valid() || L.attn_v.valid() ||
            L.attn_o.valid() || L.attn_q_norm.valid() || L.attn_k_norm.valid() ||
            L.idx_q_proj.valid() || L.idx_k_proj.valid() ||
            L.idx_q_norm.valid() || L.idx_k_norm.valid()) {
            std::fprintf(stderr, "FAIL: layer %d DeltaNet has QSA tensors\n", L.layer);
            return false;
        }
    }
    if (L.is_ple) {
        if (!ck(L.ple_key, "ple_key.weight") ||
            !ck(L.ple_value, "ple_value.weight") ||
            !ck(L.ple_norm_key, "ple_norm_key.weight") ||
            !ck(L.ple_norm_query, "ple_norm_query.weight") ||
            !ck(L.ple_norm_conv, "ple_norm_conv.weight") ||
            !ck(L.ple_conv1d, "ple_conv1d.weight")) {
            return false;
        }
    } else if (L.ple_key.valid() || L.ple_value.valid() ||
               L.ple_norm_key.valid() || L.ple_norm_query.valid() ||
               L.ple_norm_conv.valid() || L.ple_conv1d.valid()) {
        std::fprintf(stderr, "FAIL: layer %d non-PLE has PLE tensors\n", L.layer);
        return false;
    }

    const auto& chdr = manifest.cache.header();
    if (L.dense_cache_off != chdr.dense_off + chdr.dense_layer_off[L.layer] ||
        L.exp_fmt != manifest.cache.exp_fmt(L.layer) ||
        L.exp_bytes != manifest.cache.exp_bytes(L.layer) ||
        L.exp_layer_off != chdr.layer_exp_off[L.layer]) {
        std::fprintf(stderr, "FAIL: layer %d cache offsets mismatch\n", L.layer);
        return false;
    }
    if (L.exp_bytes == 0 ||
        L.exp_layer_off > manifest.cache.file_size() ||
        (static_cast<uint64_t>(manifest.n_experts) > 0 &&
         L.exp_bytes >
             (manifest.cache.file_size() - L.exp_layer_off) /
                 static_cast<uint64_t>(manifest.n_experts))) {
        std::fprintf(stderr, "FAIL: layer %d cache expert extent invalid\n", L.layer);
        return false;
    }
    if (manifest.cache.dense_layer_ptr(L.layer) == nullptr ||
        manifest.cache.hot_order(L.layer) == nullptr) {
        std::fprintf(stderr, "FAIL: layer %d cache dense/hot_order pointer invalid\n", L.layer);
        return false;
    }
    return true;
}

bool check_float_sample(const TensorRef& r, const char* label) {
    if (r.ggml_type != static_cast<uint32_t>(navisalt::GgmlType::F32)) {
        std::fprintf(stderr, "FAIL: %s expected F32, got %s\n",
                     label, navisalt::ggml_type_name(r.ggml_type));
        return false;
    }
    const size_t count = static_cast<size_t>(r.byte_size / sizeof(float));
    if (count == 0) {
        std::fprintf(stderr, "FAIL: %s has zero floats\n", label);
        return false;
    }
    const size_t n = count < 256 ? count : 256;
    size_t nonzero = 0;
    float first[4]{};
    for (size_t i = 0; i < n; ++i) {
        float v = 0.0f;
        std::memcpy(&v, r.ptr + i * sizeof(float), sizeof(v));
        if (!std::isfinite(v)) {
            std::fprintf(stderr, "FAIL: %s sample %zu is not finite\n", label, i);
            return false;
        }
        if (i < 4) first[i] = v;
        if (v != 0.0f) ++nonzero;
    }
    if (nonzero == 0) {
        std::fprintf(stderr, "FAIL: %s first %zu floats are all zero\n", label, n);
        return false;
    }
    std::printf("[sample] %-36s name=%s type=%s dims=%s bytes=%llu "
                "first=[%.8g, %.8g, %.8g, %.8g] nonzero=%zu/%zu\n",
                label, r.name.c_str(), navisalt::ggml_type_name(r.ggml_type),
                dims_str(r.dims).c_str(),
                static_cast<unsigned long long>(r.byte_size),
                static_cast<double>(first[0]), static_cast<double>(first[1]),
                static_cast<double>(first[2]), static_cast<double>(first[3]),
                nonzero, n);
    return true;
}

bool check_smooth_scales(const Qwen4WeightManifest& manifest, int layer) {
    SmoothScalesOut ss{};
    if (!manifest.read_smooth_scales(layer, &ss)) {
        std::fprintf(stderr, "FAIL: read_smooth_scales(%d) failed\n", layer);
        return false;
    }
    const float* all = &ss.inv_s_attn[0];
    const size_t total = sizeof(SmoothScalesOut) / sizeof(float);
    float min_v = all[0];
    float max_v = all[0];
    for (size_t i = 0; i < total; ++i) {
        const float v = all[i];
        if (!std::isfinite(v)) {
            std::fprintf(stderr, "FAIL: smooth_scales[%d] element %zu not finite\n", layer, i);
            return false;
        }
        if (!(v > 0.0f)) {
            std::fprintf(stderr, "FAIL: smooth_scales[%d] element %zu not positive: %.9g\n",
                         layer, i, static_cast<double>(v));
            return false;
        }
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
    }
    std::printf("[smooth] layer=%d count=%zu finite=1 positive=1 min=%.8g max=%.8g "
                "first=[%.8g, %.8g, %.8g]\n",
                layer, total, static_cast<double>(min_v), static_cast<double>(max_v),
                static_cast<double>(ss.inv_s_attn[0]),
                static_cast<double>(ss.inv_s_attn[1]),
                static_cast<double>(ss.inv_s_attn[2]));
    return true;
}

} // namespace

int main() {
    if (!test_ple_metadata_validation()) return 1;
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path root;
    if (const char* override_dir = std::getenv("NAVISALT_MODEL_DIR");
        override_dir && *override_dir) {
        root = override_dir;
    } else if (const char* home = std::getenv("HOME"); home && *home) {
        root = fs::path(home) / "models/Qwen4-35B-A3B";
    }
    if (root.empty() || !fs::exists(root, ec)) {
        std::printf("SKIP: model root not present: %s\n", root.string().c_str());
        return 77;
    }
    const fs::path gguf_path = root / "AD-Q4_K_M" /
        "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf";
    const fs::path cache_path = root / "AD-Q4_K_M" /
        "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf.tiered_v2.n100cache";
    const fs::path engram_path = root / "engram" / "Qwen4-35B-A3B-engram-Q8_0.gguf_file";
    if (!fs::exists(gguf_path, ec) || !fs::exists(cache_path, ec) ||
        !fs::exists(engram_path, ec)) {
        std::printf("SKIP: model files not present under: %s\n", root.string().c_str());
        return 77;
    }

    Qwen4WeightManifest manifest;
    std::string err;
    if (!manifest.open(root.string(), &err)) {
        std::fprintf(stderr, "FAIL: Qwen4WeightManifest::open failed: %s\n", err.c_str());
        manifest.summarize();
        return 1;
    }

    bool ok = true;
    if (manifest.layers.size() != 40) {
        std::fprintf(stderr, "FAIL: layers.size()=%zu expected 40\n", manifest.layers.size());
        ok = false;
    }
    if (manifest.missing_tensors != 0) {
        std::fprintf(stderr, "FAIL: missing_tensors=%d expected 0\n", manifest.missing_tensors);
        ok = false;
    }
    if (manifest.n_layers != 40 || manifest.n_experts != 256 ||
        manifest.top_k != 8 || manifest.hidden_dim != 2048 ||
        manifest.vocab_size != 248320) {
        std::fprintf(stderr,
                     "FAIL: hyperparams n_layers=%d n_experts=%d top_k=%d "
                     "hidden_dim=%d vocab_size=%d\n",
                     manifest.n_layers, manifest.n_experts, manifest.top_k,
                     manifest.hidden_dim, manifest.vocab_size);
        ok = false;
    }
    if (!std::isfinite(manifest.rms_eps) || !(manifest.rms_eps > 0.0f) ||
        !std::isfinite(manifest.rope_theta) || !(manifest.rope_theta > 0.0f)) {
        std::fprintf(stderr, "FAIL: invalid rms_eps=%g rope_theta=%g\n",
                     static_cast<double>(manifest.rms_eps),
                     static_cast<double>(manifest.rope_theta));
        ok = false;
    }

    if (!check_ref(manifest.token_embd, "token_embd.weight", manifest) ||
        !check_ref(manifest.output_norm, "output_norm", manifest) ||
        !check_ref(manifest.output, "output.weight", manifest) ||
        !check_ref(manifest.output_hc_down, "output_hc_down.weight", manifest) ||
        !check_ref(manifest.output_hc_up, "output_hc_up.weight", manifest)) {
        ok = false;
    }

    const auto& ple = manifest.ple_config;
    std::printf("[ple_config] layer=%u ngram=%u heads_per_ngram=%u n_heads=%u "
                "head_dim=%u conv_kernel=%u eos=%d multipliers=%zu "
                "head_offsets=%zu head_vocab_sizes=%zu\n",
                ple.ple_layer, ple.ngram_size, ple.heads_per_ngram, ple.n_heads,
                ple.head_dim, ple.conv_kernel, ple.eos_token_id,
                ple.multipliers.size(), ple.head_offsets.size(),
                ple.head_vocab_sizes.size());
    if (ple.ple_layer != 1 || ple.ngram_size != 3 || ple.heads_per_ngram != 8 ||
        ple.n_heads != 16 || ple.head_dim != 128 || ple.conv_kernel != 4 ||
        ple.eos_token_id != 248044 || ple.multipliers.size() < 3 ||
        ple.multipliers[0] != 23703573157769ULL ||
        ple.head_offsets.size() != 16 || ple.head_vocab_sizes.size() != 16 ||
        ple.head_offsets[15] != 150002747ULL ||
        ple.head_vocab_sizes[15] != 10000339ULL) {
        std::fprintf(stderr, "FAIL: PLE config mismatch\n");
        ok = false;
    }

    if (!manifest.engram_verified || manifest.engram_ggml_type != 8 ||
        manifest.engram_head_dim != 128 || manifest.engram_row_bytes != 136 ||
        manifest.engram_n_rows != 160003584ULL) {
        std::fprintf(stderr, "FAIL: Engram metadata mismatch (verified=%d type=%u head_dim=%u row_bytes=%llu n_rows=%llu)\n",
                     manifest.engram_verified ? 1 : 0, manifest.engram_ggml_type,
                     manifest.engram_head_dim,
                     static_cast<unsigned long long>(manifest.engram_row_bytes),
                     static_cast<unsigned long long>(manifest.engram_n_rows));
        ok = false;
    }
    std::printf("[engram] verified=%d tensor=%s type=%s head_dim=%u row_bytes=%llu "
                "n_rows=%llu file_off=%llu\n",
                manifest.engram_verified ? 1 : 0,
                manifest.engram.tensor_name().c_str(),
                navisalt::ggml_type_name(manifest.engram_ggml_type),
                manifest.engram_head_dim,
                static_cast<unsigned long long>(manifest.engram_row_bytes),
                static_cast<unsigned long long>(manifest.engram_n_rows),
                static_cast<unsigned long long>(manifest.engram_tensor_file_off));

    int n_full = 0;
    int n_dn = 0;
    int n_ple = 0;
    for (const auto& L : manifest.layers) {
        const bool want_full = ((L.layer + 1) % 4 == 0);
        if (L.is_full_attn != want_full || L.is_ple != (L.layer == 1)) {
            std::fprintf(stderr, "FAIL: layer %d flags full=%d ple=%d\n",
                         L.layer, L.is_full_attn ? 1 : 0, L.is_ple ? 1 : 0);
            ok = false;
        }
        if (L.is_full_attn) ++n_full;
        else ++n_dn;
        if (L.is_ple) ++n_ple;
        if (!check_layer_group(L, manifest)) ok = false;
    }
    if (n_full != 10 || n_dn != 30 || n_ple != 1) {
        std::fprintf(stderr, "FAIL: layer type counts full=%d dn=%d ple=%d\n",
                     n_full, n_dn, n_ple);
        ok = false;
    }

    const LayerWeightManifest& l0 = manifest.layers[0];
    const LayerWeightManifest& l3 = manifest.layers[3];
    if (l0.hc_attn_norm.dims != std::vector<uint64_t>{8192ULL} ||
        l0.hc_attn_norm.ggml_type != 0 ||
        l0.ssm_norm.dims != std::vector<uint64_t>{128ULL} ||
        l0.ssm_norm.ggml_type != 0 ||
        l3.attn_q_norm.dims != std::vector<uint64_t>{256ULL} ||
        l3.attn_q_norm.ggml_type != 0 ||
        manifest.output_norm.dims != std::vector<uint64_t>{8192ULL} ||
        manifest.output_norm.ggml_type != 0) {
        std::fprintf(stderr, "FAIL: expected sample tensor dtype/dims mismatch\n");
        ok = false;
    }
    if (manifest.token_embd.dims != std::vector<uint64_t>{2048ULL, 248320ULL} ||
        manifest.token_embd.ggml_type != static_cast<uint32_t>(navisalt::GgmlType::Q8_0) ||
        manifest.output.dims != std::vector<uint64_t>{2048ULL, 248320ULL} ||
        manifest.output.ggml_type != static_cast<uint32_t>(navisalt::GgmlType::Q8_0)) {
        std::fprintf(stderr, "FAIL: token_embd/output dtype/dims mismatch\n");
        ok = false;
    }

    if (!check_float_sample(l0.hc_attn_norm, "blk.0.hc_attn_norm")) ok = false;
    if (!check_float_sample(l0.ssm_norm, "blk.0.ssm_norm")) ok = false;
    if (!check_float_sample(l3.attn_q_norm, "blk.3.attn_q_norm")) ok = false;
    if (!check_float_sample(manifest.output_norm, "output_norm")) ok = false;

    if (manifest.output_norm.name == "output_norm.weight") {
        std::printf("[mapping] output_norm -> output_norm.weight; output_hc_norm separate\n");
    } else {
        std::printf("[mapping] output_norm -> %s (real final HC head norm)\n",
                    manifest.output_norm.name.c_str());
    }
    std::printf("[mapping] ssm_ba -> %s, attn_o -> %s, idx_q_proj -> %s, idx_k_proj -> %s\n",
                l0.ssm_ba.name.c_str(), l3.attn_o.name.c_str(),
                l3.idx_q_proj.name.c_str(), l3.idx_k_proj.name.c_str());
    std::printf("[mapping] router -> %s, shexp_gate_w -> %s\n",
                l0.router.name.c_str(), l0.shexp_gate_w.name.c_str());

    if (!check_smooth_scales(manifest, 0)) ok = false;
    if (!check_smooth_scales(manifest, 20)) ok = false;

    manifest.summarize();

    const auto mem = navisalt::probe_process_mem();
    std::printf("[mem] VmRSS=%llu kB VmSwap=%llu kB\n",
                static_cast<unsigned long long>(mem.vm_rss_kb),
                static_cast<unsigned long long>(mem.vm_swap_kb));
    if (mem.vm_swap_kb != 0) {
        std::fprintf(stderr, "FAIL: VmSwap=%llu kB expected 0\n",
                     static_cast<unsigned long long>(mem.vm_swap_kb));
        ok = false;
    }
    if (mem.vm_rss_kb > 512ULL * 1024ULL) {
        std::fprintf(stderr, "FAIL: VmRSS=%llu kB exceeds 512 MiB (prefault?)\n",
                     static_cast<unsigned long long>(mem.vm_rss_kb));
        ok = false;
    }

    std::printf("%s: test_qwen4_weights_loader (resolved=%d missing=%d)\n",
                ok ? "PASS" : "FAIL", manifest.resolved_tensors,
                manifest.missing_tensors);
    return ok ? 0 : 1;
}
