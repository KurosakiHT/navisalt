#include "qwen4_weights.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <set>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace navisalt::qwen4 {

namespace {

constexpr uint32_t kGgufMagic = 0x46554747u;

enum GgufValueType : uint32_t {
    GGUF_TYPE_UINT8 = 0,
    GGUF_TYPE_INT8 = 1,
    GGUF_TYPE_UINT16 = 2,
    GGUF_TYPE_INT16 = 3,
    GGUF_TYPE_UINT32 = 4,
    GGUF_TYPE_INT32 = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL = 7,
    GGUF_TYPE_STRING = 8,
    GGUF_TYPE_ARRAY = 9,
    GGUF_TYPE_UINT64 = 10,
    GGUF_TYPE_INT64 = 11,
    GGUF_TYPE_FLOAT64 = 12
};

class MetaCursor {
public:
    MetaCursor(int fd, uint64_t file_size)
        : fd_(fd), file_size_(file_size), buf_(64u * 1024u) {}

    bool ok() const { return ok_; }
    uint64_t pos() const { return pos_; }

    bool read_bytes(void* dst, size_t n) {
        if (!ok_ || n > file_size_ || pos_ > file_size_ - n) {
            ok_ = false;
            return false;
        }
        auto* out = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < n) {
            if (pos_ < buf_base_ || pos_ >= buf_base_ + buf_len_) {
                buf_base_ = pos_;
                const size_t want = static_cast<size_t>(
                    std::min<uint64_t>(buf_.size(), file_size_ - buf_base_));
                ssize_t r = -1;
                do {
                    r = ::pread(fd_, buf_.data(), want, static_cast<off_t>(buf_base_));
                } while (r < 0 && errno == EINTR);
                if (r <= 0) {
                    ok_ = false;
                    return false;
                }
                buf_len_ = static_cast<size_t>(r);
            }
            const size_t off = static_cast<size_t>(pos_ - buf_base_);
            const size_t take = std::min(n - done, buf_len_ - off);
            std::memcpy(out + done, buf_.data() + off, take);
            done += take;
            pos_ += take;
        }
        return true;
    }

    bool skip_bytes(uint64_t n) {
        if (!ok_ || n > file_size_ || pos_ > file_size_ - n) {
            ok_ = false;
            return false;
        }
        pos_ += n;
        return true;
    }

    bool read_u32(uint32_t* v) {
        return read_bytes(v, sizeof(*v));
    }

    bool read_u64(uint64_t* v) {
        return read_bytes(v, sizeof(*v));
    }

    bool read_string(std::string* out) {
        uint64_t len = 0;
        if (!read_u64(&len) || len > file_size_ - pos_) {
            ok_ = false;
            return false;
        }
        if (out == nullptr) {
            return skip_bytes(len);
        }
        out->resize(static_cast<size_t>(len));
        return len == 0 || read_bytes(out->data(), static_cast<size_t>(len));
    }

    bool read_scalar_u64(uint32_t type, uint64_t* out) {
        switch (type) {
            case GGUF_TYPE_UINT8: {
                uint8_t v = 0;
                if (!read_bytes(&v, sizeof(v))) return false;
                *out = v;
                return true;
            }
            case GGUF_TYPE_UINT16: {
                uint16_t v = 0;
                if (!read_bytes(&v, sizeof(v))) return false;
                *out = v;
                return true;
            }
            case GGUF_TYPE_UINT32: {
                uint32_t v = 0;
                if (!read_bytes(&v, sizeof(v))) return false;
                *out = v;
                return true;
            }
            case GGUF_TYPE_UINT64:
                return read_u64(out);
            case GGUF_TYPE_INT8: {
                int8_t v = 0;
                if (!read_bytes(&v, sizeof(v))) return false;
                *out = static_cast<uint64_t>(static_cast<int64_t>(v));
                return true;
            }
            case GGUF_TYPE_INT16: {
                int16_t v = 0;
                if (!read_bytes(&v, sizeof(v))) return false;
                *out = static_cast<uint64_t>(static_cast<int64_t>(v));
                return true;
            }
            case GGUF_TYPE_INT32: {
                int32_t v = 0;
                if (!read_bytes(&v, sizeof(v))) return false;
                *out = static_cast<uint64_t>(static_cast<int64_t>(v));
                return true;
            }
            case GGUF_TYPE_INT64: {
                int64_t v = 0;
                if (!read_bytes(&v, sizeof(v))) return false;
                *out = static_cast<uint64_t>(v);
                return true;
            }
            default:
                ok_ = false;
                return false;
        }
    }

    bool skip_value(uint32_t type, int depth = 0) {
        if (depth > 8) {
            ok_ = false;
            return false;
        }
        switch (type) {
            case GGUF_TYPE_UINT8:
            case GGUF_TYPE_INT8:
            case GGUF_TYPE_BOOL:
                return skip_bytes(1);
            case GGUF_TYPE_UINT16:
            case GGUF_TYPE_INT16:
                return skip_bytes(2);
            case GGUF_TYPE_UINT32:
            case GGUF_TYPE_INT32:
            case GGUF_TYPE_FLOAT32:
                return skip_bytes(4);
            case GGUF_TYPE_UINT64:
            case GGUF_TYPE_INT64:
            case GGUF_TYPE_FLOAT64:
                return skip_bytes(8);
            case GGUF_TYPE_STRING:
                return read_string(nullptr);
            case GGUF_TYPE_ARRAY: {
                uint32_t elem = 0;
                uint64_t count = 0;
                if (!read_u32(&elem) || !read_u64(&count)) return false;
                if (elem == GGUF_TYPE_STRING) {
                    for (uint64_t i = 0; i < count; ++i) {
                        if (!read_string(nullptr)) return false;
                    }
                    return true;
                }
                uint64_t elem_size = 0;
                switch (elem) {
                    case GGUF_TYPE_UINT8:
                    case GGUF_TYPE_INT8:
                    case GGUF_TYPE_BOOL:
                        elem_size = 1;
                        break;
                    case GGUF_TYPE_UINT16:
                    case GGUF_TYPE_INT16:
                        elem_size = 2;
                        break;
                    case GGUF_TYPE_UINT32:
                    case GGUF_TYPE_INT32:
                    case GGUF_TYPE_FLOAT32:
                        elem_size = 4;
                        break;
                    case GGUF_TYPE_UINT64:
                    case GGUF_TYPE_INT64:
                    case GGUF_TYPE_FLOAT64:
                        elem_size = 8;
                        break;
                    default:
                        for (uint64_t i = 0; i < count; ++i) {
                            if (!skip_value(elem, depth + 1)) return false;
                        }
                        return true;
                }
                if (count > (file_size_ - pos_) / elem_size) {
                    ok_ = false;
                    return false;
                }
                return skip_bytes(count * elem_size);
            }
            default:
                ok_ = false;
                return false;
        }
    }

private:
    int fd_ = -1;
    uint64_t file_size_ = 0;
    uint64_t pos_ = 0;
    uint64_t buf_base_ = 0;
    size_t buf_len_ = 0;
    bool ok_ = true;
    std::vector<uint8_t> buf_;
};

bool read_gguf_u64_arrays(const std::string& path,
                          const std::set<std::string>& wanted,
                          std::map<std::string, std::vector<uint64_t>>* out) {
    if (wanted.empty() || out == nullptr) return true;
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size < 24) {
        ::close(fd);
        return false;
    }
    MetaCursor cur(fd, static_cast<uint64_t>(st.st_size));
    uint32_t magic = 0;
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!cur.read_bytes(&magic, sizeof(magic)) || magic != kGgufMagic ||
        !cur.read_bytes(&version, sizeof(version)) || (version != 2 && version != 3) ||
        !cur.read_u64(&n_tensors) || !cur.read_u64(&n_kv)) {
        ::close(fd);
        return false;
    }
    (void)n_tensors;

    size_t found = 0;
    std::set<std::string> seen;
    bool ok = true;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t type = 0;
        if (!cur.read_string(&key) || !cur.read_u32(&type)) {
            ok = false;
            break;
        }
        if (wanted.find(key) == wanted.end()) {
            if (!cur.skip_value(type)) {
                ok = false;
                break;
            }
            continue;
        }

        std::vector<uint64_t> values;
        if (type == GGUF_TYPE_ARRAY) {
            uint32_t elem = 0;
            uint64_t count = 0;
            if (!cur.read_u32(&elem) || !cur.read_u64(&count) || count > (1ULL << 20)) {
                ok = false;
                break;
            }
            values.reserve(static_cast<size_t>(count));
            for (uint64_t j = 0; j < count; ++j) {
                uint64_t v = 0;
                if (elem == GGUF_TYPE_UINT8 || elem == GGUF_TYPE_INT8 || elem == GGUF_TYPE_BOOL) {
                    uint8_t b = 0;
                    if (!cur.read_bytes(&b, sizeof(b))) { ok = false; break; }
                    v = b;
                } else if (elem == GGUF_TYPE_UINT16 || elem == GGUF_TYPE_INT16) {
                    uint16_t h = 0;
                    if (!cur.read_bytes(&h, sizeof(h))) { ok = false; break; }
                    v = h;
                } else if (elem == GGUF_TYPE_UINT32 || elem == GGUF_TYPE_INT32) {
                    uint32_t w = 0;
                    if (!cur.read_bytes(&w, sizeof(w))) { ok = false; break; }
                    if (elem == GGUF_TYPE_INT32) {
                        int32_t sw = 0;
                        std::memcpy(&sw, &w, sizeof(sw));
                        v = static_cast<uint64_t>(static_cast<int64_t>(sw));
                    } else {
                        v = w;
                    }
                } else if (elem == GGUF_TYPE_UINT64 || elem == GGUF_TYPE_INT64) {
                    if (!cur.read_bytes(&v, sizeof(v))) { ok = false; break; }
                } else {
                    ok = false;
                    break;
                }
                values.push_back(v);
            }
            if (!ok) break;
        } else {
            uint64_t v = 0;
            if (!cur.read_scalar_u64(type, &v)) {
                ok = false;
                break;
            }
            values.push_back(v);
        }
        (*out)[key] = std::move(values);
        if (seen.insert(key).second) {
            ++found;
        }
        if (found == wanted.size()) {
            break;
        }
    }
    ::close(fd);
    return ok && cur.ok();
}

bool kv_u64(const GgufReader& gguf, const std::string& key, uint64_t* out) {
    auto it = gguf.kv_u64().find(key);
    if (it != gguf.kv_u64().end()) {
        *out = it->second;
        return true;
    }
    auto it_i = gguf.kv_i64().find(key);
    if (it_i != gguf.kv_i64().end() && it_i->second >= 0) {
        *out = static_cast<uint64_t>(it_i->second);
        return true;
    }
    return false;
}

bool kv_f64(const GgufReader& gguf, const std::string& key, double* out) {
    auto it = gguf.kv_f64().find(key);
    if (it != gguf.kv_f64().end()) {
        *out = it->second;
        return true;
    }
    return false;
}

std::string join_path(const std::string& dir, const std::string& rel) {
    if (dir.empty()) return rel;
    if (dir.back() == '/') return dir + rel;
    return dir + "/" + rel;
}

std::string normalize_tensor_name(const std::string& name) {
    if (name.rfind("blk.", 0) != 0) return name;
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos || dot == 4) return name;
    for (size_t i = 4; i < dot; ++i) {
        if (name[i] < '0' || name[i] > '9') return name;
    }
    std::string out = name;
    out.replace(4, dot - 4, "N");
    return out;
}

std::string format_dims(const std::vector<uint64_t>& dims) {
    std::string s = "[";
    for (size_t i = 0; i < dims.size(); ++i) {
        if (i != 0) s += ",";
        s += std::to_string(dims[i]);
    }
    s += "]";
    return s;
}

} // namespace

bool read_ple_config(const GgufReader& gguf, PleConfig* out) {
    if (out == nullptr) return false;
    PleConfig cfg{};
    cfg.ple_layer = 1;
    cfg.ngram_size = 3;
    cfg.heads_per_ngram = 8;
    cfg.head_dim = 128;
    cfg.conv_kernel = 4;
    cfg.eos_token_id = 248044;
    cfg.multipliers = {23703573157769ULL, 20109073645365ULL, 8052911324071ULL};
    cfg.head_offsets = {
        0ULL, 10000019ULL, 20000098ULL, 30000201ULL,
        40000322ULL, 50000461ULL, 60000602ULL, 70000771ULL,
        80000960ULL, 90001183ULL, 100001412ULL, 110001659ULL,
        120001912ULL, 130002173ULL, 140002444ULL, 150002747ULL};
    cfg.head_vocab_sizes = {
        10000019ULL, 10000079ULL, 10000103ULL, 10000121ULL,
        10000139ULL, 10000141ULL, 10000169ULL, 10000189ULL,
        10000223ULL, 10000229ULL, 10000247ULL, 10000253ULL,
        10000261ULL, 10000271ULL, 10000303ULL, 10000339ULL};

    std::string arch = "qwen4exp";
    auto arch_it = gguf.kv_strings().find("general.architecture");
    if (arch_it != gguf.kv_strings().end() && !arch_it->second.empty()) {
        arch = arch_it->second;
    }
    const std::string p = arch + ".";

    bool any_ple_meta = false;
    auto read_scalar = [&](const std::string& key, uint64_t* value) -> int {
        auto it_u = gguf.kv_u64().find(key);
        if (it_u != gguf.kv_u64().end()) {
            *value = it_u->second;
            any_ple_meta = true;
            return 1;
        }
        auto it_i = gguf.kv_i64().find(key);
        if (it_i != gguf.kv_i64().end()) {
            any_ple_meta = true;
            if (it_i->second < 0) return -1;
            *value = static_cast<uint64_t>(it_i->second);
            return 1;
        }
        return 0;
    };
    auto read_u32_positive = [&](const std::string& key, uint32_t* dst) -> bool {
        uint64_t tmp = 0;
        const int state = read_scalar(key, &tmp);
        if (state < 0) return false;
        if (state == 0) return true;
        if (tmp == 0 || tmp > 0xFFFFFFFFULL) return false;
        *dst = static_cast<uint32_t>(tmp);
        return true;
    };

    uint64_t tmp = 0;
    if (!read_u32_positive(p + "ple.ngram_size", &cfg.ngram_size)) return false;
    if (!read_u32_positive(p + "ple.heads_per_ngram", &cfg.heads_per_ngram)) return false;
    if (!read_u32_positive(p + "ple.conv_kernel", &cfg.conv_kernel)) return false;
    if (!read_u32_positive(p + "embedding_length_per_layer_input", &cfg.head_dim)) return false;

    const int eos_state = read_scalar(p + "ple.eos_token_id", &tmp);
    if (eos_state < 0 || (eos_state > 0 && tmp > 0x7FFFFFFFULL)) return false;
    if (eos_state > 0) cfg.eos_token_id = static_cast<int32_t>(tmp);

    const uint64_t head_calc =
        (static_cast<uint64_t>(cfg.ngram_size) - 1ULL) *
        static_cast<uint64_t>(cfg.heads_per_ngram);
    if (cfg.ngram_size == 0 || head_calc > 0xFFFFFFFFULL) return false;
    cfg.n_heads = static_cast<uint32_t>(head_calc);

    const std::set<std::string> wanted = {
        p + "ple.layers",
        p + "ple.layer_multipliers",
        p + "ple.head_offsets",
        p + "ple.head_vocab_sizes",
    };
    if (!gguf.is_open() || gguf.path().empty()) return false;
    std::map<std::string, std::vector<uint64_t>> arrays;
    if (!read_gguf_u64_arrays(gguf.path(), wanted, &arrays)) return false;
    if (!arrays.empty()) any_ple_meta = true;

    auto layers_it = arrays.find(p + "ple.layers");
    if (layers_it != arrays.end()) {
        if (layers_it->second.empty() || layers_it->second[0] > 0xFFFFFFFFULL) return false;
        cfg.ple_layer = static_cast<uint32_t>(layers_it->second[0]);
    }
    auto mult_it = arrays.find(p + "ple.layer_multipliers");
    auto off_it = arrays.find(p + "ple.head_offsets");
    auto sz_it = arrays.find(p + "ple.head_vocab_sizes");
    if (any_ple_meta) {
        if (layers_it == arrays.end() || mult_it == arrays.end() ||
            off_it == arrays.end() || sz_it == arrays.end()) {
            return false;
        }
    }
    if (mult_it != arrays.end()) {
        if (mult_it->second.size() < cfg.ngram_size) return false;
        cfg.multipliers = mult_it->second;
    }
    if (off_it != arrays.end() || sz_it != arrays.end()) {
        if (off_it == arrays.end() || sz_it == arrays.end() ||
            off_it->second.size() != cfg.n_heads ||
            sz_it->second.size() != cfg.n_heads) {
            return false;
        }
        cfg.head_offsets = off_it->second;
        cfg.head_vocab_sizes = sz_it->second;
    }
    if (!valid_ple_config(cfg)) return false;
    *out = std::move(cfg);
    return true;
}

void Qwen4WeightManifest::close() {
    if (smooth_fd_ >= 0) {
        ::close(smooth_fd_);
        smooth_fd_ = -1;
    }
    engram.close();
    engram_verified = false;
    engram_n_rows = 0;
    engram_tensor_file_off = 0;
    engram_row_bytes = 0;
    engram_ggml_type = 0;
    engram_head_dim = 0;
    cache.close();
    gguf.close();
    layers.clear();
    missing_names.clear();
    missing_tensors = 0;
    resolved_tensors = 0;
    token_embd = TensorRef{};
    output_norm = TensorRef{};
    output = TensorRef{};
    output_hc_norm = TensorRef{};
    output_hc_down = TensorRef{};
    output_hc_up = TensorRef{};
    output_tied = false;
    ple_config = PleConfig{};
}

bool Qwen4WeightManifest::open(const std::string& model_dir_path, std::string* err) {
    close();
    model_dir = model_dir_path;
    gguf_path = join_path(model_dir,
        "AD-Q4_K_M/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf");
    cache_path = gguf_path + ".tiered_v2.n100cache";
    engram_path = join_path(model_dir,
        "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file");

    auto fail = [&](const std::string& msg) {
        if (err != nullptr) *err = msg;
        return false;
    };

    std::string local_err;
    if (!gguf.open(gguf_path, &local_err)) {
        return fail("GGUF open failed: " + local_err);
    }
    if (!cache.open(cache_path, &local_err)) {
        gguf.close();
        return fail("cache open failed: " + local_err);
    }

    const auto& chdr = cache.header();
    const uint64_t smooth_table_bytes =
        static_cast<uint64_t>(TieredV2Cache::kExpectedLayers) * sizeof(SmoothScalesOut);
    if (chdr.smooth_table_off > cache.file_size() ||
        smooth_table_bytes > cache.file_size() - chdr.smooth_table_off) {
        return fail("cache smooth_scales table extends past end of file");
    }
    smooth_fd_ = ::open(cache_path.c_str(), O_RDONLY);
    if (smooth_fd_ < 0) {
        return fail("cannot open cache file for smooth_scales: " + cache_path);
    }

    if (!engram.open(engram_path, &local_err)) {
        return fail("Engram open failed: " + local_err);
    }
    engram_verified = engram.is_open();
    engram_n_rows = engram.n_rows();
    engram_tensor_file_off = engram.tensor_file_off();
    engram_row_bytes = engram.row_bytes();
    engram_ggml_type = engram.ggml_type();
    engram_head_dim = engram.head_dim();

    architecture = "qwen4exp";
    auto arch_it = gguf.kv_strings().find("general.architecture");
    if (arch_it != gguf.kv_strings().end() && !arch_it->second.empty()) {
        architecture = arch_it->second;
    }
    const std::string mp = architecture + ".";

    uint64_t v = 0;
    double d = 0.0;
    uint64_t block_count = 40;
    kv_u64(gguf, mp + "block_count", &block_count);
    uint64_t nextn = 1;
    kv_u64(gguf, mp + "nextn_predict_layers", &nextn);
    const uint64_t trunk_layers = (block_count > nextn) ? (block_count - nextn) : block_count;
    n_layers = trunk_layers > 0 ? static_cast<int>(trunk_layers) : 40;
    if (n_layers != static_cast<int>(TieredV2Cache::kExpectedLayers)) {
        return fail("unexpected trunk layer count: " + std::to_string(n_layers));
    }
    n_experts = static_cast<int>(kv_u64(gguf, mp + "expert_count", &v) ? v : 256ULL);
    top_k = static_cast<int>(kv_u64(gguf, mp + "expert_used_count", &v) ? v : 8ULL);
    hidden_dim = static_cast<int>(kv_u64(gguf, mp + "embedding_length", &v) ? v : 2048ULL);
    auto tok_len = gguf.kv_array_lens().find("tokenizer.ggml.tokens");
    vocab_size = tok_len != gguf.kv_array_lens().end()
                     ? static_cast<int>(tok_len->second)
                     : 248320;
    rms_eps = static_cast<float>(kv_f64(gguf, mp + "attention.layer_norm_rms_epsilon", &d) ? d : 1e-6);
    rope_theta = static_cast<float>(kv_f64(gguf, mp + "rope.freq_base", &d) ? d : 10000000.0);

    hc_mult = static_cast<int>(kv_u64(gguf, mp + "hyper_connection.count", &v) ? v : 4ULL);
    hc_low_rank = static_cast<int>(kv_u64(gguf, mp + "hyper_connection.low_rank", &v) ? v : 256ULL);
    n_heads = static_cast<int>(kv_u64(gguf, mp + "attention.head_count", &v) ? v : 16ULL);
    n_kv_heads = static_cast<int>(kv_u64(gguf, mp + "attention.head_count_kv", &v) ? v : 2ULL);
    attn_head_dim = static_cast<int>(kv_u64(gguf, mp + "attention.key_length", &v) ? v : 256ULL);
    moe_inter = static_cast<int>(kv_u64(gguf, mp + "expert_feed_forward_length", &v) ? v : 512ULL);
    moe_shared_inter = static_cast<int>(kv_u64(gguf, mp + "expert_shared_feed_forward_length", &v) ? v : 512ULL);
    ssm_conv_kernel = static_cast<int>(kv_u64(gguf, mp + "ssm.conv_kernel", &v) ? v : 4ULL);
    ssm_state_size = static_cast<int>(kv_u64(gguf, mp + "ssm.state_size", &v) ? v : 128ULL);
    ssm_group_count = static_cast<int>(kv_u64(gguf, mp + "ssm.group_count", &v) ? v : 16ULL);
    ssm_time_step_rank = static_cast<int>(kv_u64(gguf, mp + "ssm.time_step_rank", &v) ? v : 32ULL);
    ssm_inner_size = static_cast<int>(kv_u64(gguf, mp + "ssm.inner_size", &v) ? v : 4096ULL);
    full_attention_interval = static_cast<int>(kv_u64(gguf, mp + "full_attention_interval", &v) ? v : 4ULL);
    rope_dim = static_cast<int>(kv_u64(gguf, mp + "rope.dimension_count", &v) ? v : 64ULL);
    qsa_index_heads = static_cast<int>(kv_u64(gguf, mp + "attention.indexer.head_count", &v) ? v : 4ULL);
    qsa_index_dim = static_cast<int>(kv_u64(gguf, mp + "attention.indexer.key_length", &v) ? v : 128ULL);
    qsa_top_k = static_cast<int>(kv_u64(gguf, mp + "attention.indexer.top_k", &v) ? v : 2048ULL);
    ple_head_dim = static_cast<int>(kv_u64(gguf, mp + "embedding_length_per_layer_input", &v) ? v : 128ULL);
    nextn_predict_layers = static_cast<int>(nextn);

    if (!read_ple_config(gguf, &ple_config)) {
        return fail("failed to read PLE config from GGUF metadata");
    }

    std::map<std::string, const GgufTensorInfo*> by_name;
    for (const auto& t : gguf.tensors()) {
        by_name.emplace(t.name, &t);
    }

    auto try_resolve = [&](const std::string& name, TensorRef* dst) -> bool {
        auto it = by_name.find(name);
        if (it == by_name.end()) return false;
        const GgufTensorInfo& t = *it->second;
        if (t.byte_size == 0 || t.dims.empty() || gguf.data_offset() > gguf.file_size() ||
            t.offset > gguf.file_size() - gguf.data_offset()) {
            return false;
        }
        const uint64_t abs_off = gguf.data_offset() + t.offset;
        if (t.byte_size > gguf.file_size() - abs_off) return false;
        const uint8_t* ptr = gguf.tensor_data(t);
        if (ptr == nullptr) return false;
        TensorRef ref;
        ref.name = t.name;
        ref.ggml_type = t.ggml_type;
        ref.dims = t.dims;
        ref.abs_offset = abs_off;
        ref.byte_size = t.byte_size;
        ref.ptr = ptr;
        *dst = std::move(ref);
        return true;
    };

    auto require = [&](const std::string& name, TensorRef* dst) -> bool {
        if (try_resolve(name, dst)) {
            ++resolved_tensors;
            return true;
        }
        ++missing_tensors;
        missing_names.push_back(name);
        return false;
    };

    require("token_embd.weight", &token_embd);

    if (try_resolve("output_norm.weight", &output_norm)) {
        ++resolved_tensors;
    } else if (try_resolve("output_hc_norm.weight", &output_norm)) {
        ++resolved_tensors;
        output_hc_norm = output_norm;
    } else {
        ++missing_tensors;
        missing_names.push_back("output_norm.weight|output_hc_norm.weight");
    }

    if (try_resolve("output.weight", &output)) {
        ++resolved_tensors;
    } else if (token_embd.valid()) {
        output = token_embd;
        output_tied = true;
        ++resolved_tensors;
    } else {
        ++missing_tensors;
        missing_names.push_back("output.weight");
    }

    require("output_hc_down.weight", &output_hc_down);
    require("output_hc_up.weight", &output_hc_up);

    layers.assign(static_cast<size_t>(n_layers), LayerWeightManifest{});
    for (int l = 0; l < n_layers; ++l) {
        LayerWeightManifest& L = layers[static_cast<size_t>(l)];
        L.layer = l;
        L.is_full_attn = ((l + 1) % full_attention_interval == 0);
        L.is_ple = (static_cast<uint32_t>(l) == ple_config.ple_layer);
        const std::string p = "blk." + std::to_string(l) + ".";

        require(p + "hc_attn_norm.weight", &L.hc_attn_norm);
        require(p + "hc_ffn_norm.weight", &L.hc_ffn_norm);
        require(p + "hc_attn_down_inject.weight", &L.hc_attn_down_inj);
        require(p + "hc_attn_up.weight", &L.hc_attn_up);
        require(p + "hc_ffn_down_inject.weight", &L.hc_ffn_down_inj);
        require(p + "hc_ffn_up.weight", &L.hc_ffn_up);

        if (L.is_ple) {
            require(p + "ple_key.weight", &L.ple_key);
            require(p + "ple_value.weight", &L.ple_value);
            require(p + "ple_norm_key.weight", &L.ple_norm_key);
            require(p + "ple_norm_query.weight", &L.ple_norm_query);
            require(p + "ple_norm_conv.weight", &L.ple_norm_conv);
            require(p + "ple_conv1d.weight", &L.ple_conv1d);
        }

        if (L.is_full_attn) {
            require(p + "attn_q.weight", &L.attn_q);
            require(p + "attn_k.weight", &L.attn_k);
            require(p + "attn_v.weight", &L.attn_v);
            require(p + "attn_output.weight", &L.attn_o);
            require(p + "attn_q_norm.weight", &L.attn_q_norm);
            require(p + "attn_k_norm.weight", &L.attn_k_norm);
            require(p + "indexer.q_proj.weight", &L.idx_q_proj);
            require(p + "indexer.k_proj.weight", &L.idx_k_proj);
            require(p + "indexer.q_norm.weight", &L.idx_q_norm);
            require(p + "indexer.k_norm.weight", &L.idx_k_norm);
        } else {
            require(p + "attn_qkv_gate.weight", &L.attn_qkv_gate);
            require(p + "ssm_beta_alpha.weight", &L.ssm_ba);
            require(p + "ssm_out.weight", &L.ssm_out);
            require(p + "ssm_conv1d.weight", &L.ssm_conv1d);
            require(p + "ssm_a", &L.ssm_a);
            require(p + "ssm_dt.bias", &L.ssm_dt_bias);
            require(p + "ssm_norm.weight", &L.ssm_norm);
        }

        require(p + "ffn_gate_inp.weight", &L.router);
        require(p + "ffn_gate_inp_shexp.weight", &L.shexp_gate_w);
        require(p + "ffn_gate_shexp.weight", &L.sh_g);
        require(p + "ffn_up_shexp.weight", &L.sh_u);
        require(p + "ffn_down_shexp.weight", &L.sh_d);

        L.dense_cache_off = chdr.dense_off + chdr.dense_layer_off[l];
        L.exp_fmt = cache.exp_fmt(l);
        L.exp_bytes = cache.exp_bytes(l);
        L.exp_layer_off = chdr.layer_exp_off[l];
    }

    if (missing_tensors != 0) {
        std::string msg = "missing " + std::to_string(missing_tensors) +
                          " required tensors; first: " +
                          (missing_names.empty() ? std::string("?") : missing_names.front());
        return fail(msg);
    }
    return true;
}

bool Qwen4WeightManifest::read_smooth_scales(int layer, SmoothScalesOut* out) const {
    if (out == nullptr || smooth_fd_ < 0 || !cache.is_open() ||
        layer < 0 || layer >= n_layers) {
        return false;
    }
    const uint64_t off = cache.header().smooth_table_off +
                         static_cast<uint64_t>(layer) * sizeof(SmoothScalesOut);
    if (off > cache.file_size() || sizeof(SmoothScalesOut) > cache.file_size() - off) {
        return false;
    }
    auto* dst = reinterpret_cast<uint8_t*>(out);
    const size_t total = sizeof(SmoothScalesOut);
    size_t done = 0;
    while (done < total) {
        const ssize_t r = ::pread(smooth_fd_, dst + done, total - done,
                                  static_cast<off_t>(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += static_cast<size_t>(r);
    }
    return true;
}

void Qwen4WeightManifest::summarize(std::FILE* out) const {
    if (out == nullptr) return;

    struct GroupStats {
        uint64_t tensors = 0;
        uint64_t bytes = 0;
    };
    GroupStats dense_cache;
    GroupStats hc;
    GroupStats qsa;
    GroupStats deltanet;
    GroupStats ple;
    GroupStats moe;
    GroupStats embd;

    struct SchemaEntry {
        uint64_t count = 0;
        uint32_t ggml_type = 0;
        std::vector<uint64_t> dims;
        uint64_t bytes = 0;
    };
    std::map<std::string, SchemaEntry> schemas;

    auto add_ref = [&](GroupStats& g, const TensorRef& r) {
        if (!r.valid()) return;
        g.tensors += 1;
        g.bytes += r.byte_size;
        auto& s = schemas[normalize_tensor_name(r.name)];
        s.count += 1;
        s.ggml_type = r.ggml_type;
        s.dims = r.dims;
        s.bytes = r.byte_size;
    };

    add_ref(embd, token_embd);
    add_ref(embd, output_norm);
    if (!(output_tied && output.name == token_embd.name)) {
        add_ref(embd, output);
    }
    add_ref(embd, output_hc_down);
    add_ref(embd, output_hc_up);

    uint64_t cache_experts_bytes = 0;
    for (const auto& L : layers) {
        add_ref(hc, L.hc_attn_norm);
        add_ref(hc, L.hc_ffn_norm);
        add_ref(hc, L.hc_attn_down_inj);
        add_ref(hc, L.hc_attn_up);
        add_ref(hc, L.hc_ffn_down_inj);
        add_ref(hc, L.hc_ffn_up);
        if (L.is_full_attn) {
            add_ref(qsa, L.attn_q);
            add_ref(qsa, L.attn_k);
            add_ref(qsa, L.attn_v);
            add_ref(qsa, L.attn_o);
            add_ref(qsa, L.attn_q_norm);
            add_ref(qsa, L.attn_k_norm);
            add_ref(qsa, L.idx_q_proj);
            add_ref(qsa, L.idx_k_proj);
            add_ref(qsa, L.idx_q_norm);
            add_ref(qsa, L.idx_k_norm);
        } else {
            add_ref(deltanet, L.attn_qkv_gate);
            add_ref(deltanet, L.ssm_ba);
            add_ref(deltanet, L.ssm_out);
            add_ref(deltanet, L.ssm_conv1d);
            add_ref(deltanet, L.ssm_a);
            add_ref(deltanet, L.ssm_dt_bias);
            add_ref(deltanet, L.ssm_norm);
        }
        if (L.is_ple) {
            add_ref(ple, L.ple_key);
            add_ref(ple, L.ple_value);
            add_ref(ple, L.ple_norm_key);
            add_ref(ple, L.ple_norm_query);
            add_ref(ple, L.ple_norm_conv);
            add_ref(ple, L.ple_conv1d);
        }
        add_ref(moe, L.router);
        add_ref(moe, L.shexp_gate_w);
        add_ref(moe, L.sh_g);
        add_ref(moe, L.sh_u);
        add_ref(moe, L.sh_d);
        cache_experts_bytes += L.exp_bytes *
            static_cast<uint64_t>(TieredV2Cache::kExpectedExperts);
    }
    if (cache.is_open() && cache.header().experts_off >= cache.header().dense_off) {
        dense_cache.bytes = cache.header().experts_off - cache.header().dense_off;
    }

    std::fprintf(out, "[weights] model_dir=%s\n", model_dir.c_str());
    std::fprintf(out, "[weights] gguf=%s\n", gguf_path.c_str());
    std::fprintf(out, "[weights] cache=%s\n", cache_path.c_str());
    std::fprintf(out, "[weights] engram=%s (verified=%d type=%s head_dim=%u n_rows=%llu row_bytes=%llu)\n",
                 engram_path.c_str(), engram_verified ? 1 : 0,
                 navisalt::ggml_type_name(engram_ggml_type),
                 engram_head_dim,
                 static_cast<unsigned long long>(engram_n_rows),
                 static_cast<unsigned long long>(engram_row_bytes));
    std::fprintf(out,
                 "[weights] hyperparams: n_layers=%d n_experts=%d top_k=%d hidden_dim=%d "
                 "vocab_size=%d rms_eps=%.9g rope_theta=%.9g\n",
                 n_layers, n_experts, top_k, hidden_dim, vocab_size,
                 static_cast<double>(rms_eps), static_cast<double>(rope_theta));
    std::fprintf(out, "[weights] resolved_tensors=%d missing_tensors=%d\n",
                 resolved_tensors, missing_tensors);

    std::fprintf(out, "[weights] bytes by group:\n");
    auto print_group = [&](const char* name, const GroupStats& g) {
        std::fprintf(out, "  %-20s tensors=%4llu bytes=%llu\n", name,
                     static_cast<unsigned long long>(g.tensors),
                     static_cast<unsigned long long>(g.bytes));
    };
    print_group("dense(cache)", dense_cache);
    print_group("HC", hc);
    print_group("QSA", qsa);
    print_group("DeltaNet", deltanet);
    print_group("PLE", ple);
    print_group("router/shared", moe);
    print_group("embedding/lm_head", embd);
    std::fprintf(out, "  %-20s tensors=%4llu bytes=%llu\n", "cache experts",
                 static_cast<unsigned long long>(
                     static_cast<uint64_t>(n_layers) *
                     static_cast<uint64_t>(TieredV2Cache::kExpectedExperts)),
                 static_cast<unsigned long long>(cache_experts_bytes));

    std::fprintf(out, "[weights] tensor schemas (normalized blk.N):\n");
    std::fprintf(out, "  %-42s %5s %-8s %-20s %s\n",
                 "tensor", "count", "type", "dims", "bytes");
    for (const auto& kv : schemas) {
        const SchemaEntry& s = kv.second;
        const std::string dims = format_dims(s.dims);
        std::fprintf(out, "  %-42s %5llu %-8s %-20s %llu\n",
                     kv.first.c_str(),
                     static_cast<unsigned long long>(s.count),
                     navisalt::ggml_type_name(s.ggml_type),
                     dims.c_str(),
                     static_cast<unsigned long long>(s.bytes));
    }

    std::fprintf(out,
                 "[weights] ple_config: layer=%u ngram=%u heads_per_ngram=%u n_heads=%u "
                 "head_dim=%u conv_kernel=%u eos=%d\n",
                 ple_config.ple_layer, ple_config.ngram_size,
                 ple_config.heads_per_ngram, ple_config.n_heads,
                 ple_config.head_dim, ple_config.conv_kernel,
                 ple_config.eos_token_id);
    std::fprintf(out, "[weights] ple_config multipliers=[");
    for (size_t i = 0; i < ple_config.multipliers.size(); ++i) {
        std::fprintf(out, "%s%llu", i ? "," : "",
                     static_cast<unsigned long long>(ple_config.multipliers[i]));
    }
    std::fprintf(out, "] head_offsets=%zu head_vocab_sizes=%zu\n",
                 ple_config.head_offsets.size(), ple_config.head_vocab_sizes.size());

    if (!missing_names.empty()) {
        std::fprintf(out, "[weights] missing names (first %zu of %zu):\n",
                     std::min<size_t>(missing_names.size(), 32), missing_names.size());
        for (size_t i = 0; i < std::min<size_t>(missing_names.size(), 32); ++i) {
            std::fprintf(out, "  %s\n", missing_names[i].c_str());
        }
    }
}

} // namespace navisalt::qwen4
