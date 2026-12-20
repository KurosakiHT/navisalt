#include "navisalt/gguf_reader.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <map>

namespace navisalt {

namespace {

constexpr uint32_t kGgufMagic = 0x46554747u; // "GGUF" little-endian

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

struct Cursor {
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t pos = 0;

    bool has(size_t n) const {
        return pos <= size && n <= size - pos;
    }

    template <typename T>
    bool read_pod(T* out) {
        if (!has(sizeof(T))) {
            return false;
        }
        std::memcpy(out, data + pos, sizeof(T));
        pos += sizeof(T);
        return true;
    }

    bool read_string(std::string* out) {
        uint64_t len = 0;
        if (!read_pod(&len)) {
            return false;
        }
        if (!has(static_cast<size_t>(len))) {
            return false;
        }
        if (out) {
            out->assign(reinterpret_cast<const char*>(data + pos), static_cast<size_t>(len));
        }
        pos += static_cast<size_t>(len);
        return true;
    }

    bool skip(size_t n) {
        if (!has(n)) {
            return false;
        }
        pos += n;
        return true;
    }
};

bool skip_gguf_value(Cursor& c, uint32_t vtype, uint64_t* out_array_len = nullptr, int depth = 0) {
    if (depth > 8) {
        return false;
    }
    switch (vtype) {
        case GGUF_TYPE_UINT8:
        case GGUF_TYPE_INT8:
        case GGUF_TYPE_BOOL:
            return c.skip(1);
        case GGUF_TYPE_UINT16:
        case GGUF_TYPE_INT16:
            return c.skip(2);
        case GGUF_TYPE_UINT32:
        case GGUF_TYPE_INT32:
        case GGUF_TYPE_FLOAT32:
            return c.skip(4);
        case GGUF_TYPE_UINT64:
        case GGUF_TYPE_INT64:
        case GGUF_TYPE_FLOAT64:
            return c.skip(8);
        case GGUF_TYPE_STRING:
            return c.read_string(nullptr);
        case GGUF_TYPE_ARRAY: {
            uint32_t elem_type = 0;
            uint64_t count = 0;
            if (!c.read_pod(&elem_type) || !c.read_pod(&count)) {
                return false;
            }
            if (out_array_len) {
                *out_array_len = count;
            }
            // Fast-path fixed-size scalar arrays.
            size_t fixed_sz = 0;
            switch (elem_type) {
                case GGUF_TYPE_UINT8:
                case GGUF_TYPE_INT8:
                case GGUF_TYPE_BOOL:
                    fixed_sz = 1;
                    break;
                case GGUF_TYPE_UINT16:
                case GGUF_TYPE_INT16:
                    fixed_sz = 2;
                    break;
                case GGUF_TYPE_UINT32:
                case GGUF_TYPE_INT32:
                case GGUF_TYPE_FLOAT32:
                    fixed_sz = 4;
                    break;
                case GGUF_TYPE_UINT64:
                case GGUF_TYPE_INT64:
                case GGUF_TYPE_FLOAT64:
                    fixed_sz = 8;
                    break;
                default:
                    fixed_sz = 0;
                    break;
            }
            if (fixed_sz > 0) {
                if (count > (c.size - c.pos) / fixed_sz) {
                    return false;
                }
                return c.skip(static_cast<size_t>(count) * fixed_sz);
            }
            for (uint64_t i = 0; i < count; ++i) {
                if (!skip_gguf_value(c, elem_type, nullptr, depth + 1)) {
                    return false;
                }
            }
            return true;
        }
        default:
            return false;
    }
}

struct BlockLayout {
    uint64_t block_elems;
    uint64_t block_bytes;
};

BlockLayout ggml_block_layout(uint32_t type) {
    switch (static_cast<GgmlType>(type)) {
        case GgmlType::F32: return {1, 4};
        case GgmlType::F16: return {1, 2};
        case GgmlType::BF16: return {1, 2};
        case GgmlType::I8: return {1, 1};
        case GgmlType::I16: return {1, 2};
        case GgmlType::I32: return {1, 4};
        case GgmlType::I64: return {1, 8};
        case GgmlType::F64: return {1, 8};
        case GgmlType::Q4_0: return {32, 18};
        case GgmlType::Q4_1: return {32, 20};
        case GgmlType::Q5_0: return {32, 22};
        case GgmlType::Q5_1: return {32, 24};
        case GgmlType::Q8_0: return {32, 34};
        case GgmlType::Q8_1: return {32, 36};
        case GgmlType::Q2_K: return {256, 84};
        case GgmlType::Q3_K: return {256, 110};
        case GgmlType::Q4_K: return {256, 144};
        case GgmlType::Q5_K: return {256, 176};
        case GgmlType::Q6_K: return {256, 210};
        case GgmlType::Q8_K: return {256, 292};
        case GgmlType::IQ2_XXS: return {256, 66};
        case GgmlType::IQ2_XS: return {256, 74};
        case GgmlType::IQ3_XXS: return {256, 98};
        case GgmlType::IQ1_S: return {256, 50};
        case GgmlType::IQ4_NL: return {32, 18};
        case GgmlType::IQ3_S: return {256, 110};
        case GgmlType::IQ2_S: return {256, 82};
        case GgmlType::IQ4_XS: return {256, 136};
        case GgmlType::IQ1_M: return {256, 56};
        case GgmlType::TQ1_0: return {256, 54};
        case GgmlType::TQ2_0: return {256, 66};
        case GgmlType::MXFP4: return {32, 17};
    }
    return {1, 0};
}

bool align_up_checked(uint64_t value, uint64_t align, uint64_t* out) {
    if (out == nullptr || align == 0 || (align & (align - 1)) != 0) {
        return false;
    }
    const uint64_t rem = value % align;
    if (rem == 0) {
        *out = value;
        return true;
    }
    const uint64_t delta = align - rem;
    if (value > UINT64_MAX - delta) {
        return false;
    }
    *out = value + delta;
    return true;
}

bool tensor_nbytes_checked(uint32_t type, const std::vector<uint64_t>& dims, uint64_t* out) {
    if (out == nullptr) {
        return false;
    }
    *out = 0;
    if (dims.empty()) {
        return true;
    }
    const BlockLayout layout = ggml_block_layout(type);
    if (layout.block_bytes == 0 || layout.block_elems == 0) {
        return false;
    }
    uint64_t row_count = 1;
    for (size_t i = 1; i < dims.size(); ++i) {
        if (dims[i] == 0) {
            return true;
        }
        if (row_count > UINT64_MAX / dims[i]) {
            return false;
        }
        row_count *= dims[i];
    }
    const uint64_t row_elems = dims[0];
    if (row_elems == 0) {
        return true;
    }
    const uint64_t blocks_per_row = row_elems / layout.block_elems +
                                    (row_elems % layout.block_elems != 0 ? 1 : 0);
    if (blocks_per_row > UINT64_MAX / layout.block_bytes) {
        return false;
    }
    const uint64_t row_bytes = blocks_per_row * layout.block_bytes;
    if (row_count > UINT64_MAX / row_bytes) {
        return false;
    }
    *out = row_count * row_bytes;
    return true;
}

bool is_expert_tensor_name(const std::string& name) {
    return name.find("_exps") != std::string::npos ||
           name.find("experts") != std::string::npos;
}

} // namespace

const char* ggml_type_name(uint32_t type) {
    switch (static_cast<GgmlType>(type)) {
        case GgmlType::F32: return "F32";
        case GgmlType::F16: return "F16";
        case GgmlType::Q4_0: return "Q4_0";
        case GgmlType::Q4_1: return "Q4_1";
        case GgmlType::Q5_0: return "Q5_0";
        case GgmlType::Q5_1: return "Q5_1";
        case GgmlType::Q8_0: return "Q8_0";
        case GgmlType::Q8_1: return "Q8_1";
        case GgmlType::Q2_K: return "Q2_K";
        case GgmlType::Q3_K: return "Q3_K";
        case GgmlType::Q4_K: return "Q4_K";
        case GgmlType::Q5_K: return "Q5_K";
        case GgmlType::Q6_K: return "Q6_K";
        case GgmlType::Q8_K: return "Q8_K";
        case GgmlType::IQ2_XXS: return "IQ2_XXS";
        case GgmlType::IQ2_XS: return "IQ2_XS";
        case GgmlType::IQ3_XXS: return "IQ3_XXS";
        case GgmlType::IQ1_S: return "IQ1_S";
        case GgmlType::IQ4_NL: return "IQ4_NL";
        case GgmlType::IQ3_S: return "IQ3_S";
        case GgmlType::IQ2_S: return "IQ2_S";
        case GgmlType::IQ4_XS: return "IQ4_XS";
        case GgmlType::I8: return "I8";
        case GgmlType::I16: return "I16";
        case GgmlType::I32: return "I32";
        case GgmlType::I64: return "I64";
        case GgmlType::F64: return "F64";
        case GgmlType::IQ1_M: return "IQ1_M";
        case GgmlType::BF16: return "BF16";
        case GgmlType::TQ1_0: return "TQ1_0";
        case GgmlType::TQ2_0: return "TQ2_0";
        case GgmlType::MXFP4: return "MXFP4";
    }
    return "UNKNOWN";
}

uint64_t ggml_tensor_nbytes(uint32_t type, const std::vector<uint64_t>& dims) {
    uint64_t bytes = 0;
    return tensor_nbytes_checked(type, dims, &bytes) ? bytes : 0;
}

GgufReader::~GgufReader() {
    close();
}

void GgufReader::close() {
    if (data_ && file_size_ > 0) {
        munmap(const_cast<uint8_t*>(data_), file_size_);
    }
    data_ = nullptr;
    file_size_ = 0;
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    version_ = 0;
    alignment_ = 32;
    data_offset_ = 0;
    tensor_count_ = 0;
    metadata_kv_count_ = 0;
    kv_strings_.clear();
    kv_u64_.clear();
    kv_i64_.clear();
    kv_f64_.clear();
    kv_bool_.clear();
    kv_array_lens_.clear();
    tensors_.clear();
}

bool GgufReader::open(const std::string& path, std::string* err) {
    close();
    path_ = path;

    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        if (err) {
            *err = "failed to open GGUF file: " + path;
        }
        return false;
    }

    struct stat st{};
    if (fstat(fd_, &st) != 0 || st.st_size < 24) {
        if (err) {
            *err = "invalid or truncated GGUF file: " + path;
        }
        close();
        return false;
    }
    file_size_ = static_cast<size_t>(st.st_size);

    void* mapped = mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mapped == MAP_FAILED) {
        if (err) {
            *err = "mmap failed for GGUF file: " + path;
        }
        close();
        return false;
    }
    data_ = static_cast<const uint8_t*>(mapped);

    // Advise sequential read only for header area; avoid faulting huge model weights.
    const size_t hint_bytes = std::min<size_t>(file_size_, 64u * 1024u * 1024u);
    (void)madvise(const_cast<uint8_t*>(data_), hint_bytes, MADV_RANDOM);

    Cursor cur{data_, file_size_, 0};
    uint32_t magic = 0;
    if (!cur.read_pod(&magic) || magic != kGgufMagic) {
        if (err) {
            *err = "invalid GGUF magic in " + path;
        }
        close();
        return false;
    }

    if (!cur.read_pod(&version_) || (version_ != 2 && version_ != 3)) {
        if (err) {
            *err = "unsupported GGUF version: " + std::to_string(version_);
        }
        close();
        return false;
    }

    if (!cur.read_pod(&tensor_count_) || !cur.read_pod(&metadata_kv_count_)) {
        if (err) {
            *err = "truncated GGUF header in " + path;
        }
        close();
        return false;
    }

    for (uint64_t i = 0; i < metadata_kv_count_; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!cur.read_string(&key) || !cur.read_pod(&vtype)) {
            if (err) {
                *err = "failed reading GGUF metadata key at index " + std::to_string(i);
            }
            close();
            return false;
        }

        switch (vtype) {
            case GGUF_TYPE_UINT8: {
                uint8_t v = 0;
                if (!cur.read_pod(&v)) { close(); return false; }
                kv_u64_[key] = v;
                break;
            }
            case GGUF_TYPE_INT8: {
                int8_t v = 0;
                if (!cur.read_pod(&v)) { close(); return false; }
                kv_i64_[key] = v;
                break;
            }
            case GGUF_TYPE_UINT16: {
                uint16_t v = 0;
                if (!cur.read_pod(&v)) { close(); return false; }
                kv_u64_[key] = v;
                break;
            }
            case GGUF_TYPE_INT16: {
                int16_t v = 0;
                if (!cur.read_pod(&v)) { close(); return false; }
                kv_i64_[key] = v;
                break;
            }
            case GGUF_TYPE_UINT32: {
                uint32_t v = 0;
                if (!cur.read_pod(&v)) { close(); return false; }
                kv_u64_[key] = v;
                break;
            }
            case GGUF_TYPE_INT32: {
                int32_t v = 0;
                if (!cur.read_pod(&v)) { close(); return false; }
                kv_i64_[key] = v;
                break;
            }
            case GGUF_TYPE_FLOAT32: {
                float v = 0.0f;
                if (!cur.read_pod(&v)) { close(); return false; }
                kv_f64_[key] = static_cast<double>(v);
                break;
            }
            case GGUF_TYPE_BOOL: {
                uint8_t v = 0;
                if (!cur.read_pod(&v)) { close(); return false; }
                kv_bool_[key] = (v != 0);
                break;
            }
            case GGUF_TYPE_STRING: {
                std::string v;
                if (!cur.read_string(&v)) { close(); return false; }
                kv_strings_[key] = std::move(v);
                break;
            }
            case GGUF_TYPE_UINT64: {
                uint64_t v = 0;
                if (!cur.read_pod(&v)) { close(); return false; }
                kv_u64_[key] = v;
                break;
            }
            case GGUF_TYPE_INT64: {
                int64_t v = 0;
                if (!cur.read_pod(&v)) { close(); return false; }
                kv_i64_[key] = v;
                break;
            }
            case GGUF_TYPE_FLOAT64: {
                double v = 0.0;
                if (!cur.read_pod(&v)) { close(); return false; }
                kv_f64_[key] = v;
                break;
            }
            case GGUF_TYPE_ARRAY: {
                uint64_t arr_len = 0;
                if (!skip_gguf_value(cur, vtype, &arr_len)) {
                    if (err) {
                        *err = "failed skipping GGUF array value for key: " + key;
                    }
                    close();
                    return false;
                }
                kv_array_lens_[key] = arr_len;
                break;
            }
            default:
                if (err) {
                    *err = "unknown GGUF value type " + std::to_string(vtype) + " for key: " + key;
                }
                close();
                return false;
        }
    }

    auto align_it = kv_u64_.find("general.alignment");
    auto align_i_it = kv_i64_.find("general.alignment");
    const bool align_wrong_type =
        kv_strings_.find("general.alignment") != kv_strings_.end() ||
        kv_f64_.find("general.alignment") != kv_f64_.end() ||
        kv_bool_.find("general.alignment") != kv_bool_.end() ||
        kv_array_lens_.find("general.alignment") != kv_array_lens_.end();
    if (align_it != kv_u64_.end() || align_i_it != kv_i64_.end() || align_wrong_type) {
        uint64_t align_value = 0;
        if (align_it != kv_u64_.end()) {
            align_value = align_it->second;
        } else if (align_i_it != kv_i64_.end() && align_i_it->second > 0) {
            align_value = static_cast<uint64_t>(align_i_it->second);
        }
        if (align_wrong_type || align_value == 0 ||
            (align_value & (align_value - 1)) != 0) {
            if (err) {
                *err = "invalid GGUF general.alignment: " + std::to_string(align_value);
            }
            close();
            return false;
        }
        alignment_ = align_value;
    }

    tensors_.reserve(static_cast<size_t>(std::min<uint64_t>(tensor_count_, 1u << 20)));
    for (uint64_t i = 0; i < tensor_count_; ++i) {
        GgufTensorInfo info;
        uint32_t n_dims = 0;
        if (!cur.read_string(&info.name) || !cur.read_pod(&n_dims) || n_dims > 8) {
            if (err) {
                *err = "failed reading GGUF tensor descriptor at index " + std::to_string(i);
            }
            close();
            return false;
        }
        info.dims.resize(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) {
            if (!cur.read_pod(&info.dims[d])) {
                if (err) {
                    *err = "failed reading GGUF tensor dims for " + info.name;
                }
                close();
                return false;
            }
        }
        if (!cur.read_pod(&info.ggml_type) || !cur.read_pod(&info.offset)) {
            if (err) {
                *err = "failed reading GGUF tensor type/offset for " + info.name;
            }
            close();
            return false;
        }
        if (!tensor_nbytes_checked(info.ggml_type, info.dims, &info.byte_size)) {
            if (err) {
                *err = "invalid or overflowing GGUF tensor size for " + info.name;
            }
            close();
            return false;
        }
        tensors_.push_back(std::move(info));
    }

    if (!align_up_checked(cur.pos, alignment_, &data_offset_)) {
        if (err) {
            *err = "invalid GGUF data offset alignment";
        }
        close();
        return false;
    }
    for (const GgufTensorInfo& t : tensors_) {
        if (t.offset > UINT64_MAX - data_offset_) {
            if (err) {
                *err = "GGUF tensor offset overflow for " + t.name;
            }
            close();
            return false;
        }
        const uint64_t abs_off = data_offset_ + t.offset;
        if (abs_off > file_size_ || t.byte_size > file_size_ - abs_off) {
            if (err) {
                *err = "GGUF tensor extends past end of file: " + t.name;
            }
            close();
            return false;
        }
    }
    return true;
}

const uint8_t* GgufReader::tensor_data(const GgufTensorInfo& t) const {
    if (!data_) {
        return nullptr;
    }
    if (t.offset > UINT64_MAX - data_offset_) {
        return nullptr;
    }
    const uint64_t abs_off = data_offset_ + t.offset;
    if (abs_off > file_size_ || t.byte_size > file_size_ - abs_off) {
        return nullptr;
    }
    return data_ + abs_off;
}

GgufModelSummary GgufReader::summarize() const {
    GgufModelSummary s;
    s.path = path_;
    s.version = version_;
    s.file_size_bytes = file_size_;
    s.alignment = alignment_;
    s.data_offset = data_offset_;
    s.tensor_count = tensor_count_;
    s.metadata_kv_count = metadata_kv_count_;

    auto str_or = [&](const std::string& k) -> std::string {
        auto it = kv_strings_.find(k);
        return it == kv_strings_.end() ? std::string{} : it->second;
    };
    auto u64_or = [&](const std::string& k) -> uint64_t {
        auto it = kv_u64_.find(k);
        if (it != kv_u64_.end()) {
            return it->second;
        }
        auto it_i = kv_i64_.find(k);
        if (it_i != kv_i64_.end() && it_i->second > 0) {
            return static_cast<uint64_t>(it_i->second);
        }
        return 0;
    };

    s.architecture = str_or("general.architecture");
    s.model_name = str_or("general.name");

    const std::string prefix = s.architecture.empty() ? std::string{} : (s.architecture + ".");
    if (!prefix.empty()) {
        s.layer_count = u64_or(prefix + "block_count");
        s.expert_count = u64_or(prefix + "expert_count");
        s.experts_used_count = u64_or(prefix + "expert_used_count");
        s.hidden_dim = u64_or(prefix + "embedding_length");
        s.context_length = u64_or(prefix + "context_length");
    }
    auto tok_it = kv_array_lens_.find("tokenizer.ggml.tokens");
    if (tok_it != kv_array_lens_.end()) {
        s.vocab_size = tok_it->second;
    }

    std::map<uint32_t, GgufQuantBreakdown> by_type;
    for (const auto& t : tensors_) {
        s.total_tensor_bytes += t.byte_size;
        if (is_expert_tensor_name(t.name)) {
            s.expert_tensor_bytes += t.byte_size;
        }
        auto& b = by_type[t.ggml_type];
        b.ggml_type = t.ggml_type;
        b.type_name = ggml_type_name(t.ggml_type);
        b.tensor_count += 1;
        b.total_bytes += t.byte_size;
    }
    for (auto& kv : by_type) {
        s.quant_breakdown.push_back(std::move(kv.second));
    }
    std::sort(s.quant_breakdown.begin(), s.quant_breakdown.end(),
              [](const GgufQuantBreakdown& a, const GgufQuantBreakdown& b) {
                  return a.total_bytes > b.total_bytes;
              });
    return s;
}

} // namespace navisalt
