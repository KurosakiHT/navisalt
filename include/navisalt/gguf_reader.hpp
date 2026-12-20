#ifndef NAVISALT_GGUF_READER_HPP
#define NAVISALT_GGUF_READER_HPP

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace navisalt {

enum class GgmlType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
    MXFP4 = 39
};

struct GgufTensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t ggml_type = 0;
    uint64_t offset = 0;
    uint64_t byte_size = 0;
};

struct GgufQuantBreakdown {
    uint32_t ggml_type = 0;
    std::string type_name;
    uint64_t tensor_count = 0;
    uint64_t total_bytes = 0;
};

struct GgufModelSummary {
    std::string path;
    uint32_t version = 0;
    uint64_t file_size_bytes = 0;
    uint64_t alignment = 32;
    uint64_t data_offset = 0;
    uint64_t tensor_count = 0;
    uint64_t metadata_kv_count = 0;
    std::string architecture;
    std::string model_name;
    uint64_t layer_count = 0;
    uint64_t expert_count = 0;
    uint64_t experts_used_count = 0;
    uint64_t hidden_dim = 0;
    uint64_t context_length = 0;
    uint64_t vocab_size = 0;
    uint64_t total_tensor_bytes = 0;
    uint64_t expert_tensor_bytes = 0;
    std::vector<GgufQuantBreakdown> quant_breakdown;
};

const char* ggml_type_name(uint32_t type);
uint64_t ggml_tensor_nbytes(uint32_t type, const std::vector<uint64_t>& dims);

class GgufReader {
public:
    GgufReader() = default;
    ~GgufReader();

    GgufReader(const GgufReader&) = delete;
    GgufReader& operator=(const GgufReader&) = delete;

    bool open(const std::string& path, std::string* err = nullptr);
    void close();
    bool is_open() const { return data_ != nullptr; }

    uint32_t version() const { return version_; }
    uint64_t file_size() const { return file_size_; }
    uint64_t alignment() const { return alignment_; }
    uint64_t data_offset() const { return data_offset_; }
    const std::string& path() const { return path_; }

    const std::vector<GgufTensorInfo>& tensors() const { return tensors_; }
    const std::map<std::string, std::string>& kv_strings() const { return kv_strings_; }
    const std::map<std::string, uint64_t>& kv_u64() const { return kv_u64_; }
    const std::map<std::string, int64_t>& kv_i64() const { return kv_i64_; }
    const std::map<std::string, double>& kv_f64() const { return kv_f64_; }
    const std::map<std::string, bool>& kv_bool() const { return kv_bool_; }
    const std::map<std::string, uint64_t>& kv_array_lens() const { return kv_array_lens_; }

    const uint8_t* tensor_data(const GgufTensorInfo& t) const;
    GgufModelSummary summarize() const;

private:
    std::string path_;
    int fd_ = -1;
    const uint8_t* data_ = nullptr;
    size_t file_size_ = 0;

    uint32_t version_ = 0;
    uint64_t alignment_ = 32;
    uint64_t data_offset_ = 0;
    uint64_t tensor_count_ = 0;
    uint64_t metadata_kv_count_ = 0;

    std::map<std::string, std::string> kv_strings_;
    std::map<std::string, uint64_t> kv_u64_;
    std::map<std::string, int64_t> kv_i64_;
    std::map<std::string, double> kv_f64_;
    std::map<std::string, bool> kv_bool_;
    std::map<std::string, uint64_t> kv_array_lens_;
    std::vector<GgufTensorInfo> tensors_;
};

} // namespace navisalt

#endif // NAVISALT_GGUF_READER_HPP
