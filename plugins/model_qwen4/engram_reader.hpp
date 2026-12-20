#ifndef NAVISALT_MODEL_QWEN4_ENGRAM_READER_HPP
#define NAVISALT_MODEL_QWEN4_ENGRAM_READER_HPP

#include "navisalt/gguf_reader.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <omp.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace navisalt::qwen4 {

struct PleConfig {
    uint32_t ple_layer = 0;
    uint32_t ngram_size = 3;
    uint32_t heads_per_ngram = 8;
    uint32_t n_heads = 16;
    uint32_t head_dim = 128;
    uint32_t conv_kernel = 4;
    int32_t eos_token_id = 0;
    std::vector<uint64_t> multipliers;
    std::vector<uint64_t> head_offsets;
    std::vector<uint64_t> head_vocab_sizes;
};

inline bool valid_ple_config(const PleConfig& cfg) noexcept {
    if (cfg.ngram_size < 2 || cfg.ngram_size > 16) return false;
    if (cfg.heads_per_ngram == 0) return false;
    if (cfg.n_heads == 0 || cfg.n_heads > 16) return false;
    const uint64_t expected_heads =
        static_cast<uint64_t>(cfg.ngram_size - 1) * static_cast<uint64_t>(cfg.heads_per_ngram);
    if (expected_heads != static_cast<uint64_t>(cfg.n_heads)) return false;
    if (cfg.multipliers.size() < static_cast<size_t>(cfg.ngram_size)) return false;
    if (cfg.head_offsets.size() != static_cast<size_t>(cfg.n_heads)) return false;
    if (cfg.head_vocab_sizes.size() != static_cast<size_t>(cfg.n_heads)) return false;
    for (const uint64_t vocab : cfg.head_vocab_sizes) {
        if (vocab == 0) return false;
    }
    return true;
}

// Matches qwen4_ple_hash_rows: whole previous-context window resets to EOS after
// an EOS token or before the start of the sequence.
inline bool ple_hash_rows(const PleConfig& cfg,
                          const int32_t* token_history,
                          int cur_pos,
                          int32_t* out_rows) noexcept {
    if (token_history == nullptr || out_rows == nullptr || cur_pos < 0 ||
        !valid_ple_config(cfg)) {
        return false;
    }
    const int n_gram = static_cast<int>(cfg.ngram_size);
    const int per_gram = static_cast<int>(cfg.heads_per_ngram);
    const int64_t eos = static_cast<int64_t>(cfg.eos_token_id);

    int64_t ctx[16]{};
    ctx[0] = static_cast<int64_t>(token_history[cur_pos]);
    bool cut = false;
    for (int s = 1; s < n_gram; ++s) {
        const int p = cur_pos - s;
        const int32_t t = (cut || p < 0) ? -1 : token_history[p];
        cut = cut || (t < 0) || (static_cast<int64_t>(t) == eos);
        ctx[s] = cut ? eos : static_cast<int64_t>(t);
    }

    for (int n = 2; n <= n_gram; ++n) {
        uint64_t mixed = static_cast<uint64_t>(ctx[0]) * cfg.multipliers[0];
        for (int j = 1; j < n; ++j) {
            mixed ^= static_cast<uint64_t>(ctx[j]) * cfg.multipliers[static_cast<size_t>(j)];
        }
        const int base = (n - 2) * per_gram;
        for (int g = 0; g < per_gram; ++g) {
            const int hi = base + g;
            const uint64_t row = (mixed % cfg.head_vocab_sizes[static_cast<size_t>(hi)]) +
                                 cfg.head_offsets[static_cast<size_t>(hi)];
            out_rows[hi] = static_cast<int32_t>(row);
        }
    }
    return true;
}

namespace detail {

inline float half_to_float(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    const uint32_t exp = static_cast<uint32_t>((h >> 10) & 0x1FU);
    uint32_t mant = static_cast<uint32_t>(h & 0x3FFU);
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e = 1;
            while ((mant & 0x400U) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3FFU;
            const uint32_t fexp = static_cast<uint32_t>(e + 112);
            bits = sign | (fexp << 23) | (mant << 13);
        }
    } else if (exp == 31U) {
        bits = sign | 0x7F800000U | (mant << 13);
    } else {
        bits = sign | ((exp + 112U) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float bf16_to_float(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

} // namespace detail

class EngramReader {
public:
    static constexpr size_t kSectorSize = 4096;

    EngramReader() = default;
    ~EngramReader() { close(); }
    EngramReader(const EngramReader&) = delete;
    EngramReader& operator=(const EngramReader&) = delete;

    bool open(const std::string& path, std::string* err = nullptr) {
        close();
        navisalt::GgufReader meta;
        std::string meta_err;
        if (!meta.open(path, &meta_err)) {
            return fail(err, "cannot open Engram GGUF: " + meta_err);
        }

        const navisalt::GgufTensorInfo* chosen = nullptr;
        for (const auto& t : meta.tensors()) {
            if (t.name == "per_layer_token_embd.weight") {
                chosen = &t;
                break;
            }
        }
        if (chosen == nullptr) {
            constexpr uint64_t kLargeTensorBytes = 1ULL << 20;
            for (const auto& t : meta.tensors()) {
                if (t.ggml_type == static_cast<uint32_t>(navisalt::GgmlType::Q8_0) &&
                    t.byte_size >= kLargeTensorBytes && !t.dims.empty()) {
                    chosen = &t;
                    break;
                }
            }
        }
        if (chosen == nullptr) {
            for (const auto& t : meta.tensors()) {
                if (t.ggml_type == static_cast<uint32_t>(navisalt::GgmlType::Q8_0) && !t.dims.empty()) {
                    chosen = &t;
                    break;
                }
            }
        }
        if (chosen == nullptr) {
            meta.close();
            return fail(err, "no Q8_0 Engram tensor found in " + path);
        }

        const navisalt::GgufTensorInfo info = *chosen;
        if (info.dims.empty() || info.dims[0] == 0) {
            meta.close();
            return fail(err, "Engram tensor has invalid dimensions");
        }
        const uint64_t row_bytes64 = navisalt::ggml_tensor_nbytes(info.ggml_type, {info.dims[0]});
        if (row_bytes64 == 0 || row_bytes64 > (1ULL << 20)) {
            meta.close();
            return fail(err, "unsupported Engram tensor type or row size");
        }
        uint64_t n_rows = 1;
        for (size_t i = 1; i < info.dims.size(); ++i) {
            if (info.dims[i] != 0 && n_rows > UINT64_MAX / info.dims[i]) {
                meta.close();
                return fail(err, "Engram tensor row count overflow");
            }
            n_rows *= info.dims[i];
        }
        const uint64_t abs_off = meta.data_offset() + info.offset;
        if (abs_off > meta.file_size() || info.byte_size > meta.file_size() - abs_off) {
            meta.close();
            return fail(err, "Engram tensor extends past end of file");
        }

        float scale = 1.0f;
        for (const auto& t : meta.tensors()) {
            if (t.name == "per_layer_token_embd.scale" && t.byte_size >= sizeof(float)) {
                const uint8_t* sp = meta.tensor_data(t);
                if (sp != nullptr) {
                    float v = 1.0f;
                    std::memcpy(&v, sp, sizeof(v));
                    if (std::isfinite(v) && v != 0.0f) scale = v;
                }
                break;
            }
        }

        tensor_file_off_ = abs_off;
        file_size_ = meta.file_size();
        ggml_type_ = info.ggml_type;
        head_dim_ = static_cast<uint32_t>(info.dims[0]);
        row_bytes_ = static_cast<size_t>(row_bytes64);
        n_rows_ = n_rows;
        tensor_scale_ = scale;
        tensor_name_ = info.name;

        // Close/unmap metadata mapping immediately so the 20 GB file adds zero RSS.
        meta.close();

        if (ggml_type_ == static_cast<uint32_t>(navisalt::GgmlType::Q8_0) && (head_dim_ % 32U) != 0) {
            return fail(err, "Q8_0 Engram head_dim must be a multiple of 32");
        }

        int fd = -1;
#ifdef O_DIRECT
        fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
#endif
        if (fd < 0) {
            fd = ::open(path.c_str(), O_RDONLY);
        }
        if (fd < 0) {
            return fail(err, "cannot open Engram data fd: " + path);
        }
        direct_fd_ = fd;
        direct_io_ = false;
#ifdef O_DIRECT
        {
            const int flags = ::fcntl(direct_fd_, F_GETFL);
            direct_io_ = (flags >= 0) && ((flags & O_DIRECT) != 0);
        }
#endif

        const size_t bounce_size = ((kSectorSize + row_bytes_ + kSectorSize - 1) / kSectorSize) * kSectorSize;
        void* buf = nullptr;
        if (::posix_memalign(&buf, kSectorSize, bounce_size) != 0 || buf == nullptr) {
            close();
            return fail(err, "failed to allocate aligned Engram bounce buffer");
        }
        bounce_ = static_cast<uint8_t*>(buf);
        bounce_size_ = bounce_size;
        return true;
    }

    void close() {
        if (direct_fd_ >= 0) {
            ::close(direct_fd_);
            direct_fd_ = -1;
        }
        if (bounce_ != nullptr) {
            std::free(bounce_);
            bounce_ = nullptr;
        }
        for (uint8_t* p : scratch_) std::free(p);
        scratch_.clear();
        bounce_size_ = 0;
        tensor_file_off_ = 0;
        file_size_ = 0;
        ggml_type_ = static_cast<uint32_t>(navisalt::GgmlType::Q8_0);
        head_dim_ = 0;
        row_bytes_ = 0;
        n_rows_ = 0;
        tensor_scale_ = 1.0f;
        direct_io_ = false;
        tensor_name_.clear();
    }

    bool is_open() const { return direct_fd_ >= 0 && bounce_ != nullptr; }
    bool direct_io() const { return direct_io_; }
    uint32_t ggml_type() const { return ggml_type_; }
    uint32_t head_dim() const { return head_dim_; }
    size_t row_bytes() const { return row_bytes_; }
    uint64_t n_rows() const { return n_rows_; }
    uint64_t tensor_file_off() const { return tensor_file_off_; }
    float tensor_scale() const { return tensor_scale_; }
    const std::string& tensor_name() const { return tensor_name_; }

    bool gather_rows_f32(const int32_t* rows, int n_heads, float* out_f32) const {
        if (!is_open() || rows == nullptr || out_f32 == nullptr || n_heads < 0) return false;
        for (int h = 0; h < n_heads; ++h) {
            float* dst = out_f32 + static_cast<size_t>(h) * static_cast<size_t>(head_dim_);
            if (!read_row_f32(rows[h], bounce_, dst)) return false;
        }
        return true;
    }

    // Gathers [n_tokens, n_heads] rows with identical row IDs decoded once and
    // O_DIRECT preads spread over up to `threads` workers.
    bool gather_batch_f32(const int32_t* rows, int n_tokens, int n_heads, float* out_f32,
                          int threads = 1) const {
        if (!is_open() || rows == nullptr || out_f32 == nullptr || n_tokens < 0 || n_heads < 0)
            return false;
        const int total = n_tokens * n_heads;
        if (total == 0) return true;
        std::vector<int32_t> job_rid;
        std::vector<int> job_index(static_cast<size_t>(total));
        std::vector<int> job_first;
        job_rid.reserve(static_cast<size_t>(total));
        job_first.reserve(static_cast<size_t>(total));
        for (int i = 0; i < total; ++i) {
            const int32_t rid = rows[i];
            if (rid < 0 || static_cast<uint64_t>(rid) >= n_rows_) return false;
            int j = 0;
            for (; j < static_cast<int>(job_rid.size()); ++j)
                if (job_rid[static_cast<size_t>(j)] == rid) break;
            if (j == static_cast<int>(job_rid.size())) {
                job_rid.push_back(rid);
                job_first.push_back(i);
            }
            job_index[static_cast<size_t>(i)] = j;
        }
        const int jobs = static_cast<int>(job_rid.size());
        const int nt = std::min(std::max(1, threads), jobs);
        if (!ensure_scratch(nt)) return false;
        std::vector<unsigned char> err(static_cast<size_t>(jobs), 0);
#pragma omp parallel for num_threads(nt) schedule(dynamic, 1)
        for (int j = 0; j < jobs; ++j) {
            const int tid = omp_get_thread_num();
            float* dst = out_f32 + static_cast<size_t>(job_first[static_cast<size_t>(j)]) *
                                       static_cast<size_t>(head_dim_);
            if (!read_row_f32(job_rid[static_cast<size_t>(j)], scratch_[static_cast<size_t>(tid)], dst))
                err[static_cast<size_t>(j)] = 1;
        }
        for (int j = 0; j < jobs; ++j)
            if (err[static_cast<size_t>(j)]) return false;
        for (int i = 0; i < total; ++i) {
            const int j = job_index[static_cast<size_t>(i)];
            const int first = job_first[static_cast<size_t>(j)];
            if (first != i)
                std::memcpy(out_f32 + static_cast<size_t>(i) * static_cast<size_t>(head_dim_),
                            out_f32 + static_cast<size_t>(first) * static_cast<size_t>(head_dim_),
                            static_cast<size_t>(head_dim_) * sizeof(float));
        }
        return true;
    }

private:
    static bool fail(std::string* err, const std::string& msg) {
        if (err != nullptr) *err = msg;
        return false;
    }

    bool ensure_scratch(int n) const {
        while (static_cast<int>(scratch_.size()) < n) {
            void* buf = nullptr;
            if (::posix_memalign(&buf, kSectorSize, bounce_size_) != 0 || buf == nullptr) return false;
            scratch_.push_back(static_cast<uint8_t*>(buf));
        }
        return true;
    }

    bool read_row_f32(int32_t rid, uint8_t* bounce, float* dst) const {
        if (rid < 0 || static_cast<uint64_t>(rid) >= n_rows_) return false;
        const uint64_t byte_off = tensor_file_off_ +
                                  static_cast<uint64_t>(rid) * static_cast<uint64_t>(row_bytes_);
        if (byte_off >= file_size_ || row_bytes_ > file_size_ - byte_off) return false;
        const uint64_t aligned_off = byte_off & ~(static_cast<uint64_t>(kSectorSize) - 1ULL);
        const size_t delta = static_cast<size_t>(byte_off - aligned_off);
        const size_t need = delta + row_bytes_;
        const size_t read_len = ((need + kSectorSize - 1) / kSectorSize) * kSectorSize;
        if (read_len > bounce_size_) return false;

        size_t got = 0;
        while (got < need) {
            const ssize_t r = ::pread(direct_fd_, bounce + got, read_len - got,
                                      static_cast<off_t>(aligned_off + got));
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            got += static_cast<size_t>(r);
            // O_DIRECT requires aligned offset/buffer; a short direct read means EOF.
            if (direct_io_ && got < need) return false;
        }
        if (got < need) return false;
        return dequant_row(bounce + delta, dst);
    }

    bool dequant_row(const uint8_t* src, float* dst) const noexcept {
        const uint32_t type = ggml_type_;
        const uint32_t n = head_dim_;
        const float scale = tensor_scale_;
        if (type == static_cast<uint32_t>(navisalt::GgmlType::Q8_0)) {
            const uint32_t nb = n / 32U;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + static_cast<size_t>(b) * 34ULL;
                uint16_t d_bits = 0;
                std::memcpy(&d_bits, bp, sizeof(d_bits));
                const float d = detail::half_to_float(d_bits) * scale;
                float* out = dst + static_cast<size_t>(b) * 32ULL;
                for (int j = 0; j < 32; ++j) {
                    const int8_t q = static_cast<int8_t>(bp[2 + j]);
                    out[j] = d * static_cast<float>(q);
                }
            }
            return true;
        }
        if (type == static_cast<uint32_t>(navisalt::GgmlType::F32)) {
            for (uint32_t i = 0; i < n; ++i) {
                float v = 0.0f;
                std::memcpy(&v, src + static_cast<size_t>(i) * 4ULL, sizeof(v));
                dst[i] = v * scale;
            }
            return true;
        }
        if (type == static_cast<uint32_t>(navisalt::GgmlType::F16)) {
            for (uint32_t i = 0; i < n; ++i) {
                uint16_t h = 0;
                std::memcpy(&h, src + static_cast<size_t>(i) * 2ULL, sizeof(h));
                dst[i] = detail::half_to_float(h) * scale;
            }
            return true;
        }
        if (type == static_cast<uint32_t>(navisalt::GgmlType::BF16)) {
            for (uint32_t i = 0; i < n; ++i) {
                uint16_t b = 0;
                std::memcpy(&b, src + static_cast<size_t>(i) * 2ULL, sizeof(b));
                dst[i] = detail::bf16_to_float(b) * scale;
            }
            return true;
        }
        return false;
    }

    int direct_fd_ = -1;
    bool direct_io_ = false;
    uint8_t* bounce_ = nullptr;
    mutable std::vector<uint8_t*> scratch_;
    size_t bounce_size_ = 0;
    uint64_t tensor_file_off_ = 0;
    uint64_t file_size_ = 0;
    uint64_t n_rows_ = 0;
    uint32_t ggml_type_ = static_cast<uint32_t>(navisalt::GgmlType::Q8_0);
    uint32_t head_dim_ = 0;
    size_t row_bytes_ = 0;
    float tensor_scale_ = 1.0f;
    std::string tensor_name_;
};

} // namespace navisalt::qwen4

#endif // NAVISALT_MODEL_QWEN4_ENGRAM_READER_HPP
