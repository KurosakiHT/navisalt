#ifndef NAVISALT_MODEL_QWEN4_TIERED_CACHE_HPP
#define NAVISALT_MODEL_QWEN4_TIERED_CACHE_HPP

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace navisalt::qwen4 {

struct TieredV2CacheHeader {
    char magic[8];              // "N100Q4EC"
    uint32_t version;           // 1 = uniform HYBRID_25B, 2 = per-layer tiering
    uint32_t cold_fmt;
    uint32_t n_layers;          // 40
    uint32_t n_experts;         // 256
    uint32_t hc_mult;           // 4
    uint32_t hc_low_rank;       // 256

    uint64_t hot_expert_bytes;
    uint64_t cold_expert_bytes;
    uint64_t smooth_table_off;
    uint64_t hot_order_off;
    uint64_t dense_off;
    uint64_t experts_off;
    uint64_t layer_expert_stride;
    uint64_t total_file_bytes;

    uint64_t dense_layer_off[40];

    uint32_t layer_exp_fmt[40];   // 0 = HYBRID_25B, 1 = A2_8L
    uint64_t layer_exp_bytes[40];
    uint64_t layer_exp_off[40];
};
static_assert(sizeof(TieredV2CacheHeader) <= 4096, "TieredV2CacheHeader must fit in 4 KiB page");

class TieredV2Cache {
public:
    static constexpr uint32_t kHybrid25B = 0;
    static constexpr uint32_t kA2_8L = 1;
    static constexpr uint64_t kSectorSize = 4096;
    static constexpr uint32_t kExpectedLayers = 40;
    static constexpr uint32_t kExpectedExperts = 256;

    TieredV2Cache() = default;
    ~TieredV2Cache() { close(); }
    TieredV2Cache(const TieredV2Cache&) = delete;
    TieredV2Cache& operator=(const TieredV2Cache&) = delete;

    bool open(const std::string& path, std::string* err = nullptr) {
        close();
        mmap_fd_ = ::open(path.c_str(), O_RDONLY);
        if (mmap_fd_ < 0) {
            return fail_close(err, "cannot open cache file: " + path);
        }
        struct stat st {};
        if (::fstat(mmap_fd_, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(TieredV2CacheHeader))) {
            return fail_close(err, "invalid or truncated cache file: " + path);
        }
        file_size_ = static_cast<size_t>(st.st_size);
        void* p = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, mmap_fd_, 0);
        if (p == MAP_FAILED) {
            return fail_close(err, "mmap failed for cache file: " + path);
        }
        mapped_ = static_cast<const uint8_t*>(p);
        // Do not prefault or read ahead the ~10 GiB weights mapping.
        (void)::madvise(const_cast<uint8_t*>(mapped_), file_size_, MADV_RANDOM);
        (void)::posix_fadvise(mmap_fd_, 0, 0, POSIX_FADV_RANDOM);

        std::memcpy(&hdr_, mapped_, sizeof(hdr_));
        if (std::memcmp(hdr_.magic, "N100Q4EC", 8) != 0) {
            return fail_close(err, "invalid cache magic (expected N100Q4EC)");
        }
        if (hdr_.version != 1 && hdr_.version != 2) {
            return fail_close(err, "unsupported cache version: " + std::to_string(hdr_.version));
        }
        if (hdr_.total_file_bytes != static_cast<uint64_t>(file_size_)) {
            return fail_close(err, "cache total_file_bytes mismatch: header=" +
                             std::to_string(hdr_.total_file_bytes) +
                             " file=" + std::to_string(file_size_));
        }
        if (hdr_.n_layers != kExpectedLayers) {
            return fail_close(err, "unexpected cache n_layers: " + std::to_string(hdr_.n_layers));
        }
        if (hdr_.n_experts != kExpectedExperts) {
            return fail_close(err, "unexpected cache n_experts: " + std::to_string(hdr_.n_experts));
        }
        if (hdr_.version == 1) {
            for (uint32_t l = 0; l < kExpectedLayers; ++l) {
                hdr_.layer_exp_fmt[l] = kHybrid25B;
                hdr_.layer_exp_bytes[l] = hdr_.hot_expert_bytes;
                hdr_.layer_exp_off[l] = hdr_.experts_off + static_cast<uint64_t>(l) * hdr_.layer_expert_stride;
            }
        } else {
            for (uint32_t l = 0; l < kExpectedLayers; ++l) {
                if (hdr_.layer_exp_fmt[l] != kHybrid25B && hdr_.layer_exp_fmt[l] != kA2_8L) {
                    return fail_close(err, "invalid per-layer expert format at layer " + std::to_string(l));
                }
            }
        }

        int direct = -1;
#ifdef O_DIRECT
        direct = ::open(path.c_str(), O_RDONLY | O_DIRECT);
#endif
        if (direct < 0) {
            direct = ::open(path.c_str(), O_RDONLY);
        }
        if (direct < 0) {
            return fail_close(err, "cannot open cache data fd: " + path);
        }
        direct_fd_ = direct;
        direct_io_ = false;
#ifdef O_DIRECT
        {
            const int flags = ::fcntl(direct_fd_, F_GETFL);
            direct_io_ = (flags >= 0) && ((flags & O_DIRECT) != 0);
        }
#endif
        return true;
    }

    void close() {
        if (mapped_ != nullptr) {
            ::munmap(const_cast<uint8_t*>(mapped_), file_size_);
            mapped_ = nullptr;
        }
        if (mmap_fd_ >= 0) {
            ::close(mmap_fd_);
            mmap_fd_ = -1;
        }
        if (direct_fd_ >= 0) {
            ::close(direct_fd_);
            direct_fd_ = -1;
        }
        file_size_ = 0;
        direct_io_ = false;
    }

    bool is_open() const { return mapped_ != nullptr; }
    bool direct_io() const { return direct_io_; }
    const TieredV2CacheHeader& header() const { return hdr_; }
    size_t file_size() const { return file_size_; }

    uint32_t exp_fmt(int layer) const {
        if (layer < 0 || layer >= static_cast<int>(kExpectedLayers)) return kHybrid25B;
        return hdr_.layer_exp_fmt[layer];
    }

    uint64_t exp_bytes(int layer) const {
        if (layer < 0 || layer >= static_cast<int>(kExpectedLayers)) return 0;
        return hdr_.layer_exp_bytes[layer];
    }

    uint64_t exp_off(int layer, int expert) const {
        if (layer < 0 || layer >= static_cast<int>(kExpectedLayers)) return 0;
        if (expert < 0 || expert >= static_cast<int>(kExpectedExperts)) return 0;
        return hdr_.layer_exp_off[layer] +
               static_cast<uint64_t>(expert) * hdr_.layer_exp_bytes[layer];
    }

    const uint8_t* dense_layer_ptr(int layer) const {
        if (mapped_ == nullptr || layer < 0 || layer >= static_cast<int>(kExpectedLayers)) return nullptr;
        const uint64_t off = hdr_.dense_off + hdr_.dense_layer_off[layer];
        if (off >= file_size_) return nullptr;
        return mapped_ + off;
    }

    const uint16_t* hot_order(int layer) const {
        if (mapped_ == nullptr || layer < 0 || layer >= static_cast<int>(kExpectedLayers)) return nullptr;
        const uint64_t off = hdr_.hot_order_off + static_cast<uint64_t>(layer) * kExpectedExperts * sizeof(uint16_t);
        if (off > file_size_ || file_size_ - off < kExpectedExperts * sizeof(uint16_t)) return nullptr;
        return reinterpret_cast<const uint16_t*>(mapped_ + off);
    }

    bool read_expert_direct(int layer, int expert, void* aligned_dst, size_t dst_cap) const {
        if (direct_fd_ < 0 || aligned_dst == nullptr) return false;
        if (layer < 0 || layer >= static_cast<int>(kExpectedLayers)) return false;
        if (expert < 0 || expert >= static_cast<int>(kExpectedExperts)) return false;
        if ((reinterpret_cast<uintptr_t>(aligned_dst) % kSectorSize) != 0) return false;
        const uint64_t bytes64 = hdr_.layer_exp_bytes[layer];
        if (bytes64 == 0 || bytes64 > dst_cap || bytes64 > file_size_) return false;
        const uint64_t off = exp_off(layer, expert);
        if (off > file_size_ || bytes64 > file_size_ - off) return false;
        if ((off % kSectorSize) != 0 || (bytes64 % kSectorSize) != 0) return false;
        const size_t bytes = static_cast<size_t>(bytes64);
        auto* dst = static_cast<uint8_t*>(aligned_dst);
        size_t done = 0;
        while (done < bytes) {
            const ssize_t r = ::pread(direct_fd_, dst + done, bytes - done,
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

private:
    bool fail_close(std::string* err, const std::string& msg) {
        close();
        return fail(err, msg);
    }

    static bool fail(std::string* err, const std::string& msg) {
        if (err != nullptr) *err = msg;
        return false;
    }

    TieredV2CacheHeader hdr_{};
    const uint8_t* mapped_ = nullptr;
    size_t file_size_ = 0;
    int mmap_fd_ = -1;
    int direct_fd_ = -1;
    bool direct_io_ = false;
};

} // namespace navisalt::qwen4

#endif // NAVISALT_MODEL_QWEN4_TIERED_CACHE_HPP
