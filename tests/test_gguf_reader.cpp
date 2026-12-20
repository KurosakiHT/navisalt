#include "navisalt/gguf_reader.hpp"

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    return 1;
}

template <typename T>
void put_pod(std::vector<uint8_t>& buf, T val) {
    const size_t off = buf.size();
    buf.resize(off + sizeof(T));
    std::memcpy(buf.data() + off, &val, sizeof(T));
}

void put_str(std::vector<uint8_t>& buf, const std::string& s) {
    put_pod<uint64_t>(buf, s.size());
    buf.insert(buf.end(), s.begin(), s.end());
}

std::string write_temp_gguf(const std::vector<uint8_t>& buf, const char* suffix) {
    const std::string path =
        "/tmp/navisalt_test_" + std::to_string(getpid()) + "_" + suffix + ".gguf";
    std::ofstream ofs(path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(buf.data()),
              static_cast<std::streamsize>(buf.size()));
    return path;
}

std::vector<uint8_t> make_alignment_gguf(uint64_t alignment) {
    std::vector<uint8_t> buf;
    put_pod<uint32_t>(buf, 0x46554747u);
    put_pod<uint32_t>(buf, 3u);
    put_pod<uint64_t>(buf, 1u); // one tensor
    put_pod<uint64_t>(buf, 1u); // one KV
    put_str(buf, "general.alignment");
    put_pod<uint32_t>(buf, 10u); // UINT64
    put_pod<uint64_t>(buf, alignment);
    put_str(buf, "t");
    put_pod<uint32_t>(buf, 1u);
    put_pod<uint64_t>(buf, 4u);
    put_pod<uint32_t>(buf, 0u); // F32
    put_pod<uint64_t>(buf, 0u);
    while ((buf.size() % 64) != 0) buf.push_back(0);
    buf.resize(buf.size() + 16u, 0x11u);
    return buf;
}

std::vector<uint8_t> make_overflow_gguf(uint64_t dim0, uint64_t dim1, uint64_t offset) {
    std::vector<uint8_t> buf;
    put_pod<uint32_t>(buf, 0x46554747u);
    put_pod<uint32_t>(buf, 3u);
    put_pod<uint64_t>(buf, 1u);
    put_pod<uint64_t>(buf, 0u);
    put_str(buf, "bad");
    put_pod<uint32_t>(buf, 2u);
    put_pod<uint64_t>(buf, dim0);
    put_pod<uint64_t>(buf, dim1);
    put_pod<uint32_t>(buf, 0u); // F32
    put_pod<uint64_t>(buf, offset);
    while ((buf.size() % 32) != 0) buf.push_back(0);
    buf.resize(buf.size() + 64u, 0x22u);
    return buf;
}

} // namespace

int main() {
    if (navisalt::ggml_tensor_nbytes(static_cast<uint32_t>(navisalt::GgmlType::F32), {4, 2}) != 32) {
        return fail("valid F32 tensor byte size mismatch");
    }
    if (navisalt::ggml_tensor_nbytes(static_cast<uint32_t>(navisalt::GgmlType::F32),
                                     {UINT64_MAX, 4}) != 0) {
        return fail("overflowing F32 tensor byte size did not return 0");
    }
    if (navisalt::ggml_tensor_nbytes(static_cast<uint32_t>(navisalt::GgmlType::Q4_0),
                                     {UINT64_MAX, UINT64_MAX}) != 0) {
        return fail("overflowing Q4_0 tensor byte size did not return 0");
    }

    {
        const std::string path = write_temp_gguf(make_alignment_gguf(64), "align64");
        navisalt::GgufReader valid;
        std::string err;
        const bool ok = valid.open(path, &err);
        const uint64_t align = valid.alignment();
        valid.close();
        std::remove(path.c_str());
        if (!ok || align != 64) {
            std::fprintf(stderr, "align64 err: %s\n", err.c_str());
            return fail("valid power-of-two alignment 64 rejected");
        }
    }
    for (const uint64_t bad_align : {uint64_t{0}, uint64_t{3}, uint64_t{1} << 63}) {
        const std::string path = write_temp_gguf(make_alignment_gguf(bad_align), "badalign");
        navisalt::GgufReader reader;
        std::string err;
        const bool opened = reader.open(path, &err);
        reader.close();
        std::remove(path.c_str());
        if (opened) return fail("invalid alignment was accepted");
    }
    {
        const std::string path = write_temp_gguf(make_overflow_gguf(UINT64_MAX, 4, 0),
                                                 "ovfbytes");
        navisalt::GgufReader reader;
        std::string err;
        const bool opened = reader.open(path, &err);
        reader.close();
        std::remove(path.c_str());
        if (opened) return fail("overflowing tensor byte size was accepted");
    }
    {
        const std::string path = write_temp_gguf(make_overflow_gguf(4, 1, UINT64_MAX),
                                                 "ovfoff");
        navisalt::GgufReader reader;
        std::string err;
        const bool opened = reader.open(path, &err);
        reader.close();
        std::remove(path.c_str());
        if (opened) return fail("overflowing tensor data offset was accepted");
    }

    // Build a synthetic GGUF v3 file in /tmp with nested metadata arrays & two tensors.
    std::vector<uint8_t> buf;
    put_pod<uint32_t>(buf, 0x46554747u); // "GGUF"
    put_pod<uint32_t>(buf, 3u);          // version 3
    put_pod<uint64_t>(buf, 2u);          // 2 tensors
    put_pod<uint64_t>(buf, 6u);          // 6 metadata KVs

    // KV 1: general.architecture = "qwen4moe"
    put_str(buf, "general.architecture");
    put_pod<uint32_t>(buf, 8u); // STRING
    put_str(buf, "qwen4moe");

    // KV 2: qwen4moe.block_count = 40
    put_str(buf, "qwen4moe.block_count");
    put_pod<uint32_t>(buf, 4u); // UINT32
    put_pod<uint32_t>(buf, 40u);

    // KV 3: qwen4moe.expert_count = 256
    put_str(buf, "qwen4moe.expert_count");
    put_pod<uint32_t>(buf, 4u); // UINT32
    put_pod<uint32_t>(buf, 256u);

    // KV 4: qwen4moe.embedding_length = 2048
    put_str(buf, "qwen4moe.embedding_length");
    put_pod<uint32_t>(buf, 4u); // UINT32
    put_pod<uint32_t>(buf, 2048u);

    // KV 5: tokenizer.ggml.tokens = ["a", "bb", "ccc"]
    put_str(buf, "tokenizer.ggml.tokens");
    put_pod<uint32_t>(buf, 9u); // ARRAY
    put_pod<uint32_t>(buf, 8u); // STRING elem
    put_pod<uint64_t>(buf, 3u);
    put_str(buf, "a");
    put_str(buf, "bb");
    put_str(buf, "ccc");

    // KV 6: general.scores = float[4]
    put_str(buf, "general.scores");
    put_pod<uint32_t>(buf, 9u); // ARRAY
    put_pod<uint32_t>(buf, 6u); // FLOAT32 elem
    put_pod<uint64_t>(buf, 4u);
    for (int i = 0; i < 4; ++i) put_pod<float>(buf, static_cast<float>(i));

    // Tensor 0: token_embd.weight F32 [32, 4] offset 0 (512 bytes)
    put_str(buf, "token_embd.weight");
    put_pod<uint32_t>(buf, 2u);
    put_pod<uint64_t>(buf, 32u);
    put_pod<uint64_t>(buf, 4u);
    put_pod<uint32_t>(buf, static_cast<uint32_t>(navisalt::GgmlType::F32));
    put_pod<uint64_t>(buf, 0u);

    // Tensor 1: blk.0.ffn_gate_exps.weight Q8_0 [64, 2] offset 512 (136 bytes)
    put_str(buf, "blk.0.ffn_gate_exps.weight");
    put_pod<uint32_t>(buf, 2u);
    put_pod<uint64_t>(buf, 64u);
    put_pod<uint64_t>(buf, 2u);
    put_pod<uint32_t>(buf, static_cast<uint32_t>(navisalt::GgmlType::Q8_0));
    put_pod<uint64_t>(buf, 512u);

    // Pad to 32-byte alignment + tensor payload
    while ((buf.size() % 32) != 0) buf.push_back(0);
    buf.resize(buf.size() + 512u + 136u, 0x42u);

    const std::string tmp = "/tmp/navisalt_test_" + std::to_string(getpid()) + ".gguf";
    {
        std::ofstream ofs(tmp, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    }

    navisalt::GgufReader reader;
    std::string err;
    if (!reader.open(tmp, &err)) {
        std::remove(tmp.c_str());
        std::fprintf(stderr, "open err: %s\n", err.c_str());
        return fail("GgufReader::open failed");
    }

    const auto s = reader.summarize();
    reader.close();
    std::remove(tmp.c_str());

    if (s.version != 3) return fail("wrong version");
    if (s.architecture != "qwen4moe") return fail("wrong architecture");
    if (s.layer_count != 40) return fail("wrong layer_count");
    if (s.expert_count != 256) return fail("wrong expert_count");
    if (s.hidden_dim != 2048) return fail("wrong hidden_dim");
    if (s.vocab_size != 3) return fail("wrong vocab_size");
    if (s.tensor_count != 2) return fail("wrong tensor_count");
    if (s.total_tensor_bytes != 512u + 136u) return fail("wrong total_tensor_bytes");
    if (s.expert_tensor_bytes != 136u) return fail("wrong expert_tensor_bytes");

    std::printf("PASS: test_gguf_reader (arch=%s, tensors=%llu, expert_bytes=%llu, invalid "
                "alignment/overflow/tensor-offset rejected)\n",
                s.architecture.c_str(),
                static_cast<unsigned long long>(s.tensor_count),
                static_cast<unsigned long long>(s.expert_tensor_bytes));
    return 0;
}
