#include "hip_mtp_api.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <hip/hip_runtime.h>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
void require(bool ok, const std::string &msg) {
    if (!ok)
        throw std::runtime_error(msg);
}
void check(hipError_t status, const char *what) {
    require(status == hipSuccess, std::string(what) + ": " + hipGetErrorString(status));
}
uint16_t f16_bits(float x) {
    _Float16 h = _Float16(x);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}
float f16_float(uint16_t u) {
    _Float16 h;
    std::memcpy(&h, &u, 2);
    return float(h);
}
void fill_q8(std::vector<uint8_t> &buf, std::mt19937 &rng, size_t blocks) {
    buf.resize(blocks * 34);
    std::uniform_real_distribution<float> scale_dist(0.002f, 0.02f);
    std::uniform_int_distribution<int> q_dist(-127, 127);
    for (size_t b = 0; b < blocks; b++) {
        uint16_t scale = f16_bits(scale_dist(rng));
        buf[b * 34] = uint8_t(scale);
        buf[b * 34 + 1] = uint8_t(scale >> 8);
        for (int i = 0; i < 32; i++)
            buf[b * 34 + 2 + i] = uint8_t(int8_t(q_dist(rng)));
    }
}
float decode_q8(const uint8_t *mat, int row, int cols, int col) {
    int blocks = cols / 32;
    const uint8_t *p = mat + size_t(row) * blocks * 34 + size_t(col / 32) * 34;
    uint16_t bits = uint16_t(p[0]) | uint16_t(uint16_t(p[1]) << 8);
    return f16_float(bits) * float(int8_t(p[2 + col % 32]));
}
float decode_q4(const uint8_t *mat, int row, int cols, int col) {
    int blocks = cols / 32;
    const uint8_t *p = mat + size_t(row) * blocks * NAVISALT_MTP_Q4_BLOCK_BYTES +
                       size_t(col / 32) * NAVISALT_MTP_Q4_BLOCK_BYTES;
    uint16_t bits = uint16_t(p[0]) | uint16_t(uint16_t(p[1]) << 8);
    int i = col % 32;
    int nib = (p[2 + i / 2] >> ((i & 1) * 4)) & 0xF;
    int q = (nib ^ 8) - 8;
    return f16_float(bits) * float(q);
}
float silu(float x) { return x / (1.f + std::exp(-x)); }
} // namespace

int main() try {
    void *lib = dlopen(NAVISALT_HIP_MTP_PATH, RTLD_NOW | RTLD_LOCAL);
    require(lib, "dlopen hip_mtp failed");
    auto pack = reinterpret_cast<int (*)(const uint8_t *, uint8_t *, size_t)>(
        dlsym(lib, "navisalt_mtp_pack_q4_host"));
    auto moe = reinterpret_cast<int (*)(void *, NavisaltMtpWeights, const float *, const int *,
                                        const float *, float *, float *, float *, const float *, int)>(
        dlsym(lib, "navisalt_mtp_moe"));
    require(pack && moe, "missing MTP symbols");

    // Block layout and quantization accuracy.
    std::vector<uint8_t> simple(34, 0), simple_q4(NAVISALT_MTP_Q4_BLOCK_BYTES, 0);
    uint16_t one = f16_bits(1.f);
    simple[0] = uint8_t(one);
    simple[1] = uint8_t(one >> 8);
    for (int i = 0; i < 32; i++)
        simple[2 + i] = uint8_t(int8_t((i % 15) - 7));
    require(!pack(simple.data(), simple_q4.data(), 1), "pack simple block");
    require(uint16_t(simple_q4[0] | (uint16_t(simple_q4[1]) << 8)) == one,
            "exact block scale not preserved");
    require(simple_q4[2] == 0xA9, "nibble layout mismatch");
    for (int i = 0; i < 32; i++)
        require(decode_q4(simple_q4.data(), 0, 32, i) == float((i % 15) - 7),
                "exact 4-bit decode mismatch");

    std::mt19937 rng(12345);
    std::vector<uint8_t> rnd(34 * 64), rnd_q4(NAVISALT_MTP_Q4_BLOCK_BYTES * 64);
    fill_q8(rnd, rng, 64);
    require(!pack(rnd.data(), rnd_q4.data(), 64), "pack random blocks");
    double err = 0, base = 0;
    for (int b = 0; b < 64; b++)
        for (int i = 0; i < 32; i++) {
            int col = 32 * b + i;
            float ref = decode_q8(rnd.data(), 0, 2048, col);
            float got = decode_q4(rnd_q4.data(), 0, 2048, col);
            err += double(ref - got) * (ref - got);
            base += double(ref) * ref;
        }
    double rel = std::sqrt(err / std::max(base, 1e-30));
    require(rel < 0.12, "4-bit packing relative error too high: " + std::to_string(rel));

    std::vector<uint8_t> zero(34, 0), zero_q4(NAVISALT_MTP_Q4_BLOCK_BYTES, 0xFF);
    require(!pack(zero.data(), zero_q4.data(), 1), "pack zero block");
    for (int i = 0; i < NAVISALT_MTP_Q4_BLOCK_BYTES; i++)
        require(zero_q4[i] == 0, "zero block did not encode as zero");

    // Full MoE kernel parity against an independent scalar reference.
    constexpr int D = NAVISALT_MTP_D, W = NAVISALT_MTP_WIDTH;
    constexpr size_t kQ8Mat = NAVISALT_MTP_MATRIX_BYTES;
    constexpr size_t kQ4Mat = NAVISALT_MTP_Q4_MATRIX_BYTES;
    constexpr int kExperts = 2;
    std::vector<uint8_t> gate8, up8, down8, sg8, su8, sd8;
    fill_q8(gate8, rng, size_t(kExperts) * kQ8Mat / 34);
    fill_q8(up8, rng, size_t(kExperts) * kQ8Mat / 34);
    fill_q8(down8, rng, size_t(kExperts) * kQ8Mat / 34);
    fill_q8(sg8, rng, kQ8Mat / 34);
    fill_q8(su8, rng, kQ8Mat / 34);
    fill_q8(sd8, rng, kQ8Mat / 34);
    std::vector<uint8_t> gate4(size_t(kExperts) * kQ4Mat), up4(size_t(kExperts) * kQ4Mat),
        down4(size_t(kExperts) * kQ4Mat);
    for (int e = 0; e < kExperts; e++) {
        require(!pack(gate8.data() + size_t(e) * kQ8Mat, gate4.data() + size_t(e) * kQ4Mat,
                      kQ8Mat / 34),
                "pack gate");
        require(!pack(up8.data() + size_t(e) * kQ8Mat, up4.data() + size_t(e) * kQ4Mat,
                      kQ8Mat / 34),
                "pack up");
        require(!pack(down8.data() + size_t(e) * kQ8Mat, down4.data() + size_t(e) * kQ4Mat,
                      kQ8Mat / 34),
                "pack down");
    }

    hipStream_t stream{};
    check(hipStreamCreate(&stream), "stream create");
    auto alloc_copy = [&](const std::vector<uint8_t> &v) {
        void *p = nullptr;
        check(hipMalloc(&p, v.size()), "hipMalloc");
        check(hipMemcpyAsync(p, v.data(), v.size(), hipMemcpyHostToDevice, stream), "h2d");
        return static_cast<uint8_t *>(p);
    };
    auto alloc_f32 = [&](size_t n, const std::vector<float> &v) {
        float *p = nullptr;
        check(hipMalloc(&p, n * sizeof(float)), "hipMalloc f32");
        check(hipMemcpyAsync(p, v.data(), n * sizeof(float), hipMemcpyHostToDevice, stream), "h2d f32");
        return p;
    };

    // Cross wave and block boundaries with a mid-histogram cutoff. The last
    // row beats the tie, and the first k-1 tied rows must win in token order.
    {
        auto pack_head = reinterpret_cast<decltype(&navisalt_mtp_head_pack)>(
            dlsym(lib, "navisalt_mtp_head_pack"));
        auto run_head = reinterpret_cast<decltype(&navisalt_mtp_head_run)>(
            dlsym(lib, "navisalt_mtp_head_run"));
        require(pack_head && run_head, "missing draft head symbols");
        constexpr int vocab = 1031, k = 517, blocks = D / 32;
        std::vector<uint8_t> lm(vocab * blocks * 34);
        for (int i = 0; i < vocab * blocks; ++i) {
            auto row = lm.data() + i * 34;
            std::memcpy(row, &one, 2);
            std::fill_n(row + 2, 32, 1);
            if (i / blocks != vocab - 1)
                std::fill_n(row + 2, 16, uint8_t(255));
        }
        std::vector<float> x(D, 1.f);
        auto matrix = alloc_copy(lm);
        auto input = alloc_f32(D, x);
        std::vector<void *> buffers{matrix, input};
        auto allocate = [&](auto *&ptr, size_t count) {
            check(hipMalloc(&ptr, count * sizeof(*ptr)), "draft scratch");
            buffers.push_back(ptr);
        };
        NavisaltMtpHead head{};
        head.shortlist = k;
        allocate(head.sign, vocab * blocks);
        allocate(head.xsign, blocks);
        allocate(head.histogram, D + 1);
        allocate(head.similarity, vocab);
        allocate(head.offsets, (vocab + 255) / 256);
        allocate(head.state, 3);
        allocate(head.ids, k);
        allocate(head.scores, k);
        NavisaltMtpResult *result = nullptr, best{};
        allocate(result, 1);
        require(!pack_head(stream, matrix, &head, vocab, D), "draft pack");
        require(!run_head(stream, input, matrix, &head, vocab, D, result), "draft shortlist");
        check(hipStreamSynchronize(stream), "draft sync");
        std::vector<unsigned> shortlisted(k);
        check(hipMemcpy(shortlisted.data(), head.ids, k * sizeof(unsigned), hipMemcpyDeviceToHost),
              "draft ids");
        check(hipMemcpy(&best, result, sizeof(best), hipMemcpyDeviceToHost), "draft winner");
        require(best.token == vocab - 1 && best.conf == 1.f && shortlisted[0] == vocab - 1,
                "incorrect draft winner");
        for (unsigned i = 1; i < k; ++i)
            require(shortlisted[i] == i - 1, "incorrect cutoff tie order");
        for (auto ptr : buffers)
            check(hipFree(ptr), "draft free");
    }

    std::vector<float> mixed(D), weights(9), inject(4), hidden0(4 * D);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    for (float &v : mixed)
        v = dist(rng);
    float wsum = 0;
    for (int e = 0; e < 8; e++) {
        weights[e] = std::abs(dist(rng)) + 0.1f;
        wsum += weights[e];
    }
    for (int e = 0; e < 8; e++)
        weights[e] /= wsum;
    weights[8] = 0.2f;
    for (float &v : inject)
        v = dist(rng);
    for (float &v : hidden0)
        v = dist(rng);
    std::vector<int> ids = {0, 1, 0, 1, 1, 0, 1, 0};

    auto d_gate = alloc_copy(gate4);
    auto d_up = alloc_copy(up4);
    auto d_down = alloc_copy(down4);
    auto d_sg = alloc_copy(sg8);
    auto d_su = alloc_copy(su8);
    auto d_sd = alloc_copy(sd8);
    auto d_mixed = alloc_f32(D, mixed);
    auto d_hidden = alloc_f32(4 * D, hidden0);
    auto d_inject = alloc_f32(4, inject);
    float *d_inter = nullptr, *d_out = nullptr;
    int *d_ids = nullptr;
    float *d_weights = nullptr;
    check(hipMalloc(&d_inter, 9 * W * sizeof(float)), "alloc inter");
    check(hipMalloc(&d_out, 9 * D * sizeof(float)), "alloc out");
    check(hipMalloc(&d_ids, ids.size() * sizeof(int)), "alloc ids");
    check(hipMalloc(&d_weights, weights.size() * sizeof(float)), "alloc weights");
    check(hipMemcpyAsync(d_ids, ids.data(), ids.size() * sizeof(int), hipMemcpyHostToDevice, stream),
          "h2d ids");
    check(hipMemcpyAsync(d_weights, weights.data(), weights.size() * sizeof(float),
                         hipMemcpyHostToDevice, stream),
          "h2d weights");

    NavisaltMtpWeights w{};
    w.exp_gate = d_gate;
    w.exp_up = d_up;
    w.exp_down = d_down;
    w.sh_g = d_sg;
    w.sh_u = d_su;
    w.sh_d = d_sd;
    require(!moe(stream, w, d_mixed, d_ids, d_weights, d_inter, d_out, d_hidden, d_inject, D),
            "moe kernel failed");
    std::vector<float> got(4 * D);
    check(hipMemcpyAsync(got.data(), d_hidden, got.size() * sizeof(float),
                         hipMemcpyDeviceToHost, stream),
          "d2h");
    check(hipStreamSynchronize(stream), "sync");

    std::vector<float> inter_ref(9 * W), out_ref(9 * D);
    for (int e = 0; e < 9; e++) {
        const uint8_t *g = e < 8 ? gate4.data() + size_t(ids[e]) * kQ4Mat : sg8.data();
        const uint8_t *u = e < 8 ? up4.data() + size_t(ids[e]) * kQ4Mat : su8.data();
        const uint8_t *dn = e < 8 ? down4.data() + size_t(ids[e]) * kQ4Mat : sd8.data();
        for (int r = 0; r < W; r++) {
            double sg = 0, su = 0;
            for (int j = 0; j < D; j++) {
                sg += double(e < 8 ? decode_q4(g, r, D, j) : decode_q8(g, r, D, j)) * mixed[j];
                su += double(e < 8 ? decode_q4(u, r, D, j) : decode_q8(u, r, D, j)) * mixed[j];
            }
            inter_ref[e * W + r] = float(double(silu(float(sg))) * su);
        }
        for (int r = 0; r < D; r++) {
            double sum = 0;
            for (int j = 0; j < W; j++)
                sum += double(e < 8 ? decode_q4(dn, r, W, j) : decode_q8(dn, r, W, j)) *
                       inter_ref[e * W + j];
            out_ref[e * D + r] = float(sum);
        }
    }
    double err2 = 0, base2 = 0, peak = 0;
    for (int c = 0; c < 4; c++)
        for (int d = 0; d < D; d++) {
            float combined = weights[8] * out_ref[8 * D + d];
            for (int e = 0; e < 8; e++)
                combined += weights[e] * out_ref[e * D + d];
            float ref = hidden0[c * D + d] + inject[c] * combined;
            float diff = got[c * D + d] - ref;
            err2 += double(diff) * diff;
            base2 += double(ref) * ref;
            peak = std::max(peak, double(std::abs(diff)));
        }
    double rel2 = std::sqrt(err2 / std::max(base2, 1e-30));
    double rms2 = std::sqrt(base2 / (4.0 * D));
    std::printf("MTP Q4 pack rel_L2=%.6f MoE rel_L2=%.8f max_abs=%.8f\n", rel, rel2, peak);
    require(rel2 < 5e-4 && peak < 2e-4 * rms2, "MTP Q4 MoE parity failed");

    check(hipStreamSynchronize(stream), "final sync");
    for (void *p : {static_cast<void *>(d_gate), static_cast<void *>(d_up),
                    static_cast<void *>(d_down), static_cast<void *>(d_sg),
                    static_cast<void *>(d_su), static_cast<void *>(d_sd),
                    static_cast<void *>(d_mixed), static_cast<void *>(d_hidden),
                    static_cast<void *>(d_inject), static_cast<void *>(d_inter),
                    static_cast<void *>(d_out), static_cast<void *>(d_ids),
                    static_cast<void *>(d_weights)})
        check(hipFree(p), "hipFree");
    check(hipStreamDestroy(stream), "stream destroy");
    dlclose(lib);
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
