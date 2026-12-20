#include "hip_mtp_api.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <hip/hip_runtime.h>
#include <random>
#include <stdexcept>
#include <type_traits>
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
float sigmoid_f(float x) { return 1.f / (1.f + std::exp(-x)); }
uint16_t bf16_bits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof u);
    return uint16_t(u >> 16);
}
float bf16_float(uint16_t u) {
    uint32_t bits = uint32_t(u) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}
float half_round(float x) { return float(_Float16(x)); }

void ref_kv_pack(NavisaltMtpKV &slot, const float *p, const float *k_norm, float eps,
                 float theta, int abs_pos) {
    constexpr int H = NAVISALT_MTP_H;
    for (int h = 0; h < 2; h++) {
        const float *k = p + H + h * 256;
        const float *v = k + 512;
        float x[256];
        double sum = 0.0;
        for (int i = 0; i < 256; i++) {
            x[i] = k[i];
            sum += double(x[i]) * x[i];
        }
        const float inv = 1.f / std::sqrt(float(sum / 256.0) + eps);
        for (int i = 0; i < 256; i++) x[i] = x[i] * inv * k_norm[i];
        for (int i = 0; i < 32; i++) {
            const float a = x[i], b = x[i + 32];
            const float ang = abs_pos * std::pow(theta, -float(i) / 32.f);
            const float cs = std::cos(ang), sn = std::sin(ang);
            x[i] = a * cs - b * sn;
            x[i + 32] = a * sn + b * cs;
        }
        float pk = 0.f, vpk = 0.f;
        for (int i = 0; i < 256; i++) {
            pk = std::max(pk, std::abs(x[i]));
            vpk = std::max(vpk, std::abs(v[i]));
        }
        const float ks = half_round(pk / 127.f);
        const float vs = half_round(vpk / 127.f);
        slot.ks[h] = ks;
        slot.vs[h] = vs;
        auto quant = [](float value, float scale) {
            if (!scale) return int8_t(0);
            float q = std::nearbyint(value / scale);
            q = std::max(-127.f, std::min(127.f, q));
            return int8_t(q);
        };
        for (int i = 0; i < 256; i++) {
            slot.k[h * 256 + i] = quant(x[i], ks);
            slot.v[h * 256 + i] = quant(v[i], vs);
        }
    }
}

void ref_index_key(const uint16_t *weight, const float *mixed, float *out, int nrows, int d) {
    for (int row = 0; row < nrows; row++) {
        double sum = 0.0;
        const uint16_t *r = weight + size_t(row) * d;
        for (int j = 0; j < d; j++) sum += double(bf16_float(r[j])) * mixed[j];
        out[row] = float(sum);
    }
}

void ref_index_pool(const float *raw, const float *k_norm, int local_pos, int abs_first,
                    float eps, float theta, float *out) {
    float x[128];
    for (int i = 0; i < 128; i++) {
        double sum = 0.0;
        for (int j = 0; j < 4; j++) sum += double(raw[((local_pos - 3 + j) & 7) * 128 + i]);
        x[i] = float(0.25 * sum);
    }
    double sq = 0.0;
    for (int i = 0; i < 128; i++) sq += double(x[i]) * x[i];
    const float inv = 1.f / std::sqrt(float(sq / 128.0) + eps);
    for (int i = 0; i < 128; i++) x[i] = x[i] * inv * k_norm[i];
    for (int i = 0; i < 32; i++) {
        const float a = x[i], b = x[i + 32];
        const float ang = abs_first * std::pow(theta, -float(i) / 32.f);
        const float cs = std::cos(ang), sn = std::sin(ang);
        x[i] = a * cs - b * sn;
        x[i + 32] = a * sn + b * cs;
    }
    for (int i = 0; i < 128; i++) out[i] = half_round(x[i]);
}

void ref_index_scores(const float *query, const uint16_t *pooled, int blocks, float *out) {
    for (int b = 0; b < blocks; b++) {
        const uint16_t *k = pooled + size_t(b) * 128;
        float score = 0.f;
        for (int h = 0; h < 4; h++) {
            double sum = 0.0;
            for (int d = 0; d < 128; d++)
                sum += double(query[h * 128 + d]) * double(f16_float(k[d]));
            score += float(std::max(0.0, sum));
        }
        out[b] = score * 0.08838834764831845f;
    }
}

std::vector<int> ref_index_select(const std::vector<float> &scores, int local_pos) {
    const int n = (local_pos + 1) / 4;
    std::vector<int> idx(static_cast<size_t>(n));
    for (int i = 0; i < n; i++) idx[static_cast<size_t>(i)] = i;
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        if (scores[static_cast<size_t>(a)] != scores[static_cast<size_t>(b)])
            return scores[static_cast<size_t>(a)] > scores[static_cast<size_t>(b)];
        return a < b;
    });
    idx.resize(512);
    std::sort(idx.begin(), idx.end());
    return idx;
}

void ref_attention(const NavisaltMtpKV *kv, const float *q_norm, const float *p, int abs_pos,
                   int local_pos, int sparse, const int *selected, float eps, float theta,
                   float *out) {
    const int tail = ((local_pos + 1) / 4) * 4;
    const int count = sparse ? 2048 + std::max(0, local_pos - tail + 1) : local_pos + 1;
    std::vector<float> scores(static_cast<size_t>(count));
    for (int h = 0; h < 16; h++) {
        const int g = h / 8;
        const float *ph = p + h * 512;
        float q[256];
        double sq = 0.0;
        for (int i = 0; i < 256; i++) sq += double(ph[i]) * ph[i];
        const float inv = 1.f / std::sqrt(float(sq / 256.0) + eps);
        for (int i = 0; i < 256; i++) q[i] = ph[i] * inv * q_norm[i];
        for (int i = 0; i < 32; i++) {
            const float a = q[i], b = q[i + 32];
            const float ang = abs_pos * std::pow(theta, -float(i) / 32.f);
            const float cs = std::cos(ang), sn = std::sin(ang);
            q[i] = a * cs - b * sn;
            q[i + 32] = a * sn + b * cs;
        }
        if (sparse) {
            float peak = 0.f;
            for (int i = 0; i < 256; i++) peak = std::max(peak, std::abs(q[i]));
            if (peak > 1e-12f)
                for (int i = 0; i < 256; i++)
                    q[i] = std::nearbyint(q[i] * (127.f / peak)) * (peak / 127.f);
        }
        auto slot = [&](int j) {
            if (!sparse) return j;
            if (j < 2048) return selected[j / 4] * 4 + j % 4;
            return tail + (j - 2048);
        };
        for (int j = 0; j < count; j++) {
            const int idx = slot(j);
            double dot = 0.0;
            for (int d = 0; d < 256; d++)
                dot += double(q[d]) * double(kv[idx].k[g * 256 + d]);
            scores[static_cast<size_t>(j)] = float(dot) * kv[idx].ks[g] / 16.f;
        }
        float peak = -INFINITY;
        for (float s : scores) peak = std::max(peak, s);
        double mass = 0.0;
        for (float &s : scores) {
            s = std::exp(s - peak);
            mass += s;
        }
        for (int j = 0; j < count; j++) {
            const int idx = slot(j);
            scores[static_cast<size_t>(j)] =
                scores[static_cast<size_t>(j)] / float(mass) * kv[idx].vs[g];
        }
        for (int d = 0; d < 256; d++) {
            double y = 0.0;
            for (int j = 0; j < count; j++)
                y += double(scores[static_cast<size_t>(j)]) *
                     double(kv[slot(j)].v[g * 256 + d]);
            out[h * 256 + d] = float(y) * sigmoid_f(ph[256 + d]);
        }
    }
}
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

    // MTP sparse indexer, raw/KV overwrite rollback, selection, and attention parity.
    {
        auto kv_pack = reinterpret_cast<decltype(&navisalt_mtp_kv_pack)>(
            dlsym(lib, "navisalt_mtp_kv_pack"));
        auto index_key = reinterpret_cast<decltype(&navisalt_mtp_index_key)>(
            dlsym(lib, "navisalt_mtp_index_key"));
        auto index_pool = reinterpret_cast<decltype(&navisalt_mtp_index_pool)>(
            dlsym(lib, "navisalt_mtp_index_pool"));
        auto index_scores = reinterpret_cast<decltype(&navisalt_mtp_index_scores)>(
            dlsym(lib, "navisalt_mtp_index_scores"));
        auto index_select = reinterpret_cast<decltype(&navisalt_mtp_index_select)>(
            dlsym(lib, "navisalt_mtp_index_select"));
        auto attention = reinterpret_cast<decltype(&navisalt_mtp_attention)>(
            dlsym(lib, "navisalt_mtp_attention"));
        require(kv_pack && index_key && index_pool && index_scores && index_select && attention,
                "missing MTP sparse symbols");
        std::vector<void *> sparse_buffers;
        auto upload = [&](const auto &v) {
            using T = typename std::decay_t<decltype(v)>::value_type;
            T *p = nullptr;
            const size_t bytes = v.size() * sizeof(T);
            check(hipMalloc(&p, bytes), "sparse hipMalloc");
            sparse_buffers.push_back(p);
            check(hipMemcpyAsync(p, v.data(), bytes, hipMemcpyHostToDevice, stream), "sparse h2d");
            return p;
        };
        auto download = [&](void *dst, const void *src, size_t bytes) {
            check(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, stream), "sparse d2h");
            check(hipStreamSynchronize(stream), "sparse sync");
        };
        constexpr float eps = 1e-6f, theta = 10000.f;
        std::mt19937 sparse_rng(987654);
        std::uniform_real_distribution<float> uni(-1.f, 1.f);
        auto make_random = [&](size_t n, float scale) {
            std::vector<float> v(n);
            for (float &x : v) x = uni(sparse_rng) * scale;
            return v;
        };

        // KV pack boundary positions and in-place rollback overwrite.
        std::vector<float> p1 = make_random(9216, 1.f), p2 = make_random(9216, 1.f);
        std::vector<float> k_norm = make_random(256, 0.5f);
        for (float &x : k_norm) x += 1.f;
        auto d_p1 = upload(p1), d_p2 = upload(p2), d_kn256 = upload(k_norm);
        std::vector<NavisaltMtpKV> kv_init(2052);
        auto d_kv = upload(kv_init);
        auto check_kv = [&](int local_pos, const std::vector<float> &p, int abs_pos) {
            NavisaltMtpKV ref{};
            ref_kv_pack(ref, p.data(), k_norm.data(), eps, theta, abs_pos);
            NavisaltMtpKV got{};
            download(&got, d_kv + local_pos, sizeof(got));
            for (int h = 0; h < 2; h++) {
                require(std::abs(got.ks[h] - ref.ks[h]) < 1e-6f &&
                            std::abs(got.vs[h] - ref.vs[h]) < 1e-6f,
                        "MTP KV pack scale mismatch at pos " + std::to_string(local_pos));
                int max_diff = 0, mismatches = 0;
                for (int i = 0; i < 256; i++) {
                    const int dk = std::abs(int(got.k[h * 256 + i]) - int(ref.k[h * 256 + i]));
                    const int dv = std::abs(int(got.v[h * 256 + i]) - int(ref.v[h * 256 + i]));
                    max_diff = std::max({max_diff, dk, dv});
                    mismatches += (dk != 0) + (dv != 0);
                }
                require(max_diff <= 1 && mismatches <= 2,
                        "MTP KV pack parity mismatch at pos " + std::to_string(local_pos) +
                            " max_diff=" + std::to_string(max_diff) +
                            " mismatches=" + std::to_string(mismatches));
            }
        };
        for (int local_pos : {2048, 2049, 2051}) {
            const bool second = local_pos == 2049;
            require(!kv_pack(stream, d_kv, second ? d_p2 : d_p1, d_kn256, eps, theta,
                             4096 + local_pos, local_pos),
                    "MTP KV pack");
            check_kv(local_pos, second ? p2 : p1, 4096 + local_pos);
        }
        NavisaltMtpKV before2048{}, before2051{};
        download(&before2048, d_kv + 2048, sizeof(before2048));
        download(&before2051, d_kv + 2051, sizeof(before2051));
        require(!kv_pack(stream, d_kv, d_p1, d_kn256, eps, theta, 4096 + 2049, 2049),
                "MTP KV rollback overwrite");
        check_kv(2049, p1, 4096 + 2049);
        NavisaltMtpKV after2048{}, after2051{};
        download(&after2048, d_kv + 2048, sizeof(after2048));
        download(&after2051, d_kv + 2051, sizeof(after2051));
        require(std::memcmp(&before2048, &after2048, sizeof(before2048)) == 0 &&
                    std::memcmp(&before2051, &after2051, sizeof(before2051)) == 0,
                "MTP KV overwrite modified neighbor slots");

        // Raw index-key ring wraps every 8 positions and supports rollback overwrite.
        std::vector<uint16_t> kweight(size_t(128) * D);
        for (auto &w : kweight) w = bf16_bits(uni(sparse_rng));
        auto d_kweight = upload(kweight);
        std::vector<float> mixed1 = make_random(D, 1.f), mixed2 = make_random(D, 1.f);
        auto d_mixed1 = upload(mixed1), d_mixed2 = upload(mixed2);
        std::vector<float> raw_expected(8 * 128, 0.f), ref_rows;
        auto d_raw = upload(raw_expected);
        auto check_raw = [&](const char *why) {
            std::vector<float> got(8 * 128);
            download(got.data(), d_raw, got.size() * sizeof(float));
            double err = 0, base = 0;
            float peak = 0;
            for (size_t i = 0; i < got.size(); i++) {
                const float d = got[i] - raw_expected[i];
                err += double(d) * d;
                base += double(raw_expected[i]) * raw_expected[i];
                peak = std::max(peak, std::abs(d));
            }
            const double rel = std::sqrt(err / std::max(base, 1e-30));
            require(rel < 1e-5 && peak < 1e-4,
                    std::string("MTP index key raw ring parity: ") + why + " rel=" +
                        std::to_string(rel) + " peak=" + std::to_string(peak));
        };
        auto run_key = [&](int local_pos, const std::vector<float> &mixed, const float *d_mixed) {
            require(!index_key(stream, d_kweight, d_mixed, d_raw, local_pos, D), "MTP index key");
            ref_rows.resize(128);
            ref_index_key(kweight.data(), mixed.data(), ref_rows.data(), 128, D);
            std::copy(ref_rows.begin(), ref_rows.end(),
                      raw_expected.begin() + (local_pos & 7) * 128);
            check_raw("slot write");
        };
        for (int pos : {2045, 2046, 2047, 2048, 2049, 2050, 2051})
            run_key(pos, mixed1, d_mixed1);
        check_raw("full ring");
        // Rollback: rejected position 2049 is overwritten, neighbors stay.
        run_key(2049, mixed2, d_mixed2);
        check_raw("rollback overwrite");
        // Wrap: position 2056 overwrites ring slot 0.
        run_key(2056, mixed2, d_mixed2);
        check_raw("ring wrap overwrite");

        // Index pool boundary positions and rollback re-pool.
        std::vector<float> k_norm128 = make_random(128, 0.5f);
        for (float &x : k_norm128) x += 1.f;
        auto d_kn128 = upload(k_norm128);
        std::vector<uint16_t> pooled_host(513 * 128, 0);
        auto d_pooled = upload(pooled_host);
        auto check_pool = [&](int local_pos, int abs_first, const char *why) {
            require(!index_pool(stream, d_raw, d_kn128, d_pooled, local_pos, abs_first, eps, theta),
                    "MTP index pool");
            std::vector<uint16_t> got(128);
            download(got.data(), d_pooled + size_t(local_pos / 4) * 128, 128 * sizeof(uint16_t));
            float ref[128];
            ref_index_pool(raw_expected.data(), k_norm128.data(), local_pos, abs_first, eps, theta,
                           ref);
            double err = 0, base = 0;
            float peak = 0;
            for (int i = 0; i < 128; i++) {
                const float d = f16_float(got[static_cast<size_t>(i)]) - ref[i];
                err += double(d) * d;
                base += double(ref[i]) * ref[i];
                peak = std::max(peak, std::abs(d));
            }
            const double rel = std::sqrt(err / std::max(base, 1e-30));
            require(rel < 1e-3 && peak < 2e-3,
                    std::string("MTP index pool parity: ") + why + " rel=" + std::to_string(rel) +
                        " peak=" + std::to_string(peak));
        };
        check_pool(2048, 2045, "pos 2048");
        check_pool(2049, 2046, "pos 2049");
        check_pool(2051, 2048, "pos 2051");
        run_key(2049, mixed1, d_mixed1);
        check_pool(2051, 2048, "rollback re-pool");
        run_key(2056, mixed2, d_mixed2);
        check_pool(2051, 2048, "wrap re-pool");

        // Index score parity at the 512/513 block boundary.
        std::vector<float> query = make_random(512, 1.f);
        std::vector<uint16_t> pooled_rand(513 * 128);
        for (auto &h : pooled_rand) h = f16_bits(uni(sparse_rng));
        auto d_query = upload(query);
        auto d_pooled_rand = upload(pooled_rand);
        std::vector<float> scores_ref(513);
        ref_index_scores(query.data(), pooled_rand.data(), 513, scores_ref.data());
        std::vector<float> scores_device(513, 0.f);
        auto d_scores = upload(scores_device);
        for (int local_pos : {2048, 2049, 2051}) {
            const int blocks = (local_pos + 1) / 4;
            require(!index_scores(stream, d_query, d_pooled_rand, d_scores, local_pos),
                    "MTP index scores");
            std::vector<float> got(static_cast<size_t>(blocks));
            download(got.data(), d_scores, got.size() * sizeof(float));
            double err = 0, base = 0;
            float peak = 0;
            for (int b = 0; b < blocks; b++) {
                const float d = got[static_cast<size_t>(b)] - scores_ref[static_cast<size_t>(b)];
                err += double(d) * d;
                base += double(scores_ref[static_cast<size_t>(b)]) *
                        scores_ref[static_cast<size_t>(b)];
                peak = std::max(peak, std::abs(d));
            }
            const double rel = std::sqrt(err / std::max(base, 1e-30));
            require(rel < 1e-5 && peak < 1e-4,
                    "MTP index score parity at pos " + std::to_string(local_pos) +
                        " rel=" + std::to_string(rel) + " peak=" + std::to_string(peak));
        }

        // Index selection cutoff and tie ordering at 2048/2049/2051.
        auto check_select = [&](const std::vector<float> &scores, int local_pos, const char *why) {
            std::vector<int> selected_init(512, -1);
            auto d_s = upload(scores);
            auto d_sel = upload(selected_init);
            require(!index_select(stream, d_s, d_sel, local_pos),
                    std::string("MTP index select ") + why);
            std::vector<int> got(512);
            download(got.data(), d_sel, got.size() * sizeof(int));
            const auto want = ref_index_select(scores, local_pos);
            require(got == want, std::string("MTP index selection mismatch: ") + why);
        };
        check_select(std::vector<float>(512, 1.f), 2048, "2048 all tie");
        check_select(std::vector<float>(512, 2.f), 2049, "2049 all tie");
        check_select(std::vector<float>(513, 1.f), 2051, "2051 all tie");
        {
            std::vector<float> scores(513, 2.f);
            scores[512] = 9.f;
            check_select(scores, 2051, "2051 high last cutoff tie");
        }
        {
            std::vector<float> scores(513, 1.f);
            scores[0] = 9.f;
            scores[512] = 9.f;
            check_select(scores, 2051, "2051 two highs cutoff tie");
        }
        {
            std::vector<float> scores(513);
            for (int i = 0; i < 513; i++) scores[static_cast<size_t>(i)] = float(i);
            check_select(scores, 2051, "2051 increasing top-512");
        }

        // Sparse and non-sparse attention parity against the scalar reference.
        std::vector<NavisaltMtpKV> kv_attn(2052);
        for (int t = 0; t < 2052; t++) {
            for (int g = 0; g < 2; g++) {
                kv_attn[static_cast<size_t>(t)].ks[g] = 0.01f + 0.0005f * (t % 11) + 0.001f * g;
                kv_attn[static_cast<size_t>(t)].vs[g] = 0.02f + 0.0003f * (t % 7) + 0.002f * g;
                for (int d = 0; d < 256; d++) {
                    kv_attn[static_cast<size_t>(t)].k[g * 256 + d] =
                        int8_t(int((t * 13 + g * 29 + d * 7) % 251) - 125);
                    kv_attn[static_cast<size_t>(t)].v[g * 256 + d] =
                        int8_t(int((t * 17 + g * 23 + d * 11) % 253) - 126);
                }
            }
        }
        check(hipMemcpyAsync(d_kv, kv_attn.data(), kv_attn.size() * sizeof(NavisaltMtpKV),
                             hipMemcpyHostToDevice, stream),
              "h2d attention kv");
        std::vector<float> q_norm = make_random(256, 0.5f);
        for (float &x : q_norm) x += 1.f;
        std::vector<float> p_attn = make_random(16 * 512, 1.f);
        auto d_qnorm = upload(q_norm);
        auto d_p_attn = upload(p_attn);
        std::vector<float> out_gpu(16 * 256), out_ref(16 * 256);
        auto d_out = upload(out_gpu);
        auto check_attn = [&](int local_pos, int sparse, const std::vector<int> &selected,
                              int abs_pos, const char *why) {
            int *d_selected = nullptr;
            if (sparse) d_selected = upload(selected);
            require(!attention(stream, d_kv, d_qnorm, d_p_attn, d_out, eps, theta, abs_pos,
                               local_pos, sparse, d_selected),
                    std::string("MTP attention ") + why);
            download(out_gpu.data(), d_out, out_gpu.size() * sizeof(float));
            ref_attention(kv_attn.data(), q_norm.data(), p_attn.data(), abs_pos, local_pos, sparse,
                          sparse ? selected.data() : nullptr, eps, theta, out_ref.data());
            double err = 0, base = 0;
            float peak = 0;
            for (size_t i = 0; i < out_gpu.size(); i++) {
                const float d = out_gpu[i] - out_ref[i];
                err += double(d) * d;
                base += double(out_ref[i]) * out_ref[i];
                peak = std::max(peak, std::abs(d));
            }
            const double rel = std::sqrt(err / std::max(base, 1e-30));
            require(rel < 5e-4 && peak < 1e-4,
                    std::string("MTP attention parity ") + why + " rel=" + std::to_string(rel) +
                        " peak=" + std::to_string(peak));
        };
        const std::vector<int> selected_512 = ref_index_select(std::vector<float>(512, 1.f), 2048);
        std::vector<float> scores_513(513, 1.f);
        scores_513[512] = 9.f;
        const std::vector<int> selected_513 = ref_index_select(scores_513, 2051);
        check_attn(2048, 1, selected_512, 4096 + 2048, "sparse 2048");
        check_attn(2049, 1, selected_512, 4096 + 2049, "sparse 2049");
        check_attn(2051, 1, selected_513, 4096 + 2051, "sparse 2051");
        check_attn(16, 0, {}, 4096 + 16, "dense 16");
        check_attn(2047, 0, {}, 4096 + 2047, "dense 2047");
        check(hipStreamSynchronize(stream), "sparse final sync");
        for (void *ptr : sparse_buffers) check(hipFree(ptr), "sparse free");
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
