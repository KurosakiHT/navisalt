#include "navisalt/plugin_registry.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <immintrin.h>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Vec = std::vector<float>;
using Model = NavisaltModelVTable;
std::mt19937 rng(1234);

Vec random_vec(size_t n, float lo = -1, float hi = 1) {
    Vec x(n);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (float& v : x) v = dist(rng);
    return x;
}

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

void compare(const std::string& name, const Vec& ref, const Vec& got, float limit) {
    float error = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        float diff = std::abs(ref[i] - got[i]);
        if (!std::isfinite(diff)) throw std::runtime_error(name + " nonfinite result");
        error = std::max(error, diff);
    }
    std::printf("%s max_abs_err=%.9g\n", name.c_str(), error);
    require(error < limit, name + " exceeded tolerance");
}

template<class F>
void bench(const char* name, F call) {
    constexpr int repeats = 50;
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    for (int i = 0; i < repeats; ++i)
        if (call() != 0) throw std::runtime_error(name);
    const std::chrono::duration<double, std::micro> elapsed = Clock::now() - start;
    std::printf("%s mean=%.3f us (50 calls including transfers)\n", name, elapsed.count() / repeats);
}

void test_vectors(const Model& m, void* ctx) {
    for (int n : {2048, 1027}) {
        auto x = random_vec(n), w = random_vec(n);
        Vec ref(n), got(n);
        float sum = 0;
        for (float value : x) sum += value * value;
        constexpr float eps = 1e-6f;
        float scale = 1.f / std::sqrt(sum / n + eps);
        for (int i = 0; i < n; ++i) ref[i] = x[i] * scale * w[i];
        require(!m.rmsnorm_f32(ctx, x.data(), w.data(), got.data(), n, eps), "rmsnorm");
        compare("RMSNorm n=" + std::to_string(n), ref, got, 1e-5f);
    }
    for (int count : {4, 3}) {
        int dim = count == 4 ? 2048 : 513;
        auto x = random_vec(count * dim), a = random_vec(count);
        Vec ref(dim), got(dim);
        for (int s = 0; s < count; ++s)
            for (int i = 0; i < dim; ++i) ref[i] += a[s] * x[s * dim + i];
        require(!m.hc_mix_f32(ctx, x.data(), a.data(), got.data(), count, dim), "hc");
        compare("HC streams=" + std::to_string(count), ref, got, 1e-5f);
    }
}

void test_delta(const Model& m, void* ctx, int heads, int dim, int steps) {
    const int n = heads * dim;
    auto state = random_vec(n * dim, -.1f, .1f), gpu_state = state;
    Vec got(n);
    for (int step = 1; step <= steps; ++step) {
        auto q = random_vec(n, -.1f, .1f), k = random_vec(n, -.1f, .1f), v = random_vec(n);
        auto beta = random_vec(heads, .1f, 1), decay = random_vec(heads, .7f, 1);
        Vec ref(n);
        for (int h = 0; h < heads; ++h) {
            const int base = h * dim;
            float* s = state.data() + base * dim;
            Vec kv(dim);
            for (int r = 0; r < dim; ++r)
                for (int c = 0; c < dim; ++c) {
                    s[r * dim + c] *= decay[h];
                    kv[c] += s[r * dim + c] * k[base + r];
                }
            for (int c = 0; c < dim; ++c) {
                float delta = (v[base + c] - kv[c]) * beta[h];
                for (int r = 0; r < dim; ++r) {
                    s[r * dim + c] += k[base + r] * delta;
                    ref[base + c] += s[r * dim + c] * q[base + r];
                }
            }
        }
        auto call = [&] {
            return m.deltanet_step_f32(ctx, q.data(), k.data(), v.data(), beta.data(),
                                       decay.data(), gpu_state.data(), got.data(), heads, dim);
        };
        require(!call(), "deltanet");
        auto name = "DeltaNet dim=" + std::to_string(dim) + " step=" + std::to_string(step);
        compare(name + " out", ref, got, 1e-4f);
        compare(name + " state", state, gpu_state, 1e-4f);
        if (step == steps && dim == 128) bench("DeltaNet", call);
    }
}

void test_qsa(const Model& m, void* ctx) {
    constexpr int heads = 16, groups = 4, dim = 128, len = 257;
    const float scale = 1.f / std::sqrt(float(dim));
    auto q = random_vec(heads * dim);
    auto ks = random_vec(groups * len, .005f, .04f), vs = random_vec(groups * len, .001f, .02f);
    std::vector<int8_t> k(groups * len * dim), v(k.size());
    std::uniform_int_distribution<int> dist(-127, 127);
    for (auto& x : k) x = dist(rng);
    for (auto& x : v) x = dist(rng);
    // Force a logit above the FP32 exp overflow threshold.
    for (int d = 0; d < dim; ++d) k[d] = q[d] < 0 ? -127 : 127;
    ks[0] = .25f;
    Vec ref(q.size()), got(q.size());
    for (int h = 0; h < heads; ++h) {
        int base = h / (heads / groups) * len;
        Vec scores(len);
        for (int t = 0; t < len; ++t) {
            for (int d = 0; d < dim; ++d)
                scores[t] += q[h * dim + d] * (k[(base + t) * dim + d] * ks[base + t]);
            scores[t] *= scale;
        }
        float peak = *std::max_element(scores.begin(), scores.end()), sum = 0;
        for (float& score : scores) {
            score = std::exp(score - peak);
            sum += score;
        }
        for (int t = 0; t < len; ++t)
            for (int d = 0; d < dim; ++d)
                ref[h * dim + d] += (scores[t] / sum) * (v[(base + t) * dim + d] * vs[base + t]);
    }
    auto call = [&] {
        return m.qsa_int8_decode_f32(ctx, q.data(), k.data(), ks.data(), v.data(), vs.data(),
                                      got.data(), heads, groups, dim, len, scale);
    };
    require(!call(), "qsa");
    compare("QSA", ref, got, 1e-4f);
    bench("QSA", call);
}

struct Block {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(Block) == 34);

void test_moe(const Model& m, void* ctx) {
    constexpr int hidden = 2048, inter = 512, blocks = hidden * inter / 32;
    std::vector<Block> gate(blocks), up(blocks), down(blocks);
    std::uniform_real_distribution<float> scale(.0001f, .0008f);
    std::uniform_int_distribution<int> dist(-127, 127);
    for (auto weights : {&gate, &up, &down}) {
        for (auto& b : *weights) {
            b.d = _cvtss_sh(scale(rng), 0);
            for (auto& value : b.qs) value = dist(rng);
        }
    }
    auto dot = [](const std::vector<Block>& weights, int row, const Vec& x) {
        float sum = 0;
        for (size_t i = 0; i < x.size() / 32; ++i) {
            const auto& b = weights[row * (x.size() / 32) + i];
            float d = _cvtsh_ss(b.d);
            for (int j = 0; j < 32; ++j) sum += (d * b.qs[j]) * x[32 * i + j];
        }
        return sum;
    };
    auto x = random_vec(hidden);
    Vec h(inter), ref(hidden), got(hidden);
    for (int i = 0; i < inter; ++i) {
        float g = dot(gate, i, x);
        h[i] = g / (1.f + std::exp(-g)) * dot(up, i, x);
    }
    for (int i = 0; i < hidden; ++i) ref[i] = dot(down, i, h);
    auto call = [&] {
        return m.moe_swiglu_gemv_q8_0(ctx, gate.data(), up.data(), down.data(),
                                       x.data(), got.data(), hidden, inter);
    };
    require(!call(), "moe");
    compare("MoE SwiGLU", ref, got, 1e-2f);
    bench("MoE SwiGLU", call);
}

void memory_check() {
    std::ifstream status("/proc/self/status");
    long rss = -1, swap = -1;
    for (std::string line; std::getline(status, line);) {
        if (line.starts_with("VmRSS:")) rss = std::stol(line.substr(6));
        if (line.starts_with("VmSwap:")) swap = std::stol(line.substr(7));
    }
    std::printf("VmRSS=%ld kB VmSwap=%ld kB\n", rss, swap);
    require(rss > 0 && swap == 0, "memory check failed");
}

} // namespace

int main() try {
    navisalt::PluginRegistry registry;
    std::string error;
    if (!registry.load_plugin(NAVISALT_PLUGIN_DIR "/libnavisalt_model_qwen4_hip.so", &error))
        throw std::runtime_error(error);
    auto* plugin = registry.find(NAVISALT_PLUGIN_MODEL, "qwen4_hip");
    require(plugin && plugin->as_model(), "missing qwen4_hip model");
    const auto& m = *plugin->as_model();
    void* ctx = nullptr;
    require(!m.init(&ctx, nullptr) && ctx, "HIP init");
    std::unique_ptr<void, decltype(m.shutdown)> owner(ctx, m.shutdown);
    require(std::string(m.arch_name(ctx)) == "qwen4exp", "unexpected architecture");
    test_vectors(m, ctx);
    test_delta(m, ctx, 16, 128, 4);
    test_delta(m, ctx, 2, 37, 1);
    test_delta(m, ctx, 2, 256, 1);
    test_qsa(m, ctx);
    test_moe(m, ctx);
    memory_check();
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr, "%s\n", ex.what());
    return 1;
}
