#include "qwen4_engine.hpp"
#include "../hip_fused/hip_fused_api.h"
#include "bpe_tokenizer.hpp"
#include "engram_reader.hpp"
#include "moe_scheduler.hpp"
#include "mtp_speculator.hpp"
#include "navisalt/hardware_probe.hpp"
#include "navisalt/plugin_registry.hpp"
#include "tiered_cache.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace navisalt::qwen4 {
namespace {
using Clock = std::chrono::steady_clock;
using Vec = std::vector<float>;
constexpr int H = 2048, I = 512, V = 248320, L = 40, K = 8;
constexpr size_t matrix = H * I / 32 * 34, dense = H * H / 32 * 34,
                 mib = 1 << 20;
double elapsed(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
void require(bool ok, const std::string &msg) {
  if (!ok)
    throw std::runtime_error(msg);
}
void check(int rc) {
  if (rc)
    throw std::runtime_error("HIP/backend error " + std::to_string(rc));
}
void finite(const float *x, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (!std::isfinite(x[i]))
      throw std::runtime_error("non-finite pipeline output");
}
struct Library {
  void *handle = dlopen(NAVISALT_HIP_FUSED_PATH, RTLD_NOW | RTLD_LOCAL);
  Library() {
    if (!handle)
      throw std::runtime_error(dlerror());
  }
  ~Library() { dlclose(handle); }
  template <typename T> T symbol(const char *name) {
    auto p = dlsym(handle, name);
    if (!p)
      throw std::runtime_error(dlerror());
    return reinterpret_cast<T>(p);
  }
};
struct Device {
  Library lib;
#define LOAD(member, name)                                                     \
  decltype(&navisalt_##name) member =                                          \
      lib.symbol<decltype(&navisalt_##name)>("navisalt_" #name)
  LOAD(create, hip_fused_create);
  LOAD(destroy, hip_fused_destroy);
  LOAD(alloc, hip_malloc);
  LOAD(release, hip_free);
  LOAD(upload, hip_memcpy_h2d);
  LOAD(download, hip_memcpy_d2h);
  LOAD(mark, mark);
  LOAD(interval, interval);
  LOAD(pack, lm_head_pack_1bit);
  LOAD(sieve, lm_head_sieve_q8_0_async);
  LOAD(qsa, qsa_int8_decode_resident_async);
  LOAD(qsa_batch, qsa_batch_async);
  LOAD(axpy, vec_axpy_async);
  LOAD(broadcast, broadcast_to_streams_async);
  LOAD(rows, overflow_rows_async);
  LOAD(dn, fused_hc_deltanet_step_async);
  LOAD(f32, prefill_gemm_f32);
  LOAD(q8, prefill_gemm_q8_0);
  LOAD(moe, moe_batch_async);
#undef LOAD
  NavisaltHipFusedCtx *ctx = nullptr;
  std::vector<void *> allocations;
  size_t budget = 0;
  ~Device() {
    destroy(ctx);
    for (auto p : allocations)
      release(p);
  }
  void init(int batch, int reserve) {
    check(create(&ctx, batch));
    size_t available, total;
    check(lib.symbol<int (*)(size_t *, size_t *)>("hipMemGetInfo")(&available,
                                                                   &total));
    // HIP may report more free memory than the global DRM counters.
    for (const auto &entry :
         std::filesystem::directory_iterator("/sys/class/drm")) {
      auto path = entry.path() / "device";
      size_t capacity, used;
      if (std::ifstream(path / "mem_info_vram_total") >> capacity &&
          std::ifstream(path / "mem_info_vram_used") >> used &&
          capacity >= used)
        available = std::min(available, capacity - used);
    }
    // Leave additional room for lazy BLAS workspaces, sieve scratch and desktop
    // activity.
    size_t margin = (size_t(reserve) + 1024) * mib;
    require(available > margin, "insufficient free VRAM");
    budget = available - margin;
  }
  template <typename T> void put(T *dst, const T *src, size_t n) {
    check(upload(ctx, dst, src, n * sizeof(T)));
  }
  template <typename T> void get(T *dst, const T *src, size_t n) {
    check(download(ctx, dst, src, n * sizeof(T)));
  }
  template <typename T> T *buffer(size_t n, const std::vector<T> &pattern) {
    require(n <= budget / sizeof(T), "VRAM reserve would be exceeded");
    budget -= n * sizeof(T);
    allocations.push_back(nullptr);
    check(alloc(&allocations.back(), n * sizeof(T)));
    auto p = static_cast<T *>(allocations.back());
    for (size_t i = 0; i < n; i += pattern.size())
      put(p + i, pattern.data(), std::min(n - i, pattern.size()));
    return p;
  }
  float *floats(size_t n, float value = 0) {
    return buffer(n, Vec(std::min(n, 4 * mib), value));
  }
};
template <class Table> struct Plugin {
  const Table *api = nullptr;
  void *ctx = nullptr;
  void init(const Table *t) {
    api = t;
    require(api, "missing plugin interface");
    check(api->init(&ctx, nullptr));
  }
  ~Plugin() {
    if (ctx)
      api->shutdown(ctx);
  }
};
} // namespace

struct Qwen4Engine::Impl {
  EngineConfig cfg;
  LayerBucketProfile info;
  TieredV2Cache cache;
  EngramReader engram;
  BpeTokenizer tokenizer;
  PluginRegistry registry;
  Plugin<NavisaltBackendVTable> cpu;
  Device gpu;
  ExpertFrequencyTracker tracker;
  static constexpr int shortlist = 1024;
  uint32_t *signs, *candidates;
  int32_t *best_id;
  float *best_score, *scores, *scales;
  float *state, *mix, *rms, *comb, *beta, *decay, *norm, *streams, *combined,
      *key, *value;
  float *input, *mid, *projected, *fw, *weights, *scratch, *reduced;
  int32_t *ids;
  uint8_t *qw, *pool[3], *lm;
  int8_t *kv;
  int next_token = 0;
  Vec zero = Vec(30 * H * 128);
  std::vector<uint8_t> expert;
  double step_ms = 0;

  void open_files() {
    if (cfg.model_dir.empty())
      return;
    auto root = std::filesystem::path(cfg.model_dir);
    auto main =
        (root /
         "AD-Q4_K_M/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf")
            .string();
    std::string error;
    if (!cache.open(main + ".tiered_v2.n100cache", &error) ||
        !engram.open(
            (root / "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file").string(),
            &error) ||
        !tokenizer.open(main, &error))
      throw std::runtime_error("model open failed: " + error);
    auto &h = cache.header();
    require(h.version == 2 && h.n_layers == L && h.n_experts == 256 &&
                cache.direct_io() && engram.direct_io() &&
                engram.head_dim() == 128 && engram.n_rows() > 0 &&
                tokenizer.vocab_size() == V,
            "invalid model metadata or missing O_DIRECT");
    for (int l = 0; l < L; ++l) {
      if (cache.exp_fmt(l) == TieredV2Cache::kA2_8L)
        ++info.cache_a2_8l_layers;
      else
        ++info.cache_hybrid_25b_layers;
    }
    info.real_model_opened = true;
    info.vocab_size = tokenizer.vocab_size();
  }
  explicit Impl(const EngineConfig &c) : cfg(c) {
    require(c.n_layers == L && c.n_deltanet_layers == 30 &&
                c.n_qsa_layers == 10 && c.n_streams == 4 && c.n_heads == 16 &&
                c.n_kv_heads == 4 && c.head_dim == 128 && c.hidden_dim == H &&
                c.inter_dim == I && c.n_experts == 256 && c.top_k == K,
            "unsupported Qwen4 shape");
    require(c.max_seq > 0 && c.max_seq <= 65536 && c.prefill_chunk > 0 &&
                c.prefill_chunk <= 65536 && c.vram_reserve_mib >= 0,
            "invalid limits");
    open_files();
    std::string error;
    if (!registry.load_plugin(
            NAVISALT_PLUGIN_DIR "/libnavisalt_backend_avx2.so", &error))
      throw std::runtime_error(error);
    auto a = registry.find(NAVISALT_PLUGIN_BACKEND, "avx2");
    require(a, "missing AVX2 plugin");
    cpu.init(a->as_backend());
    gpu.init(c.prefill_chunk, c.vram_reserve_mib);
    state = gpu.floats(zero.size());
    mix = gpu.floats(4, .25f);
    comb = gpu.floats(4, .2f);
    rms = gpu.floats(H, 1);
    beta = gpu.floats(16, .25f);
    decay = gpu.floats(16, .95f);
    streams = gpu.floats(4 * H);
    combined = gpu.floats(4 * H);
    norm = gpu.floats(H);
    key = gpu.floats(H, .025f);
    value = gpu.floats(H, .05f);
    input = gpu.floats(c.prefill_chunk * H);
    mid = gpu.floats(c.prefill_chunk * H);
    projected = gpu.floats(c.prefill_chunk * H);
    weights = gpu.floats(K, 1.f / K);
    scratch = gpu.floats(c.prefill_chunk * K * I);
    reduced = gpu.floats(c.prefill_chunk * H);
    ids = gpu.buffer(L * c.prefill_chunk * K,
                     std::vector<int32_t>(L * c.prefill_chunk * K));
    std::vector<int8_t> staging(2 * 4 * c.max_seq * 128);
    scales = gpu.floats(4 * c.max_seq, .001f);
    std::mt19937 rng(42);
    for (auto &x : staging)
      x = int(rng() % 127) - 63;
    kv = gpu.buffer(10 * staging.size(), staging);
    Vec pattern(H * H);
    for (auto &x : pattern)
      x = (int(rng() % 201) - 100) * .0002f;
    fw = gpu.buffer(L * pattern.size(), pattern);

    signs = gpu.buffer(size_t(V) * H / 32, std::vector<uint32_t>(mib));
    candidates = gpu.buffer(shortlist, std::vector<uint32_t>(shortlist));
    scores = gpu.floats(shortlist);
    best_id = gpu.buffer(1, std::vector<int32_t>(1));
    best_score = gpu.floats(1);
    expert.resize(3 * matrix);
    for (size_t i = 0; i < expert.size(); i += 34) {
      expert[i] = 0;
      expert[i + 1] = 0x0c; // half scale 2^-12
      for (int j = 2; j < 34; ++j)
        expert[i + j] = uint8_t(int(rng() % 127) - 63);
    }
    lm = gpu.buffer(size_t(V) * H / 32 * 34, expert);
    check(gpu.pack(gpu.ctx, lm, signs, V, H));
    qw = gpu.buffer(L * dense, expert);
    int count = std::min<size_t>(256, gpu.budget / (L * 3 * matrix));
    require(count >= K, "insufficient VRAM for resident top eight");
    info.resident_per_layer = count;
    // Repeat one synthetic SwiGLU triple across distinct resident slots.
    for (int i = 0; i < 3; ++i) {
      auto begin = expert.begin() + i * matrix;
      pool[i] = gpu.buffer(count * L * matrix,
                           std::vector<uint8_t>(begin, begin + matrix));
    }
    std::vector<uint16_t> hot(count);
    std::iota(hot.begin(), hot.end(), 0);
    for (int l = 0; l < L; ++l)
      tracker.set_vram_resident(l, hot);
  }

  void overflow(float *x, int cold) {
    float g[I], u[I], out[H];
    auto gemv = [&](int offset, const float *src, float *dst, int rows,
                    int cols) {
      check(cpu.api->gemv_q8_0(cpu.ctx, expert.data() + offset * matrix, src,
                               dst, rows, cols));
    };
    // Each CPU slot has the same synthetic triple, just like the resident pool.
    float sum[H] = {};
    for (int s = 0; s < cold; s++) {
      gemv(0, x, g, I, H);
      gemv(1, x, u, I, H);
      for (int i = 0; i < I; ++i)
        g[i] = g[i] * u[i] / (1.f + std::exp(-g[i]));
      gemv(2, g, out, H, I);
      for (int i = 0; i < H; i++)
        sum[i] += out[i] / K;
    }
    std::copy_n(sum, H, x);
  }
  void pass(int token, int pos, int b, const int32_t *selected,
            LayerBucketProfile &p, double *times, bool last) {
    Vec x(b * H);
    int count = info.resident_per_layer;
    std::vector<int32_t> routes(L * b * K);
    int override_cold = 0;
    if (selected)
      for (int i = 0; i < K; i++) {
        require(selected[i] >= 0 && selected[i] < 256, "bad expert ID");
        override_cold += selected[i] >= count;
      }
    for (int l = 0; l < L; l++)
      for (int j = 0; j < b; j++) {
        auto row = routes.data() + (l * b + j) * K;
        for (int i = 0; i < K; i++)
          row[i] =
              selected ? selected[i] : ((pos + j) * 13 + l * 7 + i) % count;
        if (!selected && count < 256 && (pos + j + l) % 8 == 0)
          row[K - 1] = 255;
        tracker.record_routing(l, row, K);
        for (int i = 0; i < K; i++)
          if (row[i] >= count)
            row[i] = -1;
      }
    gpu.put(ids, routes.data(), routes.size());
    for (int j = 0; j < b; ++j)
      for (int i = 0; i < H; ++i)
        x[j * H + i] = (int((uint32_t(token) + j + i) % 101) - 50) * .002f;
    gpu.put(input, x.data(), x.size());
    auto c = gpu.ctx;
    auto mark = [&](int i) { check(gpu.mark(c, i)); };
    auto interval = [&](int i, int j) {
      float ms;
      check(gpu.interval(c, i, j, &ms));
      return ms;
    };
    // Seven event slots per layer cover projections, mixer and GPU MoE.
    // Read them only after the final output transfer completes.
    constexpr int end = 7 * L;
    bool has_overflow[L] = {};
    for (int l = 0; l < L; ++l) {
      int m = 7 * l;
      mark(m);
      check(gpu.f32(c, input, fw + size_t(l) * H * H, mid, b, H, H));
      if (times)
        mark(m + 1);
      check(gpu.q8(c, mid, qw + l * dense, projected, b, H, H));
      mark(m + 2);
      if (l == 1 && info.real_model_opened) {
        auto t = Clock::now();
        for (int j = 0; j < b; j++) {
          int32_t rows[16];
          for (int h = 0; h < 16; h++)
            rows[h] = (uint64_t(uint32_t(token + j)) * 65537 + (pos + j) * 17 +
                       h * 104729) %
                      engram.n_rows();
          require(engram.gather_rows_f32(rows, 16, x.data() + j * H),
                  "Engram read failed");
        }
        gpu.put(mid, x.data(), x.size());
        check(gpu.axpy(c, input, input, mid, .01f, b * H));
        p.engram_ple_ms += elapsed(t);
      }
      mark(m + 3);
      if (l % 4 == 3) {
        auto cache_base = kv + size_t(l / 4) * cfg.max_seq * 8 * 128;
        float scale = 1.f / std::sqrt(128.f);
        if (b == 1)
          check(gpu.qsa(c, projected, cache_base, scales, scales, mid, 16, 4,
                        128, pos + 1, scale));
        else
          check(gpu.qsa_batch(c, projected, cache_base, scales, scales, mid, 16,
                              4, 128, pos + 1, scale, b));
        check(gpu.axpy(c, input, input, mid, 1, b * H));
      } else {
        // Recurrent state orders tokens within each layer on the HIP stream.
        for (int j = 0; j < b; j++) {
          auto row = input + j * H;
          check(gpu.broadcast(c, streams, row, H, 4));
          check(gpu.dn(c, streams, combined, mix, rms, comb, projected + j * H,
                       key, value, beta, decay, state + (l - l / 4) * H * 128,
                       4, 16, 128, 1e-6f, norm));
          check(gpu.axpy(c, row, combined, norm, .01f, H));
        }
      }
      int first = selected ? 0 : (8 - (pos + l) % 8) % 8;
      int cold = selected ? override_cold : int(count < 256);
      int rows = cold && first < b ? 1 + (b - 1 - first) / 8 : 0;
      mark(m + 4);
      if (rows) {
        check(gpu.rows(c, input + first * H, mid, H, 8, rows, 0));
        gpu.get(x.data(), mid, rows * H);
        has_overflow[l] = true;
        mark(m + 5);
      }
      size_t offset = l * count * matrix;
      check(gpu.moe(c, input, pool[0] + offset, pool[1] + offset,
                    pool[2] + offset, ids + l * b * K, weights, scratch,
                    reduced, K, H, I, b));
      check(gpu.axpy(c, input, input, reduced, 1, b * H));
      mark(m + 6);
      if (rows) {
        auto start = Clock::now();
        for (int i = 0; i < rows; i++)
          overflow(x.data() + i * H, cold);
        p.moe_cpu_ms += elapsed(start);
        gpu.put(mid, x.data(), rows * H);
        check(gpu.rows(c, input + first * H, mid, H, 8, rows, 1));
      }
    }
    mark(end);
    if (last) {
      check(gpu.sieve(c, input + (b - 1) * H, signs, lm, candidates, scores,
                      best_id, best_score, V, H, shortlist));
      mark(end + 1);
      gpu.get(&next_token, best_id, 1);
      float score;
      gpu.get(&score, best_score, 1);
      finite(&score, 1);
      require(next_token >= 0 && next_token < V, "invalid LM winner");
      p.lm_head_ms += interval(end, end + 1);
    }
    if (times) {
      gpu.get(x.data(), input, x.size());
      finite(x.data(), x.size());
    }
    for (int l = 0; l < L; l++) {
      int m = 7 * l;
      if (times) {
        times[0] += interval(m, m + 1);
        times[1] += interval(m + 1, m + 2);
      }
      (l % 4 == 3 ? p.qsa_ms : p.hc_deltanet_ms) +=
          interval(m, m + 2) + interval(m + 3, m + 4);
      double ms = interval(has_overflow[l] ? m + 5 : m + 4, m + 6);
      p.moe_gpu_ms += ms;
      // The next projection (or LM head) starts after the CPU residual
      // has been applied. This includes both transfers and CPU/GPU overlap.
      p.moe_wall_ms += has_overflow[l] ? interval(m + 4, m + 7) : ms;
    }
  }
  void reset() { gpu.put(state, zero.data(), zero.size()); }
  void validate(int n) {
    require(n > 0 && n <= cfg.max_seq, "token count outside max_seq");
  }
};

Qwen4Engine::Qwen4Engine(const EngineConfig &c)
    : impl(std::make_unique<Impl>(c)) {}
Qwen4Engine::~Qwen4Engine() = default;

LayerBucketProfile Qwen4Engine::status() const {
  auto p = impl->info;
  auto mem = probe_process_mem();
  p.vm_rss_kb = mem.vm_rss_kb;
  p.vm_swap_kb = mem.vm_swap_kb;
  p.eviction_readable = read_amd_evicted_vram_kib(&p.amd_evicted_vram_kib);
  for (auto &e : std::filesystem::directory_iterator("/proc/self/fdinfo")) {
    std::ifstream f(e.path());
    std::string line;
    while (std::getline(f, line)) {
      uint64_t v;
      if (std::sscanf(line.c_str(), "amd-evicted-vram: %lu", &v) == 1) {
        p.eviction_readable = true;
        p.amd_evicted_vram_kib = std::max(p.amd_evicted_vram_kib, v);
      }
    }
  }
  return p;
}

void Qwen4Engine::run_decode_step(int token, int pos, int32_t *ids,
                                  LayerBucketProfile *p) {
  require(p && pos >= 0 && pos < impl->cfg.max_seq && token >= 0 && token < V,
          "invalid decode step");
  *p = impl->info;
  auto t = Clock::now();
  impl->pass(token, pos, 1, ids, *p, nullptr, true);
  p->total_ms = elapsed(t);
  p->tok_per_s = 1000 / p->total_ms;
}

void Qwen4Engine::run_decode_bench(int n, LayerBucketProfile *out,
                                   double *best) {
  impl->validate(n);
  require(out && best, "null decode result");
  LayerBucketProfile p;
  run_decode_step(1, 0, nullptr, &p);
  impl->reset();
  *best = 0;
  LayerBucketProfile sum;
  auto t = Clock::now();
  for (int i = 0; i < n; ++i) {
    run_decode_step(i ? impl->next_token : 0, i, nullptr, &p);
    *best = std::max(*best, p.tok_per_s);
    sum.hc_deltanet_ms += p.hc_deltanet_ms;
    sum.qsa_ms += p.qsa_ms;
    sum.engram_ple_ms += p.engram_ple_ms;
    sum.moe_gpu_ms += p.moe_gpu_ms;
    sum.moe_cpu_ms += p.moe_cpu_ms;
    sum.moe_wall_ms += p.moe_wall_ms;
    sum.lm_head_ms += p.lm_head_ms;
  }
  impl->step_ms = elapsed(t) / n;
  *out = status();
  auto &a = *out;
  a.total_ms = impl->step_ms;
  a.tok_per_s = 1000 / a.total_ms;
  a.hc_deltanet_ms = sum.hc_deltanet_ms / n;
  a.qsa_ms = sum.qsa_ms / n;
  a.engram_ple_ms = sum.engram_ple_ms / n;
  a.moe_gpu_ms = sum.moe_gpu_ms / n;
  a.moe_cpu_ms = sum.moe_cpu_ms / n;
  a.moe_wall_ms = sum.moe_wall_ms / n;
  a.lm_head_ms = sum.lm_head_ms / n;
  printf("40-layer synthetic PURE_AR %.3f tok/s BEST %.3f tok/s (%d steps)\n"
         "ms/t GPU events including dense projections, host PLE and overflow "
         "(overlap possible) | HC+DN %.3f QSA %.3f PLE %.3f MoE "
         "wall %.3f (GPU %.3f CPU %.3f) LM sign top-1024 %.3f total %.3f\n"
         "VmRSS %lu kB VmSwap %lu kB amd-evicted-vram %s\n",
         a.tok_per_s, *best, n, a.hc_deltanet_ms, a.qsa_ms, a.engram_ple_ms,
         a.moe_wall_ms, a.moe_gpu_ms, a.moe_cpu_ms, a.lm_head_ms, a.total_ms,
         a.vm_rss_kb, a.vm_swap_kb,
         a.eviction_readable
             ? (std::to_string(a.amd_evicted_vram_kib) + " KiB").c_str()
             : "unavailable");
}
void Qwen4Engine::run_prefill_bench(int n, PrefillBenchResult *out) {
  impl->validate(n);
  require(out, "null prefill result");
  impl->reset();
  double times[2] = {};
  LayerBucketProfile p;
  auto t = Clock::now();
  for (int pos = 0; pos < n;) {
    int b = std::min(n - pos, impl->cfg.prefill_chunk);
    impl->pass(pos, pos, b, nullptr, p, times, pos + b == n);
    pos += b;
  }
  double ms = elapsed(t), ops = 2. * n * L * H * H;
  require(times[0] > 0 && times[1] > 0, "missing GPU timing");
  *out = {n, ms, n * 1000 / ms, ops / times[0] / 1e9, ops / times[1] / 1e6};
}

void Qwen4Engine::run_spec_sim_bench(int n, bool mtp, SpecBenchResult *out) {
  impl->validate(n);
  require(out && impl->step_ms > 0, "measure decode before replay");
  *out = {};
  spec::TurboMtpController ctrl;
  ctrl.config.mtp_enabled = mtp;
  ctrl.config.sam_enabled = impl->cfg.use_sam;
  // SuffixAutomaton is the online SAM implementation exposed by speculation.
  spec::SuffixAutomaton sam;
  std::mt19937 rng(123);
  std::vector<int32_t> trace(n + 8);
  // Repeated spans with divergent tails exercise both acceptance and rejection.
  for (int i = 0; i < n + 8; ++i)
    trace[i] = i % 13 < 9 ? i % 13 : 100 + rng() % 200;
  for (int i = 0; i < n;) {
    int32_t draft[3];
    float conf[3];
    for (int j = 0; j < 3; ++j) {
      conf[j] = .2f + .79f * (rng() % 100) / 100;
      draft[j] = trace[i + j] + int(rng() % 100 >= 100 * conf[j]);
    }
    ctrl.config.sam_first_batch = 3 + out->steps % 4;
    auto b = ctrl.propose(trace.data(), i, draft, conf, 3, &sam);
    b.count = std::min(b.count, n - i - 1);
    int accepted;
    int emitted = spec::verify_greedy(b.tokens, b.count, trace.data() + i,
                                      n - i, nullptr, &accepted);
    ctrl.record_accept(b, accepted);
    out->proposed += b.count;
    out->accepted += accepted;
    ++out->steps;
    for (int j = 0; j < emitted; ++j)
      sam.extend(trace[i++]);
  }
  out->tok_per_s = 1000 * ctrl.telemetry.tokens_per_step() / impl->step_ms;
}
} // namespace navisalt::qwen4
