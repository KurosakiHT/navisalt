#include "http_server.hpp"
#include "kv_pool.hpp"
#include "slot_scheduler.hpp"

#include "navisalt/calibrator.hpp"
#include "navisalt/gguf_reader.hpp"
#include "navisalt/hardware_probe.hpp"
#include "navisalt/plugin_registry.hpp"
#include "navisalt/preset_config.hpp"
#include "navisalt_tui.hpp"

#ifdef NAVISALT_HAS_QWEN4_REAL
#include "qwen4_real_runtime.hpp"
#endif

#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

std::atomic<bool> g_serve_stop{false};

void serve_signal_handler(int) {
    g_serve_stop.store(true, std::memory_order_relaxed);
}

std::string default_plugin_dir(const char* argv0) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (argv0) {
        fs::path exe = fs::canonical(argv0, ec);
        if (!ec) {
            fs::path p = exe.parent_path() / "plugins";
            if (fs::exists(p, ec) && fs::is_directory(p, ec)) {
                return p.string();
            }
        }
    }
    if (fs::exists("build/plugins", ec)) return "build/plugins";
    return "plugins";
}

bool parse_i64(const std::string& text, int64_t min, int64_t max, int64_t& out) {
    if (text.empty()) return false;
    int64_t value = 0;
    const char* end = text.data() + text.size();
    const auto res = std::from_chars(text.data(), end, value);
    if (res.ec != std::errc{} || res.ptr != end || value < min || value > max) return false;
    out = value;
    return true;
}

bool parse_u64(const std::string& text, uint64_t max, uint64_t& out) {
    if (text.empty() || text[0] == '-') return false;
    uint64_t value = 0;
    const char* end = text.data() + text.size();
    const auto res = std::from_chars(text.data(), end, value);
    if (res.ec != std::errc{} || res.ptr != end || value > max) return false;
    out = value;
    return true;
}

bool parse_float_arg(const std::string& text, float lo, bool lo_inclusive, float hi, float& out) {
    if (text.empty()) return false;
    float value = 0.0f;
    const char* end = text.data() + text.size();
    const auto res = std::from_chars(text.data(), end, value);
    if (res.ec != std::errc{} || res.ptr != end || !std::isfinite(value)) return false;
    const bool lo_ok = lo_inclusive ? (value >= lo) : (value > lo);
    if (!lo_ok || value > hi) return false;
    out = value;
    return true;
}

int invalid_arg(const std::string& flag, const std::string& value, const char* expected) {
    std::cerr << "error: invalid value for " << flag << ": '" << value << "' (expected " << expected
              << ")\n";
    return 1;
}

std::string expand_home(const std::string& p) {
    if (!p.empty() && p[0] == '~') {
        const char* home = std::getenv("HOME");
        if (home) {
            return std::string(home) + p.substr(1);
        }
    }
    return p;
}

std::string fmt_gib(uint64_t bytes) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << (static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0)) << " GiB";
    return oss.str();
}

std::string fmt_mib(uint64_t bytes) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << (static_cast<double>(bytes) / (1024.0 * 1024.0)) << " MiB";
    return oss.str();
}

void print_usage() {
    std::cout << "Usage:\n"
              << "  navisalt                                    (opens TUI when run in a terminal)\n"
              << "  navisalt tui [--preset <name|file>] [--presets]  (alias: interface)\n"
              << "  navisalt monitor                                 (alias: attach; re-attach TUI to running server)\n"
              << "  navisalt info [--plugin-dir <dir>]\n"
              << "  navisalt calibrate [--plugin-dir <dir>] [--model <dir>] [--reserve-mib <N>] [--out <file>]\n"
              << "  navisalt inspect-model <path-to-gguf-or-dir>\n"
              << "  navisalt serve [--preset <name|file>] [--host <ip>] [--port <N>] [--model <dir>] [--max-slots <N>] [--max-queue <N>]\n"
              << "                 [--kv-blocks <N>] [--max-seq <N>] [--max-tokens <N>] [--reserve-mib <N>] [--threads <N>]\n"
              << "                 [--temp <T>] [--top-p <P>] [--top-k <K>] [--presence-penalty <F>]\n"
              << "                 [--mtp | --sam-only | --no-spec] [--no-think] [--sieve]\n"
              << "                 [--api-key <key>]   (or NAVISALT_API_KEY; auto-generated for non-loopback binds)\n";
}

int cmd_info(const std::string& plugin_dir) {
    const auto hw = navisalt::probe_hardware();
    std::cout << "=== navisalt hardware info ===\n";
    std::cout << "CPU: " << hw.cpu.model_name << "\n";
    std::cout << "  Cores: " << hw.cpu.physical_cores << "C/" << hw.cpu.logical_cores << "T"
              << ", L3: " << (hw.cpu.l3_cache_kb / 1024ull) << " MiB\n";
    std::cout << "  Flags: avx2=" << hw.cpu.avx2
              << " fma3=" << hw.cpu.fma3
              << " f16c=" << hw.cpu.f16c
              << " avx_vnni=" << hw.cpu.avx_vnni
              << " gfni=" << hw.cpu.gfni
              << " avx512f=" << hw.cpu.avx512f << "\n";
    std::cout << "  RAM: " << fmt_gib(hw.cpu.ram_total_kb * 1024ull)
              << " total, " << fmt_gib(hw.cpu.ram_available_kb * 1024ull) << " available\n";

    if (hw.gpu.available) {
        const uint32_t major = (hw.gpu.api_version >> 22) & 0x7fu;
        const uint32_t minor = (hw.gpu.api_version >> 12) & 0x3ffu;
        const uint32_t patch = hw.gpu.api_version & 0xfffu;
        std::cout << "GPU: " << hw.gpu.device_name << "\n";
        std::cout << "  Vendor/Device: 0x" << std::hex << hw.gpu.vendor_id
                  << " / 0x" << hw.gpu.device_id << std::dec
                  << ", Vulkan " << major << "." << minor << "." << patch << "\n";
        std::cout << "  VRAM heap: " << fmt_gib(hw.gpu.device_local_bytes)
                  << ", Host-visible: " << fmt_gib(hw.gpu.host_visible_bytes)
                  << ", BAR: " << fmt_mib(hw.gpu.bar_heap_bytes) << "\n";
        std::cout << "  maxStorageBufferRange: " << hw.gpu.max_storage_buffer_range
                  << ", shaderIntegerDotProduct=" << hw.gpu.shader_integer_dot_product << "\n";
        if (hw.gpu.has_evicted_vram_metric) {
            std::cout << "  amd-evicted-vram: " << hw.gpu.amd_evicted_vram_kib << " KiB\n";
        }
    } else {
        std::cout << "GPU: unavailable (" << hw.gpu.error << ")\n";
    }

    navisalt::PluginRegistry reg;
    std::vector<std::string> errs;
    const size_t n = reg.load_directory(plugin_dir, &errs);
    std::cout << "Plugins (" << plugin_dir << "): " << n << " loaded\n";
    for (const auto& p : reg.plugins()) {
        const char* kind = (p.desc->kind == NAVISALT_PLUGIN_BACKEND) ? "backend"
                         : (p.desc->kind == NAVISALT_PLUGIN_QUANT) ? "quant" : "model";
        std::cout << "  - [" << kind << "] " << p.desc->name << " v"
                  << (p.desc->version ? p.desc->version : "?") << " (" << p.path << ")\n";
    }
    for (const auto& e : errs) {
        std::cout << "  ! " << e << "\n";
    }

    if (const auto* hip_p = reg.find(NAVISALT_PLUGIN_BACKEND, "rdna2_hip")) {
        const auto* vt = hip_p->as_backend();
        void* ctx = nullptr;
        if (vt && vt->init && vt->init(&ctx, nullptr) == 0) {
            NavisaltBackendCaps caps{};
            if (vt->get_caps && vt->get_caps(ctx, &caps) == 0) {
                std::cout << "ROCm/HIP backend: " << caps.device_name
                          << " (VRAM=" << fmt_gib(caps.vram_bytes)
                          << ", max_buf=" << fmt_gib(caps.max_buffer_bytes)
                          << ", dp4a=" << caps.supports_dp4a << ")\n";
            }
            if (vt->shutdown) vt->shutdown(ctx);
        }
    }

    std::cout << "Process: VmRSS=" << (hw.mem.vm_rss_kb / 1024ull)
              << " MiB, VmSwap=" << hw.mem.vm_swap_kb << " kB\n";
    return 0;
}

int cmd_calibrate(const std::string& plugin_dir, const std::string& model_dir,
                  uint64_t reserve_mib, const std::string& out_path) {
    navisalt::PluginRegistry reg;
    std::vector<std::string> errs;
    reg.load_directory(plugin_dir, &errs);
    for (const auto& e : errs) {
        std::cerr << "[warn] " << e << "\n";
    }

    const navisalt::HardwareProfile prof = navisalt::run_calibration(reg, expand_home(model_dir), reserve_mib);
    const std::string json = prof.to_json();
    std::cout << json;

    if (!out_path.empty()) {
        std::ofstream ofs(expand_home(out_path));
        if (!ofs.is_open()) {
            std::cerr << "error: cannot write profile to " << out_path << "\n";
            return 1;
        }
        ofs << json;
    }
    return 0;
}

int inspect_one_gguf(const std::string& path) {
    navisalt::GgufReader reader;
    std::string err;
    if (!reader.open(path, &err)) {
        std::cerr << "error: " << err << "\n";
        return 1;
    }
    const auto s = reader.summarize();
    const auto mem = navisalt::probe_process_mem();
    std::cout << "=== GGUF Summary ===\n";
    std::cout << "File: " << s.path << " (" << fmt_gib(s.file_size_bytes) << ")\n";
    std::cout << "Header: GGUF v" << s.version
              << ", align=" << s.alignment
              << ", data_offset=" << s.data_offset
              << ", tensors=" << s.tensor_count
              << ", kv=" << s.metadata_kv_count << "\n";
    std::cout << "Arch: " << (s.architecture.empty() ? "?" : s.architecture)
              << ", Name: " << (s.model_name.empty() ? "?" : s.model_name) << "\n";
    std::cout << "Shape: layers=" << s.layer_count
              << ", experts=" << s.expert_count
              << " (used=" << s.experts_used_count << ")"
              << ", hidden=" << s.hidden_dim
              << ", ctx=" << s.context_length
              << ", vocab=" << s.vocab_size << "\n";
    std::cout << "Tensors: total=" << fmt_gib(s.total_tensor_bytes)
              << ", expert_tensors=" << fmt_gib(s.expert_tensor_bytes) << "\n";
    std::cout << "Quant breakdown:\n";
    for (const auto& q : s.quant_breakdown) {
        std::cout << "  " << std::setw(10) << std::left << q.type_name << std::right
                  << "  tensors=" << std::setw(5) << q.tensor_count
                  << "  bytes=" << fmt_gib(q.total_bytes) << "\n";
    }
    std::cout << "Process: VmRSS=" << (mem.vm_rss_kb / 1024ull)
              << " MiB, VmSwap=" << mem.vm_swap_kb << " kB\n";
    return 0;
}

std::string model_id_from_dir(const std::string& model_dir) {
    const std::string default_id = "navisalt-qwen4-35b-a3b";
    if (model_dir.empty()) return default_id;
    std::string s = expand_home(model_dir);
    while (s.size() > 1 && s.back() == '/') s.pop_back();
    const size_t slash = s.find_last_of('/');
    const std::string name = slash == std::string::npos ? s : s.substr(slash + 1);
    return name.empty() ? default_id : name;
}

uint64_t hash_prompt(const std::string& text) {
    uint64_t h = 1469598103934665603ULL;
    for (const char ch : text) {
        h ^= static_cast<unsigned char>(ch);
        h *= 1099511628211ULL;
    }
    return h;
}

int count_tokens(const std::string& text) {
    int count = 0;
    bool in_word = false;
    for (const char c : text) {
        const bool space = (c == ' ' || c == '\n' || c == '\t' || c == '\r');
        if (!space && !in_word) {
            ++count;
            in_word = true;
        } else if (space) {
            in_word = false;
        }
    }
    return count > 0 ? count : 1;
}

int cmd_serve(const std::string& host, int port, const std::string& model_dir,
              int max_slots, size_t max_queue, const navisalt::serving::KvPoolConfig& kv_cfg,
              int max_seq, int reserve_mib, int threads, bool no_think, bool use_sieve,
              const std::string& api_key, const std::string& spec_mode = "none",
              float default_temp = 0.0f, float top_p = 0.95f, int top_k = 20,
              int max_tokens = 0, float presence_penalty = 0.0f) {
    std::string effective_key = api_key;
    if (!navisalt::is_loopback_host(host) && effective_key.empty()) {
        effective_key = navisalt::generate_api_key();
        std::cerr << "[navisalt] non-loopback bind (" << host
                  << ") — auto-generated API key: " << effective_key << std::endl;
    }
    const std::string model_id = model_id_from_dir(model_dir);

    std::mutex serve_mu;
    uint64_t next_req_id = 1;
    uint64_t tick = 1;

#ifdef NAVISALT_HAS_QWEN4_REAL
    std::mutex runtime_mu;
    std::unique_ptr<navisalt::qwen4::Qwen4RealRuntime> real_runtime;
    if (!model_dir.empty()) {
        try {
            navisalt::qwen4::RealRunConfig cfg;
            cfg.model_dir = expand_home(model_dir);
            cfg.max_seq = max_seq;
            cfg.vram_reserve_mib = reserve_mib;
            cfg.threads = threads;
            cfg.use_sieve_lm_head = use_sieve;
            cfg.no_think = no_think;
            cfg.top_p = top_p;
            cfg.top_k = top_k;
            cfg.presence_penalty = presence_penalty;
            if (spec_mode == "mtp") cfg.spec_mode = navisalt::qwen4::SpecMode::MTP;
            else if (spec_mode == "sam-only") cfg.spec_mode = navisalt::qwen4::SpecMode::SAM_ONLY;
            else cfg.spec_mode = navisalt::qwen4::SpecMode::NONE;
            std::cerr << std::fixed << std::setprecision(2)
                      << "[navisalt] loading model: " << cfg.model_dir
                      << " (spec=" << spec_mode
                      << ", temp=" << default_temp
                      << ", top_p=" << top_p
                      << ", top_k=" << top_k
                      << ", presence_penalty=" << presence_penalty
                      << ", max_seq=" << max_seq;
            if (max_tokens > 0) std::cerr << ", max_tokens=" << max_tokens;
            std::cerr << ", reserve=" << reserve_mib << " MiB"
                      << ", threads=" << threads << ")..."
                      << std::defaultfloat << std::endl;
            const auto load_t0 = std::chrono::steady_clock::now();
            real_runtime = std::make_unique<navisalt::qwen4::Qwen4RealRuntime>(cfg);
            navisalt::qwen4::RealRunStats warmup;
            real_runtime->generate("hello", 1, 0.0f, false, nullptr, &warmup, false);
            const double load_s =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count();
            std::cerr << std::fixed << std::setprecision(2)
                      << "[navisalt] model ready in " << load_s << "s"
                      << " (spec=" << spec_mode
                      << ", VRAM experts=" << warmup.vram_experts_per_layer << "/256"
                      << ", VmRSS=" << (warmup.vm_rss_kb / 1024ull) << " MiB"
                      << ", VmSwap=" << warmup.vm_swap_kb << " kB)"
                      << std::defaultfloat << std::endl;
        } catch (const std::exception& e) {
            std::cerr << "error: failed to load real model runtime: " << e.what() << "\n";
            return 1;
        }
    }
    // Real runtime owns its GPU KV cache sized to max_seq; only attach the
    // synthetic CPU Int8KvPool when running in placeholder mode.
    std::unique_ptr<navisalt::serving::Int8KvPool> kv_pool;
    if (!real_runtime) {
        kv_pool = std::make_unique<navisalt::serving::Int8KvPool>(kv_cfg);
    }
    navisalt::serving::SlotScheduler scheduler(max_slots, max_queue, kv_pool.get());
#else
    (void)max_seq;
    (void)reserve_mib;
    (void)threads;
    (void)no_think;
    (void)use_sieve;
    (void)spec_mode;
    navisalt::serving::Int8KvPool kv_pool(kv_cfg);
    navisalt::serving::SlotScheduler scheduler(max_slots, max_queue, &kv_pool);
#endif

    std::atomic<bool> live_no_think{no_think};
    navisalt::GenerateFn gen_fn =
        [&](const navisalt::ChatRequest& req,
            const std::function<bool(const navisalt::GenerationChunk&)>& emit) -> bool {
        const int prompt_tokens = count_tokens(req.prompt);
        const uint64_t prefix_hash = hash_prompt(req.prompt);
        uint64_t req_id = 0;
        {
            std::lock_guard<std::mutex> lock(serve_mu);
            navisalt::serving::AdmissionRequest admission;
            admission.req_id = next_req_id++;
            req_id = admission.req_id;
            admission.prompt = req.prompt;
            admission.max_new_tokens = req.max_tokens > 0 ? req.max_tokens : 1;
            admission.prompt_tokens = prompt_tokens;
            admission.enqueued_tick = tick++;
            admission.prefix_hash = prefix_hash;
            if (!scheduler.submit(admission)) {
                std::cerr << "[navisalt] req#" << req_id
                          << " rejected by scheduler (prompt_tokens=" << prompt_tokens
                          << ", max_queue=" << max_queue
                          << ", kv_blocks=" << kv_cfg.total_blocks << ")" << std::endl;
                return false;
            }
        }

        navisalt::serving::RunningSlot slot;
        for (;;) {
            uint64_t admit_tick = 0;
            {
                std::lock_guard<std::mutex> lock(serve_mu);
                admit_tick = tick++;
            }
            const navisalt::serving::AdmitStatus status =
                scheduler.admit_request(req_id, admit_tick, &slot);
            if (status == navisalt::serving::AdmitStatus::Admitted) break;
            if (status == navisalt::serving::AdmitStatus::NotFound) {
                std::cerr << "[navisalt] req#" << req_id << " lost in scheduler queue"
                          << std::endl;
                return false;
            }
            if (g_serve_stop.load(std::memory_order_relaxed)) {
                scheduler.cancel(req_id);
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        bool slot_done = false;
        auto complete_slot = [&]() {
            if (slot_done) return;
            slot_done = true;
            std::lock_guard<std::mutex> lock(serve_mu);
            scheduler.complete_slot(slot.slot_id, tick++, false);
        };
        struct SlotFinish {
            std::function<void()> fn;
            ~SlotFinish() { fn(); }
        } slot_finish{complete_slot};

        bool ok = true;
        const auto req_t0 = std::chrono::steady_clock::now();
#ifdef NAVISALT_HAS_QWEN4_REAL
        if (real_runtime) {
            std::string generated;
            navisalt::qwen4::RealRunStats stats;
            const int n_predict = req.max_tokens > 0 ? req.max_tokens : 1;
            int produced = 0;
            bool aborted = false;
            std::string eff_prompt = req.prompt;
            std::string effort_hint;
            int no_think_override = -1;
            if (req.reasoning_effort == "off" || req.reasoning_effort == "none") {
                no_think_override = 1;
            } else if (req.reasoning_effort == "low") {
                no_think_override = 0;
                effort_hint = "Think briefly (1-2 short sentences) before answering.\n\n";
            } else if (req.reasoning_effort == "medium") {
                no_think_override = 0;
            } else if (req.reasoning_effort == "high") {
                no_think_override = 0;
                effort_hint =
                    "Think thoroughly step by step and verify your reasoning before answering.\n\n";
            }
            const bool eff_think =
                (no_think_override < 0) ? !live_no_think.load(std::memory_order_relaxed)
                                        : (no_think_override == 0);
            const bool use_chatml = !req.messages.empty();
            if (use_chatml) {
                eff_prompt = navisalt::format_qwen_chatml(req, eff_think, effort_hint);
            } else if (!effort_hint.empty()) {
                eff_prompt = effort_hint + req.prompt;
            }
            bool in_think = eff_think;
            bool trim_post_think = false;
            bool in_tool_call = false;
            bool tool_stop = false;
            int tool_call_seq = 0;
            std::string think_buf;
            std::string tool_buf;
            auto emit_split = [&](const std::string& reasoning, const std::string& text) -> bool {
                if (reasoning.empty() && text.empty()) return true;
                navisalt::GenerationChunk chunk;
                chunk.reasoning = reasoning;
                chunk.text = text;
                chunk.prompt_tokens =
                    stats.prefill_tokens > 0 ? stats.prefill_tokens : prompt_tokens;
                chunk.completion_tokens = produced;
                chunk.stop_reason = "stop";
                if (emit && !emit(chunk)) {
                    aborted = true;
                    return false;
                }
                return true;
            };
            auto emit_tool_call = [&](const navisalt::ToolCall& tc) -> bool {
                navisalt::GenerationChunk chunk;
                chunk.tool_calls.push_back(tc);
                chunk.prompt_tokens =
                    stats.prefill_tokens > 0 ? stats.prefill_tokens : prompt_tokens;
                chunk.completion_tokens = produced;
                chunk.stop_reason = "tool_calls";
                if (emit && !emit(chunk)) {
                    aborted = true;
                    return false;
                }
                return true;
            };
            auto handle_content_piece = [&](const std::string& piece) -> bool {
                if (!req.has_tools) {
                    return emit_split("", piece);
                }
                static constexpr char kToolOpen[] = "<tool_call>";
                static constexpr size_t kToolOpenLen = 11;
                static constexpr char kToolClose[] = "</tool_call>";
                static constexpr size_t kToolCloseLen = 12;
                tool_buf += piece;
                while (!tool_buf.empty()) {
                    if (in_tool_call) {
                        const size_t close_pos = tool_buf.find(kToolClose);
                        if (close_pos == std::string::npos) return true;
                        const std::string inner = tool_buf.substr(0, close_pos);
                        tool_buf.erase(0, close_pos + kToolCloseLen);
                        in_tool_call = false;
                        navisalt::ToolCall tc;
                        if (navisalt::parse_qwen_tool_call(inner, &tc)) {
                            tc.id = "call_" + std::to_string(req_id) + "_" +
                                    std::to_string(tool_call_seq++);
                            if (!emit_tool_call(tc)) return false;
                            tool_stop = true;
                            return false;
                        }
                        if (!emit_split(std::string(kToolOpen) + inner + kToolClose, "")) {
                            return false;
                        }
                        continue;
                    }
                    const size_t open_pos = tool_buf.find(kToolOpen);
                    if (open_pos != std::string::npos) {
                        const std::string before = tool_buf.substr(0, open_pos);
                        tool_buf.erase(0, open_pos + kToolOpenLen);
                        in_tool_call = true;
                        if (!before.empty() && !emit_split("", before)) return false;
                        continue;
                    }
                    size_t hold = 0;
                    const size_t max_hold = std::min(tool_buf.size(), kToolOpenLen - 1);
                    for (size_t len = max_hold; len > 0; --len) {
                        if (tool_buf.compare(tool_buf.size() - len, len, kToolOpen, len) == 0) {
                            hold = len;
                            break;
                        }
                    }
                    if (tool_buf.size() > hold) {
                        const std::string flush = tool_buf.substr(0, tool_buf.size() - hold);
                        tool_buf.erase(0, tool_buf.size() - hold);
                        if (!emit_split("", flush)) return false;
                    }
                    return true;
                }
                return true;
            };
            {
                std::lock_guard<std::mutex> runtime_lock(runtime_mu);
                try {
                    real_runtime->generate(
                        eff_prompt, n_predict, req.temperature, use_chatml, &generated, &stats,
                        false,
                        [&](const std::string& piece) -> bool {
                            ++produced;
                            if (in_think) {
                                static constexpr char kCloseTag[] = "</think>";
                                static constexpr size_t kCloseLen = 8;
                                static constexpr char kToolOpen[] = "<tool_call>";
                                static constexpr size_t kToolOpenLen = 11;
                                think_buf += piece;
                                const size_t pos = think_buf.find(kCloseTag);
                                const size_t tool_pos =
                                    req.has_tools ? think_buf.find(kToolOpen) : std::string::npos;
                                if (tool_pos != std::string::npos &&
                                    (pos == std::string::npos || tool_pos < pos)) {
                                    const std::string rpart = think_buf.substr(0, tool_pos);
                                    const std::string tpart = think_buf.substr(tool_pos);
                                    think_buf.clear();
                                    in_think = false;
                                    trim_post_think = false;
                                    if (!rpart.empty() && !emit_split(rpart, "")) return false;
                                    return handle_content_piece(tpart);
                                }
                                if (pos != std::string::npos) {
                                    const std::string rpart = think_buf.substr(0, pos);
                                    std::string apart = think_buf.substr(pos + kCloseLen);
                                    think_buf.clear();
                                    in_think = false;
                                    trim_post_think = true;
                                    size_t skip = 0;
                                    while (skip < apart.size() &&
                                           (apart[skip] == '\n' || apart[skip] == '\r')) {
                                        ++skip;
                                    }
                                    if (skip > 0) apart.erase(0, skip);
                                    if (!apart.empty()) trim_post_think = false;
                                    if (!rpart.empty() && !emit_split(rpart, "")) return false;
                                    if (!apart.empty()) return handle_content_piece(apart);
                                    return true;
                                }
                                size_t hold = 0;
                                const size_t max_close_hold =
                                    std::min(think_buf.size(), kCloseLen - 1);
                                for (size_t len = max_close_hold; len > 0; --len) {
                                    if (think_buf.compare(think_buf.size() - len, len, kCloseTag,
                                                          len) == 0) {
                                        hold = len;
                                        break;
                                    }
                                }
                                if (req.has_tools) {
                                    const size_t max_tool_hold =
                                        std::min(think_buf.size(), kToolOpenLen - 1);
                                    for (size_t len = max_tool_hold; len > hold; --len) {
                                        if (think_buf.compare(think_buf.size() - len, len,
                                                              kToolOpen, len) == 0) {
                                            hold = len;
                                            break;
                                        }
                                    }
                                }
                                if (think_buf.size() > hold) {
                                    const std::string flush =
                                        think_buf.substr(0, think_buf.size() - hold);
                                    think_buf.erase(0, think_buf.size() - hold);
                                    return emit_split(flush, "");
                                }
                                return true;
                            }
                            if (trim_post_think) {
                                size_t skip = 0;
                                while (skip < piece.size() &&
                                       (piece[skip] == '\n' || piece[skip] == '\r')) {
                                    ++skip;
                                }
                                if (skip == piece.size()) return true;
                                trim_post_think = false;
                                return handle_content_piece(piece.substr(skip));
                            }
                            return handle_content_piece(piece);
                        },
                        no_think_override);
                } catch (const std::exception& e) {
                    std::cerr << "error: real generation failed: " << e.what() << "\n";
                    return false;
                }
            }
            if (!aborted && !tool_stop) {
                if (in_think && !think_buf.empty()) {
                    emit_split(think_buf, "");
                    think_buf.clear();
                } else if (!tool_buf.empty()) {
                    if (in_tool_call) {
                        navisalt::ToolCall tc;
                        if (navisalt::parse_qwen_tool_call(tool_buf, &tc)) {
                            tc.id = "call_" + std::to_string(req_id) + "_" +
                                    std::to_string(tool_call_seq++);
                            if (emit_tool_call(tc)) {
                                tool_stop = true;
                            }
                        } else {
                            emit_split("<tool_call>" + tool_buf, "");
                        }
                    } else {
                        emit_split("", tool_buf);
                    }
                    tool_buf.clear();
                }
            }
            const int prompt_tok = stats.prefill_tokens > 0 ? stats.prefill_tokens : prompt_tokens;
            const int completion_tok =
                produced > 0 ? produced : (generated.empty() ? 0 : stats.decode_tokens + 1);
            ok = !aborted;
            if (ok) {
                navisalt::GenerationChunk last;
                last.done = true;
                last.prompt_tokens = prompt_tok;
                last.completion_tokens = completion_tok;
                last.stop_reason = tool_stop ? "tool_calls" : "stop";
                ok = !emit || emit(last);
            }
            const double req_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - req_t0)
                    .count();
            const double show_ms = stats.decode_ms > 0.0 ? stats.decode_ms : req_ms;
            const double show_tps = stats.decode_tok_s > 0.0
                                        ? stats.decode_tok_s
                                        : (show_ms > 0.0 ? (1000.0 * completion_tok / show_ms) : 0.0);
            std::cerr << std::fixed << std::setprecision(1)
                      << "[navisalt] req#" << req_id << (aborted ? " aborted" : " done")
                      << ": prefill=" << prompt_tok << " (cached=" << stats.prefix_cached_tokens
                      << ", " << stats.prefill_tok_s << " tok/s, " << stats.prefill_ms
                      << " ms) gen=" << completion_tok << " (" << show_tps << " tok/s, "
                      << show_ms << " ms) [vram_exp=" << stats.vram_experts_per_layer
                      << "/256, accept=" << stats.mean_accept_len << ", mtp=" << stats.mtp_ms
                      << "ms, verify=" << stats.verify_ms << "ms]" << std::defaultfloat
                      << std::endl;
            return ok;
        }
#endif
        const std::string first_text =
            "navisalt Phase 4 HTTP/scheduler loop response (model=" + model_id +
            ", slot=" + std::to_string(slot.slot_id) + "). ";
        const std::string second_text =
            "Trained-weight generation is not attached yet; this confirms OpenAI/Anthropic "
            "SSE framing, slot scheduling, and INT8 KV pool allocation/release with " +
            std::to_string(kv_cfg.total_blocks) + " blocks.";
        const int completion_tokens = count_tokens(first_text + second_text);

        navisalt::GenerationChunk first;
        first.text = first_text;
        first.prompt_tokens = prompt_tokens;
        first.completion_tokens = completion_tokens;
        first.stop_reason = "stop";
        ok = !emit || emit(first);

        if (ok) {
            navisalt::GenerationChunk last;
            last.text = second_text;
            last.done = true;
            last.prompt_tokens = prompt_tokens;
            last.completion_tokens = completion_tokens;
            last.stop_reason = "stop";
            ok = !emit || emit(last);
        }

        const double req_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - req_t0)
                .count();
        const double req_tps = req_ms > 0.0 ? (1000.0 * completion_tokens / req_ms) : 0.0;
        std::cerr << std::fixed << std::setprecision(1)
                  << "[navisalt] req#" << req_id << (ok ? " done" : " aborted")
                  << ": prompt=" << prompt_tokens << " gen=" << completion_tokens << " tok ("
                  << req_tps << " tok/s, " << req_ms << " ms)"
                  << std::defaultfloat << std::endl;

        complete_slot();
        return ok;
    };

    navisalt::HttpServer server(host, port, model_id, gen_fn, effective_key, max_seq,
                                default_temp, top_p, top_k, max_tokens, no_think,
                                presence_penalty);
    server.set_runtime_config_callback([&](const navisalt::RuntimeConfig& rc) {
        live_no_think.store(rc.no_think, std::memory_order_relaxed);
#ifdef NAVISALT_HAS_QWEN4_REAL
        if (real_runtime) {
            real_runtime->update_runtime_config(rc.top_p, rc.top_k, rc.presence_penalty,
                                                rc.no_think);
        }
#endif
    });
#ifdef NAVISALT_HAS_QWEN4_REAL
    if (real_runtime) {
        server.set_telemetry_callback([&]() -> navisalt::LiveTelemetry {
            const auto p = real_runtime->live_progress();
            navisalt::LiveTelemetry t;
            t.phase = p.phase;
            t.prefill_done = p.prefill_done;
            t.prefill_total = p.prefill_total;
            t.prefill_cached = p.prefill_cached;
            t.decode_done = p.decode_done;
            t.decode_limit = p.decode_limit;
            t.context_used = p.context_used;
            t.kv_vram_cap = p.kv_vram_cap;
            t.kv_spilled = p.kv_spilled;
            t.vram_experts = p.vram_experts;
            t.live_tok_s = p.tok_s;
            return t;
        });
    }
#endif

    g_serve_stop.store(false, std::memory_order_relaxed);
    struct sigaction sa {};
    sa.sa_handler = serve_signal_handler;
    ::sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    if (::sigaction(SIGINT, &sa, nullptr) != 0 || ::sigaction(SIGTERM, &sa, nullptr) != 0) {
        std::cerr << "error: failed to install signal handlers\n";
        return 1;
    }

    if (!server.start()) {
        std::cerr << "error: failed to bind http://" << host << ":" << port << "\n";
        return 1;
    }
    const int bound_port = server.bound_port();
    std::cout << "navisalt serve listening on http://" << host << ":" << bound_port
              << std::endl;
    std::cerr << "[navisalt] server ready: http://" << host << ":" << bound_port
              << "/ (WebUI) | API: /v1/chat/completions, /v1/messages, /v1/models"
              << " | /health | /metrics (Ctrl+C to stop)" << std::endl;

    while (!g_serve_stop.load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    std::cerr << "[navisalt] shutting down..." << std::endl;
    server.stop();
    return 0;
}

int cmd_tui(int argc, char** argv) {
    std::string preset_arg;
    bool show_presets = false;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--preset") {
            if (i + 1 >= argc) {
                std::cerr << "error: missing value for --preset\n";
                return 1;
            }
            preset_arg = argv[++i];
        } else if (arg == "--presets") {
            show_presets = true;
        } else {
            std::cerr << "error: unknown flag for tui: " << arg << "\n";
            return 1;
        }
    }
    if (!show_presets && preset_arg.empty()) {
        navisalt::RunningServerInfo running;
        if (navisalt::detect_running_server(&running)) {
            navisalt::run_navisalt_monitor_attach(running);
            return 0;
        }
    }
    navisalt::ServePreset preset;
    std::string preset_path;
    const auto hw = navisalt::probe_cpu();
    if (hw.physical_cores >= 1 && hw.physical_cores <= 256) {
        preset.threads = static_cast<int>(hw.physical_cores);
    }
    std::error_code ec;
    if (!std::filesystem::exists(navisalt::expand_user_path(preset.model), ec)) {
        const auto found = navisalt::discover_model_dirs();
        if (!found.empty()) preset.model = found.front();
    }
    if (!preset_arg.empty()) {
        preset_path = navisalt::resolve_preset_path(preset_arg);
        if (std::filesystem::exists(preset_path, ec)) {
            std::string err;
            if (!navisalt::load_serve_preset(preset_path, preset, &err)) {
                std::cerr << "error: failed to load preset '" << preset_path << "': " << err << "\n";
                return 1;
            }
        } else {
            preset.name = std::filesystem::path(preset_path).stem().string();
        }
    }
    const navisalt::TuiResult res = navisalt::run_navisalt_tui(preset, preset_path);
    if (res.action != navisalt::TuiAction::RUN_SERVER) return 0;

    navisalt::serving::KvPoolConfig kv_cfg;
    kv_cfg.total_blocks = res.preset.kv_blocks;
    std::string api_key = res.preset.api_key;
    if (api_key.empty()) {
        if (const char* env_key = std::getenv("NAVISALT_API_KEY")) api_key = env_key;
    }
#ifdef NAVISALT_HAS_NCURSES
    std::string self_exe;
    {
        char buf[4096];
        const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
        if (n > 0) {
            buf[n] = '\0';
            self_exe = buf;
        } else if (argc > 0 && argv[0]) {
            self_exe = argv[0];
        }
    }
    if (!self_exe.empty()) {
        navisalt::run_navisalt_monitor(self_exe, res.preset, res.saved_path, api_key);
        return 0;
    }
#endif
    std::cerr << "[navisalt] launching: "
              << navisalt::format_serve_command(res.preset, res.saved_path) << std::endl;
    if (!navisalt::is_loopback_host(res.preset.host) && !api_key.empty()) {
        std::cerr << "[navisalt] API key active for non-loopback bind (" << res.preset.host << ")";
        if (!res.saved_path.empty()) std::cerr << " (saved in " << res.saved_path << ")";
        std::cerr << std::endl;
    }
    return cmd_serve(res.preset.host, res.preset.port, res.preset.model,
                     res.preset.max_slots, res.preset.max_queue, kv_cfg,
                     res.preset.max_seq, res.preset.reserve_mib, res.preset.threads,
                     res.preset.no_think, res.preset.sieve, api_key, res.preset.spec,
                     res.preset.temp, res.preset.top_p, res.preset.top_k,
                     res.preset.max_tokens, res.preset.presence_penalty);
}

int cmd_inspect(const std::string& raw_target) {
    namespace fs = std::filesystem;
    const std::string target = expand_home(raw_target);
    std::error_code ec;
    if (!fs::exists(target, ec)) {
        std::cerr << "error: path does not exist: " << target << "\n";
        return 1;
    }
    if (fs::is_regular_file(target, ec)) {
        return inspect_one_gguf(target);
    }
    int rc = 0;
    size_t found = 0;
    for (const auto& entry : fs::recursive_directory_iterator(target, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const auto ext = entry.path().extension().string();
        if (ext == ".gguf" || ext == ".gguf_file") {
            ++found;
            if (inspect_one_gguf(entry.path().string()) != 0) rc = 1;
        }
    }
    if (found == 0) {
        std::cerr << "error: no GGUF files found under " << target << "\n";
        return 1;
    }
    return rc;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        if (::isatty(STDIN_FILENO) && ::isatty(STDOUT_FILENO)) {
            return cmd_tui(argc, argv);
        }
        print_usage();
        return 0;
    }
    const std::string cmd = argv[1];
    if (cmd == "-h" || cmd == "--help" || cmd == "help") {
        print_usage();
        return 0;
    }
    std::string plugin_dir = default_plugin_dir(argv[0]);
    std::string model_dir;
    std::string out_path;
    uint64_t reserve_mib = 512;

    if (cmd == "info") {
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--plugin-dir" && i + 1 < argc) plugin_dir = argv[++i];
        }
        return cmd_info(plugin_dir);
    }
    if (cmd == "calibrate") {
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--plugin-dir" || arg == "--model" || arg == "--reserve-mib" || arg == "--out") {
                if (i + 1 >= argc) {
                    std::cerr << "error: missing value for " << arg << "\n";
                    return 1;
                }
                const std::string val = argv[++i];
                if (arg == "--plugin-dir") plugin_dir = val;
                else if (arg == "--model") model_dir = val;
                else if (arg == "--out") out_path = val;
                else if (!parse_u64(val, std::numeric_limits<uint64_t>::max(), reserve_mib))
                    return invalid_arg(arg, val, "non-negative integer");
            }
        }
        return cmd_calibrate(plugin_dir, model_dir, reserve_mib, out_path);
    }
    if (cmd == "inspect-model") {
        if (argc < 3) {
            std::cerr << "error: inspect-model requires a file or directory path\n";
            return 1;
        }
        return cmd_inspect(argv[2]);
    }
    if (cmd == "tui" || cmd == "interface") {
        return cmd_tui(argc, argv);
    }
    if (cmd == "monitor" || cmd == "attach") {
        navisalt::RunningServerInfo running;
        if (navisalt::detect_running_server(&running)) {
            navisalt::run_navisalt_monitor_attach(running);
            return 0;
        }
        std::cerr << "No running navisalt server found (launch one with 'navisalt').\n";
        return 1;
    }
    if (cmd == "serve") {
        std::string host = "127.0.0.1";
        int port = 8080;
        std::string serve_model_dir;
        int max_slots = 4;
        size_t max_queue = 64;
        int max_seq = 2048;
        int max_tokens = 0;
        int reserve_mib = 512;
        int threads = 6;
        bool no_think = false;
        bool use_sieve = false;
        std::string spec_mode = "none";
        float default_temp = 0.0f;
        float top_p = 0.95f;
        int top_k = 20;
        float presence_penalty = 0.0f;
        std::string api_key;
        if (const char* env_key = std::getenv("NAVISALT_API_KEY")) api_key = env_key;
        navisalt::serving::KvPoolConfig kv_cfg;
        kv_cfg.total_blocks = 256;

        // First pass: load --preset if provided so CLI flags override preset values.
        for (int i = 2; i < argc; ++i) {
            if (std::string(argv[i]) == "--preset") {
                if (i + 1 >= argc) {
                    std::cerr << "error: missing value for --preset\n";
                    return 1;
                }
                const std::string preset_path = navisalt::resolve_preset_path(argv[++i]);
                navisalt::ServePreset preset;
                std::string err;
                if (!navisalt::load_serve_preset(preset_path, preset, &err)) {
                    std::cerr << "error: failed to load preset '" << preset_path << "': " << err << "\n";
                    return 1;
                }
                host = preset.host;
                port = preset.port;
                serve_model_dir = preset.model;
                max_slots = preset.max_slots;
                max_queue = preset.max_queue;
                kv_cfg.total_blocks = preset.kv_blocks;
                max_seq = preset.max_seq;
                max_tokens = preset.max_tokens;
                reserve_mib = preset.reserve_mib;
                threads = preset.threads;
                no_think = preset.no_think;
                use_sieve = preset.sieve;
                spec_mode = preset.spec;
                default_temp = preset.temp;
                top_p = preset.top_p;
                top_k = preset.top_k;
                presence_penalty = preset.presence_penalty;
                if (!preset.api_key.empty()) api_key = preset.api_key;
            }
        }

        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            auto take_string = [&](std::string& dst) -> bool {
                if (i + 1 >= argc) {
                    std::cerr << "error: missing value for " << arg << "\n";
                    return false;
                }
                dst = argv[++i];
                return true;
            };
            auto take_int = [&](int& dst, int64_t lo, int64_t hi, const char* expected) -> bool {
                if (i + 1 >= argc) {
                    std::cerr << "error: missing value for " << arg << "\n";
                    return false;
                }
                const std::string val = argv[++i];
                int64_t parsed = 0;
                if (!parse_i64(val, lo, hi, parsed)) {
                    invalid_arg(arg, val, expected);
                    return false;
                }
                dst = static_cast<int>(parsed);
                return true;
            };
            auto take_size = [&](size_t& dst, const char* expected) -> bool {
                if (i + 1 >= argc) {
                    std::cerr << "error: missing value for " << arg << "\n";
                    return false;
                }
                const std::string val = argv[++i];
                uint64_t parsed = 0;
                if (!parse_u64(val, static_cast<uint64_t>(std::numeric_limits<size_t>::max()),
                               parsed)) {
                    invalid_arg(arg, val, expected);
                    return false;
                }
                dst = static_cast<size_t>(parsed);
                return true;
            };
            auto take_float = [&](float& dst, float lo, bool lo_inc, float hi,
                                  const char* expected) -> bool {
                if (i + 1 >= argc) {
                    std::cerr << "error: missing value for " << arg << "\n";
                    return false;
                }
                const std::string val = argv[++i];
                if (!parse_float_arg(val, lo, lo_inc, hi, dst)) {
                    invalid_arg(arg, val, expected);
                    return false;
                }
                return true;
            };
            if (arg == "--preset") {
                ++i;
            } else if (arg == "--temp") {
                if (!take_float(default_temp, 0.0f, true, 2.0f, "0.0..2.0")) return 1;
            } else if (arg == "--top-p") {
                if (!take_float(top_p, 0.0f, false, 1.0f, "(0.0, 1.0]")) return 1;
            } else if (arg == "--top-k") {
                if (!take_int(top_k, 0, std::numeric_limits<int>::max(), ">= 0")) return 1;
            } else if (arg == "--presence-penalty") {
                if (!take_float(presence_penalty, 0.0f, true, 2.0f, "0.0..2.0")) return 1;
            } else if (arg == "--host") {
                if (!take_string(host)) return 1;
            } else if (arg == "--port") {
                if (!take_int(port, 0, 65535, "0..65535")) return 1;
            } else if (arg == "--model") {
                if (!take_string(serve_model_dir)) return 1;
            } else if (arg == "--max-slots") {
                if (!take_int(max_slots, 1, std::numeric_limits<int>::max(), ">= 1")) return 1;
            } else if (arg == "--max-queue") {
                if (!take_size(max_queue, "non-negative integer")) return 1;
            } else if (arg == "--kv-blocks") {
                if (!take_int(kv_cfg.total_blocks, 1, std::numeric_limits<int>::max(), ">= 1"))
                    return 1;
            } else if (arg == "--max-seq") {
                if (!take_int(max_seq, 1, std::numeric_limits<int>::max(), ">= 1")) return 1;
            } else if (arg == "--max-tokens") {
                if (!take_int(max_tokens, 1, std::numeric_limits<int>::max(), ">= 1")) return 1;
            } else if (arg == "--reserve-mib") {
                if (!take_int(reserve_mib, 0, std::numeric_limits<int>::max(), ">= 0")) return 1;
            } else if (arg == "--threads") {
                if (!take_int(threads, 1, 256, "1..256")) return 1;
            } else if (arg == "--api-key") {
                if (!take_string(api_key)) return 1;
            } else if (arg == "--no-think") {
                no_think = true;
            } else if (arg == "--sieve") {
                use_sieve = true;
            } else if (arg == "--mtp") {
                spec_mode = "mtp";
            } else if (arg == "--sam-only") {
                spec_mode = "sam-only";
            } else if (arg == "--no-spec") {
                spec_mode = "none";
            }
        }
        if (max_tokens > max_seq) {
            std::cerr << "error: --max-tokens (" << max_tokens << ") exceeds --max-seq ("
                      << max_seq << ")\n";
            return 1;
        }
        return cmd_serve(host, port, serve_model_dir, max_slots, max_queue, kv_cfg, max_seq,
                         reserve_mib, threads, no_think, use_sieve, api_key, spec_mode,
                         default_temp, top_p, top_k, max_tokens, presence_penalty);
    }
    print_usage();
    return 1;
}
