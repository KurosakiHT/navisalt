#include "navisalt/calibrator.hpp"

#include "navisalt/gguf_reader.hpp"
#include "navisalt/hardware_probe.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <sstream>

namespace navisalt {

namespace {

enum class ExtractStatus { missing, ok, invalid };

std::string json_escape(const std::string& s) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(s.size() + 8);
    for (char ch : s) {
        switch (ch) {
            case '\\': out += "\\\\"; break;
            case '"': out += "\\\""; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: {
                const auto uc = static_cast<unsigned char>(ch);
                if (uc < 0x20) {
                    out += "\\u00";
                    out.push_back(kHex[uc >> 4]);
                    out.push_back(kHex[uc & 0x0f]);
                } else {
                    out.push_back(ch);
                }
                break;
            }
        }
    }
    return out;
}

ExtractStatus locate_json_value(const std::string& json, const std::string& key, size_t* out,
                                std::string* err) {
    const std::string pat = "\"" + key + "\"";
    size_t p = json.find(pat);
    if (p == std::string::npos) return ExtractStatus::missing;
    p = json.find(':', p + pat.size());
    if (p == std::string::npos) {
        if (err) *err = "missing ':' after JSON key \"" + key + "\"";
        return ExtractStatus::invalid;
    }
    ++p;
    while (p < json.size() && std::isspace(static_cast<unsigned char>(json[p]))) ++p;
    if (p >= json.size()) {
        if (err) *err = "missing JSON value for key \"" + key + "\"";
        return ExtractStatus::invalid;
    }
    *out = p;
    return ExtractStatus::ok;
}

bool parse_hex4(const std::string& s, size_t pos, uint32_t* out) {
    if (pos + 4 > s.size()) return false;
    uint32_t v = 0;
    for (size_t i = 0; i < 4; ++i) {
        const char c = s[pos + i];
        v <<= 4;
        if (c >= '0' && c <= '9') {
            v |= static_cast<uint32_t>(c - '0');
        } else if (c >= 'a' && c <= 'f') {
            v |= static_cast<uint32_t>(c - 'a' + 10);
        } else if (c >= 'A' && c <= 'F') {
            v |= static_cast<uint32_t>(c - 'A' + 10);
        } else {
            return false;
        }
    }
    *out = v;
    return true;
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7f) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7ff) {
        out.push_back(static_cast<char>(0xc0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else if (cp <= 0xffff) {
        out.push_back(static_cast<char>(0xe0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else {
        out.push_back(static_cast<char>(0xf0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    }
}

ExtractStatus extract_json_string(const std::string& json, const std::string& key, std::string* out,
                                  std::string* err) {
    size_t p = 0;
    const ExtractStatus located = locate_json_value(json, key, &p, err);
    if (located != ExtractStatus::ok) return located;
    const auto bad = [&](const char* reason) {
        if (err) *err = "invalid JSON string for key \"" + key + "\": " + reason;
        return ExtractStatus::invalid;
    };
    if (json[p] != '"') return bad("expected string");
    ++p;
    std::string val;
    while (p < json.size()) {
        const auto c = static_cast<unsigned char>(json[p]);
        if (c == '"') {
            ++p;
            *out = std::move(val);
            return ExtractStatus::ok;
        }
        if (c == '\\') {
            ++p;
            if (p >= json.size()) return bad("incomplete escape");
            const char esc = json[p++];
            switch (esc) {
                case '\\': val.push_back('\\'); break;
                case '"': val.push_back('"'); break;
                case '/': val.push_back('/'); break;
                case 'b': val.push_back('\b'); break;
                case 'f': val.push_back('\f'); break;
                case 'n': val.push_back('\n'); break;
                case 'r': val.push_back('\r'); break;
                case 't': val.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(json, p, &cp)) return bad("invalid \\u escape");
                    p += 4;
                    if (cp >= 0xd800 && cp <= 0xdbff) {
                        if (p + 2 > json.size() || json[p] != '\\' || json[p + 1] != 'u') {
                            return bad("incomplete surrogate pair");
                        }
                        p += 2;
                        uint32_t lo = 0;
                        if (!parse_hex4(json, p, &lo)) return bad("invalid low surrogate");
                        p += 4;
                        if (lo < 0xdc00 || lo > 0xdfff) return bad("invalid low surrogate");
                        cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
                    } else if (cp >= 0xdc00 && cp <= 0xdfff) {
                        return bad("unexpected low surrogate");
                    }
                    append_utf8(val, cp);
                    break;
                }
                default: return bad("unknown escape");
            }
            continue;
        }
        if (c < 0x20) return bad("unescaped control character");
        val.push_back(static_cast<char>(c));
        ++p;
    }
    return bad("unterminated string");
}

ExtractStatus extract_json_raw(const std::string& json, const std::string& key, std::string* out,
                               std::string* err) {
    size_t p = 0;
    const ExtractStatus located = locate_json_value(json, key, &p, err);
    if (located != ExtractStatus::ok) return located;
    const size_t start = p;
    while (p < json.size() && json[p] != ',' && json[p] != '}' &&
           !std::isspace(static_cast<unsigned char>(json[p]))) {
        ++p;
    }
    if (p == start) {
        if (err) *err = "empty JSON value for key \"" + key + "\"";
        return ExtractStatus::invalid;
    }
    *out = json.substr(start, p - start);
    return ExtractStatus::ok;
}

bool parse_uint_value(const std::string& raw, uint64_t max_value, uint64_t* out,
                      const std::string& key, std::string* err) {
    if (raw.empty()) {
        if (err) *err = "empty unsigned integer for JSON key \"" + key + "\"";
        return false;
    }
    uint64_t v = 0;
    const auto res = std::from_chars(raw.data(), raw.data() + raw.size(), v, 10);
    if (res.ec != std::errc{} || res.ptr != raw.data() + raw.size()) {
        if (err) *err = "invalid unsigned integer for JSON key \"" + key + "\"";
        return false;
    }
    if (v > max_value) {
        if (err) *err = "integer out of range for JSON key \"" + key + "\"";
        return false;
    }
    *out = v;
    return true;
}

bool parse_double_value(const std::string& raw, double* out, const std::string& key,
                        std::string* err) {
    if (raw.empty()) {
        if (err) *err = "empty number for JSON key \"" + key + "\"";
        return false;
    }
    double v = 0.0;
    const auto res = std::from_chars(raw.data(), raw.data() + raw.size(), v,
                                     std::chars_format::general);
    if (res.ec != std::errc{} || res.ptr != raw.data() + raw.size() || !std::isfinite(v)) {
        if (err) *err = "invalid finite number for JSON key \"" + key + "\"";
        return false;
    }
    *out = v;
    return true;
}

std::string find_main_gguf(const std::string& model_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (model_dir.empty() || !fs::exists(model_dir, ec)) {
        return {};
    }
    if (fs::is_regular_file(model_dir, ec)) {
        return model_dir;
    }
    std::string best;
    uintmax_t best_size = 0;
    for (const auto& entry : fs::recursive_directory_iterator(model_dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const auto ext = entry.path().extension().string();
        if (ext != ".gguf") continue;
        const auto fname = entry.path().filename().string();
        if (fname.find("LoRA") != std::string::npos || fname.find("lora") != std::string::npos) {
            continue;
        }
        const uintmax_t sz = entry.file_size(ec);
        if (sz > best_size) {
            best_size = sz;
            best = entry.path().string();
        }
    }
    return best;
}

} // namespace

std::string HardwareProfile::to_json() const {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    oss << "{\n";
    oss << "  \"cpu_model\": \"" << json_escape(cpu_model) << "\",\n";
    oss << "  \"cpu_threads\": " << cpu_threads << ",\n";
    oss << "  \"dram_read_gbps\": " << dram_read_gbps << ",\n";
    oss << "  \"gpu_enabled\": " << (gpu_enabled ? "true" : "false") << ",\n";
    oss << "  \"gpu_backend\": \"" << json_escape(gpu_backend) << "\",\n";
    oss << "  \"gpu_name\": \"" << json_escape(gpu_name) << "\",\n";
    oss << "  \"gpu_vendor_id\": " << gpu_vendor_id << ",\n";
    oss << "  \"vram_total_bytes\": " << vram_total_bytes << ",\n";
    oss << "  \"vram_reserve_mib\": " << vram_reserve_mib << ",\n";
    oss << "  \"max_storage_buffer_range\": " << max_storage_buffer_range << ",\n";
    oss << "  \"pcie_h2d_gbps\": " << pcie_h2d_gbps << ",\n";
    oss << "  \"pcie_d2h_gbps\": " << pcie_d2h_gbps << ",\n";
    oss << "  \"model_dir\": \"" << json_escape(model_dir) << "\",\n";
    oss << "  \"total_experts\": " << total_experts << ",\n";
    oss << "  \"estimated_expert_bytes\": " << estimated_expert_bytes << ",\n";
    oss << "  \"dense_overhead_bytes\": " << dense_overhead_bytes << ",\n";
    oss << "  \"max_vram_experts\": " << max_vram_experts << ",\n";
    oss << "  \"cpu_overflow_experts\": " << cpu_overflow_experts << ",\n";
    oss << "  \"prefill_chunk_tokens\": " << prefill_chunk_tokens << ",\n";
    oss << "  \"vm_rss_kb\": " << vm_rss_kb << ",\n";
    oss << "  \"vm_swap_kb\": " << vm_swap_kb << "\n";
    oss << "}\n";
    return oss.str();
}

bool HardwareProfile::from_json(const std::string& json, HardwareProfile* out, std::string* err) {
    if (!out) {
        if (err) *err = "null output HardwareProfile";
        return false;
    }
    try {
        HardwareProfile p;
        const auto parse_string_field = [&](const char* key, std::string* dst) {
            return extract_json_string(json, key, dst, err) != ExtractStatus::invalid;
        };
        const auto parse_u32_field = [&](const char* key, uint32_t* dst) {
            std::string raw;
            const ExtractStatus st = extract_json_raw(json, key, &raw, err);
            if (st == ExtractStatus::missing) return true;
            if (st == ExtractStatus::invalid) return false;
            uint64_t v = 0;
            if (!parse_uint_value(raw, std::numeric_limits<uint32_t>::max(), &v, key, err)) {
                return false;
            }
            *dst = static_cast<uint32_t>(v);
            return true;
        };
        const auto parse_u64_field = [&](const char* key, uint64_t* dst) {
            std::string raw;
            const ExtractStatus st = extract_json_raw(json, key, &raw, err);
            if (st == ExtractStatus::missing) return true;
            if (st == ExtractStatus::invalid) return false;
            return parse_uint_value(raw, std::numeric_limits<uint64_t>::max(), dst, key, err);
        };
        const auto parse_double_field = [&](const char* key, double* dst) {
            std::string raw;
            const ExtractStatus st = extract_json_raw(json, key, &raw, err);
            if (st == ExtractStatus::missing) return true;
            if (st == ExtractStatus::invalid) return false;
            return parse_double_value(raw, dst, key, err);
        };
        const auto parse_bool_field = [&](const char* key, bool* dst) {
            std::string raw;
            const ExtractStatus st = extract_json_raw(json, key, &raw, err);
            if (st == ExtractStatus::missing) return true;
            if (st == ExtractStatus::invalid) return false;
            if (raw != "true" && raw != "false") {
                if (err) *err = "invalid boolean for JSON key \"" + std::string(key) + "\"";
                return false;
            }
            *dst = (raw == "true");
            return true;
        };

        if (!parse_string_field("cpu_model", &p.cpu_model) ||
            !parse_u32_field("cpu_threads", &p.cpu_threads) ||
            !parse_double_field("dram_read_gbps", &p.dram_read_gbps) ||
            !parse_bool_field("gpu_enabled", &p.gpu_enabled) ||
            !parse_string_field("gpu_backend", &p.gpu_backend) ||
            !parse_string_field("gpu_name", &p.gpu_name) ||
            !parse_u32_field("gpu_vendor_id", &p.gpu_vendor_id) ||
            !parse_u64_field("vram_total_bytes", &p.vram_total_bytes) ||
            !parse_u64_field("vram_reserve_mib", &p.vram_reserve_mib) ||
            !parse_u64_field("max_storage_buffer_range", &p.max_storage_buffer_range) ||
            !parse_double_field("pcie_h2d_gbps", &p.pcie_h2d_gbps) ||
            !parse_double_field("pcie_d2h_gbps", &p.pcie_d2h_gbps) ||
            !parse_string_field("model_dir", &p.model_dir) ||
            !parse_u64_field("total_experts", &p.total_experts) ||
            !parse_u64_field("estimated_expert_bytes", &p.estimated_expert_bytes) ||
            !parse_u64_field("dense_overhead_bytes", &p.dense_overhead_bytes) ||
            !parse_u64_field("max_vram_experts", &p.max_vram_experts) ||
            !parse_u64_field("cpu_overflow_experts", &p.cpu_overflow_experts) ||
            !parse_u32_field("prefill_chunk_tokens", &p.prefill_chunk_tokens) ||
            !parse_u64_field("vm_rss_kb", &p.vm_rss_kb) ||
            !parse_u64_field("vm_swap_kb", &p.vm_swap_kb)) {
            return false;
        }
        *out = std::move(p);
        return true;
    } catch (const std::exception& e) {
        if (err) *err = std::string("HardwareProfile JSON parse failed: ") + e.what();
        return false;
    }
}

HardwareProfile run_calibration(const PluginRegistry& registry,
                                const std::string& model_dir,
                                uint64_t vram_reserve_mib) {
    HardwareProfile prof;
    const HardwareInfo hw = probe_hardware();
    prof.cpu_model = hw.cpu.model_name;
    prof.cpu_threads = hw.cpu.physical_cores > 0 ? hw.cpu.physical_cores : 6;
    prof.vram_reserve_mib = vram_reserve_mib;
    prof.model_dir = model_dir;

    // Benchmark CPU AVX2 backend if loaded.
    const LoadedPlugin* cpu_plugin = registry.find(NAVISALT_PLUGIN_BACKEND, "avx2");
    if (cpu_plugin && cpu_plugin->as_backend()) {
        const auto* vt = cpu_plugin->as_backend();
        void* ctx = nullptr;
        if (vt->init && vt->init(&ctx, nullptr) == 0) {
            NavisaltBackendCaps caps{};
            if (vt->get_caps && vt->get_caps(ctx, &caps) == 0) {
                if (caps.num_threads > 0) {
                    prof.cpu_threads = caps.num_threads;
                }
            }
            if (vt->transfer_bench) {
                double read_gbps = 0.0;
                double dummy = 0.0;
                if (vt->transfer_bench(ctx, 256ull * 1024ull * 1024ull, &read_gbps, &dummy) == 0) {
                    prof.dram_read_gbps = read_gbps;
                }
            }
            if (vt->shutdown) {
                vt->shutdown(ctx);
            }
        }
    }

    // Benchmark GPU backend: prefer ROCm/HIP (rdna2_hip), fall back to Vulkan (rdna2_vk).
    auto try_gpu_plugin = [&](const char* backend_name) -> bool {
        const LoadedPlugin* gpu_plugin = registry.find(NAVISALT_PLUGIN_BACKEND, backend_name);
        if (!gpu_plugin || !gpu_plugin->as_backend()) return false;
        const auto* vt = gpu_plugin->as_backend();
        void* ctx = nullptr;
        if (!vt->init || vt->init(&ctx, nullptr) != 0) return false;
        NavisaltBackendCaps caps{};
        if (vt->get_caps && vt->get_caps(ctx, &caps) == 0 && caps.is_gpu != 0) {
            prof.gpu_enabled = true;
            prof.gpu_backend = backend_name;
            prof.gpu_name = caps.device_name;
            prof.gpu_vendor_id = caps.vendor_id;
            prof.vram_total_bytes = caps.vram_bytes;
            prof.max_storage_buffer_range = caps.max_buffer_bytes;
        }
        if (vt->transfer_bench) {
            double h2d = 0.0;
            double d2h = 0.0;
            if (vt->transfer_bench(ctx, 64ull * 1024ull * 1024ull, &h2d, &d2h) == 0) {
                prof.pcie_h2d_gbps = h2d;
                prof.pcie_d2h_gbps = d2h;
            }
        }
        if (vt->shutdown) {
            vt->shutdown(ctx);
        }
        return prof.gpu_enabled;
    };

    if (!try_gpu_plugin("rdna2_hip")) {
        (void)try_gpu_plugin("rdna2_vk");
    }

    // Fall back to hardware probe metadata if GPU plugin unavailable.
    if (!prof.gpu_enabled && hw.gpu.available) {
        prof.gpu_name = hw.gpu.device_name;
        prof.gpu_vendor_id = hw.gpu.vendor_id;
        prof.vram_total_bytes = hw.gpu.device_local_bytes;
        prof.max_storage_buffer_range = hw.gpu.max_storage_buffer_range;
    }

    // Defaults calibrated for Qwen4-35B-A3B tiered v2 cache:
    // ~37.5 MiB per expert slot across all 40 layers, ~1.8 GiB dense + KV + staging.
    constexpr uint64_t kDefaultExpertBytes = 38ull * 1024ull * 1024ull;
    constexpr uint64_t kDefaultDenseOverheadBytes = 1900ull * 1024ull * 1024ull;
    prof.total_experts = 256;
    prof.estimated_expert_bytes = kDefaultExpertBytes;
    prof.dense_overhead_bytes = kDefaultDenseOverheadBytes;

    // Refine expert count / estimate from GGUF header if model_dir is provided.
    const std::string gguf_path = find_main_gguf(model_dir);
    if (!gguf_path.empty()) {
        GgufReader reader;
        if (reader.open(gguf_path)) {
            const GgufModelSummary sum = reader.summarize();
            if (sum.expert_count > 0) {
                prof.total_experts = sum.expert_count;
            }
            if (sum.expert_tensor_bytes > 0 && prof.total_experts > 0) {
                // Tiered v2 cache packs routed experts more tightly than raw GGUF (~0.48x)
                // when A2-8L/H25 quantized; clamp to realistic floor.
                const uint64_t raw_per_exp = sum.expert_tensor_bytes / prof.total_experts;
                prof.estimated_expert_bytes = std::min<uint64_t>(raw_per_exp, kDefaultExpertBytes);
                if (prof.estimated_expert_bytes == 0) {
                    prof.estimated_expert_bytes = kDefaultExpertBytes;
                }
            }
        }
    }

    if (prof.gpu_enabled && prof.vram_total_bytes > 0) {
        const uint64_t reserve_bytes = prof.vram_reserve_mib * 1024ull * 1024ull;
        const uint64_t fixed = reserve_bytes + prof.dense_overhead_bytes;
        if (prof.vram_total_bytes > fixed && prof.estimated_expert_bytes > 0) {
            const uint64_t avail = prof.vram_total_bytes - fixed;
            prof.max_vram_experts = std::min<uint64_t>(prof.total_experts, avail / prof.estimated_expert_bytes);
        }
        prof.prefill_chunk_tokens = (prof.vram_total_bytes >= 8ull * 1024ull * 1024ull * 1024ull) ? 256u : 128u;
    } else {
        prof.max_vram_experts = 0;
        prof.prefill_chunk_tokens = 128u;
    }

    prof.cpu_overflow_experts = prof.total_experts > prof.max_vram_experts
        ? (prof.total_experts - prof.max_vram_experts)
        : 0;

    const ProcessMemStats mem = probe_process_mem();
    prof.vm_rss_kb = mem.vm_rss_kb;
    prof.vm_swap_kb = mem.vm_swap_kb;
    return prof;
}

} // namespace navisalt
