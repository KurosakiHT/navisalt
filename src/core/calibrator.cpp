#include "navisalt/calibrator.hpp"

#include "navisalt/gguf_reader.hpp"
#include "navisalt/hardware_probe.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <sstream>

namespace navisalt {

namespace {

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char ch : s) {
        switch (ch) {
            case '\\': out += "\\\\"; break;
            case '"': out += "\\\""; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out.push_back(ch); break;
        }
    }
    return out;
}

bool extract_json_string(const std::string& json, const std::string& key, std::string* out) {
    const std::string pat = "\"" + key + "\"";
    size_t p = json.find(pat);
    if (p == std::string::npos) return false;
    p = json.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    p = json.find('"', p + 1);
    if (p == std::string::npos) return false;
    ++p;
    std::string val;
    while (p < json.size() && json[p] != '"') {
        if (json[p] == '\\' && p + 1 < json.size()) {
            ++p;
            val.push_back(json[p]);
        } else {
            val.push_back(json[p]);
        }
        ++p;
    }
    if (p >= json.size()) return false;
    *out = std::move(val);
    return true;
}

bool extract_json_raw(const std::string& json, const std::string& key, std::string* out) {
    const std::string pat = "\"" + key + "\"";
    size_t p = json.find(pat);
    if (p == std::string::npos) return false;
    p = json.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < json.size() && std::isspace(static_cast<unsigned char>(json[p]))) ++p;
    size_t start = p;
    while (p < json.size() && json[p] != ',' && json[p] != '}' &&
           !std::isspace(static_cast<unsigned char>(json[p]))) {
        ++p;
    }
    if (p == start) return false;
    *out = json.substr(start, p - start);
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
    HardwareProfile p;
    std::string raw;
    extract_json_string(json, "cpu_model", &p.cpu_model);
    if (extract_json_raw(json, "cpu_threads", &raw)) p.cpu_threads = static_cast<uint32_t>(std::stoul(raw));
    if (extract_json_raw(json, "dram_read_gbps", &raw)) p.dram_read_gbps = std::stod(raw);
    if (extract_json_raw(json, "gpu_enabled", &raw)) p.gpu_enabled = (raw == "true");
    extract_json_string(json, "gpu_backend", &p.gpu_backend);
    extract_json_string(json, "gpu_name", &p.gpu_name);
    if (extract_json_raw(json, "gpu_vendor_id", &raw)) p.gpu_vendor_id = static_cast<uint32_t>(std::stoul(raw));
    if (extract_json_raw(json, "vram_total_bytes", &raw)) p.vram_total_bytes = std::stoull(raw);
    if (extract_json_raw(json, "vram_reserve_mib", &raw)) p.vram_reserve_mib = std::stoull(raw);
    if (extract_json_raw(json, "max_storage_buffer_range", &raw)) p.max_storage_buffer_range = std::stoull(raw);
    if (extract_json_raw(json, "pcie_h2d_gbps", &raw)) p.pcie_h2d_gbps = std::stod(raw);
    if (extract_json_raw(json, "pcie_d2h_gbps", &raw)) p.pcie_d2h_gbps = std::stod(raw);
    extract_json_string(json, "model_dir", &p.model_dir);
    if (extract_json_raw(json, "total_experts", &raw)) p.total_experts = std::stoull(raw);
    if (extract_json_raw(json, "estimated_expert_bytes", &raw)) p.estimated_expert_bytes = std::stoull(raw);
    if (extract_json_raw(json, "dense_overhead_bytes", &raw)) p.dense_overhead_bytes = std::stoull(raw);
    if (extract_json_raw(json, "max_vram_experts", &raw)) p.max_vram_experts = std::stoull(raw);
    if (extract_json_raw(json, "cpu_overflow_experts", &raw)) p.cpu_overflow_experts = std::stoull(raw);
    if (extract_json_raw(json, "prefill_chunk_tokens", &raw)) p.prefill_chunk_tokens = static_cast<uint32_t>(std::stoul(raw));
    if (extract_json_raw(json, "vm_rss_kb", &raw)) p.vm_rss_kb = std::stoull(raw);
    if (extract_json_raw(json, "vm_swap_kb", &raw)) p.vm_swap_kb = std::stoull(raw);
    *out = std::move(p);
    return true;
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
