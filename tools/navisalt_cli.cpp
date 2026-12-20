#include "navisalt/calibrator.hpp"
#include "navisalt/gguf_reader.hpp"
#include "navisalt/hardware_probe.hpp"
#include "navisalt/plugin_registry.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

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
              << "  navisalt info [--plugin-dir <dir>]\n"
              << "  navisalt calibrate [--plugin-dir <dir>] [--model <dir>] [--reserve-mib <N>] [--out <file>]\n"
              << "  navisalt inspect-model <path-to-gguf-or-dir>\n";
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
        print_usage();
        return 1;
    }
    const std::string cmd = argv[1];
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
            if (arg == "--plugin-dir" && i + 1 < argc) plugin_dir = argv[++i];
            else if (arg == "--model" && i + 1 < argc) model_dir = argv[++i];
            else if (arg == "--reserve-mib" && i + 1 < argc) reserve_mib = std::stoull(argv[++i]);
            else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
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
    print_usage();
    return 1;
}
