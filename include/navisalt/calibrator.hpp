#ifndef NAVISALT_CALIBRATOR_HPP
#define NAVISALT_CALIBRATOR_HPP

#include "navisalt/plugin_registry.hpp"

#include <cstdint>
#include <string>

namespace navisalt {

struct HardwareProfile {
    std::string cpu_model;
    uint32_t cpu_threads = 6;
    double dram_read_gbps = 0.0;

    bool gpu_enabled = false;
    std::string gpu_backend;
    std::string gpu_name;
    uint32_t gpu_vendor_id = 0;
    uint64_t vram_total_bytes = 0;
    uint64_t vram_reserve_mib = 512;
    uint64_t max_storage_buffer_range = 0;
    double pcie_h2d_gbps = 0.0;
    double pcie_d2h_gbps = 0.0;

    std::string model_dir;
    uint64_t total_experts = 256;
    uint64_t estimated_expert_bytes = 0;
    uint64_t dense_overhead_bytes = 0;
    uint64_t max_vram_experts = 0;
    uint64_t cpu_overflow_experts = 0;
    uint32_t prefill_chunk_tokens = 256;
    uint64_t vm_rss_kb = 0;
    uint64_t vm_swap_kb = 0;

    std::string to_json() const;
    static bool from_json(const std::string& json, HardwareProfile* out, std::string* err = nullptr);
};

HardwareProfile run_calibration(const PluginRegistry& registry,
                                const std::string& model_dir,
                                uint64_t vram_reserve_mib = 512);

} // namespace navisalt

#endif // NAVISALT_CALIBRATOR_HPP
