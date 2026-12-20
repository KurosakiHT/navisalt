#ifndef NAVISALT_HARDWARE_PROBE_HPP
#define NAVISALT_HARDWARE_PROBE_HPP

#include <cstdint>
#include <string>
#include <vector>

namespace navisalt {

struct CpuInfo {
    std::string model_name;
    uint32_t physical_cores = 0;
    uint32_t logical_cores = 0;
    bool avx2 = false;
    bool fma3 = false;
    bool f16c = false;
    bool avx_vnni = false;
    bool gfni = false;
    bool avx512f = false;
    uint64_t ram_total_kb = 0;
    uint64_t ram_available_kb = 0;
    uint64_t l3_cache_kb = 0;
};

struct ProcessMemStats {
    uint64_t vm_rss_kb = 0;
    uint64_t vm_swap_kb = 0;
};

struct GpuInfo {
    bool available = false;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    uint32_t device_type = 0; // 2 = discrete, 1 = integrated
    uint32_t api_version = 0;
    uint32_t driver_version = 0;
    std::string device_name;
    uint64_t device_local_bytes = 0;
    uint64_t host_visible_bytes = 0;
    uint64_t bar_heap_bytes = 0;
    uint64_t max_storage_buffer_range = 0;
    bool shader_integer_dot_product = false;
    bool has_evicted_vram_metric = false;
    uint64_t amd_evicted_vram_kib = 0;
    std::string error;
};

struct HardwareInfo {
    CpuInfo cpu;
    GpuInfo gpu;
    ProcessMemStats mem;
};

CpuInfo probe_cpu();
ProcessMemStats probe_process_mem();
GpuInfo probe_gpu_vulkan();
HardwareInfo probe_hardware();
bool read_amd_evicted_vram_kib(uint64_t* out_kib);

} // namespace navisalt

#endif // NAVISALT_HARDWARE_PROBE_HPP
