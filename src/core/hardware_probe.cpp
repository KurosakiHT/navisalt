#include "navisalt/hardware_probe.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace navisalt {

namespace {

std::string trim(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return s.substr(b, e - b);
}

bool has_flag(const std::string& flags_line, const char* target) {
    std::istringstream iss(flags_line);
    std::string tok;
    while (iss >> tok) {
        if (tok == target) return true;
    }
    return false;
}

uint64_t parse_kb_field(const std::string& line) {
    size_t colon = line.find(':');
    if (colon == std::string::npos) return 0;
    std::istringstream iss(line.substr(colon + 1));
    uint64_t val = 0;
    iss >> val;
    return val;
}

// Minimal self-contained Vulkan 1.3 ABI (zero libvulkan-dev dependency).
namespace vk {
using VkResult = int32_t;
using VkFlags = uint32_t;
using VkBool32 = uint32_t;
using VkDeviceSize = uint64_t;
using VkStructureType = int32_t;
using VkInstance = struct VkInstance_T*;
using VkPhysicalDevice = struct VkPhysicalDevice_T*;

constexpr VkStructureType STYPE_APPLICATION_INFO = 0;
constexpr VkStructureType STYPE_INSTANCE_CREATE_INFO = 1;
constexpr VkStructureType STYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES = 53;
constexpr VkStructureType STYPE_PHYSICAL_DEVICE_FEATURES_2 = 1000059000;
constexpr VkFlags MEMORY_DEVICE_LOCAL = 0x1;
constexpr VkFlags MEMORY_HOST_VISIBLE = 0x2;
constexpr VkFlags HEAP_DEVICE_LOCAL = 0x1;

struct VkApplicationInfo {
    VkStructureType sType;
    const void* pNext;
    const char* pApplicationName;
    uint32_t applicationVersion;
    const char* pEngineName;
    uint32_t engineVersion;
    uint32_t apiVersion;
};

struct VkInstanceCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    const VkApplicationInfo* pApplicationInfo;
    uint32_t enabledLayerCount;
    const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char* const* ppEnabledExtensionNames;
};

struct VkPhysicalDeviceLimitsPrefix {
    uint32_t unused[7];
    uint32_t maxStorageBufferRange;
};

struct VkPhysicalDeviceProperties {
    uint32_t apiVersion;
    uint32_t driverVersion;
    uint32_t vendorID;
    uint32_t deviceID;
    uint32_t deviceType;
    char deviceName[256];
    uint8_t pipelineCacheUUID[16];
    alignas(8) VkPhysicalDeviceLimitsPrefix limits;
    uint8_t remaining[1024];
};
static_assert(offsetof(VkPhysicalDeviceProperties, limits) == 296, "VkPhysicalDeviceProperties layout");

struct VkMemoryType {
    VkFlags propertyFlags;
    uint32_t heapIndex;
};

struct VkMemoryHeap {
    VkDeviceSize size;
    VkFlags flags;
};

struct VkPhysicalDeviceMemoryProperties {
    uint32_t memoryTypeCount;
    VkMemoryType memoryTypes[32];
    uint32_t memoryHeapCount;
    VkMemoryHeap memoryHeaps[16];
};

struct VkPhysicalDeviceVulkan13Features {
    VkStructureType sType;
    void* pNext;
    VkBool32 robustImageAccess;
    VkBool32 inlineUniformBlock;
    VkBool32 descriptorBindingInlineUniformBlockUpdateAfterBind;
    VkBool32 pipelineCreationCacheControl;
    VkBool32 privateData;
    VkBool32 shaderDemoteToHelperInvocation;
    VkBool32 shaderTerminateInvocation;
    VkBool32 subgroupSizeControl;
    VkBool32 computeFullSubgroups;
    VkBool32 synchronization2;
    VkBool32 textureCompressionASTC_HDR;
    VkBool32 shaderZeroInitializeWorkgroupMemory;
    VkBool32 dynamicRendering;
    VkBool32 shaderIntegerDotProduct;
    VkBool32 maintenance4;
};

struct VkPhysicalDeviceFeatures2 {
    VkStructureType sType;
    void* pNext;
    VkBool32 features[55];
};

using PFN_vkVoidFunction = void (*)();
using PFN_vkGetInstanceProcAddr = PFN_vkVoidFunction (*)(VkInstance, const char*);
using PFN_vkCreateInstance = VkResult (*)(const VkInstanceCreateInfo*, const void*, VkInstance*);
using PFN_vkDestroyInstance = void (*)(VkInstance, const void*);
using PFN_vkEnumeratePhysicalDevices = VkResult (*)(VkInstance, uint32_t*, VkPhysicalDevice*);
using PFN_vkGetPhysicalDeviceProperties = void (*)(VkPhysicalDevice, VkPhysicalDeviceProperties*);
using PFN_vkGetPhysicalDeviceMemoryProperties = void (*)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*);
using PFN_vkGetPhysicalDeviceFeatures2 = void (*)(VkPhysicalDevice, VkPhysicalDeviceFeatures2*);

template <typename Fn>
Fn load_fn(PFN_vkGetInstanceProcAddr gipa, VkInstance inst, const char* name) {
    PFN_vkVoidFunction p = gipa(inst, name);
    Fn out = nullptr;
    __builtin_memcpy(&out, &p, sizeof(out));
    return out;
}

} // namespace vk

} // namespace

CpuInfo probe_cpu() {
    CpuInfo info;
    std::ifstream cpuinfo("/proc/cpuinfo");
    if (cpuinfo.is_open()) {
        std::string line;
        std::string cur_phys_id = "0";
        std::set<std::string> core_keys;
        uint32_t logical = 0;
        std::string flags;
        while (std::getline(cpuinfo, line)) {
            if (line.rfind("processor", 0) == 0) {
                ++logical;
            } else if (line.rfind("model name", 0) == 0 && info.model_name.empty()) {
                size_t c = line.find(':');
                if (c != std::string::npos) info.model_name = trim(line.substr(c + 1));
            } else if (line.rfind("physical id", 0) == 0) {
                size_t c = line.find(':');
                if (c != std::string::npos) cur_phys_id = trim(line.substr(c + 1));
            } else if (line.rfind("core id", 0) == 0) {
                size_t c = line.find(':');
                if (c != std::string::npos) {
                    core_keys.insert(cur_phys_id + ":" + trim(line.substr(c + 1)));
                }
            } else if (line.rfind("flags", 0) == 0 && flags.empty()) {
                size_t c = line.find(':');
                if (c != std::string::npos) flags = line.substr(c + 1);
            }
        }
        info.logical_cores = logical;
        info.physical_cores = core_keys.empty() ? logical : static_cast<uint32_t>(core_keys.size());
        info.avx2 = has_flag(flags, "avx2");
        info.fma3 = has_flag(flags, "fma");
        info.f16c = has_flag(flags, "f16c");
        info.avx_vnni = has_flag(flags, "avx_vnni");
        info.gfni = has_flag(flags, "gfni");
        info.avx512f = has_flag(flags, "avx512f");
    }

    // Read L3 cache size from sysfs if present.
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path cache_dir("/sys/devices/system/cpu/cpu0/cache");
    if (fs::exists(cache_dir, ec)) {
        for (const auto& entry : fs::directory_iterator(cache_dir, ec)) {
            if (!entry.is_directory(ec)) continue;
            std::ifstream lvl(entry.path() / "level");
            int level = 0;
            if (lvl >> level && level == 3) {
                std::ifstream sz_f(entry.path() / "size");
                std::string sz_s;
                if (sz_f >> sz_s) {
                    uint64_t val = 0;
                    char unit = 0;
                    std::istringstream iss(sz_s);
                    iss >> val >> unit;
                    if (unit == 'K' || unit == 'k') info.l3_cache_kb = val;
                    else if (unit == 'M' || unit == 'm') info.l3_cache_kb = val * 1024ull;
                }
            }
        }
    }

    std::ifstream meminfo("/proc/meminfo");
    if (meminfo.is_open()) {
        std::string line;
        while (std::getline(meminfo, line)) {
            if (line.rfind("MemTotal:", 0) == 0) info.ram_total_kb = parse_kb_field(line);
            else if (line.rfind("MemAvailable:", 0) == 0) info.ram_available_kb = parse_kb_field(line);
        }
    }
    return info;
}

ProcessMemStats probe_process_mem() {
    ProcessMemStats m;
    std::ifstream status("/proc/self/status");
    if (status.is_open()) {
        std::string line;
        while (std::getline(status, line)) {
            if (line.rfind("VmRSS:", 0) == 0) m.vm_rss_kb = parse_kb_field(line);
            else if (line.rfind("VmSwap:", 0) == 0) m.vm_swap_kb = parse_kb_field(line);
        }
    }
    return m;
}

bool read_amd_evicted_vram_kib(uint64_t* out_kib) {
    if (!out_kib) return false;
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path drm_dir("/sys/class/drm");
    if (!fs::exists(drm_dir, ec)) return false;
    for (const auto& entry : fs::directory_iterator(drm_dir, ec)) {
        const auto name = entry.path().filename().string();
        if (name.rfind("card", 0) != 0 || name.find('-') != std::string::npos) continue;
        // Check readable sysfs fdinfo/mem metrics if exposed.
        const fs::path vendor_path = entry.path() / "device" / "vendor";
        std::ifstream vf(vendor_path);
        std::string vendor;
        if (!(vf >> vendor) || vendor != "0x1002") continue;
        const fs::path mem_used = entry.path() / "device" / "mem_info_evicted_vram";
        if (fs::exists(mem_used, ec)) {
            std::ifstream ef(mem_used);
            uint64_t bytes = 0;
            if (ef >> bytes) {
                *out_kib = bytes / 1024ull;
                return true;
            }
        }
    }
    return false;
}

GpuInfo probe_gpu_vulkan() {
    GpuInfo gpu;
    void* lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        gpu.error = "libvulkan.so.1 not found";
        return gpu;
    }

    void* gipa_sym = dlsym(lib, "vkGetInstanceProcAddr");
    if (!gipa_sym) {
        gpu.error = "vkGetInstanceProcAddr not found";
        dlclose(lib);
        return gpu;
    }
    vk::PFN_vkGetInstanceProcAddr gipa = nullptr;
    __builtin_memcpy(&gipa, &gipa_sym, sizeof(gipa));

    auto create_inst = vk::load_fn<vk::PFN_vkCreateInstance>(gipa, nullptr, "vkCreateInstance");
    if (!create_inst) {
        gpu.error = "vkCreateInstance not found";
        dlclose(lib);
        return gpu;
    }

    vk::VkApplicationInfo app{};
    app.sType = vk::STYPE_APPLICATION_INFO;
    app.pApplicationName = "navisalt-probe";
    app.apiVersion = (1u << 22) | (3u << 12); // Vulkan 1.3

    vk::VkInstanceCreateInfo ici{};
    ici.sType = vk::STYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;

    vk::VkInstance inst = nullptr;
    vk::VkResult res = create_inst(&ici, nullptr, &inst);
    if (res != 0 || !inst) {
        gpu.error = "vkCreateInstance failed (VkResult=" + std::to_string(res) + ")";
        dlclose(lib);
        return gpu;
    }

    auto destroy_inst = vk::load_fn<vk::PFN_vkDestroyInstance>(gipa, inst, "vkDestroyInstance");
    auto enum_devs = vk::load_fn<vk::PFN_vkEnumeratePhysicalDevices>(gipa, inst, "vkEnumeratePhysicalDevices");
    auto get_props = vk::load_fn<vk::PFN_vkGetPhysicalDeviceProperties>(gipa, inst, "vkGetPhysicalDeviceProperties");
    auto get_mem = vk::load_fn<vk::PFN_vkGetPhysicalDeviceMemoryProperties>(gipa, inst, "vkGetPhysicalDeviceMemoryProperties");
    auto get_feat2 = vk::load_fn<vk::PFN_vkGetPhysicalDeviceFeatures2>(gipa, inst, "vkGetPhysicalDeviceFeatures2");

    if (!enum_devs || !get_props || !get_mem) {
        gpu.error = "missing core Vulkan physical device functions";
        if (destroy_inst) destroy_inst(inst, nullptr);
        dlclose(lib);
        return gpu;
    }

    uint32_t dev_count = 0;
    enum_devs(inst, &dev_count, nullptr);
    if (dev_count == 0) {
        gpu.error = "no Vulkan physical devices found";
        if (destroy_inst) destroy_inst(inst, nullptr);
        dlclose(lib);
        return gpu;
    }

    std::vector<vk::VkPhysicalDevice> devs(dev_count);
    enum_devs(inst, &dev_count, devs.data());

    int best_idx = -1;
    int best_score = -1;
    vk::VkPhysicalDeviceProperties best_props{};

    for (uint32_t i = 0; i < dev_count; ++i) {
        vk::VkPhysicalDeviceProperties props{};
        get_props(devs[i], &props);
        int score = 0;
        if (props.vendorID == 0x1002 && props.deviceType == 2) score = 100; // AMD discrete (RDNA2/3/4)
        else if (props.deviceType == 2) score = 50; // other discrete
        else if (props.deviceType == 1) score = 20; // integrated
        else score = 1;
        if (score > best_score) {
            best_score = score;
            best_idx = static_cast<int>(i);
            best_props = props;
        }
    }

    if (best_idx >= 0) {
        vk::VkPhysicalDevice pdev = devs[static_cast<size_t>(best_idx)];
        gpu.available = true;
        gpu.vendor_id = best_props.vendorID;
        gpu.device_id = best_props.deviceID;
        gpu.device_type = best_props.deviceType;
        gpu.api_version = best_props.apiVersion;
        gpu.driver_version = best_props.driverVersion;
        gpu.device_name = best_props.deviceName;
        gpu.max_storage_buffer_range = best_props.limits.maxStorageBufferRange;

        vk::VkPhysicalDeviceMemoryProperties mp{};
        get_mem(pdev, &mp);
        for (uint32_t h = 0; h < mp.memoryHeapCount && h < 16; ++h) {
            const uint64_t sz = mp.memoryHeaps[h].size;
            const bool is_local = (mp.memoryHeaps[h].flags & vk::HEAP_DEVICE_LOCAL) != 0;
            bool is_host_vis = false;
            for (uint32_t t = 0; t < mp.memoryTypeCount && t < 32; ++t) {
                if (mp.memoryTypes[t].heapIndex == h &&
                    (mp.memoryTypes[t].propertyFlags & vk::MEMORY_HOST_VISIBLE) != 0) {
                    is_host_vis = true;
                }
            }
            if (is_local && is_host_vis) {
                if (sz <= 512ull * 1024ull * 1024ull) {
                    gpu.bar_heap_bytes += sz;
                } else {
                    gpu.device_local_bytes += sz;
                    gpu.host_visible_bytes += sz;
                }
            } else if (is_local) {
                gpu.device_local_bytes += sz;
            } else if (is_host_vis) {
                gpu.host_visible_bytes += sz;
            }
        }

        if (get_feat2 && best_props.apiVersion >= ((1u << 22) | (3u << 12))) {
            vk::VkPhysicalDeviceVulkan13Features f13{};
            f13.sType = vk::STYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
            vk::VkPhysicalDeviceFeatures2 f2{};
            f2.sType = vk::STYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f13;
            get_feat2(pdev, &f2);
            gpu.shader_integer_dot_product = (f13.shaderIntegerDotProduct != 0);
        }

        gpu.has_evicted_vram_metric = read_amd_evicted_vram_kib(&gpu.amd_evicted_vram_kib);
    }

    if (destroy_inst) destroy_inst(inst, nullptr);
    dlclose(lib);
    return gpu;
}

HardwareInfo probe_hardware() {
    HardwareInfo hw;
    hw.cpu = probe_cpu();
    hw.gpu = probe_gpu_vulkan();
    hw.mem = probe_process_mem();
    return hw;
}

} // namespace navisalt
