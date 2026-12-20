#include "navisalt/plugin_abi.h"

#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

// Self-contained Vulkan 1.3 compute ABI (zero libvulkan-dev dependency).
namespace vk {
using VkResult = int32_t;
using VkFlags = uint32_t;
using VkBool32 = uint32_t;
using VkDeviceSize = uint64_t;
using VkStructureType = int32_t;

using VkInstance = struct VkInstance_T*;
using VkPhysicalDevice = struct VkPhysicalDevice_T*;
using VkDevice = struct VkDevice_T*;
using VkQueue = struct VkQueue_T*;
using VkCommandPool = struct VkCommandPool_T*;
using VkCommandBuffer = struct VkCommandBuffer_T*;
using VkBuffer = uint64_t;
using VkDeviceMemory = uint64_t;
using VkShaderModule = uint64_t;
using VkDescriptorSetLayout = uint64_t;
using VkPipelineLayout = uint64_t;
using VkPipeline = uint64_t;
using VkDescriptorPool = uint64_t;
using VkDescriptorSet = uint64_t;
using VkFence = uint64_t;

constexpr VkStructureType STYPE_APPLICATION_INFO = 0;
constexpr VkStructureType STYPE_INSTANCE_CREATE_INFO = 1;
constexpr VkStructureType STYPE_DEVICE_QUEUE_CREATE_INFO = 2;
constexpr VkStructureType STYPE_DEVICE_CREATE_INFO = 3;
constexpr VkStructureType STYPE_SUBMIT_INFO = 4;
constexpr VkStructureType STYPE_MEMORY_ALLOCATE_INFO = 5;
constexpr VkStructureType STYPE_FENCE_CREATE_INFO = 8;
constexpr VkStructureType STYPE_BUFFER_CREATE_INFO = 12;
constexpr VkStructureType STYPE_SHADER_MODULE_CREATE_INFO = 16;
constexpr VkStructureType STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18;
constexpr VkStructureType STYPE_COMPUTE_PIPELINE_CREATE_INFO = 29;
constexpr VkStructureType STYPE_PIPELINE_LAYOUT_CREATE_INFO = 30;
constexpr VkStructureType STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32;
constexpr VkStructureType STYPE_DESCRIPTOR_POOL_CREATE_INFO = 33;
constexpr VkStructureType STYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 34;
constexpr VkStructureType STYPE_WRITE_DESCRIPTOR_SET = 35;
constexpr VkStructureType STYPE_COMMAND_POOL_CREATE_INFO = 39;
constexpr VkStructureType STYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40;
constexpr VkStructureType STYPE_COMMAND_BUFFER_BEGIN_INFO = 42;
constexpr VkStructureType STYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES = 53;
constexpr VkStructureType STYPE_PHYSICAL_DEVICE_FEATURES_2 = 1000059000;

constexpr VkFlags MEMORY_DEVICE_LOCAL = 0x1;
constexpr VkFlags MEMORY_HOST_VISIBLE = 0x2;
constexpr VkFlags MEMORY_HOST_COHERENT = 0x4;
constexpr VkFlags HEAP_DEVICE_LOCAL = 0x1;
constexpr VkFlags MEMORY_AMD_OPTIONAL = 0xc0;

constexpr VkFlags BUFFER_TRANSFER_SRC = 0x1;
constexpr VkFlags BUFFER_TRANSFER_DST = 0x2;
constexpr VkFlags BUFFER_STORAGE_BUFFER = 0x80;

constexpr VkFlags QUEUE_COMPUTE = 0x2;
constexpr VkFlags CMD_POOL_RESET = 0x2;
constexpr VkFlags CMD_BEGIN_ONE_TIME = 0x1;
constexpr VkFlags SHADER_STAGE_COMPUTE = 0x20;
constexpr uint32_t DESCRIPTOR_TYPE_STORAGE_BUFFER = 7;
constexpr uint32_t PIPELINE_BIND_POINT_COMPUTE = 1;

struct VkApplicationInfo {
    VkStructureType sType; const void* pNext;
    const char* pApplicationName; uint32_t applicationVersion;
    const char* pEngineName; uint32_t engineVersion;
    uint32_t apiVersion;
};
struct VkInstanceCreateInfo {
    VkStructureType sType; const void* pNext; VkFlags flags;
    const VkApplicationInfo* pApplicationInfo;
    uint32_t enabledLayerCount; const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount; const char* const* ppEnabledExtensionNames;
};
struct VkPhysicalDeviceLimitsPrefix {
    uint32_t unused[7];
    uint32_t maxStorageBufferRange;
};
struct VkPhysicalDeviceProperties {
    uint32_t apiVersion; uint32_t driverVersion;
    uint32_t vendorID; uint32_t deviceID; uint32_t deviceType;
    char deviceName[256];
    uint8_t pipelineCacheUUID[16];
    alignas(8) VkPhysicalDeviceLimitsPrefix limits;
    uint8_t remaining[1024];
};
struct VkQueueFamilyProperties {
    VkFlags queueFlags;
    uint32_t queueCount;
    uint32_t timestampValidBits;
    uint32_t minImageTransferGranularity[3];
};
struct VkMemoryType { VkFlags propertyFlags; uint32_t heapIndex; };
struct VkMemoryHeap { VkDeviceSize size; VkFlags flags; };
struct VkPhysicalDeviceMemoryProperties {
    uint32_t memoryTypeCount; VkMemoryType memoryTypes[32];
    uint32_t memoryHeapCount; VkMemoryHeap memoryHeaps[16];
};
struct VkPhysicalDeviceVulkan13Features {
    VkStructureType sType; void* pNext;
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
    VkStructureType sType; void* pNext; VkBool32 features[55];
};
struct VkDeviceQueueCreateInfo {
    VkStructureType sType; const void* pNext; VkFlags flags;
    uint32_t queueFamilyIndex; uint32_t queueCount; const float* pQueuePriorities;
};
struct VkDeviceCreateInfo {
    VkStructureType sType; const void* pNext; VkFlags flags;
    uint32_t queueCreateInfoCount; const VkDeviceQueueCreateInfo* pQueueCreateInfos;
    uint32_t enabledLayerCount; const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount; const char* const* ppEnabledExtensionNames;
    const void* pEnabledFeatures;
};
struct VkBufferCreateInfo {
    VkStructureType sType; const void* pNext; VkFlags flags;
    VkDeviceSize size; VkFlags usage; uint32_t sharingMode;
    uint32_t queueFamilyIndexCount; const uint32_t* pQueueFamilyIndices;
};
struct VkMemoryRequirements {
    VkDeviceSize size; VkDeviceSize alignment; uint32_t memoryTypeBits;
};
struct VkMemoryAllocateInfo {
    VkStructureType sType; const void* pNext;
    VkDeviceSize allocationSize; uint32_t memoryTypeIndex;
};
struct VkBufferCopy {
    VkDeviceSize srcOffset; VkDeviceSize dstOffset; VkDeviceSize size;
};
struct VkCommandPoolCreateInfo {
    VkStructureType sType; const void* pNext; VkFlags flags; uint32_t queueFamilyIndex;
};
struct VkCommandBufferAllocateInfo {
    VkStructureType sType; const void* pNext;
    VkCommandPool commandPool; uint32_t level; uint32_t commandBufferCount;
};
struct VkCommandBufferBeginInfo {
    VkStructureType sType; const void* pNext; VkFlags flags; const void* pInheritanceInfo;
};
struct VkSubmitInfo {
    VkStructureType sType; const void* pNext;
    uint32_t waitSemaphoreCount; const uint64_t* pWaitSemaphores;
    const VkFlags* pWaitDstStageMask;
    uint32_t commandBufferCount; const VkCommandBuffer* pCommandBuffers;
    uint32_t signalSemaphoreCount; const uint64_t* pSignalSemaphores;
};
struct VkFenceCreateInfo { VkStructureType sType; const void* pNext; VkFlags flags; };
struct VkShaderModuleCreateInfo {
    VkStructureType sType; const void* pNext; VkFlags flags;
    size_t codeSize; const uint32_t* pCode;
};
struct VkDescriptorSetLayoutBinding {
    uint32_t binding; uint32_t descriptorType; uint32_t descriptorCount;
    VkFlags stageFlags; const void* pImmutableSamplers;
};
struct VkDescriptorSetLayoutCreateInfo {
    VkStructureType sType; const void* pNext; VkFlags flags;
    uint32_t bindingCount; const VkDescriptorSetLayoutBinding* pBindings;
};
struct VkPushConstantRange { VkFlags stageFlags; uint32_t offset; uint32_t size; };
struct VkPipelineLayoutCreateInfo {
    VkStructureType sType; const void* pNext; VkFlags flags;
    uint32_t setLayoutCount; const VkDescriptorSetLayout* pSetLayouts;
    uint32_t pushConstantRangeCount; const VkPushConstantRange* pPushConstantRanges;
};
struct VkPipelineShaderStageCreateInfo {
    VkStructureType sType; const void* pNext; VkFlags flags;
    VkFlags stage; VkShaderModule module; const char* pName; const void* pSpecializationInfo;
};
struct VkComputePipelineCreateInfo {
    VkStructureType sType; const void* pNext; VkFlags flags;
    VkPipelineShaderStageCreateInfo stage; VkPipelineLayout layout;
    VkPipeline basePipelineHandle; int32_t basePipelineIndex;
};
struct VkDescriptorPoolSize { uint32_t type; uint32_t descriptorCount; };
struct VkDescriptorPoolCreateInfo {
    VkStructureType sType; const void* pNext; VkFlags flags;
    uint32_t maxSets; uint32_t poolSizeCount; const VkDescriptorPoolSize* pPoolSizes;
};
struct VkDescriptorSetAllocateInfo {
    VkStructureType sType; const void* pNext;
    VkDescriptorPool descriptorPool; uint32_t descriptorSetCount;
    const VkDescriptorSetLayout* pSetLayouts;
};
struct VkDescriptorBufferInfo { VkBuffer buffer; VkDeviceSize offset; VkDeviceSize range; };
struct VkWriteDescriptorSet {
    VkStructureType sType; const void* pNext;
    VkDescriptorSet dstSet; uint32_t dstBinding; uint32_t dstArrayElement;
    uint32_t descriptorCount; uint32_t descriptorType;
    const void* pImageInfo; const VkDescriptorBufferInfo* pBufferInfo;
    const void* pTexelBufferView;
};

using PFN_vkVoidFunction = void (*)();
using PFN_vkGetInstanceProcAddr = PFN_vkVoidFunction (*)(VkInstance, const char*);
using PFN_vkGetDeviceProcAddr = PFN_vkVoidFunction (*)(VkDevice, const char*);
using PFN_vkCreateInstance = VkResult (*)(const VkInstanceCreateInfo*, const void*, VkInstance*);
using PFN_vkDestroyInstance = void (*)(VkInstance, const void*);
using PFN_vkEnumeratePhysicalDevices = VkResult (*)(VkInstance, uint32_t*, VkPhysicalDevice*);
using PFN_vkGetPhysicalDeviceProperties = void (*)(VkPhysicalDevice, VkPhysicalDeviceProperties*);
using PFN_vkGetPhysicalDeviceQueueFamilyProperties = void (*)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*);
using PFN_vkGetPhysicalDeviceMemoryProperties = void (*)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*);
using PFN_vkGetPhysicalDeviceFeatures2 = void (*)(VkPhysicalDevice, VkPhysicalDeviceFeatures2*);
using PFN_vkCreateDevice = VkResult (*)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*);
using PFN_vkDestroyDevice = void (*)(VkDevice, const void*);
using PFN_vkGetDeviceQueue = void (*)(VkDevice, uint32_t, uint32_t, VkQueue*);
using PFN_vkCreateBuffer = VkResult (*)(VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*);
using PFN_vkDestroyBuffer = void (*)(VkDevice, VkBuffer, const void*);
using PFN_vkGetBufferMemoryRequirements = void (*)(VkDevice, VkBuffer, VkMemoryRequirements*);
using PFN_vkAllocateMemory = VkResult (*)(VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*);
using PFN_vkFreeMemory = void (*)(VkDevice, VkDeviceMemory, const void*);
using PFN_vkBindBufferMemory = VkResult (*)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
using PFN_vkMapMemory = VkResult (*)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**);
using PFN_vkUnmapMemory = void (*)(VkDevice, VkDeviceMemory);
using PFN_vkCreateCommandPool = VkResult (*)(VkDevice, const VkCommandPoolCreateInfo*, const void*, VkCommandPool*);
using PFN_vkDestroyCommandPool = void (*)(VkDevice, VkCommandPool, const void*);
using PFN_vkAllocateCommandBuffers = VkResult (*)(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*);
using PFN_vkBeginCommandBuffer = VkResult (*)(VkCommandBuffer, const VkCommandBufferBeginInfo*);
using PFN_vkEndCommandBuffer = VkResult (*)(VkCommandBuffer);
using PFN_vkResetCommandBuffer = VkResult (*)(VkCommandBuffer, VkFlags);
using PFN_vkCmdCopyBuffer = void (*)(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy*);
using PFN_vkCmdBindPipeline = void (*)(VkCommandBuffer, uint32_t, VkPipeline);
using PFN_vkCmdBindDescriptorSets = void (*)(VkCommandBuffer, uint32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet*, uint32_t, const uint32_t*);
using PFN_vkCmdPushConstants = void (*)(VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t, uint32_t, const void*);
using PFN_vkCmdDispatch = void (*)(VkCommandBuffer, uint32_t, uint32_t, uint32_t);
using PFN_vkQueueSubmit = VkResult (*)(VkQueue, uint32_t, const VkSubmitInfo*, VkFence);
using PFN_vkCreateFence = VkResult (*)(VkDevice, const VkFenceCreateInfo*, const void*, VkFence*);
using PFN_vkDestroyFence = void (*)(VkDevice, VkFence, const void*);
using PFN_vkWaitForFences = VkResult (*)(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t);
using PFN_vkResetFences = VkResult (*)(VkDevice, uint32_t, const VkFence*);
using PFN_vkCreateShaderModule = VkResult (*)(VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*);
using PFN_vkDestroyShaderModule = void (*)(VkDevice, VkShaderModule, const void*);
using PFN_vkCreateDescriptorSetLayout = VkResult (*)(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const void*, VkDescriptorSetLayout*);
using PFN_vkDestroyDescriptorSetLayout = void (*)(VkDevice, VkDescriptorSetLayout, const void*);
using PFN_vkCreatePipelineLayout = VkResult (*)(VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*);
using PFN_vkDestroyPipelineLayout = void (*)(VkDevice, VkPipelineLayout, const void*);
using PFN_vkCreateComputePipelines = VkResult (*)(VkDevice, VkPipeline, uint32_t, const VkComputePipelineCreateInfo*, const void*, VkPipeline*);
using PFN_vkDestroyPipeline = void (*)(VkDevice, VkPipeline, const void*);
using PFN_vkCreateDescriptorPool = VkResult (*)(VkDevice, const VkDescriptorPoolCreateInfo*, const void*, VkDescriptorPool*);
using PFN_vkDestroyDescriptorPool = void (*)(VkDevice, VkDescriptorPool, const void*);
using PFN_vkAllocateDescriptorSets = VkResult (*)(VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*);
using PFN_vkUpdateDescriptorSets = void (*)(VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const void*);

template <typename Fn>
Fn load_inst(PFN_vkGetInstanceProcAddr gipa, VkInstance inst, const char* name) {
    PFN_vkVoidFunction p = gipa(inst, name);
    Fn out = nullptr;
    __builtin_memcpy(&out, &p, sizeof(out));
    return out;
}

template <typename Fn>
Fn load_dev(PFN_vkGetDeviceProcAddr gdpa, VkDevice dev, const char* name) {
    PFN_vkVoidFunction p = gdpa(dev, name);
    Fn out = nullptr;
    __builtin_memcpy(&out, &p, sizeof(out));
    return out;
}

} // namespace vk

// ============================================================================
// Minimal SPIR-V 1.3 Compute Shader Emitter
// ============================================================================
struct SpirvBuilder {
    uint32_t next_id = 1;
    std::vector<uint32_t> caps;
    std::vector<uint32_t> exts;
    std::vector<uint32_t> mem_model;
    std::vector<uint32_t> entry_pts;
    std::vector<uint32_t> exec_modes;
    std::vector<uint32_t> decor;
    std::vector<uint32_t> types;
    std::vector<uint32_t> body;

    uint32_t id() { return next_id++; }

    static void emit_op(std::vector<uint32_t>& out, uint16_t op, std::initializer_list<uint32_t> words) {
        out.push_back((static_cast<uint32_t>(words.size() + 1) << 16) | op);
        for (uint32_t w : words) out.push_back(w);
    }

    static void append_str(std::vector<uint32_t>& out, const char* s) {
        const size_t len = std::strlen(s) + 1; // include NUL
        const size_t words = (len + 3) / 4;
        const size_t base = out.size();
        out.resize(base + words, 0u);
        std::memcpy(out.data() + base, s, len);
    }

    void emit_ext(const char* name) {
        const size_t base = exts.size();
        exts.push_back(0);
        append_str(exts, name);
        exts[base] = (static_cast<uint32_t>(exts.size() - base) << 16) | 10u; // OpExtension
    }

    void emit_entry(uint32_t fn_id, const char* name, uint32_t iface_id) {
        const size_t base = entry_pts.size();
        entry_pts.push_back(0);
        entry_pts.push_back(5u); // GLCompute
        entry_pts.push_back(fn_id);
        append_str(entry_pts, name);
        entry_pts.push_back(iface_id);
        entry_pts[base] = (static_cast<uint32_t>(entry_pts.size() - base) << 16) | 15u; // OpEntryPoint
    }

    std::vector<uint32_t> finalize() const {
        std::vector<uint32_t> spv;
        spv.push_back(0x07230203u); // Magic
        spv.push_back(0x00010300u); // SPIR-V 1.3
        spv.push_back(0u);          // Generator
        spv.push_back(next_id);     // Bound
        spv.push_back(0u);          // Schema
        spv.insert(spv.end(), caps.begin(), caps.end());
        spv.insert(spv.end(), exts.begin(), exts.end());
        spv.insert(spv.end(), mem_model.begin(), mem_model.end());
        spv.insert(spv.end(), entry_pts.begin(), entry_pts.end());
        spv.insert(spv.end(), exec_modes.begin(), exec_modes.end());
        spv.insert(spv.end(), decor.begin(), decor.end());
        spv.insert(spv.end(), types.begin(), types.end());
        spv.insert(spv.end(), body.begin(), body.end());
        return spv;
    }
};

// Shader 1: dp4a_dot_i8 (exact signed 4x8bit dot product reduction in 1 workgroup of 64 lanes)
// Bindings: set 0, binding 0 = A (int[]), binding 1 = B (int[]), binding 2 = Out (int[])
// PushConstant: uint n_words
std::vector<uint32_t> build_dp4a_dot_spirv(bool use_hw_dp4a) {
    SpirvBuilder s;
    SpirvBuilder::emit_op(s.caps, 17, {1}); // OpCapability Shader
    if (use_hw_dp4a) {
        SpirvBuilder::emit_op(s.caps, 17, {6019}); // OpCapability DotProduct
        SpirvBuilder::emit_op(s.caps, 17, {6018}); // OpCapability DotProductInput4x8BitPacked
        s.emit_ext("SPV_KHR_integer_dot_product");
    }
    SpirvBuilder::emit_op(s.mem_model, 14, {0, 1}); // OpMemoryModel Logical GLSL450

    const uint32_t t_void = s.id();
    const uint32_t t_fn = s.id();
    const uint32_t t_bool = s.id();
    const uint32_t t_u32 = s.id();
    const uint32_t t_i32 = s.id();
    const uint32_t t_v3u32 = s.id();
    const uint32_t t_ptr_in_v3u32 = s.id();
    const uint32_t t_ptr_in_u32 = s.id();
    const uint32_t t_arr_i32 = s.id();
    const uint32_t t_ssbo_i32 = s.id();
    const uint32_t t_ptr_ssbo_s = s.id();
    const uint32_t t_ptr_ssbo_i32 = s.id();
    const uint32_t t_pc_s = s.id();
    const uint32_t t_ptr_pc_s = s.id();
    const uint32_t t_ptr_pc_u32 = s.id();
    const uint32_t t_wg_arr = s.id();
    const uint32_t t_ptr_wg_arr = s.id();
    const uint32_t t_ptr_wg_i32 = s.id();
    const uint32_t t_ptr_fn_i32 = s.id();
    const uint32_t t_ptr_fn_u32 = s.id();

    const uint32_t c_u32_0 = s.id();
    const uint32_t c_u32_1 = s.id();
    const uint32_t c_u32_8 = s.id();
    const uint32_t c_u32_16 = s.id();
    const uint32_t c_u32_24 = s.id();
    const uint32_t c_u32_64 = s.id();
    const uint32_t c_i32_0 = s.id();
    const uint32_t c_u32_32 = s.id();

    const uint32_t v_lid = s.id();
    const uint32_t v_bufA = s.id();
    const uint32_t v_bufB = s.id();
    const uint32_t v_bufO = s.id();
    const uint32_t v_pc = s.id();
    const uint32_t v_sh = s.id();
    const uint32_t fn_main = s.id();

    s.emit_entry(fn_main, "main", v_lid);
    SpirvBuilder::emit_op(s.exec_modes, 16, {fn_main, 17, 64, 1, 1}); // LocalSize 64 1 1

    // Decorations
    SpirvBuilder::emit_op(s.decor, 71, {v_lid, 11, 27}); // BuiltIn LocalInvocationId
    SpirvBuilder::emit_op(s.decor, 71, {t_arr_i32, 6, 4}); // ArrayStride 4
    SpirvBuilder::emit_op(s.decor, 71, {t_ssbo_i32, 2}); // Block
    SpirvBuilder::emit_op(s.decor, 72, {t_ssbo_i32, 0, 35, 0}); // Offset 0
    SpirvBuilder::emit_op(s.decor, 71, {t_pc_s, 2}); // Block
    SpirvBuilder::emit_op(s.decor, 72, {t_pc_s, 0, 35, 0}); // Offset 0
    SpirvBuilder::emit_op(s.decor, 71, {v_bufA, 34, 0});
    SpirvBuilder::emit_op(s.decor, 71, {v_bufA, 33, 0});
    SpirvBuilder::emit_op(s.decor, 71, {v_bufA, 24}); // NonWritable
    SpirvBuilder::emit_op(s.decor, 71, {v_bufB, 34, 0});
    SpirvBuilder::emit_op(s.decor, 71, {v_bufB, 33, 1});
    SpirvBuilder::emit_op(s.decor, 71, {v_bufB, 24}); // NonWritable
    SpirvBuilder::emit_op(s.decor, 71, {v_bufO, 34, 0});
    SpirvBuilder::emit_op(s.decor, 71, {v_bufO, 33, 2});

    // Types
    SpirvBuilder::emit_op(s.types, 19, {t_void});
    SpirvBuilder::emit_op(s.types, 33, {t_fn, t_void});
    SpirvBuilder::emit_op(s.types, 20, {t_bool});
    SpirvBuilder::emit_op(s.types, 21, {t_u32, 32, 0});
    SpirvBuilder::emit_op(s.types, 21, {t_i32, 32, 1});
    SpirvBuilder::emit_op(s.types, 23, {t_v3u32, t_u32, 3});
    SpirvBuilder::emit_op(s.types, 32, {t_ptr_in_v3u32, 1, t_v3u32}); // Input
    SpirvBuilder::emit_op(s.types, 32, {t_ptr_in_u32, 1, t_u32});
    SpirvBuilder::emit_op(s.types, 29, {t_arr_i32, t_i32}); // RuntimeArray
    SpirvBuilder::emit_op(s.types, 30, {t_ssbo_i32, t_arr_i32});
    SpirvBuilder::emit_op(s.types, 32, {t_ptr_ssbo_s, 12, t_ssbo_i32}); // StorageBuffer
    SpirvBuilder::emit_op(s.types, 32, {t_ptr_ssbo_i32, 12, t_i32});
    SpirvBuilder::emit_op(s.types, 30, {t_pc_s, t_u32});
    SpirvBuilder::emit_op(s.types, 32, {t_ptr_pc_s, 9, t_pc_s}); // PushConstant
    SpirvBuilder::emit_op(s.types, 32, {t_ptr_pc_u32, 9, t_u32});
    SpirvBuilder::emit_op(s.types, 43, {t_u32, c_u32_0, 0});
    SpirvBuilder::emit_op(s.types, 43, {t_u32, c_u32_1, 1});
    SpirvBuilder::emit_op(s.types, 43, {t_u32, c_u32_8, 8});
    SpirvBuilder::emit_op(s.types, 43, {t_u32, c_u32_16, 16});
    SpirvBuilder::emit_op(s.types, 43, {t_u32, c_u32_24, 24});
    SpirvBuilder::emit_op(s.types, 43, {t_u32, c_u32_32, 32});
    SpirvBuilder::emit_op(s.types, 43, {t_u32, c_u32_64, 64});
    SpirvBuilder::emit_op(s.types, 43, {t_i32, c_i32_0, 0});
    SpirvBuilder::emit_op(s.types, 28, {t_wg_arr, t_i32, c_u32_64}); // Array[64]
    SpirvBuilder::emit_op(s.types, 32, {t_ptr_wg_arr, 4, t_wg_arr}); // Workgroup
    SpirvBuilder::emit_op(s.types, 32, {t_ptr_wg_i32, 4, t_i32});
    SpirvBuilder::emit_op(s.types, 32, {t_ptr_fn_i32, 7, t_i32}); // Function
    SpirvBuilder::emit_op(s.types, 32, {t_ptr_fn_u32, 7, t_u32});

    // Global Variables
    SpirvBuilder::emit_op(s.types, 59, {t_ptr_in_v3u32, v_lid, 1});
    SpirvBuilder::emit_op(s.types, 59, {t_ptr_ssbo_s, v_bufA, 12});
    SpirvBuilder::emit_op(s.types, 59, {t_ptr_ssbo_s, v_bufB, 12});
    SpirvBuilder::emit_op(s.types, 59, {t_ptr_ssbo_s, v_bufO, 12});
    SpirvBuilder::emit_op(s.types, 59, {t_ptr_pc_s, v_pc, 9});
    SpirvBuilder::emit_op(s.types, 59, {t_ptr_wg_arr, v_sh, 4});

    // Function main
    const uint32_t lbl_entry = s.id();
    const uint32_t lbl_hdr = s.id();
    const uint32_t lbl_body = s.id();
    const uint32_t lbl_cont = s.id();
    const uint32_t lbl_end = s.id();
    const uint32_t lbl_rhdr = s.id();
    const uint32_t lbl_rbody = s.id();
    const uint32_t lbl_rif = s.id();
    const uint32_t lbl_rmerge = s.id();
    const uint32_t lbl_rcont = s.id();
    const uint32_t lbl_rend = s.id();
    const uint32_t lbl_w0 = s.id();
    const uint32_t lbl_exit = s.id();

    const uint32_t v_acc = s.id();
    const uint32_t v_idx = s.id();
    const uint32_t v_stride = s.id();

    SpirvBuilder::emit_op(s.body, 54, {t_void, fn_main, 0, t_fn}); // OpFunction
    SpirvBuilder::emit_op(s.body, 248, {lbl_entry});
    SpirvBuilder::emit_op(s.body, 59, {t_ptr_fn_i32, v_acc, 7});
    SpirvBuilder::emit_op(s.body, 59, {t_ptr_fn_u32, v_idx, 7});
    SpirvBuilder::emit_op(s.body, 59, {t_ptr_fn_u32, v_stride, 7});

    const uint32_t p_tid = s.id();
    const uint32_t tid = s.id();
    const uint32_t p_nw = s.id();
    const uint32_t nw = s.id();
    SpirvBuilder::emit_op(s.body, 65, {t_ptr_in_u32, p_tid, v_lid, c_u32_0});
    SpirvBuilder::emit_op(s.body, 61, {t_u32, tid, p_tid});
    SpirvBuilder::emit_op(s.body, 65, {t_ptr_pc_u32, p_nw, v_pc, c_u32_0});
    SpirvBuilder::emit_op(s.body, 61, {t_u32, nw, p_nw});
    SpirvBuilder::emit_op(s.body, 62, {v_acc, c_i32_0});
    SpirvBuilder::emit_op(s.body, 62, {v_idx, tid});
    SpirvBuilder::emit_op(s.body, 249, {lbl_hdr});

    // Loop header: while (idx < nw)
    SpirvBuilder::emit_op(s.body, 248, {lbl_hdr});
    const uint32_t cur_idx = s.id();
    const uint32_t cond = s.id();
    SpirvBuilder::emit_op(s.body, 61, {t_u32, cur_idx, v_idx});
    SpirvBuilder::emit_op(s.body, 176, {t_bool, cond, cur_idx, nw}); // OpULessThan
    SpirvBuilder::emit_op(s.body, 246, {lbl_end, lbl_cont, 0}); // OpLoopMerge
    SpirvBuilder::emit_op(s.body, 250, {cond, lbl_body, lbl_end});

    // Loop body
    SpirvBuilder::emit_op(s.body, 248, {lbl_body});
    const uint32_t p_a = s.id();
    const uint32_t p_b = s.id();
    const uint32_t va = s.id();
    const uint32_t vb = s.id();
    const uint32_t cur_acc = s.id();
    SpirvBuilder::emit_op(s.body, 65, {t_ptr_ssbo_i32, p_a, v_bufA, c_u32_0, cur_idx});
    SpirvBuilder::emit_op(s.body, 65, {t_ptr_ssbo_i32, p_b, v_bufB, c_u32_0, cur_idx});
    SpirvBuilder::emit_op(s.body, 61, {t_i32, va, p_a});
    SpirvBuilder::emit_op(s.body, 61, {t_i32, vb, p_b});
    SpirvBuilder::emit_op(s.body, 61, {t_i32, cur_acc, v_acc});

    uint32_t dot_res = 0;
    if (use_hw_dp4a) {
        dot_res = s.id();
        SpirvBuilder::emit_op(s.body, 4450, {t_i32, dot_res, va, vb, 0}); // OpSDot 4x8BitPacked
    } else {
        uint32_t sum = 0;
        const uint32_t offs[4] = {c_u32_0, c_u32_8, c_u32_16, c_u32_24};
        for (int k = 0; k < 4; ++k) {
            const uint32_t ea = s.id();
            const uint32_t eb = s.id();
            const uint32_t pr = s.id();
            SpirvBuilder::emit_op(s.body, 202, {t_i32, ea, va, offs[k], c_u32_8}); // OpBitFieldSExtract
            SpirvBuilder::emit_op(s.body, 202, {t_i32, eb, vb, offs[k], c_u32_8});
            SpirvBuilder::emit_op(s.body, 132, {t_i32, pr, ea, eb}); // OpIMul
            if (k == 0) {
                sum = pr;
            } else {
                const uint32_t nxt = s.id();
                SpirvBuilder::emit_op(s.body, 128, {t_i32, nxt, sum, pr}); // OpIAdd
                sum = nxt;
            }
        }
        dot_res = sum;
    }
    const uint32_t next_acc = s.id();
    SpirvBuilder::emit_op(s.body, 128, {t_i32, next_acc, cur_acc, dot_res});
    SpirvBuilder::emit_op(s.body, 62, {v_acc, next_acc});
    SpirvBuilder::emit_op(s.body, 249, {lbl_cont});

    // Loop continue
    SpirvBuilder::emit_op(s.body, 248, {lbl_cont});
    const uint32_t inc_idx = s.id();
    SpirvBuilder::emit_op(s.body, 128, {t_u32, inc_idx, cur_idx, c_u32_64});
    SpirvBuilder::emit_op(s.body, 62, {v_idx, inc_idx});
    SpirvBuilder::emit_op(s.body, 249, {lbl_hdr});

    // After accumulation: store to shared memory & barrier
    SpirvBuilder::emit_op(s.body, 248, {lbl_end});
    const uint32_t final_acc = s.id();
    const uint32_t p_sh_t = s.id();
    const uint32_t c_scope_wg = s.id();
    const uint32_t c_sem = s.id();
    SpirvBuilder::emit_op(s.types, 43, {t_u32, c_scope_wg, 2});
    SpirvBuilder::emit_op(s.types, 43, {t_u32, c_sem, 0x108}); // AcquireRelease | WorkgroupMemory
    SpirvBuilder::emit_op(s.body, 61, {t_i32, final_acc, v_acc});
    SpirvBuilder::emit_op(s.body, 65, {t_ptr_wg_i32, p_sh_t, v_sh, tid});
    SpirvBuilder::emit_op(s.body, 62, {p_sh_t, final_acc});
    SpirvBuilder::emit_op(s.body, 224, {c_scope_wg, c_scope_wg, c_sem}); // OpControlBarrier
    SpirvBuilder::emit_op(s.body, 62, {v_stride, c_u32_32});
    SpirvBuilder::emit_op(s.body, 249, {lbl_rhdr});

    // Reduction loop: for (stride = 32; stride > 0; stride >>= 1)
    SpirvBuilder::emit_op(s.body, 248, {lbl_rhdr});
    const uint32_t st = s.id();
    const uint32_t rcond = s.id();
    SpirvBuilder::emit_op(s.body, 61, {t_u32, st, v_stride});
    SpirvBuilder::emit_op(s.body, 172, {t_bool, rcond, st, c_u32_0}); // OpUGreaterThan
    SpirvBuilder::emit_op(s.body, 246, {lbl_rend, lbl_rcont, 0});
    SpirvBuilder::emit_op(s.body, 250, {rcond, lbl_rbody, lbl_rend});

    SpirvBuilder::emit_op(s.body, 248, {lbl_rbody});
    const uint32_t icond = s.id();
    SpirvBuilder::emit_op(s.body, 176, {t_bool, icond, tid, st});
    SpirvBuilder::emit_op(s.body, 247, {lbl_rmerge, 0}); // OpSelectionMerge
    SpirvBuilder::emit_op(s.body, 250, {icond, lbl_rif, lbl_rmerge});

    SpirvBuilder::emit_op(s.body, 248, {lbl_rif});
    const uint32_t tid_st = s.id();
    const uint32_t p_other = s.id();
    const uint32_t lv = s.id();
    const uint32_t rv = s.id();
    const uint32_t rsum = s.id();
    SpirvBuilder::emit_op(s.body, 128, {t_u32, tid_st, tid, st});
    SpirvBuilder::emit_op(s.body, 65, {t_ptr_wg_i32, p_other, v_sh, tid_st});
    SpirvBuilder::emit_op(s.body, 61, {t_i32, lv, p_sh_t});
    SpirvBuilder::emit_op(s.body, 61, {t_i32, rv, p_other});
    SpirvBuilder::emit_op(s.body, 128, {t_i32, rsum, lv, rv});
    SpirvBuilder::emit_op(s.body, 62, {p_sh_t, rsum});
    SpirvBuilder::emit_op(s.body, 249, {lbl_rmerge});

    SpirvBuilder::emit_op(s.body, 248, {lbl_rmerge});
    SpirvBuilder::emit_op(s.body, 224, {c_scope_wg, c_scope_wg, c_sem});
    SpirvBuilder::emit_op(s.body, 249, {lbl_rcont});

    SpirvBuilder::emit_op(s.body, 248, {lbl_rcont});
    const uint32_t next_st = s.id();
    SpirvBuilder::emit_op(s.body, 194, {t_u32, next_st, st, c_u32_1}); // OpShiftRightLogical
    SpirvBuilder::emit_op(s.body, 62, {v_stride, next_st});
    SpirvBuilder::emit_op(s.body, 249, {lbl_rhdr});

    // Write output on lane 0
    SpirvBuilder::emit_op(s.body, 248, {lbl_rend});
    const uint32_t is_zero = s.id();
    SpirvBuilder::emit_op(s.body, 170, {t_bool, is_zero, tid, c_u32_0}); // OpIEqual
    SpirvBuilder::emit_op(s.body, 247, {lbl_exit, 0});
    SpirvBuilder::emit_op(s.body, 250, {is_zero, lbl_w0, lbl_exit});

    SpirvBuilder::emit_op(s.body, 248, {lbl_w0});
    const uint32_t p_sh0 = s.id();
    const uint32_t res_v = s.id();
    const uint32_t p_out0 = s.id();
    SpirvBuilder::emit_op(s.body, 65, {t_ptr_wg_i32, p_sh0, v_sh, c_u32_0});
    SpirvBuilder::emit_op(s.body, 61, {t_i32, res_v, p_sh0});
    SpirvBuilder::emit_op(s.body, 65, {t_ptr_ssbo_i32, p_out0, v_bufO, c_u32_0, c_u32_0});
    SpirvBuilder::emit_op(s.body, 62, {p_out0, res_v});
    SpirvBuilder::emit_op(s.body, 249, {lbl_exit});

    SpirvBuilder::emit_op(s.body, 248, {lbl_exit});
    SpirvBuilder::emit_op(s.body, 253, {}); // OpReturn
    SpirvBuilder::emit_op(s.body, 56, {});  // OpFunctionEnd
    return s.finalize();
}

// Shader 2: gemv_f32 (1 workgroup of 64 lanes per output row)
// Bindings: set 0, binding 0 = W (float[]), binding 1 = X (float[]), binding 2 = Y (float[])
// PushConstant: uint cols
std::vector<uint32_t> build_gemv_f32_spirv() {
    SpirvBuilder s;
    SpirvBuilder::emit_op(s.caps, 17, {1}); // OpCapability Shader
    SpirvBuilder::emit_op(s.mem_model, 14, {0, 1}); // Logical GLSL450

    const uint32_t t_void = s.id();
    const uint32_t t_fn = s.id();
    const uint32_t t_bool = s.id();
    const uint32_t t_u32 = s.id();
    const uint32_t t_f32 = s.id();
    const uint32_t t_v3u32 = s.id();
    const uint32_t t_ptr_in_v3u32 = s.id();
    const uint32_t t_ptr_in_u32 = s.id();
    const uint32_t t_arr_f32 = s.id();
    const uint32_t t_ssbo_f32 = s.id();
    const uint32_t t_ptr_ssbo_s = s.id();
    const uint32_t t_ptr_ssbo_f32 = s.id();
    const uint32_t t_pc_s = s.id();
    const uint32_t t_ptr_pc_s = s.id();
    const uint32_t t_ptr_pc_u32 = s.id();
    const uint32_t t_wg_arr = s.id();
    const uint32_t t_ptr_wg_arr = s.id();
    const uint32_t t_ptr_wg_f32 = s.id();
    const uint32_t t_ptr_fn_f32 = s.id();
    const uint32_t t_ptr_fn_u32 = s.id();

    const uint32_t c_u32_0 = s.id();
    const uint32_t c_u32_1 = s.id();
    const uint32_t c_u32_32 = s.id();
    const uint32_t c_u32_64 = s.id();
    const uint32_t c_f32_0 = s.id();
    const uint32_t c_scope_wg = s.id();
    const uint32_t c_sem = s.id();

    const uint32_t v_lid = s.id();
    const uint32_t v_wgid = s.id();
    const uint32_t v_bufW = s.id();
    const uint32_t v_bufX = s.id();
    const uint32_t v_bufY = s.id();
    const uint32_t v_pc = s.id();
    const uint32_t v_sh = s.id();
    const uint32_t fn_main = s.id();

    // OpEntryPoint with two Input built-ins
    {
        const size_t base = s.entry_pts.size();
        s.entry_pts.push_back(0);
        s.entry_pts.push_back(5u); // GLCompute
        s.entry_pts.push_back(fn_main);
        SpirvBuilder::append_str(s.entry_pts, "main");
        s.entry_pts.push_back(v_lid);
        s.entry_pts.push_back(v_wgid);
        s.entry_pts[base] = (static_cast<uint32_t>(s.entry_pts.size() - base) << 16) | 15u;
    }
    SpirvBuilder::emit_op(s.exec_modes, 16, {fn_main, 17, 64, 1, 1}); // LocalSize 64 1 1

    SpirvBuilder::emit_op(s.decor, 71, {v_lid, 11, 27}); // LocalInvocationId
    SpirvBuilder::emit_op(s.decor, 71, {v_wgid, 11, 26}); // WorkgroupId
    SpirvBuilder::emit_op(s.decor, 71, {t_arr_f32, 6, 4});
    SpirvBuilder::emit_op(s.decor, 71, {t_ssbo_f32, 2});
    SpirvBuilder::emit_op(s.decor, 72, {t_ssbo_f32, 0, 35, 0});
    SpirvBuilder::emit_op(s.decor, 71, {t_pc_s, 2});
    SpirvBuilder::emit_op(s.decor, 72, {t_pc_s, 0, 35, 0});
    SpirvBuilder::emit_op(s.decor, 71, {v_bufW, 34, 0});
    SpirvBuilder::emit_op(s.decor, 71, {v_bufW, 33, 0});
    SpirvBuilder::emit_op(s.decor, 71, {v_bufW, 24});
    SpirvBuilder::emit_op(s.decor, 71, {v_bufX, 34, 0});
    SpirvBuilder::emit_op(s.decor, 71, {v_bufX, 33, 1});
    SpirvBuilder::emit_op(s.decor, 71, {v_bufX, 24});
    SpirvBuilder::emit_op(s.decor, 71, {v_bufY, 34, 0});
    SpirvBuilder::emit_op(s.decor, 71, {v_bufY, 33, 2});

    SpirvBuilder::emit_op(s.types, 19, {t_void});
    SpirvBuilder::emit_op(s.types, 33, {t_fn, t_void});
    SpirvBuilder::emit_op(s.types, 20, {t_bool});
    SpirvBuilder::emit_op(s.types, 21, {t_u32, 32, 0});
    SpirvBuilder::emit_op(s.types, 22, {t_f32, 32});
    SpirvBuilder::emit_op(s.types, 23, {t_v3u32, t_u32, 3});
    SpirvBuilder::emit_op(s.types, 32, {t_ptr_in_v3u32, 1, t_v3u32});
    SpirvBuilder::emit_op(s.types, 32, {t_ptr_in_u32, 1, t_u32});
    SpirvBuilder::emit_op(s.types, 29, {t_arr_f32, t_f32});
    SpirvBuilder::emit_op(s.types, 30, {t_ssbo_f32, t_arr_f32});
    SpirvBuilder::emit_op(s.types, 32, {t_ptr_ssbo_s, 12, t_ssbo_f32});
    SpirvBuilder::emit_op(s.types, 32, {t_ptr_ssbo_f32, 12, t_f32});
    SpirvBuilder::emit_op(s.types, 30, {t_pc_s, t_u32});
    SpirvBuilder::emit_op(s.types, 32, {t_ptr_pc_s, 9, t_pc_s});
    SpirvBuilder::emit_op(s.types, 32, {t_ptr_pc_u32, 9, t_u32});
    SpirvBuilder::emit_op(s.types, 43, {t_u32, c_u32_0, 0});
    SpirvBuilder::emit_op(s.types, 43, {t_u32, c_u32_1, 1});
    SpirvBuilder::emit_op(s.types, 43, {t_u32, c_u32_32, 32});
    SpirvBuilder::emit_op(s.types, 43, {t_u32, c_u32_64, 64});
    SpirvBuilder::emit_op(s.types, 43, {t_f32, c_f32_0, 0});
    SpirvBuilder::emit_op(s.types, 43, {t_u32, c_scope_wg, 2});
    SpirvBuilder::emit_op(s.types, 43, {t_u32, c_sem, 0x108});
    SpirvBuilder::emit_op(s.types, 28, {t_wg_arr, t_f32, c_u32_64});
    SpirvBuilder::emit_op(s.types, 32, {t_ptr_wg_arr, 4, t_wg_arr});
    SpirvBuilder::emit_op(s.types, 32, {t_ptr_wg_f32, 4, t_f32});
    SpirvBuilder::emit_op(s.types, 32, {t_ptr_fn_f32, 7, t_f32});
    SpirvBuilder::emit_op(s.types, 32, {t_ptr_fn_u32, 7, t_u32});

    SpirvBuilder::emit_op(s.types, 59, {t_ptr_in_v3u32, v_lid, 1});
    SpirvBuilder::emit_op(s.types, 59, {t_ptr_in_v3u32, v_wgid, 1});
    SpirvBuilder::emit_op(s.types, 59, {t_ptr_ssbo_s, v_bufW, 12});
    SpirvBuilder::emit_op(s.types, 59, {t_ptr_ssbo_s, v_bufX, 12});
    SpirvBuilder::emit_op(s.types, 59, {t_ptr_ssbo_s, v_bufY, 12});
    SpirvBuilder::emit_op(s.types, 59, {t_ptr_pc_s, v_pc, 9});
    SpirvBuilder::emit_op(s.types, 59, {t_ptr_wg_arr, v_sh, 4});

    const uint32_t lbl_entry = s.id();
    const uint32_t lbl_hdr = s.id();
    const uint32_t lbl_body = s.id();
    const uint32_t lbl_cont = s.id();
    const uint32_t lbl_end = s.id();
    const uint32_t lbl_rhdr = s.id();
    const uint32_t lbl_rbody = s.id();
    const uint32_t lbl_rif = s.id();
    const uint32_t lbl_rmerge = s.id();
    const uint32_t lbl_rcont = s.id();
    const uint32_t lbl_rend = s.id();
    const uint32_t lbl_w0 = s.id();
    const uint32_t lbl_exit = s.id();

    const uint32_t v_acc = s.id();
    const uint32_t v_idx = s.id();
    const uint32_t v_stride = s.id();

    SpirvBuilder::emit_op(s.body, 54, {t_void, fn_main, 0, t_fn});
    SpirvBuilder::emit_op(s.body, 248, {lbl_entry});
    SpirvBuilder::emit_op(s.body, 59, {t_ptr_fn_f32, v_acc, 7});
    SpirvBuilder::emit_op(s.body, 59, {t_ptr_fn_u32, v_idx, 7});
    SpirvBuilder::emit_op(s.body, 59, {t_ptr_fn_u32, v_stride, 7});

    const uint32_t p_tid = s.id();
    const uint32_t tid = s.id();
    const uint32_t p_row = s.id();
    const uint32_t row = s.id();
    const uint32_t p_cols = s.id();
    const uint32_t cols = s.id();
    const uint32_t row_off = s.id();

    SpirvBuilder::emit_op(s.body, 65, {t_ptr_in_u32, p_tid, v_lid, c_u32_0});
    SpirvBuilder::emit_op(s.body, 61, {t_u32, tid, p_tid});
    SpirvBuilder::emit_op(s.body, 65, {t_ptr_in_u32, p_row, v_wgid, c_u32_0});
    SpirvBuilder::emit_op(s.body, 61, {t_u32, row, p_row});
    SpirvBuilder::emit_op(s.body, 65, {t_ptr_pc_u32, p_cols, v_pc, c_u32_0});
    SpirvBuilder::emit_op(s.body, 61, {t_u32, cols, p_cols});
    SpirvBuilder::emit_op(s.body, 132, {t_u32, row_off, row, cols}); // OpIMul

    SpirvBuilder::emit_op(s.body, 62, {v_acc, c_f32_0});
    SpirvBuilder::emit_op(s.body, 62, {v_idx, tid});
    SpirvBuilder::emit_op(s.body, 249, {lbl_hdr});

    SpirvBuilder::emit_op(s.body, 248, {lbl_hdr});
    const uint32_t cur_idx = s.id();
    const uint32_t cond = s.id();
    SpirvBuilder::emit_op(s.body, 61, {t_u32, cur_idx, v_idx});
    SpirvBuilder::emit_op(s.body, 176, {t_bool, cond, cur_idx, cols});
    SpirvBuilder::emit_op(s.body, 246, {lbl_end, lbl_cont, 0});
    SpirvBuilder::emit_op(s.body, 250, {cond, lbl_body, lbl_end});

    SpirvBuilder::emit_op(s.body, 248, {lbl_body});
    const uint32_t w_idx = s.id();
    const uint32_t p_w = s.id();
    const uint32_t p_x = s.id();
    const uint32_t vw = s.id();
    const uint32_t vx = s.id();
    const uint32_t prod = s.id();
    const uint32_t cur_acc = s.id();
    const uint32_t next_acc = s.id();
    SpirvBuilder::emit_op(s.body, 128, {t_u32, w_idx, row_off, cur_idx});
    SpirvBuilder::emit_op(s.body, 65, {t_ptr_ssbo_f32, p_w, v_bufW, c_u32_0, w_idx});
    SpirvBuilder::emit_op(s.body, 65, {t_ptr_ssbo_f32, p_x, v_bufX, c_u32_0, cur_idx});
    SpirvBuilder::emit_op(s.body, 61, {t_f32, vw, p_w});
    SpirvBuilder::emit_op(s.body, 61, {t_f32, vx, p_x});
    SpirvBuilder::emit_op(s.body, 133, {t_f32, prod, vw, vx}); // OpFMul
    SpirvBuilder::emit_op(s.body, 61, {t_f32, cur_acc, v_acc});
    SpirvBuilder::emit_op(s.body, 129, {t_f32, next_acc, cur_acc, prod}); // OpFAdd
    SpirvBuilder::emit_op(s.body, 62, {v_acc, next_acc});
    SpirvBuilder::emit_op(s.body, 249, {lbl_cont});

    SpirvBuilder::emit_op(s.body, 248, {lbl_cont});
    const uint32_t inc_idx = s.id();
    SpirvBuilder::emit_op(s.body, 128, {t_u32, inc_idx, cur_idx, c_u32_64});
    SpirvBuilder::emit_op(s.body, 62, {v_idx, inc_idx});
    SpirvBuilder::emit_op(s.body, 249, {lbl_hdr});

    SpirvBuilder::emit_op(s.body, 248, {lbl_end});
    const uint32_t final_acc = s.id();
    const uint32_t p_sh_t = s.id();
    SpirvBuilder::emit_op(s.body, 61, {t_f32, final_acc, v_acc});
    SpirvBuilder::emit_op(s.body, 65, {t_ptr_wg_f32, p_sh_t, v_sh, tid});
    SpirvBuilder::emit_op(s.body, 62, {p_sh_t, final_acc});
    SpirvBuilder::emit_op(s.body, 224, {c_scope_wg, c_scope_wg, c_sem});
    SpirvBuilder::emit_op(s.body, 62, {v_stride, c_u32_32});
    SpirvBuilder::emit_op(s.body, 249, {lbl_rhdr});

    SpirvBuilder::emit_op(s.body, 248, {lbl_rhdr});
    const uint32_t st = s.id();
    const uint32_t rcond = s.id();
    SpirvBuilder::emit_op(s.body, 61, {t_u32, st, v_stride});
    SpirvBuilder::emit_op(s.body, 172, {t_bool, rcond, st, c_u32_0});
    SpirvBuilder::emit_op(s.body, 246, {lbl_rend, lbl_rcont, 0});
    SpirvBuilder::emit_op(s.body, 250, {rcond, lbl_rbody, lbl_rend});

    SpirvBuilder::emit_op(s.body, 248, {lbl_rbody});
    const uint32_t icond = s.id();
    SpirvBuilder::emit_op(s.body, 176, {t_bool, icond, tid, st});
    SpirvBuilder::emit_op(s.body, 247, {lbl_rmerge, 0});
    SpirvBuilder::emit_op(s.body, 250, {icond, lbl_rif, lbl_rmerge});

    SpirvBuilder::emit_op(s.body, 248, {lbl_rif});
    const uint32_t tid_st = s.id();
    const uint32_t p_other = s.id();
    const uint32_t lv = s.id();
    const uint32_t rv = s.id();
    const uint32_t rsum = s.id();
    SpirvBuilder::emit_op(s.body, 128, {t_u32, tid_st, tid, st});
    SpirvBuilder::emit_op(s.body, 65, {t_ptr_wg_f32, p_other, v_sh, tid_st});
    SpirvBuilder::emit_op(s.body, 61, {t_f32, lv, p_sh_t});
    SpirvBuilder::emit_op(s.body, 61, {t_f32, rv, p_other});
    SpirvBuilder::emit_op(s.body, 129, {t_f32, rsum, lv, rv});
    SpirvBuilder::emit_op(s.body, 62, {p_sh_t, rsum});
    SpirvBuilder::emit_op(s.body, 249, {lbl_rmerge});

    SpirvBuilder::emit_op(s.body, 248, {lbl_rmerge});
    SpirvBuilder::emit_op(s.body, 224, {c_scope_wg, c_scope_wg, c_sem});
    SpirvBuilder::emit_op(s.body, 249, {lbl_rcont});

    SpirvBuilder::emit_op(s.body, 248, {lbl_rcont});
    const uint32_t next_st = s.id();
    SpirvBuilder::emit_op(s.body, 194, {t_u32, next_st, st, c_u32_1});
    SpirvBuilder::emit_op(s.body, 62, {v_stride, next_st});
    SpirvBuilder::emit_op(s.body, 249, {lbl_rhdr});

    SpirvBuilder::emit_op(s.body, 248, {lbl_rend});
    const uint32_t is_zero = s.id();
    SpirvBuilder::emit_op(s.body, 170, {t_bool, is_zero, tid, c_u32_0});
    SpirvBuilder::emit_op(s.body, 247, {lbl_exit, 0});
    SpirvBuilder::emit_op(s.body, 250, {is_zero, lbl_w0, lbl_exit});

    SpirvBuilder::emit_op(s.body, 248, {lbl_w0});
    const uint32_t p_sh0 = s.id();
    const uint32_t res_v = s.id();
    const uint32_t p_out = s.id();
    SpirvBuilder::emit_op(s.body, 65, {t_ptr_wg_f32, p_sh0, v_sh, c_u32_0});
    SpirvBuilder::emit_op(s.body, 61, {t_f32, res_v, p_sh0});
    SpirvBuilder::emit_op(s.body, 65, {t_ptr_ssbo_f32, p_out, v_bufY, c_u32_0, row});
    SpirvBuilder::emit_op(s.body, 62, {p_out, res_v});
    SpirvBuilder::emit_op(s.body, 249, {lbl_exit});

    SpirvBuilder::emit_op(s.body, 248, {lbl_exit});
    SpirvBuilder::emit_op(s.body, 253, {});
    SpirvBuilder::emit_op(s.body, 56, {});
    return s.finalize();
}

struct VkBufferObj {
    vk::VkBuffer buf = 0;
    vk::VkDeviceMemory mem = 0;
    vk::VkDeviceSize size = 0;
    void* mapped = nullptr;
};

struct Rdna2Ctx {
    void* lib = nullptr;
    vk::VkInstance inst = nullptr;
    vk::VkPhysicalDevice pdev = nullptr;
    vk::VkDevice dev = nullptr;
    vk::VkQueue queue = nullptr;
    uint32_t queue_family = 0;
    vk::VkCommandPool cmd_pool = 0;
    vk::VkCommandBuffer cmd = 0;
    vk::VkFence fence = 0;

    vk::VkPhysicalDeviceProperties props{};
    vk::VkPhysicalDeviceMemoryProperties mem_props{};
    uint64_t device_local_bytes = 0;
    uint64_t max_safe_buffer_bytes = 0;
    bool supports_dp4a = false;

    // Function pointers
    vk::PFN_vkDestroyInstance destroy_instance = nullptr;
    vk::PFN_vkDestroyDevice destroy_device = nullptr;
    vk::PFN_vkCreateBuffer create_buffer = nullptr;
    vk::PFN_vkDestroyBuffer destroy_buffer = nullptr;
    vk::PFN_vkGetBufferMemoryRequirements get_buf_mem_req = nullptr;
    vk::PFN_vkAllocateMemory alloc_mem = nullptr;
    vk::PFN_vkFreeMemory free_mem = nullptr;
    vk::PFN_vkBindBufferMemory bind_buf_mem = nullptr;
    vk::PFN_vkMapMemory map_mem = nullptr;
    vk::PFN_vkUnmapMemory unmap_mem = nullptr;
    vk::PFN_vkCreateCommandPool create_cmd_pool = nullptr;
    vk::PFN_vkDestroyCommandPool destroy_cmd_pool = nullptr;
    vk::PFN_vkAllocateCommandBuffers alloc_cmd_bufs = nullptr;
    vk::PFN_vkBeginCommandBuffer begin_cmd = nullptr;
    vk::PFN_vkEndCommandBuffer end_cmd = nullptr;
    vk::PFN_vkResetCommandBuffer reset_cmd = nullptr;
    vk::PFN_vkCmdCopyBuffer cmd_copy_buf = nullptr;
    vk::PFN_vkCmdBindPipeline cmd_bind_pipeline = nullptr;
    vk::PFN_vkCmdBindDescriptorSets cmd_bind_desc = nullptr;
    vk::PFN_vkCmdPushConstants cmd_push_const = nullptr;
    vk::PFN_vkCmdDispatch cmd_dispatch = nullptr;
    vk::PFN_vkQueueSubmit queue_submit = nullptr;
    vk::PFN_vkCreateFence create_fence = nullptr;
    vk::PFN_vkDestroyFence destroy_fence = nullptr;
    vk::PFN_vkWaitForFences wait_fences = nullptr;
    vk::PFN_vkResetFences reset_fences = nullptr;
    vk::PFN_vkCreateShaderModule create_shader = nullptr;
    vk::PFN_vkDestroyShaderModule destroy_shader = nullptr;
    vk::PFN_vkCreateDescriptorSetLayout create_dsl = nullptr;
    vk::PFN_vkDestroyDescriptorSetLayout destroy_dsl = nullptr;
    vk::PFN_vkCreatePipelineLayout create_pl = nullptr;
    vk::PFN_vkDestroyPipelineLayout destroy_pl = nullptr;
    vk::PFN_vkCreateComputePipelines create_cp = nullptr;
    vk::PFN_vkDestroyPipeline destroy_pipeline = nullptr;
    vk::PFN_vkCreateDescriptorPool create_dp = nullptr;
    vk::PFN_vkDestroyDescriptorPool destroy_dp = nullptr;
    vk::PFN_vkAllocateDescriptorSets alloc_ds = nullptr;
    vk::PFN_vkUpdateDescriptorSets update_ds = nullptr;

    // Cached compute pipelines
    struct ComputePipe {
        vk::VkShaderModule shader = 0;
        vk::VkDescriptorSetLayout dsl = 0;
        vk::VkPipelineLayout pl = 0;
        vk::VkPipeline pipe = 0;
        vk::VkDescriptorPool dp = 0;
        vk::VkDescriptorSet ds = 0;
    };
    ComputePipe dp4a_pipe{};
    ComputePipe gemv_pipe{};

    uint32_t find_mem_type(uint32_t type_bits, vk::VkFlags required, vk::VkFlags preferred = 0) const {
        uint32_t best = std::numeric_limits<uint32_t>::max();
        for (uint32_t i = 0; i < mem_props.memoryTypeCount && i < 32; ++i) {
            if ((type_bits & (1u << i)) == 0) continue;
            const vk::VkFlags flags = mem_props.memoryTypes[i].propertyFlags;
            if ((flags & vk::MEMORY_AMD_OPTIONAL) != 0) continue;
            if ((flags & required) != required) continue;
            if (preferred != 0 && (flags & preferred) == preferred) return i;
            if (best == std::numeric_limits<uint32_t>::max()) best = i;
        }
        return best;
    }

    bool create_buffer_obj(vk::VkDeviceSize size, vk::VkFlags usage, vk::VkFlags mem_req_flags,
                           bool map_it, VkBufferObj* out) {
        if (!out || size == 0) return false;
        // Enforce strict < 4 GiB range guard per RDNA2 maxStorageBufferRange constraint.
        if (size > max_safe_buffer_bytes && max_safe_buffer_bytes > 0) return false;

        vk::VkBufferCreateInfo bci{};
        bci.sType = vk::STYPE_BUFFER_CREATE_INFO;
        bci.size = size;
        bci.usage = usage;
        bci.sharingMode = 0; // EXCLUSIVE

        if (create_buffer(dev, &bci, nullptr, &out->buf) != 0) return false;
        vk::VkMemoryRequirements req{};
        get_buf_mem_req(dev, out->buf, &req);

        const uint32_t mt = find_mem_type(req.memoryTypeBits, mem_req_flags);
        if (mt == std::numeric_limits<uint32_t>::max()) {
            destroy_buffer(dev, out->buf, nullptr);
            out->buf = 0;
            return false;
        }

        vk::VkMemoryAllocateInfo mai{};
        mai.sType = vk::STYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mt;
        if (alloc_mem(dev, &mai, nullptr, &out->mem) != 0) {
            destroy_buffer(dev, out->buf, nullptr);
            out->buf = 0;
            return false;
        }
        if (bind_buf_mem(dev, out->buf, out->mem, 0) != 0) {
            free_mem(dev, out->mem, nullptr);
            destroy_buffer(dev, out->buf, nullptr);
            out->buf = 0;
            out->mem = 0;
            return false;
        }
        out->size = size;
        if (map_it) {
            if (map_mem(dev, out->mem, 0, size, 0, &out->mapped) != 0) {
                free_mem(dev, out->mem, nullptr);
                destroy_buffer(dev, out->buf, nullptr);
                out->buf = 0;
                out->mem = 0;
                return false;
            }
        }
        return true;
    }

    void destroy_buffer_obj(VkBufferObj* b) {
        if (!b) return;
        if (b->mapped) {
            unmap_mem(dev, b->mem);
            b->mapped = nullptr;
        }
        if (b->buf) {
            destroy_buffer(dev, b->buf, nullptr);
            b->buf = 0;
        }
        if (b->mem) {
            free_mem(dev, b->mem, nullptr);
            b->mem = 0;
        }
        b->size = 0;
    }

    bool submit_and_wait() {
        reset_fences(dev, 1, &fence);
        vk::VkSubmitInfo si{};
        si.sType = vk::STYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        if (queue_submit(queue, 1, &si, fence) != 0) return false;
        return wait_fences(dev, 1, &fence, 1, UINT64_MAX) == 0;
    }

    bool build_pipe(const std::vector<uint32_t>& spv, ComputePipe* out) {
        vk::VkShaderModuleCreateInfo smci{};
        smci.sType = vk::STYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = spv.size() * sizeof(uint32_t);
        smci.pCode = spv.data();
        if (create_shader(dev, &smci, nullptr, &out->shader) != 0) return false;

        vk::VkDescriptorSetLayoutBinding bindings[3]{};
        for (uint32_t i = 0; i < 3; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = vk::DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = vk::SHADER_STAGE_COMPUTE;
        }
        vk::VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = vk::STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 3;
        dslci.pBindings = bindings;
        if (create_dsl(dev, &dslci, nullptr, &out->dsl) != 0) return false;

        vk::VkPushConstantRange pcr{vk::SHADER_STAGE_COMPUTE, 0, 4};
        vk::VkPipelineLayoutCreateInfo plci{};
        plci.sType = vk::STYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &out->dsl;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        if (create_pl(dev, &plci, nullptr, &out->pl) != 0) return false;

        vk::VkComputePipelineCreateInfo cpci{};
        cpci.sType = vk::STYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = vk::STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = vk::SHADER_STAGE_COMPUTE;
        cpci.stage.module = out->shader;
        cpci.stage.pName = "main";
        cpci.layout = out->pl;
        if (create_cp(dev, 0, 1, &cpci, nullptr, &out->pipe) != 0) return false;

        vk::VkDescriptorPoolSize pool_sz{vk::DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
        vk::VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = vk::STYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 1;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &pool_sz;
        if (create_dp(dev, &dpci, nullptr, &out->dp) != 0) return false;

        vk::VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = vk::STYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = out->dp;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &out->dsl;
        if (alloc_ds(dev, &dsai, &out->ds) != 0) return false;
        return true;
    }

    void destroy_pipe(ComputePipe* p) {
        if (!p || !dev) return;
        if (p->dp && destroy_dp) destroy_dp(dev, p->dp, nullptr);
        if (p->pipe && destroy_pipeline) destroy_pipeline(dev, p->pipe, nullptr);
        if (p->pl && destroy_pl) destroy_pl(dev, p->pl, nullptr);
        if (p->dsl && destroy_dsl) destroy_dsl(dev, p->dsl, nullptr);
        if (p->shader && destroy_shader) destroy_shader(dev, p->shader, nullptr);
        *p = ComputePipe{};
    }

    void bind_three_buffers(ComputePipe& p, vk::VkBuffer b0, vk::VkDeviceSize s0,
                            vk::VkBuffer b1, vk::VkDeviceSize s1,
                            vk::VkBuffer b2, vk::VkDeviceSize s2) {
        vk::VkDescriptorBufferInfo bi[3] = {
            {b0, 0, s0},
            {b1, 0, s1},
            {b2, 0, s2}
        };
        vk::VkWriteDescriptorSet ws[3]{};
        for (uint32_t i = 0; i < 3; ++i) {
            ws[i].sType = vk::STYPE_WRITE_DESCRIPTOR_SET;
            ws[i].dstSet = p.ds;
            ws[i].dstBinding = i;
            ws[i].descriptorCount = 1;
            ws[i].descriptorType = vk::DESCRIPTOR_TYPE_STORAGE_BUFFER;
            ws[i].pBufferInfo = &bi[i];
        }
        update_ds(dev, 3, ws, 0, nullptr);
    }

    void cleanup() {
        if (dev) {
            destroy_pipe(&dp4a_pipe);
            destroy_pipe(&gemv_pipe);
            if (fence && destroy_fence) destroy_fence(dev, fence, nullptr);
            if (cmd_pool && destroy_cmd_pool) destroy_cmd_pool(dev, cmd_pool, nullptr);
            if (destroy_device) destroy_device(dev, nullptr);
            dev = nullptr;
        }
        if (inst && destroy_instance) {
            destroy_instance(inst, nullptr);
            inst = nullptr;
        }
        if (lib) {
            dlclose(lib);
            lib = nullptr;
        }
    }
};

int rdna2_init(void** out_ctx, const char* /*options_json*/) {
    auto* c = new Rdna2Ctx();
    c->lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!c->lib) { delete c; return -1; }

    void* gipa_sym = dlsym(c->lib, "vkGetInstanceProcAddr");
    if (!gipa_sym) { c->cleanup(); delete c; return -1; }
    vk::PFN_vkGetInstanceProcAddr gipa = nullptr;
    __builtin_memcpy(&gipa, &gipa_sym, sizeof(gipa));

    auto create_inst = vk::load_inst<vk::PFN_vkCreateInstance>(gipa, nullptr, "vkCreateInstance");
    if (!create_inst) { c->cleanup(); delete c; return -1; }

    vk::VkApplicationInfo app{};
    app.sType = vk::STYPE_APPLICATION_INFO;
    app.pApplicationName = "navisalt-rdna2";
    app.apiVersion = (1u << 22) | (3u << 12); // Vulkan 1.3

    vk::VkInstanceCreateInfo ici{};
    ici.sType = vk::STYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    if (create_inst(&ici, nullptr, &c->inst) != 0 || !c->inst) {
        c->cleanup(); delete c; return -1;
    }

    c->destroy_instance = vk::load_inst<vk::PFN_vkDestroyInstance>(gipa, c->inst, "vkDestroyInstance");
    auto enum_devs = vk::load_inst<vk::PFN_vkEnumeratePhysicalDevices>(gipa, c->inst, "vkEnumeratePhysicalDevices");
    auto get_props = vk::load_inst<vk::PFN_vkGetPhysicalDeviceProperties>(gipa, c->inst, "vkGetPhysicalDeviceProperties");
    auto get_qf = vk::load_inst<vk::PFN_vkGetPhysicalDeviceQueueFamilyProperties>(gipa, c->inst, "vkGetPhysicalDeviceQueueFamilyProperties");
    auto get_mp = vk::load_inst<vk::PFN_vkGetPhysicalDeviceMemoryProperties>(gipa, c->inst, "vkGetPhysicalDeviceMemoryProperties");
    auto get_f2 = vk::load_inst<vk::PFN_vkGetPhysicalDeviceFeatures2>(gipa, c->inst, "vkGetPhysicalDeviceFeatures2");
    auto create_dev = vk::load_inst<vk::PFN_vkCreateDevice>(gipa, c->inst, "vkCreateDevice");
    auto gdpa = vk::load_inst<vk::PFN_vkGetDeviceProcAddr>(gipa, c->inst, "vkGetDeviceProcAddr");

    if (!enum_devs || !get_props || !get_qf || !get_mp || !create_dev || !gdpa) {
        c->cleanup(); delete c; return -1;
    }

    uint32_t dev_count = 0;
    enum_devs(c->inst, &dev_count, nullptr);
    if (dev_count == 0) { c->cleanup(); delete c; return -1; }
    std::vector<vk::VkPhysicalDevice> devs(dev_count);
    enum_devs(c->inst, &dev_count, devs.data());

    int best_idx = -1;
    int best_score = -1;
    for (uint32_t i = 0; i < dev_count; ++i) {
        vk::VkPhysicalDeviceProperties p{};
        get_props(devs[i], &p);
        int score = 0;
        if (p.vendorID == 0x1002 && p.deviceType == 2) score = 100;
        else if (p.deviceType == 2) score = 50;
        else if (p.deviceType == 1) score = 20;
        else score = 1;
        if (score > best_score) {
            best_score = score;
            best_idx = static_cast<int>(i);
            c->props = p;
        }
    }
    if (best_idx < 0) { c->cleanup(); delete c; return -1; }
    c->pdev = devs[static_cast<size_t>(best_idx)];
    get_mp(c->pdev, &c->mem_props);

    for (uint32_t h = 0; h < c->mem_props.memoryHeapCount && h < 16; ++h) {
        if ((c->mem_props.memoryHeaps[h].flags & vk::HEAP_DEVICE_LOCAL) != 0) {
            if (c->mem_props.memoryHeaps[h].size > 512ull * 1024ull * 1024ull) {
                c->device_local_bytes += c->mem_props.memoryHeaps[h].size;
            }
        }
    }
    const uint64_t kCap = (4096ull - 64ull) * 1024ull * 1024ull;
    const uint64_t hw_lim = static_cast<uint64_t>(c->props.limits.maxStorageBufferRange);
    c->max_safe_buffer_bytes = hw_lim > 0 ? std::min<uint64_t>(hw_lim, kCap) : kCap;

    if (get_f2 && c->props.apiVersion >= ((1u << 22) | (3u << 12))) {
        vk::VkPhysicalDeviceVulkan13Features f13{};
        f13.sType = vk::STYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        vk::VkPhysicalDeviceFeatures2 f2{};
        f2.sType = vk::STYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &f13;
        get_f2(c->pdev, &f2);
        c->supports_dp4a = (f13.shaderIntegerDotProduct != 0);
    }

    uint32_t qf_count = 0;
    get_qf(c->pdev, &qf_count, nullptr);
    std::vector<vk::VkQueueFamilyProperties> qfs(qf_count);
    get_qf(c->pdev, &qf_count, qfs.data());
    bool found_q = false;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if ((qfs[i].queueFlags & vk::QUEUE_COMPUTE) != 0 && qfs[i].queueCount > 0) {
            c->queue_family = i;
            found_q = true;
            break;
        }
    }
    if (!found_q) { c->cleanup(); delete c; return -1; }

    float prio = 1.0f;
    vk::VkDeviceQueueCreateInfo qci{};
    qci.sType = vk::STYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = c->queue_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    vk::VkPhysicalDeviceVulkan13Features enable_f13{};
    enable_f13.sType = vk::STYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    enable_f13.shaderIntegerDotProduct = c->supports_dp4a ? 1u : 0u;

    vk::VkDeviceCreateInfo dci{};
    dci.sType = vk::STYPE_DEVICE_CREATE_INFO;
    dci.pNext = c->supports_dp4a ? &enable_f13 : nullptr;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    if (create_dev(c->pdev, &dci, nullptr, &c->dev) != 0 || !c->dev) {
        c->cleanup(); delete c; return -1;
    }

    auto get_q = vk::load_dev<vk::PFN_vkGetDeviceQueue>(gdpa, c->dev, "vkGetDeviceQueue");
    c->destroy_device = vk::load_dev<vk::PFN_vkDestroyDevice>(gdpa, c->dev, "vkDestroyDevice");
    c->create_buffer = vk::load_dev<vk::PFN_vkCreateBuffer>(gdpa, c->dev, "vkCreateBuffer");
    c->destroy_buffer = vk::load_dev<vk::PFN_vkDestroyBuffer>(gdpa, c->dev, "vkDestroyBuffer");
    c->get_buf_mem_req = vk::load_dev<vk::PFN_vkGetBufferMemoryRequirements>(gdpa, c->dev, "vkGetBufferMemoryRequirements");
    c->alloc_mem = vk::load_dev<vk::PFN_vkAllocateMemory>(gdpa, c->dev, "vkAllocateMemory");
    c->free_mem = vk::load_dev<vk::PFN_vkFreeMemory>(gdpa, c->dev, "vkFreeMemory");
    c->bind_buf_mem = vk::load_dev<vk::PFN_vkBindBufferMemory>(gdpa, c->dev, "vkBindBufferMemory");
    c->map_mem = vk::load_dev<vk::PFN_vkMapMemory>(gdpa, c->dev, "vkMapMemory");
    c->unmap_mem = vk::load_dev<vk::PFN_vkUnmapMemory>(gdpa, c->dev, "vkUnmapMemory");
    c->create_cmd_pool = vk::load_dev<vk::PFN_vkCreateCommandPool>(gdpa, c->dev, "vkCreateCommandPool");
    c->destroy_cmd_pool = vk::load_dev<vk::PFN_vkDestroyCommandPool>(gdpa, c->dev, "vkDestroyCommandPool");
    c->alloc_cmd_bufs = vk::load_dev<vk::PFN_vkAllocateCommandBuffers>(gdpa, c->dev, "vkAllocateCommandBuffers");
    c->begin_cmd = vk::load_dev<vk::PFN_vkBeginCommandBuffer>(gdpa, c->dev, "vkBeginCommandBuffer");
    c->end_cmd = vk::load_dev<vk::PFN_vkEndCommandBuffer>(gdpa, c->dev, "vkEndCommandBuffer");
    c->reset_cmd = vk::load_dev<vk::PFN_vkResetCommandBuffer>(gdpa, c->dev, "vkResetCommandBuffer");
    c->cmd_copy_buf = vk::load_dev<vk::PFN_vkCmdCopyBuffer>(gdpa, c->dev, "vkCmdCopyBuffer");
    c->cmd_bind_pipeline = vk::load_dev<vk::PFN_vkCmdBindPipeline>(gdpa, c->dev, "vkCmdBindPipeline");
    c->cmd_bind_desc = vk::load_dev<vk::PFN_vkCmdBindDescriptorSets>(gdpa, c->dev, "vkCmdBindDescriptorSets");
    c->cmd_push_const = vk::load_dev<vk::PFN_vkCmdPushConstants>(gdpa, c->dev, "vkCmdPushConstants");
    c->cmd_dispatch = vk::load_dev<vk::PFN_vkCmdDispatch>(gdpa, c->dev, "vkCmdDispatch");
    c->queue_submit = vk::load_dev<vk::PFN_vkQueueSubmit>(gdpa, c->dev, "vkQueueSubmit");
    c->create_fence = vk::load_dev<vk::PFN_vkCreateFence>(gdpa, c->dev, "vkCreateFence");
    c->destroy_fence = vk::load_dev<vk::PFN_vkDestroyFence>(gdpa, c->dev, "vkDestroyFence");
    c->wait_fences = vk::load_dev<vk::PFN_vkWaitForFences>(gdpa, c->dev, "vkWaitForFences");
    c->reset_fences = vk::load_dev<vk::PFN_vkResetFences>(gdpa, c->dev, "vkResetFences");
    c->create_shader = vk::load_dev<vk::PFN_vkCreateShaderModule>(gdpa, c->dev, "vkCreateShaderModule");
    c->destroy_shader = vk::load_dev<vk::PFN_vkDestroyShaderModule>(gdpa, c->dev, "vkDestroyShaderModule");
    c->create_dsl = vk::load_dev<vk::PFN_vkCreateDescriptorSetLayout>(gdpa, c->dev, "vkCreateDescriptorSetLayout");
    c->destroy_dsl = vk::load_dev<vk::PFN_vkDestroyDescriptorSetLayout>(gdpa, c->dev, "vkDestroyDescriptorSetLayout");
    c->create_pl = vk::load_dev<vk::PFN_vkCreatePipelineLayout>(gdpa, c->dev, "vkCreatePipelineLayout");
    c->destroy_pl = vk::load_dev<vk::PFN_vkDestroyPipelineLayout>(gdpa, c->dev, "vkDestroyPipelineLayout");
    c->create_cp = vk::load_dev<vk::PFN_vkCreateComputePipelines>(gdpa, c->dev, "vkCreateComputePipelines");
    c->destroy_pipeline = vk::load_dev<vk::PFN_vkDestroyPipeline>(gdpa, c->dev, "vkDestroyPipeline");
    c->create_dp = vk::load_dev<vk::PFN_vkCreateDescriptorPool>(gdpa, c->dev, "vkCreateDescriptorPool");
    c->destroy_dp = vk::load_dev<vk::PFN_vkDestroyDescriptorPool>(gdpa, c->dev, "vkDestroyDescriptorPool");
    c->alloc_ds = vk::load_dev<vk::PFN_vkAllocateDescriptorSets>(gdpa, c->dev, "vkAllocateDescriptorSets");
    c->update_ds = vk::load_dev<vk::PFN_vkUpdateDescriptorSets>(gdpa, c->dev, "vkUpdateDescriptorSets");

    get_q(c->dev, c->queue_family, 0, &c->queue);

    vk::VkCommandPoolCreateInfo cpci{};
    cpci.sType = vk::STYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = vk::CMD_POOL_RESET;
    cpci.queueFamilyIndex = c->queue_family;
    if (c->create_cmd_pool(c->dev, &cpci, nullptr, &c->cmd_pool) != 0) {
        c->cleanup(); delete c; return -1;
    }

    vk::VkCommandBufferAllocateInfo cbai{};
    cbai.sType = vk::STYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = c->cmd_pool;
    cbai.level = 0;
    cbai.commandBufferCount = 1;
    if (c->alloc_cmd_bufs(c->dev, &cbai, &c->cmd) != 0) {
        c->cleanup(); delete c; return -1;
    }

    vk::VkFenceCreateInfo fci{};
    fci.sType = vk::STYPE_FENCE_CREATE_INFO;
    if (c->create_fence(c->dev, &fci, nullptr, &c->fence) != 0) {
        c->cleanup(); delete c; return -1;
    }

    // Build SPIR-V compute pipelines (try HW DP4A first, fall back to extract+mul).
    const auto dp4a_spv = build_dp4a_dot_spirv(c->supports_dp4a);
    if (!c->build_pipe(dp4a_spv, &c->dp4a_pipe)) {
        c->destroy_pipe(&c->dp4a_pipe);
        const auto fallback_spv = build_dp4a_dot_spirv(false);
        if (!c->build_pipe(fallback_spv, &c->dp4a_pipe)) {
            c->cleanup(); delete c; return -1;
        }
    }

    const auto gemv_spv = build_gemv_f32_spirv();
    if (!c->build_pipe(gemv_spv, &c->gemv_pipe)) {
        c->cleanup(); delete c; return -1;
    }

    *out_ctx = c;
    return 0;
}

void rdna2_shutdown(void* ctx) {
    if (!ctx) return;
    auto* c = static_cast<Rdna2Ctx*>(ctx);
    c->cleanup();
    delete c;
}

int rdna2_get_caps(void* ctx, NavisaltBackendCaps* out) {
    if (!ctx || !out) return -1;
    const auto* c = static_cast<const Rdna2Ctx*>(ctx);
    std::memset(out, 0, sizeof(*out));
    std::strncpy(out->name, "rdna2_vk", sizeof(out->name) - 1);
    out->is_gpu = (c->props.deviceType == 2 || c->props.deviceType == 1) ? 1u : 0u;
    out->vendor_id = c->props.vendorID;
    std::memcpy(out->device_name, c->props.deviceName, sizeof(out->device_name) - 1);
    out->device_name[sizeof(out->device_name) - 1] = '\0';
    out->vram_bytes = c->device_local_bytes;
    out->max_buffer_bytes = c->max_safe_buffer_bytes;
    out->supports_dp4a = c->supports_dp4a ? 1u : 0u;
    out->num_threads = 0;
    return 0;
}

int rdna2_gemv_q8_0(void* /*ctx*/, const void* /*w*/, const float* /*x*/, float* /*y*/, int /*rows*/, int /*cols*/) {
    // Phase 2 implements tiled DP4A Q8_0/A2-8L/H25 shaders.
    return -2;
}

int rdna2_gemv_f32(void* ctx, const float* weights, const float* x, float* y, int rows, int cols) {
    if (!ctx || !weights || !x || !y || rows <= 0 || cols <= 0) return -1;
    auto* c = static_cast<Rdna2Ctx*>(ctx);

    const vk::VkDeviceSize w_bytes = static_cast<vk::VkDeviceSize>(rows) * static_cast<vk::VkDeviceSize>(cols) * sizeof(float);
    const vk::VkDeviceSize x_bytes = static_cast<vk::VkDeviceSize>(cols) * sizeof(float);
    const vk::VkDeviceSize y_bytes = static_cast<vk::VkDeviceSize>(rows) * sizeof(float);

    VkBufferObj bw{}, bx{}, by{};
    const vk::VkFlags usage = vk::BUFFER_STORAGE_BUFFER;
    const vk::VkFlags host_flags = vk::MEMORY_HOST_VISIBLE | vk::MEMORY_HOST_COHERENT;
    if (!c->create_buffer_obj(w_bytes, usage, host_flags, true, &bw) ||
        !c->create_buffer_obj(x_bytes, usage, host_flags, true, &bx) ||
        !c->create_buffer_obj(y_bytes, usage, host_flags, true, &by)) {
        c->destroy_buffer_obj(&by);
        c->destroy_buffer_obj(&bx);
        c->destroy_buffer_obj(&bw);
        return -1;
    }

    std::memcpy(bw.mapped, weights, static_cast<size_t>(w_bytes));
    std::memcpy(bx.mapped, x, static_cast<size_t>(x_bytes));

    c->bind_three_buffers(c->gemv_pipe, bw.buf, w_bytes, bx.buf, x_bytes, by.buf, y_bytes);
    c->reset_cmd(c->cmd, 0);
    vk::VkCommandBufferBeginInfo bi{};
    bi.sType = vk::STYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = vk::CMD_BEGIN_ONE_TIME;
    c->begin_cmd(c->cmd, &bi);
    c->cmd_bind_pipeline(c->cmd, vk::PIPELINE_BIND_POINT_COMPUTE, c->gemv_pipe.pipe);
    c->cmd_bind_desc(c->cmd, vk::PIPELINE_BIND_POINT_COMPUTE, c->gemv_pipe.pl, 0, 1, &c->gemv_pipe.ds, 0, nullptr);
    const uint32_t ucols = static_cast<uint32_t>(cols);
    c->cmd_push_const(c->cmd, c->gemv_pipe.pl, vk::SHADER_STAGE_COMPUTE, 0, 4, &ucols);
    c->cmd_dispatch(c->cmd, static_cast<uint32_t>(rows), 1, 1);
    c->end_cmd(c->cmd);

    const bool ok = c->submit_and_wait();
    if (ok) {
        std::memcpy(y, by.mapped, static_cast<size_t>(y_bytes));
    }

    c->destroy_buffer_obj(&by);
    c->destroy_buffer_obj(&bx);
    c->destroy_buffer_obj(&bw);
    return ok ? 0 : -1;
}

int rdna2_dp4a_dot_i8(void* ctx, const int8_t* a, const int8_t* b, int32_t* out, int n) {
    if (!ctx || !a || !b || !out || n < 0) return -1;
    if (n == 0) { *out = 0; return 0; }
    auto* c = static_cast<Rdna2Ctx*>(ctx);

    const uint32_t n_words = static_cast<uint32_t>((n + 3) / 4);
    const vk::VkDeviceSize vec_bytes = static_cast<vk::VkDeviceSize>(n_words) * 4u;
    const vk::VkDeviceSize out_bytes = 4u;

    VkBufferObj ba{}, bb{}, bo{};
    const vk::VkFlags usage = vk::BUFFER_STORAGE_BUFFER;
    const vk::VkFlags host_flags = vk::MEMORY_HOST_VISIBLE | vk::MEMORY_HOST_COHERENT;
    if (!c->create_buffer_obj(vec_bytes, usage, host_flags, true, &ba) ||
        !c->create_buffer_obj(vec_bytes, usage, host_flags, true, &bb) ||
        !c->create_buffer_obj(out_bytes, usage, host_flags, true, &bo)) {
        c->destroy_buffer_obj(&bo);
        c->destroy_buffer_obj(&bb);
        c->destroy_buffer_obj(&ba);
        return -1;
    }

    std::memset(ba.mapped, 0, static_cast<size_t>(vec_bytes));
    std::memset(bb.mapped, 0, static_cast<size_t>(vec_bytes));
    std::memcpy(ba.mapped, a, static_cast<size_t>(n));
    std::memcpy(bb.mapped, b, static_cast<size_t>(n));

    c->bind_three_buffers(c->dp4a_pipe, ba.buf, vec_bytes, bb.buf, vec_bytes, bo.buf, out_bytes);
    c->reset_cmd(c->cmd, 0);
    vk::VkCommandBufferBeginInfo bi{};
    bi.sType = vk::STYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = vk::CMD_BEGIN_ONE_TIME;
    c->begin_cmd(c->cmd, &bi);
    c->cmd_bind_pipeline(c->cmd, vk::PIPELINE_BIND_POINT_COMPUTE, c->dp4a_pipe.pipe);
    c->cmd_bind_desc(c->cmd, vk::PIPELINE_BIND_POINT_COMPUTE, c->dp4a_pipe.pl, 0, 1, &c->dp4a_pipe.ds, 0, nullptr);
    c->cmd_push_const(c->cmd, c->dp4a_pipe.pl, vk::SHADER_STAGE_COMPUTE, 0, 4, &n_words);
    c->cmd_dispatch(c->cmd, 1, 1, 1);
    c->end_cmd(c->cmd);

    const bool ok = c->submit_and_wait();
    if (ok) {
        std::memcpy(out, bo.mapped, sizeof(int32_t));
    }

    c->destroy_buffer_obj(&bo);
    c->destroy_buffer_obj(&bb);
    c->destroy_buffer_obj(&ba);
    return ok ? 0 : -1;
}

int rdna2_transfer_bench(void* ctx, size_t bytes, double* h2d_gbps, double* d2h_gbps) {
    if (!ctx || !h2d_gbps || !d2h_gbps || bytes == 0) return -1;
    auto* c = static_cast<Rdna2Ctx*>(ctx);
    const vk::VkDeviceSize sz = std::min<vk::VkDeviceSize>(
        static_cast<vk::VkDeviceSize>(bytes),
        c->max_safe_buffer_bytes > 0 ? c->max_safe_buffer_bytes : static_cast<vk::VkDeviceSize>(bytes));

    VkBufferObj staging{}, device{};
    if (!c->create_buffer_obj(sz, vk::BUFFER_TRANSFER_SRC | vk::BUFFER_TRANSFER_DST,
                              vk::MEMORY_HOST_VISIBLE | vk::MEMORY_HOST_COHERENT, true, &staging) ||
        !c->create_buffer_obj(sz, vk::BUFFER_TRANSFER_SRC | vk::BUFFER_TRANSFER_DST,
                              vk::MEMORY_DEVICE_LOCAL, false, &device)) {
        c->destroy_buffer_obj(&device);
        c->destroy_buffer_obj(&staging);
        return -1;
    }

    std::memset(staging.mapped, 0x5A, static_cast<size_t>(sz));
    vk::VkBufferCopy region{0, 0, sz};
    vk::VkCommandBufferBeginInfo bi{};
    bi.sType = vk::STYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = vk::CMD_BEGIN_ONE_TIME;

    // Warmup copy
    c->reset_cmd(c->cmd, 0);
    c->begin_cmd(c->cmd, &bi);
    c->cmd_copy_buf(c->cmd, staging.buf, device.buf, 1, &region);
    c->end_cmd(c->cmd);
    if (!c->submit_and_wait()) {
        c->destroy_buffer_obj(&device);
        c->destroy_buffer_obj(&staging);
        return -1;
    }

    constexpr int kIters = 4;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
        c->reset_cmd(c->cmd, 0);
        c->begin_cmd(c->cmd, &bi);
        c->cmd_copy_buf(c->cmd, staging.buf, device.buf, 1, &region);
        c->end_cmd(c->cmd);
        c->submit_and_wait();
    }
    const auto t1 = std::chrono::steady_clock::now();

    const auto t2 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
        c->reset_cmd(c->cmd, 0);
        c->begin_cmd(c->cmd, &bi);
        c->cmd_copy_buf(c->cmd, device.buf, staging.buf, 1, &region);
        c->end_cmd(c->cmd);
        c->submit_and_wait();
    }
    const auto t3 = std::chrono::steady_clock::now();

    const double h2d_s = std::chrono::duration<double>(t1 - t0).count();
    const double d2h_s = std::chrono::duration<double>(t3 - t2).count();
    const double total_b = static_cast<double>(sz) * kIters;
    *h2d_gbps = h2d_s > 0.0 ? total_b / (h2d_s * 1e9) : 0.0;
    *d2h_gbps = d2h_s > 0.0 ? total_b / (d2h_s * 1e9) : 0.0;

    c->destroy_buffer_obj(&device);
    c->destroy_buffer_obj(&staging);
    return 0;
}

const NavisaltBackendVTable kRdna2VTable = {
    rdna2_init,
    rdna2_shutdown,
    rdna2_get_caps,
    rdna2_gemv_q8_0,
    rdna2_gemv_f32,
    rdna2_dp4a_dot_i8,
    rdna2_transfer_bench
};

const NavisaltPluginDesc kRdna2Desc = {
    NAVISALT_PLUGIN_ABI_VERSION,
    NAVISALT_PLUGIN_BACKEND,
    "rdna2_vk",
    "0.1.0",
    &kRdna2VTable
};

} // namespace

extern "C" const NavisaltPluginDesc* navisalt_plugin_register(void) {
    return &kRdna2Desc;
}
