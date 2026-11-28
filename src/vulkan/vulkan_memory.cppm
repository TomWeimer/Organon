module;

#include <vulkan/vulkan.h>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnullability-completeness"
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wmissing-field-initializers"
#define VMA_IMPLEMENTATION
#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#include "vma/vk_mem_alloc.h"
#pragma clang diagnostic pop

#include <cstdint>
#include <cstddef>
#include <utility>
#include <cstring>

export module organon.vulkan.memory;

namespace organon::vulkan {

export struct MemoryConfig {
    size_t slab_size = 512 * 1024 * 1024; // 512MB default
    size_t rebar_size = 64 * 1024 * 1024;  // 64MB default
};

/**
 * @brief VMA-backed GPU memory manager powering VRAM Slabs and ReBAR staging.
 *
 * Provides 64-bit Buffer Device Addresses (BDA) for zero-descriptor GPU pointer
 * arithmetic and persistently mapped host-visible memory for CPU-GPU transfers.
 */
export class VulkanMemoryManager {
public:
    VulkanMemoryManager() = default;

    ~VulkanMemoryManager() {
        shutdown();
    }

    VulkanMemoryManager(const VulkanMemoryManager&) = delete;
    VulkanMemoryManager& operator=(const VulkanMemoryManager&) = delete;

    VulkanMemoryManager(VulkanMemoryManager&& other) noexcept {
        swap(other);
    }

    VulkanMemoryManager& operator=(VulkanMemoryManager&& other) noexcept {
        if (this != &other) {
            shutdown();
            swap(other);
        }
        return *this;
    }

    bool initialize(VkInstance instance, VkPhysicalDevice physical_device, VkDevice device, const MemoryConfig& config = {}) {
        if (allocator_ != VK_NULL_HANDLE) {
            shutdown();
        }

        instance_ = instance;
        physical_device_ = physical_device;
        device_ = device;
        slab_size_ = config.slab_size;
        rebar_size_ = config.rebar_size;

        // Setup dynamic VMA Vulkan functions
        VmaVulkanFunctions vulkan_functions{};
        vulkan_functions.vkGetInstanceProcAddr = &vkGetInstanceProcAddr;
        vulkan_functions.vkGetDeviceProcAddr = &vkGetDeviceProcAddr;

        VmaAllocatorCreateInfo allocator_info{};
        allocator_info.vulkanApiVersion = VK_API_VERSION_1_3;
        allocator_info.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
        allocator_info.physicalDevice = physical_device_;
        allocator_info.device = device_;
        allocator_info.instance = instance_;
        allocator_info.pVulkanFunctions = &vulkan_functions;

        VkResult res = vmaCreateAllocator(&allocator_info, &allocator_);
        if (res != VK_SUCCESS) {
            return false;
        }

        if (!allocate_slab()) {
            shutdown();
            return false;
        }

        if (!allocate_rebar()) {
            shutdown();
            return false;
        }

        return true;
    }

    void shutdown() noexcept {
        if (allocator_ != VK_NULL_HANDLE) {
            if (slab_buffer_ != VK_NULL_HANDLE && slab_allocation_ != VK_NULL_HANDLE) {
                vmaDestroyBuffer(allocator_, slab_buffer_, slab_allocation_);
                slab_buffer_ = VK_NULL_HANDLE;
                slab_allocation_ = VK_NULL_HANDLE;
            }
            if (rebar_buffer_ != VK_NULL_HANDLE && rebar_allocation_ != VK_NULL_HANDLE) {
                vmaDestroyBuffer(allocator_, rebar_buffer_, rebar_allocation_);
                rebar_buffer_ = VK_NULL_HANDLE;
                rebar_allocation_ = VK_NULL_HANDLE;
            }
            vmaDestroyAllocator(allocator_);
            allocator_ = VK_NULL_HANDLE;
        }

        slab_device_address_ = 0;
        rebar_device_address_ = 0;
        rebar_host_ptr_ = nullptr;
        slab_size_ = 0;
        rebar_size_ = 0;
        device_ = VK_NULL_HANDLE;
        physical_device_ = VK_NULL_HANDLE;
        instance_ = VK_NULL_HANDLE;
    }

    [[nodiscard]] uint64_t slab_address() const noexcept { return slab_device_address_; }
    [[nodiscard]] size_t slab_size() const noexcept { return slab_size_; }
    [[nodiscard]] VkBuffer slab_buffer() const noexcept { return slab_buffer_; }

    [[nodiscard]] void* rebar_host_ptr() const noexcept { return rebar_host_ptr_; }
    [[nodiscard]] size_t rebar_size() const noexcept { return rebar_size_; }
    [[nodiscard]] uint64_t rebar_address() const noexcept { return rebar_device_address_; }
    [[nodiscard]] VkBuffer rebar_buffer() const noexcept { return rebar_buffer_; }

    [[nodiscard]] VmaAllocator allocator() const noexcept { return allocator_; }

    void flush_rebar(size_t offset = 0, size_t size = VK_WHOLE_SIZE) const {
        if (allocator_ != VK_NULL_HANDLE && rebar_allocation_ != VK_NULL_HANDLE) {
            vmaFlushAllocation(allocator_, rebar_allocation_, offset, size);
        }
    }

private:
    void swap(VulkanMemoryManager& other) noexcept {
        std::swap(instance_, other.instance_);
        std::swap(physical_device_, other.physical_device_);
        std::swap(device_, other.device_);
        std::swap(allocator_, other.allocator_);
        std::swap(slab_buffer_, other.slab_buffer_);
        std::swap(slab_allocation_, other.slab_allocation_);
        std::swap(slab_device_address_, other.slab_device_address_);
        std::swap(slab_size_, other.slab_size_);
        std::swap(rebar_buffer_, other.rebar_buffer_);
        std::swap(rebar_allocation_, other.rebar_allocation_);
        std::swap(rebar_device_address_, other.rebar_device_address_);
        std::swap(rebar_host_ptr_, other.rebar_host_ptr_);
        std::swap(rebar_size_, other.rebar_size_);
    }

    bool allocate_slab() {
        VkBufferCreateInfo buffer_info{};
        buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        buffer_info.size = slab_size_;
        buffer_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                            VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                            VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VmaAllocationCreateInfo alloc_create_info{};
        alloc_create_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

        VkResult res = vmaCreateBuffer(allocator_, &buffer_info, &alloc_create_info,
                                       &slab_buffer_, &slab_allocation_, nullptr);
        if (res != VK_SUCCESS) {
            return false;
        }

        VkBufferDeviceAddressInfo addr_info{};
        addr_info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        addr_info.buffer = slab_buffer_;
        slab_device_address_ = vkGetBufferDeviceAddress(device_, &addr_info);

        return (slab_device_address_ != 0);
    }

    bool allocate_rebar() {
        VkBufferCreateInfo buffer_info{};
        buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        buffer_info.size = rebar_size_;
        buffer_info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                            VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VmaAllocationCreateInfo alloc_create_info{};
        alloc_create_info.usage = VMA_MEMORY_USAGE_AUTO;
        alloc_create_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                                  VMA_ALLOCATION_CREATE_MAPPED_BIT;

        VmaAllocationInfo alloc_info{};
        VkResult res = vmaCreateBuffer(allocator_, &buffer_info, &alloc_create_info,
                                       &rebar_buffer_, &rebar_allocation_, &alloc_info);
        if (res != VK_SUCCESS) {
            return false;
        }

        rebar_host_ptr_ = alloc_info.pMappedData;

        VkBufferDeviceAddressInfo addr_info{};
        addr_info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        addr_info.buffer = rebar_buffer_;
        rebar_device_address_ = vkGetBufferDeviceAddress(device_, &addr_info);

        return (rebar_host_ptr_ != nullptr);
    }

    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VmaAllocator allocator_ = VK_NULL_HANDLE;

    VkBuffer slab_buffer_ = VK_NULL_HANDLE;
    VmaAllocation slab_allocation_ = VK_NULL_HANDLE;
    uint64_t slab_device_address_ = 0;
    size_t slab_size_ = 0;

    VkBuffer rebar_buffer_ = VK_NULL_HANDLE;
    VmaAllocation rebar_allocation_ = VK_NULL_HANDLE;
    uint64_t rebar_device_address_ = 0;
    void* rebar_host_ptr_ = nullptr;
    size_t rebar_size_ = 0;
};

} // namespace organon::vulkan
