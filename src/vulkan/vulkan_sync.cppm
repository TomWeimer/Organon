module;

#include <vulkan/vulkan.h>
#include <cstdint>
#include <utility>

export module organon.vulkan.sync;

namespace organon::vulkan {

/**
 * @brief 64-bit Timeline Semaphore wrapper satisfying Vulkan 1.3+ core synchronization.
 * 
 * Replaces legacy fences and binary semaphores with a monotonic 64-bit counter.
 */
export class VulkanTimelineSemaphore {
public:
    VulkanTimelineSemaphore() = default;

    ~VulkanTimelineSemaphore() {
        destroy();
    }

    VulkanTimelineSemaphore(const VulkanTimelineSemaphore&) = delete;
    VulkanTimelineSemaphore& operator=(const VulkanTimelineSemaphore&) = delete;

    VulkanTimelineSemaphore(VulkanTimelineSemaphore&& other) noexcept {
        swap(other);
    }

    VulkanTimelineSemaphore& operator=(VulkanTimelineSemaphore&& other) noexcept {
        if (this != &other) {
            destroy();
            swap(other);
        }
        return *this;
    }

    bool initialize(VkDevice device, uint64_t initial_value = 0) {
        if (semaphore_ != VK_NULL_HANDLE) {
            destroy();
        }

        device_ = device;

        VkSemaphoreTypeCreateInfo timeline_info{};
        timeline_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        timeline_info.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        timeline_info.initialValue = initial_value;

        VkSemaphoreCreateInfo create_info{};
        create_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        create_info.pNext = &timeline_info;

        VkResult res = vkCreateSemaphore(device_, &create_info, nullptr, &semaphore_);
        return (res == VK_SUCCESS);
    }

    void destroy() noexcept {
        if (semaphore_ != VK_NULL_HANDLE) {
            vkDestroySemaphore(device_, semaphore_, nullptr);
            semaphore_ = VK_NULL_HANDLE;
        }
        device_ = VK_NULL_HANDLE;
    }

    [[nodiscard]] bool signal(uint64_t value) const noexcept {
        if (semaphore_ == VK_NULL_HANDLE) {
            return false;
        }

        VkSemaphoreSignalInfo signal_info{};
        signal_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
        signal_info.semaphore = semaphore_;
        signal_info.value = value;

        return (vkSignalSemaphore(device_, &signal_info) == VK_SUCCESS);
    }

    [[nodiscard]] bool wait(uint64_t value, uint64_t timeout_ns = UINT64_MAX) const noexcept {
        if (semaphore_ == VK_NULL_HANDLE) {
            return false;
        }

        VkSemaphoreWaitInfo wait_info{};
        wait_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wait_info.semaphoreCount = 1;
        wait_info.pSemaphores = &semaphore_;
        wait_info.pValues = &value;

        return (vkWaitSemaphores(device_, &wait_info, timeout_ns) == VK_SUCCESS);
    }

    [[nodiscard]] uint64_t query_counter() const noexcept {
        if (semaphore_ == VK_NULL_HANDLE) {
            return 0;
        }

        uint64_t counter = 0;
        VkResult res = vkGetSemaphoreCounterValue(device_, semaphore_, &counter);
        if (res != VK_SUCCESS) {
            return 0;
        }
        return counter;
    }

    [[nodiscard]] VkSemaphore handle() const noexcept { return semaphore_; }
    [[nodiscard]] bool is_valid() const noexcept { return semaphore_ != VK_NULL_HANDLE; }

private:
    void swap(VulkanTimelineSemaphore& other) noexcept {
        std::swap(device_, other.device_);
        std::swap(semaphore_, other.semaphore_);
    }

    VkDevice device_ = VK_NULL_HANDLE;
    VkSemaphore semaphore_ = VK_NULL_HANDLE;
};

} // namespace organon::vulkan
