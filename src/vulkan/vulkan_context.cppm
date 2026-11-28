module;

#include <vulkan/vulkan.h>
#include <string>
#include <string_view>
#include <vector>
#include <cstring>
#include <iostream>

export module organon.vulkan.context;

namespace organon::vulkan {

export struct ContextConfig {
    bool enable_validation = false;
    const char* app_name = "Organon";
    uint32_t preferred_device_index = 0;
};

export class VulkanContext {
public:
    VulkanContext() = default;
    ~VulkanContext() { shutdown(); }

    VulkanContext(const VulkanContext&) = delete;
    VulkanContext& operator=(const VulkanContext&) = delete;

    VulkanContext(VulkanContext&& other) noexcept {
        swap(other);
    }

    VulkanContext& operator=(VulkanContext&& other) noexcept {
        if (this != &other) {
            shutdown();
            swap(other);
        }
        return *this;
    }

    bool initialize(const ContextConfig& config = {}) {
        if (initialized_) {
            return true;
        }

        if (!create_instance(config)) {
            return false;
        }

        if (!select_physical_device(config.preferred_device_index)) {
            shutdown();
            return false;
        }

        if (!create_logical_device()) {
            shutdown();
            return false;
        }

        initialized_ = true;
        return true;
    }

    void shutdown() {
        if (device_ != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(device_);
            vkDestroyDevice(device_, nullptr);
            device_ = VK_NULL_HANDLE;
        }
        if (instance_ != VK_NULL_HANDLE) {
            vkDestroyInstance(instance_, nullptr);
            instance_ = VK_NULL_HANDLE;
        }
        physical_device_ = VK_NULL_HANDLE;
        compute_queue_ = VK_NULL_HANDLE;
        compute_queue_family_ = 0;
        initialized_ = false;
        device_name_.clear();
    }

    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] VkInstance instance() const noexcept { return instance_; }
    [[nodiscard]] VkPhysicalDevice physical_device() const noexcept { return physical_device_; }
    [[nodiscard]] VkDevice device() const noexcept { return device_; }
    [[nodiscard]] VkQueue compute_queue() const noexcept { return compute_queue_; }
    [[nodiscard]] uint32_t compute_queue_family() const noexcept { return compute_queue_family_; }
    [[nodiscard]] std::string_view device_name() const noexcept { return device_name_; }
    [[nodiscard]] const VkPhysicalDeviceProperties& properties() const noexcept { return properties_; }

    void wait_idle() const {
        if (device_ != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(device_);
        }
    }

private:
    void swap(VulkanContext& other) noexcept {
        std::swap(instance_, other.instance_);
        std::swap(physical_device_, other.physical_device_);
        std::swap(device_, other.device_);
        std::swap(compute_queue_, other.compute_queue_);
        std::swap(compute_queue_family_, other.compute_queue_family_);
        std::swap(properties_, other.properties_);
        std::swap(device_name_, other.device_name_);
        std::swap(initialized_, other.initialized_);
    }

    bool create_instance(const ContextConfig& config) {
        VkApplicationInfo app_info{};
        app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app_info.pApplicationName = config.app_name;
        app_info.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
        app_info.pEngineName = "Hyle-Organon";
        app_info.engineVersion = VK_MAKE_VERSION(1, 0, 0);
        app_info.apiVersion = VK_API_VERSION_1_3;

        std::vector<const char*> instance_extensions;
        std::vector<const char*> instance_layers;

        // Query available instance extensions
        uint32_t ext_count = 0;
        vkEnumerateInstanceExtensionProperties(nullptr, &ext_count, nullptr);
        std::vector<VkExtensionProperties> available_exts(ext_count);
        vkEnumerateInstanceExtensionProperties(nullptr, &ext_count, available_exts.data());

        bool has_portability_enum = false;
        for (const auto& ext : available_exts) {
            if (std::strcmp(ext.extensionName, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME) == 0) {
                has_portability_enum = true;
            }
        }

        if (has_portability_enum) {
            instance_extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
        }

        if (config.enable_validation) {
            // Check for Khronos validation layer
            uint32_t layer_count = 0;
            vkEnumerateInstanceLayerProperties(&layer_count, nullptr);
            std::vector<VkLayerProperties> available_layers(layer_count);
            vkEnumerateInstanceLayerProperties(&layer_count, available_layers.data());

            for (const auto& layer : available_layers) {
                if (std::strcmp(layer.layerName, "VK_LAYER_KHRONOS_validation") == 0) {
                    instance_layers.push_back("VK_LAYER_KHRONOS_validation");
                    break;
                }
            }
        }

        VkInstanceCreateInfo create_info{};
        create_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        create_info.pApplicationInfo = &app_info;
        create_info.enabledExtensionCount = static_cast<uint32_t>(instance_extensions.size());
        create_info.ppEnabledExtensionNames = instance_extensions.data();
        create_info.enabledLayerCount = static_cast<uint32_t>(instance_layers.size());
        create_info.ppEnabledLayerNames = instance_layers.data();

        if (has_portability_enum) {
            create_info.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
        }

        VkResult res = vkCreateInstance(&create_info, nullptr, &instance_);
        return (res == VK_SUCCESS);
    }

    bool select_physical_device(uint32_t preferred_index) {
        uint32_t device_count = 0;
        vkEnumeratePhysicalDevices(instance_, &device_count, nullptr);
        if (device_count == 0) {
            return false;
        }

        std::vector<VkPhysicalDevice> devices(device_count);
        vkEnumeratePhysicalDevices(instance_, &device_count, devices.data());

        if (preferred_index < device_count) {
            physical_device_ = devices[preferred_index];
        } else {
            physical_device_ = devices[0];
        }

        vkGetPhysicalDeviceProperties(physical_device_, &properties_);
        device_name_ = properties_.deviceName;

        // Find compute queue family
        uint32_t queue_family_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &queue_family_count, nullptr);
        std::vector<VkQueueFamilyProperties> queue_families(queue_family_count);
        vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &queue_family_count, queue_families.data());

        bool found_compute = false;
        for (uint32_t i = 0; i < queue_family_count; ++i) {
            if (queue_families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                compute_queue_family_ = i;
                found_compute = true;
                break;
            }
        }

        return found_compute;
    }

    bool create_logical_device() {
        float queue_priority = 1.0f;
        VkDeviceQueueCreateInfo queue_create_info{};
        queue_create_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queue_create_info.queueFamilyIndex = compute_queue_family_;
        queue_create_info.queueCount = 1;
        queue_create_info.pQueuePriorities = &queue_priority;

        // Check for portability subset extension on physical device
        uint32_t ext_count = 0;
        vkEnumerateDeviceExtensionProperties(physical_device_, nullptr, &ext_count, nullptr);
        std::vector<VkExtensionProperties> available_exts(ext_count);
        vkEnumerateDeviceExtensionProperties(physical_device_, nullptr, &ext_count, available_exts.data());

        std::vector<const char*> device_extensions;
        for (const auto& ext : available_exts) {
            // Portability subset is required by MoltenVK if advertised
            if (std::strcmp(ext.extensionName, "VK_KHR_portability_subset") == 0) {
                device_extensions.push_back("VK_KHR_portability_subset");
            }
        }

        // Vulkan 1.3 features: dynamicRendering & synchronization2
        VkPhysicalDeviceVulkan13Features features13{};
        features13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        features13.dynamicRendering = VK_TRUE;
        features13.synchronization2 = VK_TRUE;

        // Vulkan 1.2 features: timelineSemaphore & bufferDeviceAddress
        VkPhysicalDeviceVulkan12Features features12{};
        features12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        features12.pNext = &features13;
        features12.timelineSemaphore = VK_TRUE;
        features12.bufferDeviceAddress = VK_TRUE;

        // Physical device features2 chain
        VkPhysicalDeviceFeatures2 features2{};
        features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        features2.pNext = &features12;

        VkDeviceCreateInfo create_info{};
        create_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        create_info.pNext = &features2;
        create_info.queueCreateInfoCount = 1;
        create_info.pQueueCreateInfos = &queue_create_info;
        create_info.enabledExtensionCount = static_cast<uint32_t>(device_extensions.size());
        create_info.ppEnabledExtensionNames = device_extensions.data();

        VkResult res = vkCreateDevice(physical_device_, &create_info, nullptr, &device_);
        if (res != VK_SUCCESS) {
            return false;
        }

        vkGetDeviceQueue(device_, compute_queue_family_, 0, &compute_queue_);
        return true;
    }

    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue compute_queue_ = VK_NULL_HANDLE;
    uint32_t compute_queue_family_ = 0;
    VkPhysicalDeviceProperties properties_{};
    std::string device_name_;
    bool initialized_ = false;
};

} // namespace organon::vulkan
