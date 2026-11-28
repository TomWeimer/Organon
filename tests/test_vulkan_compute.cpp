#include <organon/organon.hpp>
#include <vulkan/vulkan.h>
#include "compute_shader.spv.hpp"
#include <iostream>
#include <vector>
#include <cstdint>
#include <cassert>
#include <iomanip>

import organon.vulkan.adapter;

struct ComputePushConstants {
    uint64_t buffer_address;
    uint32_t count;
};

int main() {
    std::cout << "========================================================\n";
    std::cout << "  Organon (Hyle GPU Hardware Adapter) Headless Test\n";
    std::cout << "========================================================\n\n";

    organon::vulkan::VulkanAdapter adapter;

    // 1. Adapter Initialization & Capabilities
    std::cout << "[Step 1] Initializing Vulkan 1.3 Adapter...\n";
    organon::vulkan::VulkanAdapter::Config config{
        .slab_size = 512 * 1024 * 1024, // 512 MB default VRAM slab
        .rebar_size = 64 * 1024 * 1024, // 64 MB ReBAR staging ring
        .enable_validation = false,
        .app_name = "OrganonTest"
    };

    if (!adapter.initialize(config)) {
        std::cerr << "[-] FAILED: VulkanAdapter initialization failed!\n";
        return 1;
    }

    assert(adapter.is_initialized());
    std::cout << "[+] SUCCESS: Initialized GPU Adapter: " << adapter.device_name() << "\n";
    std::cout << "[+] Native Device Handle: " << adapter.native_device() << "\n\n";

    // 2. Memory: VMA Slab Pre-allocation (512MB) & ReBAR Mapper
    std::cout << "[Step 2] Verifying VRAM Slab & ReBAR Allocations...\n";
    uint64_t slab_addr = adapter.slab_address();
    size_t slab_sz = adapter.slab_size();
    void* rebar_ptr = adapter.rebar_host_ptr();
    size_t rebar_sz = adapter.rebar_size();
    uint64_t rebar_addr = adapter.rebar_address();

    std::cout << "[+] VRAM Slab Address (BDA): 0x" << std::hex << slab_addr << std::dec << "\n";
    std::cout << "[+] VRAM Slab Size:          " << (slab_sz / (1024 * 1024)) << " MB\n";
    std::cout << "[+] ReBAR Host Mapped Ptr:   " << rebar_ptr << "\n";
    std::cout << "[+] ReBAR Size:              " << (rebar_sz / (1024 * 1024)) << " MB\n";
    std::cout << "[+] ReBAR Device Address:    0x" << std::hex << rebar_addr << std::dec << "\n";

    assert(slab_addr != 0);
    assert(slab_sz == 512 * 1024 * 1024);
    assert(rebar_ptr != nullptr);
    assert(rebar_sz == 64 * 1024 * 1024);
    assert(rebar_addr != 0);
    std::cout << "[+] SUCCESS: VRAM Slab and ReBAR Staging Ring verified!\n\n";

    // 3. 64-bit Timeline Semaphore Synchronization
    std::cout << "[Step 3] Testing 64-bit Timeline Semaphores...\n";
    uint64_t initial_val = adapter.query_timeline();
    std::cout << "[+] Initial Timeline Counter: " << initial_val << "\n";
    assert(initial_val == 0);

    bool signal_ok = adapter.signal_timeline(1);
    assert(signal_ok);
    uint64_t after_signal = adapter.query_timeline();
    std::cout << "[+] Host Signaled Value 1 -> Current Counter: " << after_signal << "\n";
    assert(after_signal == 1);

    bool wait_ok = adapter.wait_timeline(1, 1'000'000'000); // 1 sec timeout
    assert(wait_ok);
    std::cout << "[+] SUCCESS: 64-bit Timeline Semaphore Host Wait & Non-blocking Query OK!\n\n";

    // 4. Minimal Compute Dispatch via MoltenVK (BDA + Push Constants)
    std::cout << "[Step 4] Dispatching Headless Compute Kernel via MoltenVK...\n";
    constexpr uint32_t NUM_ELEMENTS = 1024;
    auto* host_data = static_cast<uint32_t*>(rebar_ptr);

    // Initialize test pattern
    for (uint32_t i = 0; i < NUM_ELEMENTS; ++i) {
        host_data[i] = i * 7;
    }
    adapter.memory().flush_rebar(0, NUM_ELEMENTS * sizeof(uint32_t));

    // Create compute pipeline with push constants
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    bool pipeline_ok = adapter.create_compute_pipeline(
        BDA_COMPUTE_SPV,
        sizeof(BDA_COMPUTE_SPV),
        sizeof(ComputePushConstants),
        &layout,
        &pipeline
    );

    if (!pipeline_ok) {
        std::cerr << "[-] FAILED: Compute pipeline creation failed!\n";
        adapter.shutdown();
        return 1;
    }
    std::cout << "[+] Compute Pipeline created (BDA + Push Constants, NO descriptor sets)\n";

    ComputePushConstants pc{
        .buffer_address = rebar_addr,
        .count = NUM_ELEMENTS
    };

    // Dispatch compute and signal timeline semaphore value 2 upon GPU completion
    constexpr uint64_t TARGET_TIMELINE = 2;
    uint32_t workgroups = (NUM_ELEMENTS + 63) / 64;
    bool dispatch_ok = adapter.dispatch_compute(
        layout, pipeline,
        &pc, sizeof(pc),
        workgroups, 1, 1,
        TARGET_TIMELINE
    );

    if (!dispatch_ok) {
        std::cerr << "[-] FAILED: Compute dispatch submission failed!\n";
        vkDestroyPipeline(adapter.native_device(), pipeline, nullptr);
        vkDestroyPipelineLayout(adapter.native_device(), layout, nullptr);
        adapter.shutdown();
        return 1;
    }

    std::cout << "[+] Submitted dispatch: " << workgroups << " workgroups. Waiting for timeline = " << TARGET_TIMELINE << "...\n";
    bool gpu_wait_ok = adapter.wait_timeline(TARGET_TIMELINE, 5'000'000'000ULL); // 5 sec timeout
    assert(gpu_wait_ok);

    uint64_t final_timeline = adapter.query_timeline();
    assert(final_timeline >= TARGET_TIMELINE);
    std::cout << "[+] GPU Compute Completed! Timeline Counter: " << final_timeline << "\n";

    // 5. Verification of Compute Results
    std::cout << "[Step 5] Verifying GPU output buffer...\n";
    bool verified = true;
    for (uint32_t i = 0; i < NUM_ELEMENTS; ++i) {
        uint32_t expected = (i * 7) * 2 + 1;
        if (host_data[i] != expected) {
            std::cerr << "[-] Mismatch at index " << i << ": expected " << expected << ", got " << host_data[i] << "\n";
            verified = false;
            break;
        }
    }

    if (!verified) {
        std::cerr << "[-] FAILED: Output buffer verification failed!\n";
        vkDestroyPipeline(adapter.native_device(), pipeline, nullptr);
        vkDestroyPipelineLayout(adapter.native_device(), layout, nullptr);
        adapter.shutdown();
        return 1;
    }

    std::cout << "[+] SUCCESS: All " << NUM_ELEMENTS << " elements computed correctly by MoltenVK!\n";
    std::cout << "    Sample: host_data[0] = " << host_data[0] << " (expected 1)\n";
    std::cout << "    Sample: host_data[1] = " << host_data[1] << " (expected 15)\n";
    std::cout << "    Sample: host_data[42] = " << host_data[42] << " (expected " << (42 * 7 * 2 + 1) << ")\n\n";

    // Cleanup pipeline objects
    vkDestroyPipeline(adapter.native_device(), pipeline, nullptr);
    vkDestroyPipelineLayout(adapter.native_device(), layout, nullptr);

    // 6. Clean Adapter Shutdown
    std::cout << "[Step 6] Shutting down adapter...\n";
    adapter.shutdown();
    assert(!adapter.is_initialized());
    std::cout << "[+] SUCCESS: Adapter safely destroyed all VMA slabs, semaphores, and device context.\n\n";

    std::cout << "========================================================\n";
    std::cout << "  ALL ORGANON HYLE GPU ADAPTER TESTS PASSED!\n";
    std::cout << "========================================================\n";

    return 0;
}
