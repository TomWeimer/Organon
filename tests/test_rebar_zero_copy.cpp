#include <organon/organon.hpp>
#include <vulkan/vulkan.h>
#include "float_compute.spv.hpp"
#include <iostream>
#include <vector>
#include <cstdint>
#include <cassert>
#include <cmath>

import organon.vulkan.adapter;

struct FloatPushConstants {
    uint64_t buffer_address;
    float multiplier;
    uint32_t count;
};

int main() {
    std::cout << "========================================================\n";
    std::cout << "  Organon Test: ReBAR Zero-Copy Float Computation\n";
    std::cout << "========================================================\n\n";

    organon::vulkan::VulkanAdapter adapter;
    organon::vulkan::VulkanAdapter::Config config{
        .slab_size = 512 * 1024 * 1024,
        .rebar_size = 64 * 1024 * 1024, // 64 MB host-visible ReBAR
        .enable_validation = false
    };

    if (!adapter.initialize(config)) {
        std::cerr << "[-] Failed to initialize adapter!\n";
        return 1;
    }

    void* rebar_ptr = adapter.rebar_host_ptr();
    uint64_t rebar_addr = adapter.rebar_address();
    assert(rebar_ptr != nullptr);
    assert(rebar_addr != 0);

    std::cout << "[+] ReBAR Host-Visible Pointer: 0x" << rebar_ptr << "\n";
    std::cout << "[+] ReBAR Device Address (BDA): 0x" << std::hex << rebar_addr << std::dec << "\n";
    std::cout << "[+] ReBAR Size:                 " << (adapter.rebar_size() / (1024 * 1024)) << " MB\n\n";

    // 1. Direct Zero-Copy CPU Write into Host-Visible ReBAR Pointer
    std::cout << "[Step 1] CPU directly writing array of floats to ReBAR mapped pointer...\n";
    constexpr uint32_t NUM_FLOATS = 2048;
    auto* host_floats = static_cast<float*>(rebar_ptr);

    for (uint32_t i = 0; i < NUM_FLOATS; ++i) {
        host_floats[i] = static_cast<float>(i) * 1.5f + 0.25f;
    }
    adapter.memory().flush_rebar(0, NUM_FLOATS * sizeof(float));
    std::cout << "[+] SUCCESS: Written " << NUM_FLOATS << " floats directly to ReBAR without bounce buffer!\n\n";

    // 2. Create Compute Pipeline for In-Place Float Math via Buffer Device Address
    std::cout << "[Step 2] Creating float multiplication compute pipeline...\n";
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;

    bool pipeline_ok = adapter.create_compute_pipeline(
        FLOAT_COMPUTE_SPV,
        FLOAT_COMPUTE_SPV_SIZE,
        sizeof(FloatPushConstants),
        &layout,
        &pipeline
    );
    assert(pipeline_ok);
    std::cout << "[+] Pipeline created successfully.\n\n";

    // 3. Dispatch GPU Compute Kernel Reading Directly Over PCIe / Unified Bus
    std::cout << "[Step 3] Dispatching GPU kernel directly reading ReBAR memory...\n";
    constexpr float MULTIPLIER = 2.5f;
    FloatPushConstants pc{
        .buffer_address = rebar_addr,
        .multiplier = MULTIPLIER,
        .count = NUM_FLOATS
    };

    constexpr uint64_t TARGET_TIMELINE = 5;
    uint32_t workgroups = (NUM_FLOATS + 63) / 64;

    bool dispatch_ok = adapter.dispatch_compute(
        layout, pipeline,
        &pc, sizeof(pc),
        workgroups, 1, 1,
        TARGET_TIMELINE
    );
    assert(dispatch_ok);

    std::cout << "[+] Waiting for timeline semaphore = " << TARGET_TIMELINE << "...\n";
    bool wait_ok = adapter.wait_timeline(TARGET_TIMELINE, 5'000'000'000ULL);
    assert(wait_ok);
    std::cout << "[+] GPU Compute finished. Timeline counter = " << adapter.query_timeline() << "\n\n";

    // 4. Assert Computational Correctness with Zero Staging Bounce Copies
    std::cout << "[Step 4] Verifying compute results directly from mapped ReBAR pointer...\n";
    adapter.memory().flush_rebar(0, NUM_FLOATS * sizeof(float));

    for (uint32_t i = 0; i < NUM_FLOATS; ++i) {
        float expected = (static_cast<float>(i) * 1.5f + 0.25f) * MULTIPLIER;
        float actual = host_floats[i];
        if (std::abs(actual - expected) > 1e-4f) {
            std::cerr << "[-] Mismatch at index " << i << ": expected " << expected << ", got " << actual << "\n";
            return 1;
        }
    }

    std::cout << "[+] SUCCESS: All " << NUM_FLOATS << " float values computed correctly with zero-copy!\n";
    std::cout << "    Sample: host_floats[0]   = " << host_floats[0] << " (expected " << (0.25f * MULTIPLIER) << ")\n";
    std::cout << "    Sample: host_floats[10]  = " << host_floats[10] << " (expected " << ((10 * 1.5f + 0.25f) * MULTIPLIER) << ")\n";
    std::cout << "    Sample: host_floats[100] = " << host_floats[100] << " (expected " << ((100 * 1.5f + 0.25f) * MULTIPLIER) << ")\n\n";

    vkDestroyPipeline(adapter.native_device(), pipeline, nullptr);
    vkDestroyPipelineLayout(adapter.native_device(), layout, nullptr);
    adapter.shutdown();

    std::cout << "========================================================\n";
    std::cout << "  TEST PASSED: ReBAR Zero-Copy Execution Verified!\n";
    std::cout << "========================================================\n";
    return 0;
}
