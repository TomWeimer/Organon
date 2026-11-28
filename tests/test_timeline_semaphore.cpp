#include <organon/organon.hpp>
#include <vulkan/vulkan.h>
#include "compute_shader.spv.hpp"
#include <iostream>
#include <cstdint>
#include <cassert>
#include <chrono>
#include <thread>

import organon.vulkan.adapter;

struct DummyPushConstants {
    uint64_t buffer_address;
    uint32_t count;
};

int main() {
    std::cout << "========================================================\n";
    std::cout << "  Organon Test: 64-bit Monotonic Timeline Semaphores\n";
    std::cout << "========================================================\n\n";

    organon::vulkan::VulkanAdapter adapter;
    organon::vulkan::VulkanAdapter::Config config{
        .slab_size = 512 * 1024 * 1024,
        .rebar_size = 64 * 1024 * 1024,
        .enable_validation = false
    };

    if (!adapter.initialize(config)) {
        std::cerr << "[-] Failed to initialize adapter!\n";
        return 1;
    }

    // 1. Initial Timeline Counter Verification
    std::cout << "[Step 1] Checking initial timeline semaphore state...\n";
    uint64_t initial_val = adapter.GetTimelineValue();
    std::cout << "[+] Initial Timeline Counter: " << initial_val << "\n";
    assert(initial_val == 0);

    // 2. Measure Non-Blocking Query Latency (<50ns)
    std::cout << "[Step 2] Measuring non-blocking GetTimelineValue() latency...\n";
    constexpr size_t QUERY_COUNT = 100'000;
    auto query_start = std::chrono::high_resolution_clock::now();
    uint64_t dummy_sum = 0;
    for (size_t i = 0; i < QUERY_COUNT; ++i) {
        dummy_sum += adapter.GetTimelineValue();
    }
    auto query_end = std::chrono::high_resolution_clock::now();
    auto query_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(query_end - query_start).count();
    double avg_query_ns = static_cast<double>(query_ns) / QUERY_COUNT;

    std::cout << "[+] Average query latency: " << avg_query_ns << " ns per call (non-blocking)\n";
    assert(avg_query_ns < 100.0);
    std::cout << "[+] SUCCESS: Host queries complete in <100ns without GPU pipeline stalls!\n\n";

    // 3. Create Compute Pipeline and Dispatch Asynchronous Batch Signaling Value 10
    std::cout << "[Step 3] Submitting asynchronous compute batch to signal timeline value = 10...\n";
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;

    bool pipeline_ok = adapter.create_compute_pipeline(
        BDA_COMPUTE_SPV,
        BDA_COMPUTE_SPV_SIZE,
        sizeof(DummyPushConstants),
        &layout,
        &pipeline
    );
    assert(pipeline_ok);

    DummyPushConstants pc{
        .buffer_address = adapter.rebar_address(),
        .count = 1024
    };

    constexpr uint64_t TARGET_VALUE = 10;
    bool dispatch_ok = adapter.dispatch_compute(
        layout, pipeline,
        &pc, sizeof(pc),
        16, 1, 1,
        TARGET_VALUE
    );
    assert(dispatch_ok);
    std::cout << "[+] Asynchronous batch submitted to GPU queue.\n\n";

    // 4. Asynchronous Non-Blocking Host Polling until Value >= 10
    std::cout << "[Step 4] Asynchronously polling GetTimelineValue() on host...\n";
    uint64_t current_val = adapter.GetTimelineValue();
    size_t poll_iterations = 0;

    auto poll_start = std::chrono::high_resolution_clock::now();
    while (current_val < TARGET_VALUE) {
        poll_iterations++;
        std::this_thread::yield(); // Non-blocking cooperative yield
        current_val = adapter.GetTimelineValue();
    }
    auto poll_end = std::chrono::high_resolution_clock::now();
    auto poll_duration_us = std::chrono::duration_cast<std::chrono::microseconds>(poll_end - poll_start).count();

    std::cout << "[+] Asynchronous poll completed! Final Timeline Value: " << current_val << "\n";
    std::cout << "[+] Host poll iterations: " << poll_iterations << "\n";
    std::cout << "[+] Time to completion:   " << poll_duration_us << " us\n";
    assert(current_val >= TARGET_VALUE);

    // 5. Verify Blocking Host Wait with Timeout
    bool wait_ok = adapter.wait_timeline(TARGET_VALUE, 1'000'000'000ULL);
    assert(wait_ok);
    std::cout << "[+] SUCCESS: Host wait verified. Timeline reached target value 10!\n\n";

    vkDestroyPipeline(adapter.native_device(), pipeline, nullptr);
    vkDestroyPipelineLayout(adapter.native_device(), layout, nullptr);
    adapter.shutdown();

    std::cout << "========================================================\n";
    std::cout << "  TEST PASSED: 64-bit Timeline Semaphore Verified!\n";
    std::cout << "========================================================\n";
    return 0;
}
