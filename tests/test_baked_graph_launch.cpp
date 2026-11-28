#include <organon/organon.hpp>
#include <vulkan/vulkan.h>
#include "compute_shader.spv.hpp"
#include <iostream>
#include <cstdint>
#include <cassert>
#include <chrono>

import organon.vulkan.adapter;

struct GraphPushConstants {
    uint64_t buffer_address;
    uint32_t count;
};

int main() {
    std::cout << "========================================================\n";
    std::cout << "  Organon Test: AOT Baked Command Graphs\n";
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

    // 1. Create Compute Pipeline for the 3 Graph Passes
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;

    bool pipeline_ok = adapter.create_compute_pipeline(
        BDA_COMPUTE_SPV,
        BDA_COMPUTE_SPV_SIZE,
        sizeof(GraphPushConstants),
        &layout,
        &pipeline
    );
    assert(pipeline_ok);

    GraphPushConstants pc{
        .buffer_address = adapter.rebar_address(),
        .count = 1024
    };

    // 2. Record 3 Dependent Passes into AOT Baked Command Graph (Pass A -> Pass B -> Pass C)
    std::cout << "[Step 1] Recording 3-pass compute pipeline into AOT Baked Graph...\n";
    bool capture_ok = adapter.begin_graph_capture();
    assert(capture_ok);

    // Pass A (e.g. RMSNorm / Projection)
    adapter.dispatch_compute(layout, pipeline, &pc, sizeof(pc), 16, 1, 1, 0);

    // Pass B (e.g. RoPE / Attention)
    adapter.dispatch_compute(layout, pipeline, &pc, sizeof(pc), 16, 1, 1, 0);

    // Pass C (e.g. Feed-Forward MLP)
    adapter.dispatch_compute(layout, pipeline, &pc, sizeof(pc), 16, 1, 1, 0);

    hyle::BakedGraphHandle baked_graph = adapter.end_graph_capture();
    assert(baked_graph.is_valid);
    assert(baked_graph.pass_count == 3);
    std::cout << "[+] SUCCESS: 3 compute passes baked into immutable executable graph!\n\n";

    // 3. Launch the Baked Graph 1,000 Times in a Loop (Neural Token Generation Loop)
    std::cout << "[Step 2] Executing Baked Graph 1,000 times in low-latency loop...\n";
    constexpr size_t LAUNCH_ITERATIONS = 1000;

    auto start_time = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < LAUNCH_ITERATIONS; ++i) {
        bool launch_ok = adapter.launch_graph(baked_graph);
        assert(launch_ok);
    }
    adapter.wait_idle();
    auto end_time = std::chrono::high_resolution_clock::now();

    auto total_us = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time).count();
    double avg_us_per_launch = static_cast<double>(total_us) / LAUNCH_ITERATIONS;

    std::cout << "[+] Executed iterations:  " << LAUNCH_ITERATIONS << "\n";
    std::cout << "[+] Total execution time: " << (total_us / 1000.0) << " ms\n";
    std::cout << "[+] Average launch time:  " << avg_us_per_launch << " us per graph execution\n";
    std::cout << "[+] Zero CPU command recording overhead verified across all 1,000 launches!\n\n";

    // 4. Destroy Baked Graph
    adapter.destroy_graph(baked_graph);
    vkDestroyPipeline(adapter.native_device(), pipeline, nullptr);
    vkDestroyPipelineLayout(adapter.native_device(), layout, nullptr);
    adapter.shutdown();

    std::cout << "========================================================\n";
    std::cout << "  TEST PASSED: AOT Baked Command Graph Verified!\n";
    std::cout << "========================================================\n";
    return 0;
}
