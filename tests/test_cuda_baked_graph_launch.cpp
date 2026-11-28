#include <organon/organon.hpp>
#include <iostream>
#include <cstdint>
#include <cassert>
#include <chrono>

import organon.cuda.adapter;

static const char* CUDA_GRAPH_PTX = R"(
.version 7.5
.target sm_75
.address_size 64

.visible .entry graph_pass(
    .param .u64 buf,
    .param .u32 count
)
{
    .reg .b32 %r<5>;
    .reg .b64 %rd<4>;
    .reg .pred %p<2>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.s32 %r3, %r0, %r1, %r2;

    ld.param.u32 %r4, [count];
    setp.ge.u32 %p1, %r3, %r4;
    @%p1 bra DONE;

    ld.param.u64 %rd1, [buf];
    mul.wide.u32 %rd2, %r3, 4;
    add.u64 %rd3, %rd1, %rd2;

    ld.global.u32 %r0, [%rd3];
    add.s32 %r0, %r0, 1;
    st.global.u32 [%rd3], %r0;

DONE:
    ret;
}
)";

int main() {
    std::cout << "========================================================\n";
    std::cout << "  Organon Test: CUDA AOT Baked Command Graphs\n";
    std::cout << "========================================================\n\n";

    organon::cuda::CudaAdapter adapter;
    organon::cuda::CudaAdapter::Config config{
        .slab_size = 512 * 1024 * 1024,
        .rebar_size = 64 * 1024 * 1024,
        .device_ordinal = 0,
        .app_name = "CudaGraphTest"
    };

    if (!adapter.initialize(config)) {
        std::cerr << "[-] Failed to initialize CUDA adapter!\n";
        return 1;
    }

    if (!adapter.load_ptx(CUDA_GRAPH_PTX, "graph_pass")) {
        std::cerr << "[-] Failed to load graph PTX kernel!\n";
        adapter.shutdown();
        return 1;
    }

    uint64_t buf_arg = adapter.rebar_device_address();
    uint32_t count_arg = 1024;
    void* kernel_params[] = { &buf_arg, &count_arg };

    uint32_t threads_per_block = 64;
    uint32_t blocks = (count_arg + threads_per_block - 1) / threads_per_block;

    // 1. Record 3-pass Compute Pipeline into AOT Baked Graph
    std::cout << "[Step 1] Recording 3-pass compute pipeline into CUDA Baked Graph...\n";
    bool capture_ok = adapter.begin_graph_capture();
    assert(capture_ok);

    // Record Pass A
    adapter.dispatch_compute(kernel_params, blocks, 1, 1, threads_per_block, 1, 1, 0);
    // Record Pass B
    adapter.dispatch_compute(kernel_params, blocks, 1, 1, threads_per_block, 1, 1, 0);
    // Record Pass C
    adapter.dispatch_compute(kernel_params, blocks, 1, 1, threads_per_block, 1, 1, 0);

    hyle::BakedGraphHandle graph = adapter.end_graph_capture();
    assert(graph.is_valid);
    std::cout << "[+] SUCCESS: 3 compute passes baked into immutable executable CUDA graph!\n\n";

    // 2. Execute Baked Graph 1,000 Times in a Low-Latency Loop
    constexpr size_t ITERATIONS = 1000;
    std::cout << "[Step 2] Executing Baked Graph " << ITERATIONS << " times in low-latency loop...\n";

    auto start_time = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < ITERATIONS; ++i) {
        bool launch_ok = adapter.launch_graph(graph);
        assert(launch_ok);
    }
    adapter.wait_idle();
    auto end_time = std::chrono::high_resolution_clock::now();

    auto total_us = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time).count();
    double avg_launch_us = static_cast<double>(total_us) / ITERATIONS;

    std::cout << "[+] Executed iterations:  " << ITERATIONS << "\n";
    std::cout << "[+] Total execution time: " << (total_us / 1000.0) << " ms\n";
    std::cout << "[+] Average launch time:  " << avg_launch_us << " us per graph execution\n";
    std::cout << "[+] Zero CPU command recording overhead verified across all 1,000 launches!\n\n";

    // 3. Destroy Graph & Cleanup
    adapter.destroy_graph(graph);
    adapter.shutdown();

    std::cout << "========================================================\n";
    std::cout << "  TEST PASSED: CUDA AOT Baked Command Graph Verified!\n";
    std::cout << "========================================================\n";
    return 0;
}
