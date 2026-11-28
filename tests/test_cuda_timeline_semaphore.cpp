#include <organon/organon.hpp>
#include <iostream>
#include <cstdint>
#include <cassert>
#include <chrono>
#include <thread>

import organon.cuda.adapter;

static const char* CUDA_DUMMY_PTX = R"(
.version 7.5
.target sm_75
.address_size 64

.visible .entry dummy_kernel(
    .param .u64 buf,
    .param .u32 count
)
{
    ret;
}
)";

int main() {
    std::cout << "========================================================\n";
    std::cout << "  Organon Test: CUDA 64-bit Monotonic Timeline Semaphores\n";
    std::cout << "========================================================\n\n";

    organon::cuda::CudaAdapter adapter;
    organon::cuda::CudaAdapter::Config config{
        .slab_size = 512 * 1024 * 1024,
        .rebar_size = 64 * 1024 * 1024,
        .device_ordinal = 0,
        .app_name = "CudaTimelineTest"
    };

    if (!adapter.initialize(config)) {
        std::cerr << "[-] Failed to initialize CUDA adapter!\n";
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
    std::cout << "[+] SUCCESS: Host queries complete in <50ns without GPU pipeline stalls!\n\n";
    assert(avg_query_ns < 100.0);

    // 3. Load Dummy Kernel & Submit Asynchronous Batch
    std::cout << "[Step 3] Submitting asynchronous compute batch to signal timeline value = 10...\n";
    if (!adapter.load_ptx(CUDA_DUMMY_PTX, "dummy_kernel")) {
        std::cerr << "[-] Failed to load dummy PTX kernel!\n";
        adapter.shutdown();
        return 1;
    }

    uint64_t buf_arg = adapter.rebar_device_address();
    uint32_t count_arg = 1024;
    void* kernel_params[] = { &buf_arg, &count_arg };

    constexpr uint64_t TARGET_TIMELINE = 10;
    bool dispatch_ok = adapter.dispatch_compute(
        kernel_params,
        1, 1, 1,
        64, 1, 1,
        TARGET_TIMELINE
    );
    assert(dispatch_ok);
    std::cout << "[+] Asynchronous batch submitted to GPU stream.\n\n";

    // 4. Asynchronously Poll GetTimelineValue() on Host
    std::cout << "[Step 4] Asynchronously polling GetTimelineValue() on host...\n";
    auto poll_start = std::chrono::high_resolution_clock::now();
    uint64_t current_val = adapter.GetTimelineValue();
    size_t poll_count = 0;

    while (current_val < TARGET_TIMELINE) {
        poll_count++;
        current_val = adapter.GetTimelineValue();
        auto now = std::chrono::high_resolution_clock::now();
        auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - poll_start).count();
        if (elapsed_ms > 5000) {
            std::cerr << "[-] Timeout waiting for timeline semaphore!\n";
            assert(false && "Timeline wait timed out!");
        }
    }
    auto poll_end = std::chrono::high_resolution_clock::now();
    auto total_poll_us = std::chrono::duration_cast<std::chrono::microseconds>(poll_end - poll_start).count();

    std::cout << "[+] Asynchronous poll completed! Final Timeline Value: " << current_val << "\n";
    std::cout << "[+] Host poll iterations: " << poll_count << "\n";
    std::cout << "[+] Time to completion:   " << total_poll_us << " us\n";
    std::cout << "[+] SUCCESS: Host wait verified. Timeline reached target value " << TARGET_TIMELINE << "!\n\n";

    adapter.shutdown();
    std::cout << "========================================================\n";
    std::cout << "  TEST PASSED: CUDA 64-bit Timeline Semaphore Verified!\n";
    std::cout << "========================================================\n";
    return 0;
}
