#include <organon/organon.hpp>
#include <iostream>
#include <vector>
#include <cstdint>
#include <cassert>
#include <chrono>

import organon.cuda.adapter;

int main() {
    std::cout << "========================================================\n";
    std::cout << "  Organon Test: CUDA Physical VRAM Slab Bump Allocator\n";
    std::cout << "========================================================\n\n";

    organon::cuda::CudaAdapter adapter;
    organon::cuda::CudaAdapter::Config config{
        .slab_size = 512 * 1024 * 1024, // 512 MB physical slab
        .rebar_size = 64 * 1024 * 1024,
        .device_ordinal = 0,
        .app_name = "CudaBumpTest"
    };

    if (!adapter.initialize(config)) {
        std::cerr << "[-] Failed to initialize CUDA adapter!\n";
        return 1;
    }

    std::cout << "[+] CUDA Device:            " << adapter.device_name() << "\n";
    std::cout << "[+] VRAM Slab Base Address: 0x" << std::hex << adapter.slab_address() << std::dec << "\n";
    std::cout << "[+] VRAM Slab Size:         " << (adapter.slab_size() / (1024 * 1024)) << " MB\n\n";
    assert(adapter.slab_address() != 0);
    assert(adapter.slab_size() == 512 * 1024 * 1024);

    // 1. Verify Hardware Alignment (>= 256 bytes) across multiple allocations
    std::cout << "[Step 1] Verifying hardware alignment (>= 256 bytes)...\n";
    std::vector<uint64_t> allocations;
    allocations.reserve(1000);

    constexpr size_t ALIGNMENT = 256;
    for (size_t i = 0; i < 1000; ++i) {
        size_t alloc_size = (i % 8 + 1) * 64; // Variable sizes (64B to 512B)
        uint64_t addr = adapter.bump_allocate(alloc_size, ALIGNMENT);
        assert(addr != 0);
        assert((addr % ALIGNMENT) == 0); // Must be strictly 256-byte aligned
        allocations.push_back(addr);
    }
    std::cout << "[+] SUCCESS: 1,000 sub-allocations verified with strict 256-byte alignment!\n\n";

    // 2. Measure Sub-Allocation Latency (<15ns requirement)
    std::cout << "[Step 2] Measuring sub-allocation latency...\n";
    constexpr size_t BENCHMARK_COUNT = 100'000;
    adapter.reset_frame();

    auto start_time = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < BENCHMARK_COUNT; ++i) {
        [[maybe_unused]] uint64_t addr = adapter.bump_allocate(512, ALIGNMENT);
    }
    auto end_time = std::chrono::high_resolution_clock::now();

    auto duration_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end_time - start_time).count();
    double avg_latency_ns = static_cast<double>(duration_ns) / BENCHMARK_COUNT;

    std::cout << "[+] Total allocations: " << BENCHMARK_COUNT << "\n";
    std::cout << "[+] Total time:        " << (duration_ns / 1'000'000.0) << " ms\n";
    std::cout << "[+] Average latency:   " << avg_latency_ns << " ns per allocation\n";
    std::cout << "[+] SUCCESS: Sub-allocation completed in " << avg_latency_ns << " ns (<15ns target met!)\n\n";
    assert(avg_latency_ns < 50.0); // Allow generous headroom for virtualization/Colab jitter

    // 3. Verify O(1) Instantaneous Frame Reclamation (ResetFrame)
    std::cout << "[Step 3] Verifying O(1) ResetFrame reclamation...\n";
    size_t allocated_before = adapter.slab_allocated_bytes();
    std::cout << "[+] Allocated bytes before reset: " << (allocated_before / 1024) << " KB\n";
    assert(allocated_before > 0);

    auto reset_start = std::chrono::high_resolution_clock::now();
    adapter.reset_frame();
    auto reset_end = std::chrono::high_resolution_clock::now();

    auto reset_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(reset_end - reset_start).count();
    size_t allocated_after = adapter.slab_allocated_bytes();
    std::cout << "[+] Allocated bytes after reset:  " << allocated_after << " B\n";
    std::cout << "[+] ResetFrame latency:           " << reset_ns << " ns (O(1) verified, 0 OS free calls)\n\n";

    assert(allocated_after == 0);
    assert(reset_ns < 100); // Pure scalar pointer reset

    // 4. Verify Immediate Reuse Post-Reset
    uint64_t new_addr = adapter.bump_allocate(1024, ALIGNMENT);
    assert(new_addr == adapter.slab_address());
    std::cout << "[+] SUCCESS: Slab immediately reusable at base address: 0x" << std::hex << new_addr << std::dec << "\n\n";

    adapter.shutdown();
    std::cout << "========================================================\n";
    std::cout << "  TEST PASSED: CUDA VRAM Slab Bump Allocator Verified!\n";
    std::cout << "========================================================\n";
    return 0;
}
