#include <organon/organon.hpp>
#include <iostream>
#include <vector>
#include <cstdint>
#include <cassert>
#include <iomanip>

import organon.cuda.adapter;

// Minimal PTX compute kernel compatible with sm_75+ (Turing, Ampere, Ada, Hopper)
// Kernel: buf[idx] = buf[idx] * 2 + 1
static const char* CUDA_COMPUTE_PTX = R"(
.version 7.5
.target sm_75
.address_size 64

.visible .entry compute_kernel(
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
    shl.b32 %r1, %r0, 1;
    add.s32 %r1, %r1, 1;
    st.global.u32 [%rd3], %r1;

DONE:
    ret;
}
)";

int main() {
    std::cout << "========================================================\n";
    std::cout << "  Organon (Hyle CUDA Hardware Adapter) Headless Test\n";
    std::cout << "========================================================\n\n";

    organon::cuda::CudaAdapter adapter;

    // 1. Adapter Initialization & Capabilities
    std::cout << "[Step 1] Initializing CUDA 12 Adapter...\n";
    organon::cuda::CudaAdapter::Config config{
        .slab_size = 512 * 1024 * 1024, // 512 MB VRAM slab
        .rebar_size = 64 * 1024 * 1024, // 64 MB ReBAR staging
        .device_ordinal = 0,
        .app_name = "OrganonCudaTest"
    };

    if (!adapter.initialize(config)) {
        std::cerr << "[-] FAILED: CudaAdapter initialization failed!\n";
        return 1;
    }

    assert(adapter.is_initialized());
    std::cout << "[+] SUCCESS: Initialized CUDA Adapter: " << adapter.device_name() << "\n";
    std::cout << "[+] Native Device Context: " << adapter.native_device() << "\n\n";

    // 2. Memory: VRAM Slab (512MB) & ReBAR Staging
    std::cout << "[Step 2] Verifying VRAM Slab & ReBAR Allocations...\n";
    uint64_t slab_addr = adapter.slab_address();
    size_t slab_sz = adapter.slab_size();
    void* rebar_ptr = adapter.rebar_host_ptr();
    size_t rebar_sz = adapter.rebar_size();
    uint64_t rebar_dev_addr = adapter.rebar_device_address();

    std::cout << "[+] VRAM Slab Address (GPU ptr): 0x" << std::hex << slab_addr << std::dec << "\n";
    std::cout << "[+] VRAM Slab Size:              " << (slab_sz / (1024 * 1024)) << " MB\n";
    std::cout << "[+] ReBAR Host Mapped Ptr:       " << rebar_ptr << "\n";
    std::cout << "[+] ReBAR Size:                  " << (rebar_sz / (1024 * 1024)) << " MB\n";
    std::cout << "[+] ReBAR Device Address:        0x" << std::hex << rebar_dev_addr << std::dec << "\n";

    assert(slab_addr != 0);
    assert(slab_sz == 512 * 1024 * 1024);
    assert(rebar_ptr != nullptr);
    assert(rebar_sz == 64 * 1024 * 1024);
    assert(rebar_dev_addr != 0);
    std::cout << "[+] SUCCESS: VRAM Slab and ReBAR allocations verified!\n\n";

    // 3. 64-bit Timeline Synchronization
    std::cout << "[Step 3] Testing 64-bit Timeline Synchronization...\n";
    uint64_t initial_val = adapter.query_timeline();
    std::cout << "[+] Initial Timeline Counter: " << initial_val << "\n";
    assert(initial_val == 0);

    bool signal_ok = adapter.signal_timeline(1);
    assert(signal_ok);
    uint64_t after_signal = adapter.query_timeline();
    std::cout << "[+] Host Signaled Value 1 -> Current Counter: " << after_signal << "\n";
    assert(after_signal == 1);

    bool wait_ok = adapter.wait_timeline(1, 1'000'000'000);
    assert(wait_ok);
    std::cout << "[+] SUCCESS: 64-bit Timeline Synchronization OK!\n\n";

    // 4. Compute Dispatch (PTX on CUDA / Host compute on mock)
    std::cout << "[Step 4] Loading PTX Compute Module & Dispatching Kernel...\n";
    constexpr uint32_t NUM_ELEMENTS = 1024;
    auto* host_data = static_cast<uint32_t*>(rebar_ptr);

    for (uint32_t i = 0; i < NUM_ELEMENTS; ++i) {
        host_data[i] = i * 7;
    }

    if (!adapter.load_ptx(CUDA_COMPUTE_PTX, "compute_kernel")) {
        std::cerr << "[-] FAILED: Failed to load PTX compute module!\n";
        adapter.shutdown();
        return 1;
    }
    std::cout << "[+] PTX Module loaded successfully.\n";

    uint64_t buf_arg = rebar_dev_addr;
    uint32_t count_arg = NUM_ELEMENTS;
    void* kernel_params[] = { &buf_arg, &count_arg };

    constexpr uint64_t TARGET_TIMELINE = 2;
    uint32_t threads_per_block = 64;
    uint32_t blocks = (NUM_ELEMENTS + threads_per_block - 1) / threads_per_block;

    bool dispatch_ok = adapter.dispatch_compute(
        kernel_params,
        blocks, 1, 1,
        threads_per_block, 1, 1,
        TARGET_TIMELINE
    );

    if (!dispatch_ok) {
        std::cerr << "[-] FAILED: Compute dispatch failed!\n";
        adapter.shutdown();
        return 1;
    }

    std::cout << "[+] Submitted dispatch: " << blocks << " blocks (" << threads_per_block << " threads/block). Waiting for timeline = " << TARGET_TIMELINE << "...\n";
    bool gpu_wait_ok = adapter.wait_timeline(TARGET_TIMELINE, 5'000'000'000ULL);
    assert(gpu_wait_ok);

    uint64_t final_timeline = adapter.query_timeline();
    assert(final_timeline >= TARGET_TIMELINE);
    std::cout << "[+] Compute Finished! Final Timeline Counter: " << final_timeline << "\n\n";

    // 5. Verification of Compute Results
    std::cout << "[Step 5] Verifying output buffer...\n";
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
        adapter.shutdown();
        return 1;
    }

    std::cout << "[+] SUCCESS: All " << NUM_ELEMENTS << " elements computed correctly by CUDA Adapter!\n";
    std::cout << "    Sample: host_data[0] = " << host_data[0] << " (expected 1)\n";
    std::cout << "    Sample: host_data[1] = " << host_data[1] << " (expected 15)\n";
    std::cout << "    Sample: host_data[42] = " << host_data[42] << " (expected " << (42 * 7 * 2 + 1) << ")\n\n";

    // 6. Clean Shutdown
    std::cout << "[Step 6] Shutting down CUDA adapter...\n";
    adapter.shutdown();
    assert(!adapter.is_initialized());
    std::cout << "[+] SUCCESS: CUDA Adapter safely freed all VRAM slabs and context.\n\n";

    std::cout << "========================================================\n";
    std::cout << "  ALL ORGANON CUDA ADAPTER TESTS PASSED!\n";
    std::cout << "========================================================\n";

    return 0;
}
