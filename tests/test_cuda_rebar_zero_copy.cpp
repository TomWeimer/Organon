#include <organon/organon.hpp>
#include <iostream>
#include <vector>
#include <cstdint>
#include <cassert>
#include <cmath>

import organon.cuda.adapter;

static const char* CUDA_FLOAT_MUL_PTX = R"(
.version 7.5
.target sm_75
.address_size 64

.visible .entry float_mul_kernel(
    .param .u64 buf,
    .param .f32 mult,
    .param .u32 count
)
{
    .reg .b32 %r<4>;
    .reg .b64 %rd<4>;
    .reg .f32 %f<3>;
    .reg .pred %p<2>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.s32 %r3, %r0, %r1, %r2;

    ld.param.u32 %r0, [count];
    setp.ge.u32 %p1, %r3, %r0;
    @%p1 bra DONE;

    ld.param.u64 %rd1, [buf];
    mul.wide.u32 %rd2, %r3, 4;
    add.u64 %rd3, %rd1, %rd2;

    ld.global.f32 %f1, [%rd3];
    ld.param.f32 %f2, [mult];
    mul.f32 %f1, %f1, %f2;
    st.global.f32 [%rd3], %f1;

DONE:
    ret;
}
)";

int main() {
    std::cout << "========================================================\n";
    std::cout << "  Organon Test: CUDA ReBAR Zero-Copy Float Computation\n";
    std::cout << "========================================================\n\n";

    organon::cuda::CudaAdapter adapter;
    organon::cuda::CudaAdapter::Config config{
        .slab_size = 512 * 1024 * 1024,
        .rebar_size = 64 * 1024 * 1024, // 64 MB host-visible ReBAR
        .device_ordinal = 0,
        .app_name = "CudaReBarTest"
    };

    if (!adapter.initialize(config)) {
        std::cerr << "[-] Failed to initialize CUDA adapter!\n";
        return 1;
    }

    void* rebar_ptr = adapter.rebar_host_ptr();
    uint64_t rebar_addr = adapter.rebar_device_address();
    assert(rebar_ptr != nullptr);
    assert(rebar_addr != 0);

    std::cout << "[+] ReBAR Host-Visible Pointer: 0x" << rebar_ptr << "\n";
    std::cout << "[+] ReBAR Device Address:       0x" << std::hex << rebar_addr << std::dec << "\n";
    std::cout << "[+] ReBAR Size:                 " << (adapter.rebar_size() / (1024 * 1024)) << " MB\n\n";

    // 1. Direct Zero-Copy CPU Write into Host-Visible ReBAR Pointer
    std::cout << "[Step 1] CPU directly writing array of floats to ReBAR mapped pointer...\n";
    constexpr uint32_t NUM_FLOATS = 2048;
    auto* host_floats = static_cast<float*>(rebar_ptr);

    for (uint32_t i = 0; i < NUM_FLOATS; ++i) {
        host_floats[i] = static_cast<float>(i) * 1.5f + 0.25f;
    }
    std::cout << "[+] SUCCESS: Written " << NUM_FLOATS << " floats directly to ReBAR without bounce buffer!\n\n";

    // 2. Load PTX Kernel
    std::cout << "[Step 2] Loading PTX Float Multiplication Kernel...\n";
    if (!adapter.load_ptx(CUDA_FLOAT_MUL_PTX, "float_mul_kernel")) {
        std::cerr << "[-] Failed to load PTX float module!\n";
        adapter.shutdown();
        return 1;
    }
    std::cout << "[+] PTX float multiplication kernel loaded successfully.\n\n";

    // 3. Dispatch GPU Kernel Reading Directly from ReBAR Memory
    std::cout << "[Step 3] Dispatching GPU kernel directly reading ReBAR memory...\n";
    float multiplier = 2.5f;
    uint32_t count = NUM_FLOATS;
    uint64_t buf_arg = rebar_addr;
    void* kernel_params[] = { &buf_arg, &multiplier, &count };

    uint32_t threads_per_block = 64;
    uint32_t blocks = (NUM_FLOATS + threads_per_block - 1) / threads_per_block;

    bool dispatch_ok = adapter.dispatch_compute(
        kernel_params,
        blocks, 1, 1,
        threads_per_block, 1, 1,
        5 // Signal timeline value 5
    );
    assert(dispatch_ok);

    std::cout << "[+] Waiting for timeline semaphore = 5...\n";
    bool wait_ok = adapter.wait_timeline(5, 5'000'000'000ULL);
    assert(wait_ok);
    std::cout << "[+] GPU Compute finished. Timeline counter = " << adapter.query_timeline() << "\n\n";

    // 4. Direct Zero-Copy CPU Read Verification
    std::cout << "[Step 4] Verifying compute results directly from mapped ReBAR pointer...\n";
    bool all_correct = true;
    for (uint32_t i = 0; i < NUM_FLOATS; ++i) {
        float expected = (static_cast<float>(i) * 1.5f + 0.25f) * multiplier;
        float actual = host_floats[i];
        if (std::abs(actual - expected) > 1e-4f) {
            std::cerr << "[-] Value mismatch at index " << i << ": expected " << expected << ", got " << actual << "\n";
            all_correct = false;
            break;
        }
    }

    assert(all_correct);
    std::cout << "[+] SUCCESS: All " << NUM_FLOATS << " float values computed correctly with zero-copy!\n";
    std::cout << "    Sample: host_floats[0]   = " << host_floats[0] << " (expected " << (0.25f * multiplier) << ")\n";
    std::cout << "    Sample: host_floats[10]  = " << host_floats[10] << " (expected " << ((10.0f * 1.5f + 0.25f) * multiplier) << ")\n";
    std::cout << "    Sample: host_floats[100] = " << host_floats[100] << " (expected " << ((100.0f * 1.5f + 0.25f) * multiplier) << ")\n\n";

    adapter.shutdown();
    std::cout << "========================================================\n";
    std::cout << "  TEST PASSED: CUDA ReBAR Zero-Copy Execution Verified!\n";
    std::cout << "========================================================\n";
    return 0;
}
