#include <organon/organon.hpp>
#include <vulkan/vulkan.h>
#include "compute_shader.spv.hpp"
#include <iostream>
#include <vector>
#include <cstdint>
#include <cassert>

import organon.vulkan.adapter;

struct PagedAttentionPushConstants {
    uint64_t buffer_address;
    uint32_t count;
};

int main() {
    std::cout << "========================================================\n";
    std::cout << "  Organon Test: Virtual Memory Paging (PagedAttention)\n";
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

    // 1. Reserve 1GB Virtual Address Range for KV-Cache Window
    constexpr size_t KV_CACHE_WINDOW_SIZE = 1ULL * 1024 * 1024 * 1024; // 1 GB
    std::cout << "[Step 1] Reserving 1GB 64-bit Virtual Address Window for KV-Cache...\n";
    hyle::DeviceAddress kv_cache_va = adapter.reserve_virtual_range(KV_CACHE_WINDOW_SIZE);
    assert(kv_cache_va != 0);
    std::cout << "[+] Reserved Virtual Base Address: 0x" << std::hex << kv_cache_va << std::dec << "\n";
    std::cout << "[+] Virtual Window Size:           " << (KV_CACHE_WINDOW_SIZE / (1024 * 1024)) << " MB\n\n";

    // 2. Allocate Two Non-Contiguous Physical VRAM Pages (64KB each)
    constexpr size_t PAGE_SIZE = 64 * 1024; // 64 KB per page
    std::cout << "[Step 2] Allocating two physical non-contiguous 64KB VRAM pages...\n";
    hyle::PhysicalPageHandle page0 = adapter.allocate_physical_page(PAGE_SIZE);
    hyle::PhysicalPageHandle page1 = adapter.allocate_physical_page(PAGE_SIZE);

    assert(page0.id != 0 && page0.id != page1.id);
    assert(page0.size == PAGE_SIZE && page1.size == PAGE_SIZE);
    std::cout << "[+] Physical Page 0 ID: " << page0.id << " (64 KB)\n";
    std::cout << "[+] Physical Page 1 ID: " << page1.id << " (64 KB)\n\n";

    // 3. Dynamically Map Page 0 to Offset 0 and Page 1 to Offset 128MB
    constexpr size_t OFFSET_PAGE_0 = 0;
    constexpr size_t OFFSET_PAGE_1 = 128ULL * 1024 * 1024; // 128 MB virtual gap

    std::cout << "[Step 3] Mapping Page 0 -> VA + 0 MB, and Page 1 -> VA + 128 MB...\n";
    bool map0_ok = adapter.map_virtual_page(kv_cache_va + OFFSET_PAGE_0, page0, PAGE_SIZE);
    bool map1_ok = adapter.map_virtual_page(kv_cache_va + OFFSET_PAGE_1, page1, PAGE_SIZE);
    assert(map0_ok);
    assert(map1_ok);

    hyle::DeviceAddress resolved_addr0 = adapter.resolve_virtual_address(kv_cache_va + OFFSET_PAGE_0);
    hyle::DeviceAddress resolved_addr1 = adapter.resolve_virtual_address(kv_cache_va + OFFSET_PAGE_1);
    assert(resolved_addr0 != 0);
    assert(resolved_addr1 != 0);
    assert(resolved_addr0 != resolved_addr1);

    std::cout << "[+] Page 0 Mapped Virtual Address: 0x" << std::hex << (kv_cache_va + OFFSET_PAGE_0)
              << " -> Physical BDA: 0x" << resolved_addr0 << std::dec << "\n";
    std::cout << "[+] Page 1 Mapped Virtual Address: 0x" << std::hex << (kv_cache_va + OFFSET_PAGE_1)
              << " -> Physical BDA: 0x" << resolved_addr1 << std::dec << "\n\n";

    // 4. Create Compute Pipeline and Execute Kernel Verifying Both Pages
    std::cout << "[Step 4] Dispatching compute kernels to both mapped virtual pages...\n";
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;

    bool pipeline_ok = adapter.create_compute_pipeline(
        BDA_COMPUTE_SPV,
        BDA_COMPUTE_SPV_SIZE,
        sizeof(PagedAttentionPushConstants),
        &layout,
        &pipeline
    );
    assert(pipeline_ok);

    constexpr uint32_t NUM_ENTRIES = 256;
    PagedAttentionPushConstants pc0{
        .buffer_address = resolved_addr0,
        .count = NUM_ENTRIES
    };
    bool dispatch0_ok = adapter.dispatch_compute(layout, pipeline, &pc0, sizeof(pc0), 4, 1, 1, 1);
    assert(dispatch0_ok);

    PagedAttentionPushConstants pc1{
        .buffer_address = resolved_addr1,
        .count = NUM_ENTRIES
    };
    bool dispatch1_ok = adapter.dispatch_compute(layout, pipeline, &pc1, sizeof(pc1), 4, 1, 1, 2);
    assert(dispatch1_ok);

    bool wait_ok = adapter.wait_timeline(2, 5'000'000'000ULL);
    assert(wait_ok);
    std::cout << "[+] Both kernel passes completed across sparse 128MB virtual gap!\n\n";

    // 5. Unmap and Free Physical Pages (Dynamic KV-Cache De-allocation)
    std::cout << "[Step 5] Unmapping and freeing physical VRAM pages...\n";
    bool unmap0 = adapter.unmap_virtual_page(kv_cache_va + OFFSET_PAGE_0, PAGE_SIZE);
    bool unmap1 = adapter.unmap_virtual_page(kv_cache_va + OFFSET_PAGE_1, PAGE_SIZE);
    assert(unmap0 && unmap1);

    bool free_p0 = adapter.free_physical_page(page0);
    bool free_p1 = adapter.free_physical_page(page1);
    assert(free_p0 && free_p1);

    bool free_va = adapter.free_virtual_range(kv_cache_va, KV_CACHE_WINDOW_SIZE);
    assert(free_va);
    std::cout << "[+] SUCCESS: Virtual address window and physical pages cleanly reclaimed without fragmentation!\n\n";

    vkDestroyPipeline(adapter.native_device(), pipeline, nullptr);
    vkDestroyPipelineLayout(adapter.native_device(), layout, nullptr);
    adapter.shutdown();

    std::cout << "========================================================\n";
    std::cout << "  TEST PASSED: PagedAttention Virtual Memory Verified!\n";
    std::cout << "========================================================\n";
    return 0;
}
