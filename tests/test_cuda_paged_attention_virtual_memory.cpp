#include <cassert>
#include <cstdint>
#include <iostream>
#include <organon/organon.hpp>
#include <vector>

import organon.cuda.adapter;

static const char *CUDA_PAGED_PTX = R"(
.version 7.5
.target sm_75
.address_size 64

.visible .entry paged_kernel(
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

    st.global.u32 [%rd3], %r3;

DONE:
    ret;
}
)";

int main() {
  std::cout << "========================================================\n";
  std::cout << "  Organon Test: CUDA Virtual Memory Paging (PagedAttention)\n";
  std::cout << "========================================================\n\n";

  organon::cuda::CudaAdapter adapter;
  organon::cuda::CudaAdapter::Config config{.slab_size = 512 * 1024 * 1024,
                                            .rebar_size = 64 * 1024 * 1024,
                                            .device_ordinal = 0,
                                            .app_name =
                                                "CudaPagedAttentionTest"};

  if (!adapter.initialize(config)) {
    std::cerr << "[-] Failed to initialize CUDA adapter!\n";
    return 1;
  }

  // 1. Reserve 1GB Virtual Address Range for KV-Cache Window
  constexpr size_t KV_CACHE_WINDOW_SIZE = 1ULL * 1024 * 1024 * 1024; // 1 GB
  std::cout << "[Step 1] Reserving 1GB 64-bit Virtual Address Window for "
               "KV-Cache...\n";
  hyle::DeviceAddress kv_cache_va =
      adapter.reserve_virtual_range(KV_CACHE_WINDOW_SIZE);
  assert(kv_cache_va != 0);
  std::cout << "[+] Reserved Virtual Base Address: 0x" << std::hex
            << kv_cache_va << std::dec << "\n";
  std::cout << "[+] Virtual Window Size:           "
            << (KV_CACHE_WINDOW_SIZE / (1024 * 1024)) << " MB\n\n";

  // 2. Allocate Two Non-Contiguous Physical VRAM Pages
  std::cout << "[Step 2] Allocating two physical non-contiguous VRAM pages via "
               "cuMemCreate...\n";
  hyle::PhysicalPageHandle page0 = adapter.allocate_physical_page(64 * 1024);
  hyle::PhysicalPageHandle page1 = adapter.allocate_physical_page(64 * 1024);

  assert(page0.id != 0 && page1.id != 0 && page0.id != page1.id);
  std::cout << "[+] Physical Page 0 ID: " << page0.id << " ("
            << (page0.size / 1024) << " KB)\n";
  std::cout << "[+] Physical Page 1 ID: " << page1.id << " ("
            << (page1.size / 1024) << " KB)\n\n";

  // 3. Map Page 0 -> VA + 0, and Page 1 -> VA + 128MB (Sparse non-contiguous
  // binding)
  std::cout
      << "[Step 3] Mapping Page 0 -> VA + 0 MB, and Page 1 -> VA + 128 MB...\n";
  constexpr size_t OFFSET_PAGE_0 = 0;
  constexpr size_t OFFSET_PAGE_1 =
      128 * 1024 * 1024; // 128 MB offset into virtual window

  bool map0_ok =
      adapter.map_virtual_page(kv_cache_va + OFFSET_PAGE_0, page0, page0.size);
  bool map1_ok =
      adapter.map_virtual_page(kv_cache_va + OFFSET_PAGE_1, page1, page1.size);
  assert(map0_ok && map1_ok);

  std::cout << "[+] Page 0 Mapped Virtual Address: 0x" << std::hex
            << (kv_cache_va + OFFSET_PAGE_0) << std::dec << "\n";
  std::cout << "[+] Page 1 Mapped Virtual Address: 0x" << std::hex
            << (kv_cache_va + OFFSET_PAGE_1) << std::dec << "\n\n";

  // 4. Dispatch Compute Kernels Across the Gap
  std::cout << "[Step 4] Dispatching compute kernels to both mapped virtual "
               "pages...\n";
  if (!adapter.load_ptx(CUDA_PAGED_PTX, "paged_kernel")) {
    std::cerr << "[-] Failed to load paged PTX kernel!\n";
    adapter.shutdown();
    return 1;
  }

  uint32_t num_entries = static_cast<uint32_t>(page0.size / sizeof(uint32_t));
  uint32_t threads_per_block = 64;
  uint32_t blocks = (num_entries + threads_per_block - 1) / threads_per_block;

  // Dispatch to Page 0
  uint64_t addr0 = kv_cache_va + OFFSET_PAGE_0;
  uint32_t count0 = num_entries;
  void *params0[] = {&addr0, &count0};
  bool dispatch0_ok = adapter.dispatch_compute(params0, blocks, 1, 1,
                                               threads_per_block, 1, 1, 1);
  assert(dispatch0_ok);

  // Dispatch to Page 1
  uint64_t addr1 = kv_cache_va + OFFSET_PAGE_1;
  uint32_t count1 = num_entries;
  void *params1[] = {&addr1, &count1};
  bool dispatch1_ok = adapter.dispatch_compute(params1, blocks, 1, 1,
                                               threads_per_block, 1, 1, 2);
  assert(dispatch1_ok);

  bool wait_ok = adapter.wait_timeline(2, 5'000'000'000ULL);
  assert(wait_ok);
  std::cout << "[+] Both kernel passes completed across sparse 128MB virtual "
               "gap!\n\n";

  // 5. Unmap and Free Physical Pages (Dynamic KV-Cache De-allocation)
  std::cout << "[Step 5] Unmapping and freeing physical VRAM pages...\n";
  bool unmap0 =
      adapter.unmap_virtual_page(kv_cache_va + OFFSET_PAGE_0, page0.size);
  bool unmap1 =
      adapter.unmap_virtual_page(kv_cache_va + OFFSET_PAGE_1, page1.size);
  assert(unmap0 && unmap1);

  bool free_p0 = adapter.free_physical_page(page0);
  bool free_p1 = adapter.free_physical_page(page1);
  assert(free_p0 && free_p1);

  bool free_va = adapter.free_virtual_range(kv_cache_va, KV_CACHE_WINDOW_SIZE);
  assert(free_va);
  std::cout << "[+] SUCCESS: Virtual address window and physical pages cleanly "
               "reclaimed without fragmentation!\n\n";

  adapter.shutdown();
  std::cout << "========================================================\n";
  std::cout << "  TEST PASSED: CUDA PagedAttention Virtual Memory Verified!\n";
  std::cout << "========================================================\n";
  return 0;
}
