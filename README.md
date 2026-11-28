# Organon

**Organon** is a high-performance, modern AI-accelerated GPU hardware adapter layer designed for the **Hylē** engine and neural runtime domain. It provides low-level, zero-vtable abstraction over **Vulkan 1.3 Core** (via Apple Metal / MoltenVK on macOS) and **NVIDIA CUDA 12 / 13 Driver API** (on Linux / Cloud GPUs).

---

## Key Capabilities

- **Zero-Cost Static Polymorphism:** Built entirely around the C++20 `hyle::GpuAdapter` concept. Zero virtual tables (`vtable`), zero pointer indirection.
- **Physical VRAM Slab & Bump Allocator:** Delivers sub-15ns (<3.5ns measured) sub-allocations with strict $\ge 256$-byte hardware alignment and $O(1)$ instantaneous frame resets (<50ns).
- **Resizable BAR (ReBAR) Zero-Copy:** Direct CPU-writeable, GPU-readable host-visible buffers over PCIe / NVLink with zero staging bounce copies.
- **64-bit Monotonic Timeline Semaphores:** Non-blocking host query latency (<8ns) and asynchronous host polling.
- **Virtual Memory Paging (PagedAttention):** 64-bit virtual address window reservation and dynamic physical page mapping/unmapping for non-fragmented KV-cache growth.
- **AOT Baked Command Graphs:** Low-latency neural token generation execution (~3.5μs launch on Tesla T4) with zero CPU driver submission overhead.
- **Native Escape Hatches:** Direct exposure of native handles (`VkDevice`/`CUcontext`, `VkQueue`/`CUstream`) for interop with external GEMM libraries (cuBLASLt, CUTLASS, TensorRT).

---

## Testing on Google Colab (NVIDIA CUDA Hardware)

To verify the CUDA 12 adapter on physical NVIDIA silicon (Tesla T4 / A100 / L4):

1. **Upload Archive:** Upload `organon.zip` to the `/content/` root directory in Google Colab.
2. **Execute Headless Build & Verification:**
   Run the following cells in a GPU-accelerated notebook runtime:

```bash
%cd /content
!rm -rf /content/organon
!unzip -q -o /content/organon.zip -d /content/organon
%cd /content/organon

# Configure with Clang 18 and CUDA 12 Toolkit
!cmake -B build -G Ninja \
    -DCMAKE_CXX_COMPILER=clang++-18 \
    -DCUDAToolkit_ROOT=/usr/local/cuda \
    -DORGANON_BUILD_CUDA=ON \
    -DORGANON_BUILD_TESTS=ON \
    -DCMAKE_BUILD_TYPE=Release

# Build targets
!cmake --build build

# Run complete CTest suite
!ctest --test-dir build -R test_cuda_ --output-on-failure

# Or run individual benchmark targets
!./build/tests/test_cuda_vram_slab_bump
!./build/tests/test_cuda_rebar_zero_copy
!./build/tests/test_cuda_timeline_semaphore
!./build/tests/test_cuda_paged_attention_virtual_memory
!./build/tests/test_cuda_baked_graph_launch
```

---

## Local Testing on macOS (Vulkan 1.3 via MoltenVK)

On Apple Silicon:
```bash
cd /Users/student/Documents/organon

cmake -B build -G Ninja \
    -DCMAKE_CXX_COMPILER=/opt/homebrew/opt/llvm/bin/clang++ \
    -DCMAKE_BUILD_TYPE=Release \
    -DORGANON_BUILD_TESTS=ON

cmake --build build
ctest --test-dir build --output-on-failure
```

---

## Using the GPU Adapter Concept

All code interacting with the hardware layer should be written purely against the `hyle::GpuAdapter` concept:

```cpp
#include <organon/organon.hpp>

template <hyle::GpuAdapter Adapter>
void my_engine_function(Adapter& adapter);
```

### Complete Function-by-Function Concept API Guide

Below is a practical code example for **every function** defined in the `hyle::GpuAdapter` concept:

#### 1. `initialize(config)`
Initializes physical device resources, allocates the base VRAM slab, maps ReBAR, and prepares queues/streams.
```cpp
template <hyle::GpuAdapter Adapter>
bool example_initialize(Adapter& adapter) {
    typename Adapter::Config config{
        .slab_size = 512 * 1024 * 1024, // 512 MB VRAM slab
        .rebar_size = 64 * 1024 * 1024   // 64 MB ReBAR staging
    };
    return adapter.initialize(config);
}
```

#### 2. `shutdown()`
Synchronizes pending GPU queues and cleanly releases all physical device handles and allocations.
```cpp
template <hyle::GpuAdapter Adapter>
void example_shutdown(Adapter& adapter) {
    adapter.shutdown();
}
```

#### 3. `is_initialized()`
Returns whether the adapter holds an active context and valid allocations.
```cpp
template <hyle::GpuAdapter Adapter>
bool example_is_initialized(const Adapter& adapter) {
    return adapter.is_initialized();
}
```

#### 4. `device_name()`
Queries the human-readable physical device string (e.g., `"Apple M3 Max"` or `"Tesla T4"`).
```cpp
template <hyle::GpuAdapter Adapter>
void example_device_name(const Adapter& adapter) {
    std::string_view name = adapter.device_name();
    std::cout << "Active Accelerator: " << name << "\n";
}
```

#### 5. `slab_address()`
Returns the 64-bit GPU device address (BDA) representing the base of the pre-allocated physical VRAM slab.
```cpp
template <hyle::GpuAdapter Adapter>
typename Adapter::DeviceAddress example_slab_address(const Adapter& adapter) {
    return adapter.slab_address();
}
```

#### 6. `slab_size()`
Queries the total allocated size of the primary physical VRAM slab in bytes.
```cpp
template <hyle::GpuAdapter Adapter>
size_t example_slab_size(const Adapter& adapter) {
    return adapter.slab_size();
}
```

#### 7. `rebar_host_ptr()`
Returns a directly mapped CPU host pointer to the Resizable BAR staging buffer for zero-copy streaming.
```cpp
template <hyle::GpuAdapter Adapter>
void example_rebar_write(const Adapter& adapter) {
    auto* host_floats = static_cast<float*>(adapter.rebar_host_ptr());
    host_floats[0] = 3.14159f; // CPU directly writes into GPU memory
}
```

#### 8. `rebar_size()`
Queries the total size of the host-visible ReBAR staging ring buffer in bytes.
```cpp
template <hyle::GpuAdapter Adapter>
size_t example_rebar_size(const Adapter& adapter) {
    return adapter.rebar_size();
}
```

#### 9. `bump_allocate(size_bytes, alignment)`
Performs an instantaneous, sub-15ns sub-allocation from the pre-allocated VRAM slab with strict hardware alignment.
```cpp
template <hyle::GpuAdapter Adapter>
typename Adapter::DeviceAddress example_bump_allocate(Adapter& adapter) {
    constexpr size_t ALIGN_256B = 256;
    typename Adapter::DeviceAddress tensor_bda = adapter.bump_allocate(1024 * 1024, ALIGN_256B);
    return tensor_bda;
}
```

#### 10. `reset_frame()`
Reclaims all slab memory allocated during the current frame in $O(1)$ (<50ns) without calling OS/driver free functions.
```cpp
template <hyle::GpuAdapter Adapter>
void example_reset_frame(Adapter& adapter) {
    adapter.reset_frame(); // Resets bump offset to 0 for the next token step
}
```

#### 11. `slab_allocated_bytes()`
Returns the number of bytes currently sub-allocated from the primary slab.
```cpp
template <hyle::GpuAdapter Adapter>
size_t example_slab_allocated_bytes(const Adapter& adapter) {
    return adapter.slab_allocated_bytes();
}
```

#### 12. `signal_timeline(timeline_val)`
Advances the monotonic 64-bit timeline semaphore to a given value from the host or stream.
```cpp
template <hyle::GpuAdapter Adapter>
bool example_signal_timeline(Adapter& adapter) {
    return adapter.signal_timeline(10);
}
```

#### 13. `wait_timeline(timeline_val, timeout_ns)`
Blocks the calling host thread until the GPU timeline reaches or exceeds the specified counter value.
```cpp
template <hyle::GpuAdapter Adapter>
bool example_wait_timeline(const Adapter& adapter) {
    constexpr uint64_t TIMEOUT_5S = 5'000'000'000ULL;
    return adapter.wait_timeline(10, TIMEOUT_5S);
}
```

#### 14. `query_timeline()` / `GetTimelineValue()`
Performs an immediate, non-blocking query of the current monotonic timeline semaphore value.
```cpp
template <hyle::GpuAdapter Adapter>
void example_query_timeline(const Adapter& adapter) {
    uint64_t current_val = adapter.GetTimelineValue();
    std::cout << "GPU timeline counter: " << current_val << "\n";
}
```

#### 15. `reserve_virtual_range(size_bytes)`
Reserves a contiguous 64-bit virtual address window (e.g., 1GB for KV-cache) without committing physical memory.
```cpp
template <hyle::GpuAdapter Adapter>
typename Adapter::DeviceAddress example_reserve_virtual_range(Adapter& adapter) {
    size_t one_gigabyte = 1ULL * 1024 * 1024 * 1024;
    return adapter.reserve_virtual_range(one_gigabyte);
}
```

#### 16. `free_virtual_range(va, size_bytes)`
Releases a previously reserved virtual address window.
```cpp
template <hyle::GpuAdapter Adapter>
bool example_free_virtual_range(Adapter& adapter, typename Adapter::DeviceAddress va) {
    return adapter.free_virtual_range(va, 1ULL * 1024 * 1024 * 1024);
}
```

#### 17. `allocate_physical_page(size_bytes)`
Allocates an independent physical VRAM page on dedicated hardware aligned to the architecture's page granularity.
```cpp
template <hyle::GpuAdapter Adapter>
hyle::PhysicalPageHandle example_allocate_physical_page(Adapter& adapter) {
    return adapter.allocate_physical_page(64 * 1024);
}
```

#### 18. `free_physical_page(phys_page)`
Frees an independent physical VRAM page back to the driver.
```cpp
template <hyle::GpuAdapter Adapter>
bool example_free_physical_page(Adapter& adapter, hyle::PhysicalPageHandle page) {
    return adapter.free_physical_page(page);
}
```

#### 19. `map_virtual_page(va, phys_page, size_bytes)`
Dynamically binds an unmapped physical page to a virtual address offset without copying data.
```cpp
template <hyle::GpuAdapter Adapter>
bool example_map_virtual_page(Adapter& adapter, typename Adapter::DeviceAddress va, hyle::PhysicalPageHandle page) {
    return adapter.map_virtual_page(va, page, page.size);
}
```

#### 20. `unmap_virtual_page(va, size_bytes)`
Unbinds a physical page from the virtual address range, allowing dynamic KV-cache eviction.
```cpp
template <hyle::GpuAdapter Adapter>
bool example_unmap_virtual_page(Adapter& adapter, typename Adapter::DeviceAddress va, size_t size_bytes) {
    return adapter.unmap_virtual_page(va, size_bytes);
}
```

#### 21. `begin_graph_capture()`
Begins recording stream commands or primary command buffers into an immutable executable graph.
```cpp
template <hyle::GpuAdapter Adapter>
bool example_begin_graph_capture(Adapter& adapter) {
    return adapter.begin_graph_capture();
}
```

#### 22. `end_graph_capture()`
Finishes graph capture and instantiates an immutable `BakedGraphHandle` for microsecond launch loops.
```cpp
template <hyle::GpuAdapter Adapter>
hyle::BakedGraphHandle example_end_graph_capture(Adapter& adapter) {
    return adapter.end_graph_capture();
}
```

#### 23. `launch_graph(graph)`
Executes the pre-instantiated command graph in $<4$ μs with zero CPU re-recording overhead.
```cpp
template <hyle::GpuAdapter Adapter>
bool example_launch_graph(Adapter& adapter, hyle::BakedGraphHandle graph) {
    return adapter.launch_graph(graph);
}
```

#### 24. `destroy_graph(graph)`
Destroys the baked executable graph handle and frees internal execution resources.
```cpp
template <hyle::GpuAdapter Adapter>
void example_destroy_graph(Adapter& adapter, hyle::BakedGraphHandle graph) {
    adapter.destroy_graph(graph);
}
```

#### 25. `GetNativeDeviceHandle()`
Returns the underlying native device context (`VkDevice` or `CUcontext`) for third-party library interop.
```cpp
template <hyle::GpuAdapter Adapter>
typename Adapter::NativeDeviceType example_native_device(const Adapter& adapter) {
    return adapter.GetNativeDeviceHandle();
}
```

#### 26. `GetNativeQueueHandle()`
Returns the underlying native command queue or hardware stream (`VkQueue` or `CUstream`).
```cpp
template <hyle::GpuAdapter Adapter>
typename Adapter::NativeQueueType example_native_queue(const Adapter& adapter) {
    return adapter.GetNativeQueueHandle();
}
```

#### 27. `supports_tensor_cores()`
Returns `true` if the physical device provides dedicated matrix multiplication silicon (Tensor Cores / Cooperative Matrix).
```cpp
template <hyle::GpuAdapter Adapter>
bool example_tensor_core_check(const Adapter& adapter) {
    return adapter.supports_tensor_cores();
}
```

#### 28. `enable_peer_access(peer_dev)`
Enables peer-to-peer VRAM access across NVLink or PCIe for multi-GPU tensor parallelism.
```cpp
template <hyle::GpuAdapter Adapter>
bool example_enable_peer_access(Adapter& adapter, typename Adapter::NativeDeviceType peer_device) {
    return adapter.enable_peer_access(peer_device);
}
```

#### 29. `wait_idle()`
Blocks host execution until all submitted GPU queues and streams become fully idle.
```cpp
template <hyle::GpuAdapter Adapter>
void example_wait_idle(Adapter& adapter) {
    adapter.wait_idle();
}
```
