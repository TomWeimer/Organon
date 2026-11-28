#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace hyle {

/**
 * @brief 64-bit GPU Device Virtual Address (Buffer Device Address / BDA).
 */
using DeviceAddress = uint64_t;

/**
 * @brief Handle representing an independent physical VRAM page for virtual
 * memory paging.
 */
struct PhysicalPageHandle {
  uint64_t id = 0;
  size_t size = 0;
  void *internal_handle = nullptr;
};

/**
 * @brief Handle representing an immutable pre-recorded AOT executable command
 * graph.
 */
struct BakedGraphHandle {
  void *native_handle = nullptr;
  uint32_t pass_count = 0;
  bool is_valid = false;
};

/**
 * @brief Zero-Overhead Modern AI-Accelerated GPU Hardware Adapter Concept for
 * Hylē / Organon.
 *
 * Statically verified at compile-time with zero virtual table dispatch
 * overhead. Covers:
 * 1. Physical VRAM Slabs & O(1) Bump Allocators (<15ns sub-allocations).
 * 2. Host-visible Zero-Copy ReBAR Staging Rings.
 * 3. Monotonic 64-bit Timeline Semaphores.
 * 4. Virtual Memory Paging for PagedAttention (cuMem* / Sparse Binding).
 * 5. AOT Baked Command Graphs (<3μs token generation loops).
 * 6. Native Interop (VkDevice/CUcontext, VkQueue/CUstream) & Tensor Core
 * queries.
 * 7. Peer-to-Peer Multi-GPU transfers for Tensor Parallelism.
 */
template <typename T>
concept GpuAdapter =
    requires(T adapter, const T const_adapter, const typename T::Config &config,
             uint64_t timeline_val, uint64_t timeout_ns, size_t size_bytes,
             size_t alignment, DeviceAddress va, PhysicalPageHandle phys_page,
             const std::vector<PhysicalPageHandle> &phys_pages,
             BakedGraphHandle graph, typename T::NativeDeviceType peer_dev) {
      // -----------------------------------------------------------------------
      // Member Types
      // -----------------------------------------------------------------------

      /**
       * @brief Backend configuration structure for adapter initialization.
       */
      typename T::Config;

      /**
       * @brief Underlying native driver device context handle (VkDevice or
       * CUcontext).
       */
      typename T::NativeDeviceType;

      /**
       * @brief Underlying native hardware command queue or execution stream
       * (VkQueue or CUstream).
       */
      typename T::NativeQueueType;

      /**
       * @brief 64-bit GPU Device Virtual Address type (Buffer Device Address /
       * BDA).
       */
      typename T::DeviceAddress;

      // -----------------------------------------------------------------------
      // Initialization & Lifecycle
      // -----------------------------------------------------------------------

      /**
       * @brief Initializes physical GPU hardware resources, queues, and memory
       * slabs.
       * @param config Backend configuration options (slab size, ReBAR size,
       * device ordinal).
       * @return true if hardware context and memory allocations succeeded,
       * false otherwise.
       */
      { adapter.initialize(config) } -> std::same_as<bool>;

      /**
       * @brief Synchronizes pending queues and releases all allocated GPU
       * resources.
       */
      { adapter.shutdown() } -> std::same_as<void>;

      /**
       * @brief Queries whether the adapter holds an active context and valid
       * allocations.
       * @return true if initialized, false otherwise.
       */
      { const_adapter.is_initialized() } -> std::same_as<bool>;

      /**
       * @brief Returns the human-readable physical GPU device name.
       */
      { const_adapter.device_name() } -> std::convertible_to<std::string_view>;

      // -----------------------------------------------------------------------
      // Memory: VRAM Slab (BDA) & Resizable BAR (Zero-Copy)
      // -----------------------------------------------------------------------

      /**
       * @brief Returns the 64-bit GPU virtual address pointing to the base of
       * the physical VRAM slab.
       */
      {
        const_adapter.slab_address()
      } -> std::same_as<typename T::DeviceAddress>;

      /**
       * @brief Queries the total capacity of the physical VRAM slab in bytes.
       */
      { const_adapter.slab_size() } -> std::same_as<size_t>;

      /**
       * @brief Returns the CPU-mapped pointer to the Resizable BAR staging
       * buffer for zero-copy transfers.
       */
      { const_adapter.rebar_host_ptr() } -> std::same_as<void *>;

      /**
       * @brief Queries the total capacity of the host-visible ReBAR buffer in
       * bytes.
       */
      { const_adapter.rebar_size() } -> std::same_as<size_t>;

      // -----------------------------------------------------------------------
      // Slab Bump Allocator (<15ns latency, >=256B alignment, O(1) ResetFrame)
      // -----------------------------------------------------------------------

      /**
       * @brief Sub-allocates a contiguous aligned memory block from the
       * pre-allocated VRAM slab.
       * @param size_bytes Number of bytes to allocate.
       * @param alignment  Hardware alignment boundary in bytes (minimum 256
       * bytes).
       * @return 64-bit GPU device address pointing to the allocated block, or 0
       * on overflow.
       * @note Latency budget: < 15 ns.
       */
      {
        adapter.bump_allocate(size_bytes, alignment)
      } -> std::same_as<typename T::DeviceAddress>;

      /**
       * @brief Reclaims all sub-allocations in O(1) time (< 50 ns) without
       * calling driver free functions.
       */
      { adapter.reset_frame() } -> std::same_as<void>;

      /**
       * @brief Queries the number of bytes currently allocated from the VRAM
       * slab.
       */
      { const_adapter.slab_allocated_bytes() } -> std::same_as<size_t>;

      // -----------------------------------------------------------------------
      // 64-bit Monotonic Timeline Synchronization
      // -----------------------------------------------------------------------

      /**
       * @brief Advances the 64-bit monotonic timeline semaphore to the
       * specified milestone value.
       * @param timeline_val Monotonic milestone value to signal.
       * @return true on success, false otherwise.
       */
      { adapter.signal_timeline(timeline_val) } -> std::same_as<bool>;

      /**
       * @brief Blocks the host CPU until the timeline counter reaches or
       * exceeds the target value.
       * @param timeline_val Milestone counter value to await.
       * @param timeout_ns   Maximum duration to wait in nanoseconds before
       * timing out.
       * @return true if milestone was reached, false on timeout or error.
       */
      {
        const_adapter.wait_timeline(timeline_val, timeout_ns)
      } -> std::same_as<bool>;

      /**
       * @brief Non-blocking query of the current monotonic timeline semaphore
       * value.
       */
      { const_adapter.query_timeline() } -> std::same_as<uint64_t>;

      /**
       * @brief Non-blocking query of the current monotonic timeline semaphore
       * value.
       */
      { const_adapter.GetTimelineValue() } -> std::same_as<uint64_t>;

      // -----------------------------------------------------------------------
      // Feature 1: Virtual Memory Paging (Dynamic Memory Management /
      // PagedAttention)
      // -----------------------------------------------------------------------

      /**
       * @brief Reserves a contiguous 64-bit virtual address window without
       * committing physical VRAM.
       * @param size_bytes Virtual address window capacity in bytes.
       * @return Base 64-bit virtual device address of the reserved range, or 0
       * on failure.
       */
      {
        adapter.reserve_virtual_range(size_bytes)
      } -> std::same_as<typename T::DeviceAddress>;

      /**
       * @brief Releases a previously reserved virtual address window.
       * @param va         Base virtual address of the window to free.
       * @param size_bytes Size of the window that was reserved.
       * @return true on success, false otherwise.
       */
      { adapter.free_virtual_range(va, size_bytes) } -> std::same_as<bool>;

      /**
       * @brief Allocates an independent physical VRAM page aligned to hardware
       * page granularity.
       * @param size_bytes Requested page capacity (automatically aligned to
       * device granularity).
       * @return PhysicalPageHandle containing the page ID, aligned size, and
       * driver handle.
       */
      {
        adapter.allocate_physical_page(size_bytes)
      } -> std::same_as<PhysicalPageHandle>;

      /**
       * @brief Releases an independent physical VRAM page back to the driver.
       * @param phys_page Handle of the physical page to release.
       * @return true on success, false otherwise.
       */
      { adapter.free_physical_page(phys_page) } -> std::same_as<bool>;

      /**
       * @brief Dynamically binds an unmapped physical page to a virtual address
       * offset without data copying.
       * @param va         Target virtual address within a reserved range where
       * the page will reside.
       * @param phys_page  Physical page handle to map.
       * @param size_bytes Number of bytes to map.
       * @return true on success, false otherwise.
       */
      {
        adapter.map_virtual_page(va, phys_page, size_bytes)
      } -> std::same_as<bool>;

      /**
       * @brief Unbinds a physical page from the virtual address range.
       * @param va         Virtual address offset where the page was previously
       * mapped.
       * @param size_bytes Number of bytes to unbind.
       * @return true on success, false otherwise.
       */
      { adapter.unmap_virtual_page(va, size_bytes) } -> std::same_as<bool>;

      // -----------------------------------------------------------------------
      // Feature 2: AOT Baked Command Graphs
      // -----------------------------------------------------------------------

      /**
       * @brief Begins capturing GPU command dispatches into an executable graph
       * dependency chain.
       * @return true if stream entered capture mode, false otherwise.
       */
      { adapter.begin_graph_capture() } -> std::same_as<bool>;

      /**
       * @brief Finalizes graph capture and bakes an optimized executable graph
       * instance.
       * @return BakedGraphHandle with is_valid true on success.
       */
      { adapter.end_graph_capture() } -> std::same_as<BakedGraphHandle>;

      /**
       * @brief Submits a pre-compiled command graph to the hardware queue in <
       * 4 microseconds.
       * @param graph Valid BakedGraphHandle returned by end_graph_capture().
       * @return true if successfully submitted, false otherwise.
       */
      { adapter.launch_graph(graph) } -> std::same_as<bool>;

      /**
       * @brief Destroys an instantiated baked command graph and frees execution
       * resources.
       * @param graph Handle of the graph to destroy.
       */
      { adapter.destroy_graph(graph) } -> std::same_as<void>;

      // -----------------------------------------------------------------------
      // Feature 3: Native Interoperability & Hardware Tensor Cores
      // -----------------------------------------------------------------------

      /**
       * @brief Returns the underlying native device context handle (VkDevice or
       * CUcontext).
       */
      {
        const_adapter.GetNativeDeviceHandle()
      } -> std::same_as<typename T::NativeDeviceType>;

      /**
       * @brief Returns the underlying native command queue or hardware stream
       * (VkQueue or CUstream).
       */
      {
        const_adapter.GetNativeQueueHandle()
      } -> std::same_as<typename T::NativeQueueType>;

      /**
       * @brief Queries whether the physical GPU provides dedicated matrix
       * multiplication silicon.
       * @return true if Tensor Cores / Cooperative Matrix hardware is
       * supported.
       */
      { const_adapter.supports_tensor_cores() } -> std::same_as<bool>;

      // -----------------------------------------------------------------------
      // Feature 4: Multi-GPU Peer-to-Peer
      // -----------------------------------------------------------------------

      /**
       * @brief Enables direct Peer-to-Peer (P2P) memory access across NVLink or
       * PCIe.
       * @param peer_dev Native handle of the peer GPU context.
       * @return true if hardware peer access is enabled, false otherwise.
       */
      { adapter.enable_peer_access(peer_dev) } -> std::same_as<bool>;

      // -----------------------------------------------------------------------
      // General Device Synchronization
      // -----------------------------------------------------------------------

      /**
       * @brief Blocks host execution until all GPU pipelines, queues, and
       * streams are idle.
       */
      { adapter.wait_idle() } -> std::same_as<void>;
    };

} // namespace hyle

namespace organon {

template <typename T>
concept GpuAdapter = hyle::GpuAdapter<T>;

using PhysicalPageHandle = hyle::PhysicalPageHandle;
using BakedGraphHandle = hyle::BakedGraphHandle;

inline constexpr size_t DEFAULT_SLAB_SIZE =
    512 * 1024 * 1024; // 512 MB VRAM Slab
inline constexpr size_t DEFAULT_REBAR_SIZE =
    64 * 1024 * 1024; // 64 MB ReBAR Staging Ring
inline constexpr size_t DEFAULT_PAGE_SIZE = 64 * 1024; // 64 KB Physical Page
inline constexpr size_t LARGE_PAGE_SIZE = 2 * 1024 * 1024; // 2 MB Physical Page

} // namespace organon
