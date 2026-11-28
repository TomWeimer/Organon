# Vulkan Compute Tests
set(VULKAN_TEST_TARGETS
    test_vulkan_compute
    test_vram_slab_bump
    test_rebar_zero_copy
    test_timeline_semaphore
    test_paged_attention_virtual_memory
    test_baked_graph_launch
)

foreach(test_target ${VULKAN_TEST_TARGETS})
    add_executable(${test_target} ${test_target}.cpp)
    target_link_libraries(${test_target} PRIVATE
        organon
        Vulkan::Vulkan
    )
    if(APPLE AND MOLTENVK_LIB)
        target_link_libraries(${test_target} PRIVATE ${MOLTENVK_LIB})
    endif()
    add_test(NAME ${test_target} COMMAND ${test_target})
endforeach()

# CUDA Compute & AI Feature Tests
if(ORGANON_BUILD_CUDA)
    set(CUDA_TEST_TARGETS
        test_cuda_compute
        test_cuda_vram_slab_bump
        test_cuda_rebar_zero_copy
        test_cuda_timeline_semaphore
        test_cuda_paged_attention_virtual_memory
        test_cuda_baked_graph_launch
    )
    foreach(cuda_target ${CUDA_TEST_TARGETS})
        add_executable(${cuda_target} ${cuda_target}.cpp)
        target_link_libraries(${cuda_target} PRIVATE
            organon
            CUDA::cuda_driver
        )
        add_test(NAME ${cuda_target} COMMAND ${cuda_target})
    endforeach()
endif()
