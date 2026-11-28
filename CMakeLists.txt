cmake_minimum_required(VERSION 3.28)
project(organon LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(ORGANON_BUILD_CUDA "Build NVIDIA CUDA Adapter" OFF)
option(ORGANON_BUILD_TESTS "Build headless test suite" ON)

# -----------------------------------------------------------------------------
# Dependencies: Vulkan & MoltenVK
# -----------------------------------------------------------------------------
find_package(Vulkan REQUIRED)

# On macOS, link MoltenVK for local Apple Silicon Vulkan support
if(APPLE)
    find_library(MOLTENVK_LIB MoltenVK HINTS /opt/homebrew/lib /opt/homebrew/opt/molten-vk/lib /usr/local/lib)
endif()

# -----------------------------------------------------------------------------
# Organon Library Target (C++20 Modules)
# -----------------------------------------------------------------------------
set(ORGANON_MODULES
    "${CMAKE_CURRENT_SOURCE_DIR}/src/gpu_adapter.cppm"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/vulkan_context.cppm"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/vulkan_sync.cppm"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/vulkan_memory.cppm"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/vulkan_adapter.cppm"
)

if(ORGANON_BUILD_CUDA)
    find_package(CUDAToolkit REQUIRED)
    list(APPEND ORGANON_MODULES "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/cuda_adapter.cppm")
endif()

add_library(organon)
target_sources(organon
    PUBLIC
        FILE_SET CXX_MODULES
        BASE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/src"
        FILES ${ORGANON_MODULES}
)

target_include_directories(organon PUBLIC
    ${Vulkan_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)

target_link_libraries(organon PUBLIC
    Vulkan::Vulkan
)

if(APPLE AND MOLTENVK_LIB)
    target_link_libraries(organon PRIVATE ${MOLTENVK_LIB})
endif()

if(ORGANON_BUILD_CUDA)
    target_link_libraries(organon PUBLIC CUDA::cuda_driver)
endif()

target_compile_options(organon PRIVATE
    -Wall -Wextra -Wpedantic
    -Wno-nullability-completeness
    -Wno-nullability-extension
    -Wno-unused-private-field
    -Wno-unused-variable
)

# -----------------------------------------------------------------------------
# Headless Tests
# -----------------------------------------------------------------------------
if(ORGANON_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
