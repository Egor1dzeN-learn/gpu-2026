cmake_minimum_required(VERSION 3.16)

option(GPU2026_ASCEND_CPU_DEBUG "Build the Ascend C labs for CPU Debug" OFF)
if(GPU2026_ASCEND_CPU_DEBUG)
    project(gpu_2026 LANGUAGES CXX)
    set(CANN_ROOT "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN toolkit directory")
    find_package(tikicpulib CONFIG REQUIRED HINTS "${CANN_ROOT}/tools/tikicpulib/lib/cmake")

    add_library(ascend_cpu_debug INTERFACE)
    target_compile_features(ascend_cpu_debug INTERFACE cxx_std_17)
    target_include_directories(ascend_cpu_debug SYSTEM INTERFACE
        "${CANN_ROOT}/${CMAKE_SYSTEM_PROCESSOR}-linux/asc")
    target_link_libraries(ascend_cpu_debug INTERFACE tikicpulib::Ascend910B4)
    enable_testing()
    add_subdirectory(tasks)
    return()
endif()

cmake_minimum_required(VERSION 3.31)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

project(gpu_2026 CUDA CXX)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)

set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)

set(OpenMP_RUNTIME_MSVC experimental)
find_package(OpenMP REQUIRED)

add_subdirectory(tasks)
