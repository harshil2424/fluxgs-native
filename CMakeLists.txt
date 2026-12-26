cmake_minimum_required(VERSION 3.24)

project(fluxgs-native
    VERSION 0.1.0
    DESCRIPTION "Standalone single-binary Flux-GS trainer (C++20 + CUDA)"
    LANGUAGES C CXX CUDA
)

# --- Standards ---
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

# --- Strict Static CUDA Runtime ---
set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
find_package(CUDAToolkit REQUIRED)

# --- GPU Architectures ---
# Dev/test on Kaggle T4: pass -DCMAKE_CUDA_ARCHITECTURES=75
# Release: 75;80;86;89 (+ 120 when CUDA >= 12.8) + PTX fallback
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    set(FLUXGS_ARCHES "75-real;80-real;86-real;89-real;89-virtual")
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
        list(APPEND FLUXGS_ARCHES "120-real" "120-virtual")
    endif()
    set(CMAKE_CUDA_ARCHITECTURES "${FLUXGS_ARCHES}" CACHE STRING "Target CUDA architectures" FORCE)
endif()

message(STATUS "Flux-GS target CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "CUDA compiler version: ${CMAKE_CUDA_COMPILER_VERSION}")
message(STATUS "CUDA runtime library: ${CMAKE_CUDA_RUNTIME_LIBRARY}")

# --- Sources ---
set(FLUXGS_SOURCES
    src/main.cpp
    src/colmap_reader.cpp
    src/pano_slice.cpp
    src/video_extract.cpp
    src/rasterizer.cu
    src/exporter.cpp
)

# Phase 2 & 3 Flux-GS modules
foreach(EXTRA_SRC src/flux_ops.cu src/flux_mlp.cu)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${EXTRA_SRC}")
        list(APPEND FLUXGS_SOURCES "${EXTRA_SRC}")
    endif()
endforeach()

# --- Optional Integrated Pure-CUDA SfM ('fluxgs sfm') ---
option(FLUXGS_BUILD_SFM "Build integrated pure-CUDA SfM subcommand ('fluxgs sfm')" ON)
if(FLUXGS_BUILD_SFM)
    set(FLUXGS_SFM_PROVIDE_STB_IMPL OFF CACHE BOOL "" FORCE)
    set(FLUXGS_SFM_CPU_TESTS OFF CACHE BOOL "" FORCE)
    add_subdirectory(src/sfm)
    list(APPEND FLUXGS_SOURCES src/sfm_cmd.cpp src/undistort_cmd.cpp src/pipeline_cmd.cpp)
    set_source_files_properties(src/sfm_cmd.cpp src/undistort_cmd.cpp PROPERTIES
        INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/src/sfm/compat"
    )
endif()

# --- Optional Static libjpeg-turbo (fast JPEG preload, zero runtime deps) ---
option(FLUXGS_ENABLE_TURBOJPEG "Statically link libjpeg-turbo for fast JPEG decoding" ON)
set(FLUXGS_HAS_TURBOJPEG FALSE)
if(FLUXGS_ENABLE_TURBOJPEG)
    include(ExternalProject)
    find_program(NASM_EXECUTABLE nasm)
    if(NASM_EXECUTABLE)
        set(TURBOJPEG_SIMD_FLAG ON)
        message(STATUS "libjpeg-turbo: found nasm (${NASM_EXECUTABLE}), enabling SIMD")
    else()
        set(TURBOJPEG_SIMD_FLAG OFF)
        message(STATUS "libjpeg-turbo: nasm not found, building portable C static decoder")
    endif()
    set(TURBOJPEG_PREFIX "${CMAKE_BINARY_DIR}/libjpeg_turbo_ep")
    set(TURBOJPEG_INSTALL_DIR "${TURBOJPEG_PREFIX}/install")
    set(TURBOJPEG_STATIC_LIB "${TURBOJPEG_INSTALL_DIR}/lib/libturbojpeg.a")
    set(TURBOJPEG_INCLUDE_DIR "${TURBOJPEG_INSTALL_DIR}/include")
    ExternalProject_Add(
        libjpeg_turbo_ep
        GIT_REPOSITORY https://github.com/libjpeg-turbo/libjpeg-turbo.git
        GIT_TAG 3.0.4
        GIT_SHALLOW TRUE
        PREFIX "${TURBOJPEG_PREFIX}"
        CMAKE_ARGS
            -DCMAKE_INSTALL_PREFIX=${TURBOJPEG_INSTALL_DIR}
            -DCMAKE_INSTALL_LIBDIR=lib
            -DCMAKE_BUILD_TYPE=Release
            -DCMAKE_POSITION_INDEPENDENT_CODE=ON
            -DCMAKE_POLICY_VERSION_MINIMUM=3.5
            -DENABLE_SHARED=OFF
            -DENABLE_STATIC=ON
            -DWITH_TURBOJPEG=ON
            -DWITH_SIMD=${TURBOJPEG_SIMD_FLAG}
            -DWITH_JAVA=OFF
            -DWITH_TESTS=OFF
        BUILD_BYPRODUCTS "${TURBOJPEG_STATIC_LIB}"
    )
    set(FLUXGS_HAS_TURBOJPEG TRUE)
endif()

add_executable(fluxgs ${FLUXGS_SOURCES})

target_include_directories(fluxgs PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/glm"
    ${CUDAToolkit_INCLUDE_DIRS}
)

if(FLUXGS_HAS_TURBOJPEG)
    add_dependencies(fluxgs libjpeg_turbo_ep)
    target_compile_definitions(fluxgs PRIVATE FLUXGS_HAVE_TURBOJPEG=1)
    target_include_directories(fluxgs PRIVATE "${TURBOJPEG_INCLUDE_DIR}")
    target_link_libraries(fluxgs PRIVATE "${TURBOJPEG_STATIC_LIB}")
    message(STATUS "Flux-GS: linked static libjpeg-turbo via ExternalProject_Add")
endif()

if(FLUXGS_BUILD_SFM)
    target_compile_definitions(fluxgs PRIVATE FLUXGS_HAVE_SFM=1)
    target_link_libraries(fluxgs PRIVATE fluxgs_sfm)
    message(STATUS "Flux-GS: integrated pure-CUDA SfM ('fluxgs sfm')")
endif()

# --- Compiler Flags ---
target_compile_options(fluxgs PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:-O3 -DNDEBUG>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Debug>>:-O0 -g>
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wno-unused-parameter>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:-O3 -DNDEBUG>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-O0 -g -G>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -diag-suppress=20012 -Xcompiler=-Wall,-Wno-unused-parameter>
)

# --- Strict Static Linking (Linux) ---
if(UNIX AND NOT APPLE)
    target_link_options(fluxgs PRIVATE
        -static-libstdc++
        -static-libgcc
    )
    target_link_libraries(fluxgs PRIVATE
        pthread
        dl
        rt
    )
endif()

# Ensure CUDA separable compilation is off (faster builds, cleaner single-binary linking)
set_target_properties(fluxgs PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)
