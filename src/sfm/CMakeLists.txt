cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(FLUXGS_SFM_IS_STANDALONE ON)
else()
    set(FLUXGS_SFM_IS_STANDALONE OFF)
endif()

# Standalone Phase 1 build for ported spirula-studio SfM module (CUDA backend).
# Kept completely separate from root CMakeLists.txt so existing fluxgs-native
# trainer targets stay untouched during bring-up.
project(fluxgs_sfm_standalone
    VERSION 0.1.0
    LANGUAGES C CXX CUDA
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(FLUXGS_SFM_IS_STANDALONE)
    set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
endif()
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

option(FLUXGS_SFM_PROVIDE_STB_IMPL "Compile stb_image_impl.cpp inside fluxgs_sfm" ${FLUXGS_SFM_IS_STANDALONE})
option(FLUXGS_SFM_CPU_TESTS "Build Phase 1 CPU verification tests" ${FLUXGS_SFM_IS_STANDALONE})

set(SFM_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")
set(SFM_SRC_PARENT "${CMAKE_CURRENT_SOURCE_DIR}/..")
set(SFM_COMPAT "${SFM_ROOT}/compat")

# Host SfM sources (exclude tests_cpu/ and compat/ — compat is listed explicitly).
file(GLOB_RECURSE SFM_HOST_SOURCES CONFIGURE_DEPENDS
    "${SFM_ROOT}/core/*.cpp"
    "${SFM_ROOT}/feature/*.cpp"
    "${SFM_ROOT}/geometry/*.cpp"
    "${SFM_ROOT}/map/*.cpp"
    "${SFM_ROOT}/ba/*.cpp"
    "${SFM_ROOT}/slam/*.cpp"
    "${SFM_ROOT}/Pipeline.cpp"
    "${SFM_ROOT}/SfmConfig.cpp"
)

# Minimal external sources required by cmake/SsSfm.cmake
set(SFM_COMPAT_SOURCES
    "${SFM_COMPAT}/external/stb_image_write_impl.cpp"
    "${SFM_COMPAT}/external/miniz.c"
    "${SFM_COMPAT}/core/ExrImage.cpp"
    "${SFM_COMPAT}/core/IccProfile.cpp"
    "${SFM_COMPAT}/core/ImageFile.cpp"
    "${SFM_COMPAT}/core/MappedFile.cpp"
    "${SFM_COMPAT}/core/TiffImage.cpp"
    "${SFM_COMPAT}/core/SceneAlign.cpp"
    "${SFM_COMPAT}/i18n/Locale.cpp"
)
if(FLUXGS_SFM_PROVIDE_STB_IMPL)
    list(APPEND SFM_COMPAT_SOURCES "${SFM_COMPAT}/external/stb_image_impl.cpp")
endif()

file(GLOB SFM_CUDA_SOURCES CONFIGURE_DEPENDS
    "${SFM_ROOT}/cuda/*.cu"
)

add_library(fluxgs_sfm STATIC
    ${SFM_HOST_SOURCES}
    ${SFM_COMPAT_SOURCES}
    ${SFM_CUDA_SOURCES}
)

target_include_directories(fluxgs_sfm
    PUBLIC  "${SFM_SRC_PARENT}" "${CUDAToolkit_INCLUDE_DIRS}"
    PRIVATE "${SFM_COMPAT}"
)

set_target_properties(fluxgs_sfm PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CUDA_SEPARABLE_COMPILATION OFF
)

target_compile_definitions(fluxgs_sfm PUBLIC
    SS_HAVE_ALIKED=0
    SS_HAVE_LOMA=0
    SS_HAVE_FLEXGLUE=0
)

target_compile_options(fluxgs_sfm PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:-O3 -DNDEBUG>
    $<$<COMPILE_LANGUAGE:CXX>:-Wno-unused-parameter -Wno-sign-compare>
    $<$<COMPILE_LANGUAGE:C>:-O3 -DNDEBUG>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -DNDEBUG --expt-relaxed-constexpr>
)

target_link_libraries(fluxgs_sfm PUBLIC
    Threads::Threads
    CUDA::cudart_static
)
if(UNIX AND NOT APPLE)
    target_link_libraries(fluxgs_sfm PUBLIC pthread dl rt)
endif()

if(FLUXGS_SFM_CPU_TESTS)
    foreach(t sfm_cholesky_test sfm_essential_test sfm_ransac_test sfm_geometry_test sfm_ba_cpu_test sfm_cuda_smoke_test sfm_sift_parity sfm_match_parity sfm_cli_main)
        set(tsrc "${SFM_ROOT}/tests_cpu/${t}.cpp")
        if(EXISTS "${tsrc}")
            add_executable(${t} "${tsrc}")
            target_link_libraries(${t} PRIVATE fluxgs_sfm)
            if(UNIX AND NOT APPLE)
                target_link_options(${t} PRIVATE -static-libstdc++ -static-libgcc)
            endif()
        endif()
    endforeach()
endif()
