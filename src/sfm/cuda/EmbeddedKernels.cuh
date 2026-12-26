// Drop-in CUDA replacement for spirula-studio's src/sfm/vk/EmbeddedSpirv.h.
// Returns a lightweight sentinel pointer naming the kernel bundle so
// CudaContext::loadPipelines() registers the corresponding native CUDA kernels.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace sfm {

inline const char* const kCudaBlobNames[] = {
    "sift",
    "match",
    "match_nodot",
    "match_d256",
    "match_nodot_d256",
    "ba_float_trivial",
    "ba_float_huber",
    "ba_float_cauchy",
    "ba_double_trivial",
    "ba_double_huber",
    "ba_double_cauchy",
    // Phase 6: "global_position"
};

inline const uint32_t* findSpirv(const char* name, size_t* words) {
    if (!name) {
        if (words) *words = 0;
        return nullptr;
    }
    for (const char* b : kCudaBlobNames) {
        if (std::strcmp(name, b) == 0) {
            if (words) *words = (std::strlen(b) + 1 + 3) / 4;
            return reinterpret_cast<const uint32_t*>(b);
        }
    }
    if (words) *words = 0;
    return nullptr;
}

inline const char* spirvBlobName(size_t i) {
    constexpr size_t N = sizeof(kCudaBlobNames) / sizeof(kCudaBlobNames[0]);
    return (i < N) ? kCudaBlobNames[i] : nullptr;
}

}  // namespace sfm
