#pragma once
// Pure-CUDA, zero-Vulkan VRAM budget shim matching spirula::vkmemory::Budget.
#include <cuda_runtime.h>
#include <cstdint>

namespace spirula::vkmemory {

struct Budget {
    uint64_t budget_bytes = 0, usage_bytes = 0, available_bytes = 0;
};

inline Budget queryBudget(int /*device*/ = 0) {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return {};
    Budget out;
    out.budget_bytes = total_b;
    out.usage_bytes = (total_b >= free_b) ? (total_b - free_b) : 0;
    out.available_bytes = free_b;
    return out;
}

}  // namespace spirula::vkmemory
