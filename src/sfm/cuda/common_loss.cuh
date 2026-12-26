// CUDA robust loss functions for Spirula SfM BA port.
// Replaces src/sfm/shaders/common/loss.slang.
#pragma once

#include "sfm/cuda/common_real.cuh"

namespace sfm_cuda {

enum class LossKind { Trivial = 0, Huber = 1, Cauchy = 2 };

template <LossKind Loss, typename Real>
__device__ __host__ __forceinline__ Real loss_cost(Real s, float param) {
    if constexpr (Loss == LossKind::Trivial) {
        (void)param;
        return s;
    } else if constexpr (Loss == LossKind::Huber) {
        const Real d = Real(param);
        const Real d2 = d * d;
        return (s <= d2) ? s : (Real(2.0) * d * r_sqrt(s) - d2);
    } else {
        const Real c = Real(param);
        const Real c2 = c * c;
        return c2 * r_log(Real(1.0) + s / c2);
    }
}

template <LossKind Loss, typename Real>
__device__ __host__ __forceinline__ Real loss_weight(Real s, float param) {
    if constexpr (Loss == LossKind::Trivial) {
        (void)s;
        (void)param;
        return Real(1.0);
    } else if constexpr (Loss == LossKind::Huber) {
        const Real d = Real(param);
        const Real d2 = d * d;
        return (s <= d2) ? Real(1.0) : (d / r_sqrt(s));
    } else {
        const Real c = Real(param);
        const Real c2 = c * c;
        return Real(1.0) / (Real(1.0) + s / c2);
    }
}

}  // namespace sfm_cuda
