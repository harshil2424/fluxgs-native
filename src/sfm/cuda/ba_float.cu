// Explicit CUDA instantiation for float BA kernels (Trivial, Huber, Cauchy).
#include "sfm/cuda/ba_eval.cuh"
#include "sfm/cuda/ba_solver.cuh"

namespace sfm_cuda {

void registerBaFloatLaunchers(VkContext& ctx, LossKind loss) {
    registerBaCoreLaunchers<float>(ctx);
    if (loss == LossKind::Trivial) registerBaEvalLaunchers<float, LossKind::Trivial>(ctx);
    else if (loss == LossKind::Huber) registerBaEvalLaunchers<float, LossKind::Huber>(ctx);
    else registerBaEvalLaunchers<float, LossKind::Cauchy>(ctx);
}

}  // namespace sfm_cuda
