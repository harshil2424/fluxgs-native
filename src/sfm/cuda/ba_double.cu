// Explicit CUDA instantiation for double BA kernels (Trivial, Huber, Cauchy).
#include "sfm/cuda/ba_eval.cuh"
#include "sfm/cuda/ba_solver.cuh"

namespace sfm_cuda {

void registerBaDoubleLaunchers(VkContext& ctx, LossKind loss) {
    registerBaCoreLaunchers<double>(ctx);
    if (loss == LossKind::Trivial) registerBaEvalLaunchers<double, LossKind::Trivial>(ctx);
    else if (loss == LossKind::Huber) registerBaEvalLaunchers<double, LossKind::Huber>(ctx);
    else registerBaEvalLaunchers<double, LossKind::Cauchy>(ctx);
}

}  // namespace sfm_cuda
