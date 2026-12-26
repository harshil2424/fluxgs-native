// Dispatcher mapping Spirula BA blob names ("ba_{float|double}_{trivial|huber|cauchy}")
// to native CUDA kernel launcher registration.
#include "sfm/cuda/CudaContext.cuh"
#include "sfm/cuda/common_loss.cuh"

#include <cstring>

namespace sfm_cuda {

void registerBaFloatLaunchers(VkContext& ctx, LossKind loss);
void registerBaDoubleLaunchers(VkContext& ctx, LossKind loss);

void registerBaLaunchers(VkContext& ctx, const char* blobName) {
    if (!blobName) return;
    const bool is_double = (std::strstr(blobName, "ba_double_") == blobName);
    LossKind loss = LossKind::Trivial;
    if (std::strstr(blobName, "_huber")) loss = LossKind::Huber;
    else if (std::strstr(blobName, "_cauchy")) loss = LossKind::Cauchy;

    if (is_double) registerBaDoubleLaunchers(ctx, loss);
    else registerBaFloatLaunchers(ctx, loss);
}

}  // namespace sfm_cuda
