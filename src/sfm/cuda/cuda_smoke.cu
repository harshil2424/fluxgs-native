// Phase 2 CUDA smoke kernels + launcher registration helpers.
#include "sfm/cuda/CudaContext.cuh"
#include "sfm/cuda/common_camera.cuh"
#include "sfm/cuda/common_loss.cuh"

namespace sfm_cuda {

__global__ void smoke_atomic_accum_f64_kernel(BindingTable b, Push p) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.u0) return;
    const auto* src = static_cast<const double*>(b.ptr[0]);
    auto* sum_out = static_cast<double*>(b.ptr[1]);
    atomicAccum(sum_out, 0u, src[i]);
}

__global__ void smoke_opencv_dual_kernel(BindingTable b, Push /*p*/) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    auto* out = static_cast<double*>(b.ptr[2]);
    // Verify forward-mode Dual<double> OpenCV projection & Huber loss on GPU.
    Dual<double> intr[8] = {1000.0, 1000.0, -0.1, 0.02, 0.001, -0.001, 640.0, 360.0};
    Dual<double> pose[6] = {0.05, -0.03, 0.02, 0.1, -0.2, 0.5};
    Dual<double> X = Dual<double>(0.4, 1.0);  // d/dX
    Dual<double> Y = Dual<double>(-0.3, 0.0);
    Dual<double> Z = Dual<double>(3.0, 0.0);
    Dual<double> obs_x = Dual<double>(700.0, 0.0);
    Dual<double> obs_y = Dual<double>(300.0, 0.0);
    const auto res = reproject<OpenCVModel>(pose, intr, rvec3(X, Y, Z), rvec2(obs_x, obs_y));
    out[0] = res.x.v;
    out[1] = res.x.d;  // Exact d(u)/d(X)
    out[2] = res.y.v;
    out[3] = res.y.d;  // Exact d(v)/d(X)
    const double s = res.x.v * res.x.v + res.y.v * res.y.v;
    out[4] = loss_cost<LossKind::Huber>(s, 1.5f);
    out[5] = loss_weight<LossKind::Cauchy>(s, 1.5f);
}

void registerSmokeLaunchers(VkContext& ctx) {
    ctx.registerLauncher("smoke_atomic_accum_f64",
        [](cudaStream_t s, const BindingTable& b, uint32_t gx, uint32_t /*gy*/, const Push& p) {
            smoke_atomic_accum_f64_kernel<<<gx, 64, 0, s>>>(b, p);
        });
    ctx.registerLauncher("smoke_opencv_dual",
        [](cudaStream_t s, const BindingTable& b, uint32_t gx, uint32_t /*gy*/, const Push& p) {
            smoke_opencv_dual_kernel<<<gx, 1, 0, s>>>(b, p);
        });
}

}  // namespace sfm_cuda
