#include <cmath>
#include <cstdio>
#include <vector>

#include "sfm/cuda/CudaContext.cuh"
#include "sfm/cuda/common_camera.cuh"
#include "sfm/cuda/common_loss.cuh"

namespace sfm_cuda {
void registerSmokeLaunchers(VkContext& ctx);
}

int main() {
    VkContextOptions opt;
    opt.needFloat64 = true;
    opt.needFloatAtomics = true;
    opt.needIntDotProduct = true;

    const auto caps = VkContext::probeCaps(opt);
    std::printf("caps: f64=%d f32_atom=%d f64_atom=%d i64_atom=%d dp4a=%d\n",
                caps.float64, caps.float32AtomicAdd, caps.float64AtomicAdd,
                caps.int64Atomics, caps.intDotProductFast);
    if (!caps.float64 || !caps.float64AtomicAdd || !caps.intDotProductFast) {
        std::fprintf(stderr, "FAIL: missing required CUDA caps\n");
        return 1;
    }

    VkContext ctx;
    ctx.init(opt);
    std::printf("device: %s (%s)\n", ctx.deviceName().c_str(), ctx.selector().c_str());
    sfm_cuda::registerSmokeLaunchers(ctx);

    // Test 1: FP64 atomicAccum via CudaContext dispatch
    const uint32_t N = 4096;
    std::vector<double> h_src(N);
    double expected_sum = 0.0;
    for (uint32_t i = 0; i < N; ++i) {
        h_src[i] = 0.125 * double(i + 1);
        expected_sum += h_src[i];
    }

    auto b_src = ctx.createBuffer(N * sizeof(double));
    auto b_sum = ctx.createBuffer(sizeof(double));
    auto b_out = ctx.createBuffer(6 * sizeof(double));
    ctx.upload(b_src, h_src.data(), N * sizeof(double));
    ctx.createDescriptors({b_src.buf, b_sum.buf, b_out.buf});

    auto cb = ctx.begin();
    ctx.fillZero(cb, b_sum);
    ctx.fillZero(cb, b_out);
    Push p;
    p.u0 = N;
    ctx.dispatch(cb, "smoke_atomic_accum_f64", (N + 63) / 64, p);
    ctx.dispatch(cb, "smoke_opencv_dual", 1, p);
    ctx.submit(cb);

    double got_sum = 0.0;
    double out[6] = {};
    ctx.download(b_sum, &got_sum, sizeof(double));
    ctx.download(b_out, out, sizeof(out));

    const double sum_err = std::fabs(got_sum - expected_sum);
    std::printf("atomicAccum f64: got=%.6f exp=%.6f err=%.3e\n", got_sum, expected_sum, sum_err);
    if (sum_err > 1e-9) {
        std::fprintf(stderr, "FAIL: atomicAccum f64 mismatch\n");
        return 1;
    }

    // Test 2: Verify GPU Dual<double> OpenCV derivatives against CPU finite differences
    auto eval_cpu = [](double x) {
        double intr[8] = {1000.0, 1000.0, -0.1, 0.02, 0.001, -0.001, 640.0, 360.0};
        double pose[6] = {0.05, -0.03, 0.02, 0.1, -0.2, 0.5};
        return sfm_cuda::reproject<sfm_cuda::OpenCVModel>(
            pose, intr, sfm_cuda::rvec3(x, -0.3, 3.0), sfm_cuda::rvec2(700.0, 300.0));
    };
    const double eps = 1e-7;
    const auto r0 = eval_cpu(0.4);
    const auto rp = eval_cpu(0.4 + eps);
    const auto rm = eval_cpu(0.4 - eps);
    const double fd_dx = (rp.x - rm.x) / (2.0 * eps);
    const double fd_dy = (rp.y - rm.y) / (2.0 * eps);

    const double err_x = std::fabs(out[0] - r0.x);
    const double err_dx = std::fabs(out[1] - fd_dx);
    const double err_dy = std::fabs(out[3] - fd_dy);
    std::printf("OpenCV Dual<double>: res_err=%.3e dx_err=%.3e dy_err=%.3e huber=%.6f cauchy_w=%.6f\n",
                err_x, err_dx, err_dy, out[4], out[5]);
    if (err_x > 1e-12 || err_dx > 1e-6 || err_dy > 1e-6) {
        std::fprintf(stderr, "FAIL: Dual<double> derivative mismatch\n");
        return 1;
    }

    ctx.destroyBuffer(b_out);
    ctx.destroyBuffer(b_sum);
    ctx.destroyBuffer(b_src);
    std::printf("PASS: sfm_cuda_smoke_test\n");
    return 0;
}
