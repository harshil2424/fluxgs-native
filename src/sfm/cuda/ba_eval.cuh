// CUDA BA cost & Jacobian evaluation kernels (all 10 models x rig/non-rig).
// Uses exact forward-mode Dual<Real> differentiation (replaces Slang autodiff).
#pragma once

#include "sfm/cuda/ba_common.cuh"
#include "sfm/cuda/common_camera.cuh"
#include "sfm/cuda/common_loss.cuh"

namespace sfm_cuda {

template <typename Real, LossKind Loss, typename Model, bool RIG>
__global__ void ba_cost_kernel(BindingTable b, Push p) {
    __shared__ Real sh[kCostWg];
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t lid = threadIdx.x;
    Real c = Real(0.0);
    if (tid < p.u0) {
        const uint32_t o = modelObs(b, p.u1 + tid);
        const uint32_t img = B_U(b, 1)[o];
        const uint32_t pt = B_U(b, 2)[o];
        const uint4 ii = B_U4(b, 3)[img];
        const uint4 gi = B_U4(b, 4)[ii.z];
        Real pose[6];
        #pragma unroll
        for (int i = 0; i < 6; ++i) pose[i] = B_R<Real>(b, 5)[6 * ii.x + i];
        Real intr[Model::kNumIntr];
        #pragma unroll
        for (int i = 0; i < Model::kNumIntr; ++i) intr[i] = B_R<Real>(b, 6)[gi.x + i];
        const RVec3<Real> X = rvec3(B_R<Real>(b, 7)[3 * pt], B_R<Real>(b, 7)[3 * pt + 1],
                                    B_R<Real>(b, 7)[3 * pt + 2]);
        const RVec2<Real> obs = obsAt<Real>(b, o);
        RVec2<Real> r;
        if constexpr (RIG) {
            const uint4 mi = B_U4(b, 45)[ii.y];
            Real ext[6];
            #pragma unroll
            for (int i = 0; i < 6; ++i) ext[i] = B_R<Real>(b, 46)[mi.x + i];
            r = reprojectRig<Model>(pose, ext, intr, X, obs);
        } else {
            r = reproject<Model>(pose, intr, X, obs);
        }
        const Real s = r.x * r.x + r.y * r.y;
        c = Real(0.5) * loss_cost<Loss>(s, p.f0);
    }
    sh[lid] = c;
    __syncthreads();
    #pragma unroll
    for (uint32_t stride = kCostWg / 2; stride > 0; stride >>= 1) {
        if (lid < stride) sh[lid] += sh[lid + stride];
        __syncthreads();
    }
    if (lid == 0) atomicAccum(B_RW<Real>(b, 20), 0u, sh[0]);
}

template <typename Real, LossKind Loss, typename Model, bool RIG>
__global__ void ba_jac_kernel(BindingTable b, Push p) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.u0) return;
    const uint32_t o = modelObs(b, p.u1 + tid);
    const uint32_t img = B_U(b, 1)[o];
    const uint32_t pt = B_U(b, 2)[o];
    const uint4 ii = B_U4(b, 3)[img];
    const uint4 gi = B_U4(b, 4)[ii.z];

    constexpr int NE = RIG ? 6 : 0;
    constexpr int DOF = 6 + NE + Model::kNumIntr;

    Real pose[6];
    #pragma unroll
    for (int i = 0; i < 6; ++i) pose[i] = B_R<Real>(b, 5)[6 * ii.x + i];
    Real intr[Model::kNumIntr];
    #pragma unroll
    for (int i = 0; i < Model::kNumIntr; ++i) intr[i] = B_R<Real>(b, 6)[gi.x + i];
    const RVec3<Real> X = rvec3(B_R<Real>(b, 7)[3 * pt], B_R<Real>(b, 7)[3 * pt + 1],
                                B_R<Real>(b, 7)[3 * pt + 2]);
    const RVec2<Real> obs = obsAt<Real>(b, o);

    uint32_t mfree = 0, mmask = 0;
    Real ext[6] = {0, 0, 0, 0, 0, 0};
    if constexpr (RIG) {
        const uint4 mi = B_U4(b, 45)[ii.y];
        #pragma unroll
        for (int i = 0; i < 6; ++i) ext[i] = B_R<Real>(b, 46)[mi.x + i];
        mfree = mi.z;
        mmask = (mfree != 0u) ? mi.w : 0u;
    }

    RVec2<Real> r;
    if constexpr (RIG) {
        r = reprojectRig<Model>(pose, ext, intr, X, obs);
    } else {
        r = reproject<Model>(pose, intr, X, obs);
    }
    const Real s = r.x * r.x + r.y * r.y;
    const Real sw = r_sqrt(loss_weight<Loss>(s, p.f0));

    auto eval_dual = [&](int seed_idx) -> RVec2<Dual<Real>> {
        Dual<Real> dp[6], de[6], di[Model::kNumIntr];
        #pragma unroll
        for (int i = 0; i < 6; ++i) dp[i] = Dual<Real>(pose[i], (seed_idx == i) ? Real(1) : Real(0));
        #pragma unroll
        for (int i = 0; i < 6; ++i)
            de[i] = Dual<Real>(ext[i], (RIG && seed_idx == 6 + i) ? Real(1) : Real(0));
        #pragma unroll
        for (int i = 0; i < Model::kNumIntr; ++i)
            di[i] = Dual<Real>(intr[i], (seed_idx == 6 + NE + i) ? Real(1) : Real(0));
        const RVec3<Dual<Real>> dX = rvec3(
            Dual<Real>(X.x, (seed_idx == DOF + 0) ? Real(1) : Real(0)),
            Dual<Real>(X.y, (seed_idx == DOF + 1) ? Real(1) : Real(0)),
            Dual<Real>(X.z, (seed_idx == DOF + 2) ? Real(1) : Real(0)));
        const RVec2<Dual<Real>> dobs = rvec2(Dual<Real>(obs.x), Dual<Real>(obs.y));
        if constexpr (RIG) return reprojectRig<Model>(dp, de, di, dX, dobs);
        else return reproject<Model>(dp, di, dX, dobs);
    };

    const uint32_t jb = B_U(b, 10)[o];
    #pragma unroll
    for (int a = 0; a < DOF; ++a) {
        uint32_t dst = 0;
        bool write = false;
        if (a < 6) {
            dst = uint32_t(a);
            write = true;
        } else if (a < 6 + NE) {
            const uint32_t i = uint32_t(a - 6);
            dst = 6u + uint32_t(__popc(mmask & ((1u << i) - 1u)));
            write = ((mmask >> i) & 1u) != 0u;
        } else {
            const uint32_t i = uint32_t(a - 6 - NE);
            dst = 6u + mfree + i;
            write = (i < gi.z);
        }
        if (!write) continue;
        if (a < 3 && p.u2 != 0u) {
            jcPut<Real>(b, jb + 2 * dst, Real(0));
            jcPut<Real>(b, jb + 2 * dst + 1, Real(0));
        } else {
            const auto dr = eval_dual(a);
            jcPut<Real>(b, jb + 2 * dst, jRound<Real>(b, dr.x.d * sw));
            jcPut<Real>(b, jb + 2 * dst + 1, jRound<Real>(b, dr.y.d * sw));
        }
    }

    Real Jp[2][3];
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const auto dr = eval_dual(DOF + j);
        Jp[0][j] = jRound<Real>(b, dr.x.d * sw);
        Jp[1][j] = jRound<Real>(b, dr.y.d * sw);
        jpPut<Real>(b, 6 * o + 2 * j, Jp[0][j]);
        jpPut<Real>(b, 6 * o + 2 * j + 1, Jp[1][j]);
    }
    const Real r0 = jRound<Real>(b, r.x * sw);
    const Real r1 = jRound<Real>(b, r.y * sw);
    resPut<Real>(b, 2 * o, r0);
    resPut<Real>(b, 2 * o + 1, r1);

    Real* App = B_RW<Real>(b, 16);
    Real* Bp = B_RW<Real>(b, 18);
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const Real v = Jp[0][i] * Jp[0][j] + Jp[1][i] * Jp[1][j];
            if (isFiniteR(v)) atomicAccum(App, 9 * pt + uint32_t(3 * i + j), v);
        }
        const Real bv = Jp[0][i] * r0 + Jp[1][i] * r1;
        if (isFiniteR(bv)) atomicAccum(Bp, 3 * pt + uint32_t(i), bv);
    }
}

template <typename Real, LossKind Loss, typename Model>
void regModel(VkContext& ctx, const char* base) {
    const std::string c0 = std::string("cost_") + base;
    const std::string j0 = std::string("jac_") + base;
    const std::string c1 = c0 + "_rig";
    const std::string j1 = j0 + "_rig";
    ctx.registerLauncher(c0, [](cudaStream_t s, const BindingTable& b, uint32_t gx, uint32_t, const Push& p) {
        ba_cost_kernel<Real, Loss, Model, false><<<gx, 256, 0, s>>>(b, p);
    });
    ctx.registerLauncher(j0, [](cudaStream_t s, const BindingTable& b, uint32_t gx, uint32_t, const Push& p) {
        ba_jac_kernel<Real, Loss, Model, false><<<gx, 128, 0, s>>>(b, p);
    });
    ctx.registerLauncher(c1, [](cudaStream_t s, const BindingTable& b, uint32_t gx, uint32_t, const Push& p) {
        ba_cost_kernel<Real, Loss, Model, true><<<gx, 256, 0, s>>>(b, p);
    });
    ctx.registerLauncher(j1, [](cudaStream_t s, const BindingTable& b, uint32_t gx, uint32_t, const Push& p) {
        ba_jac_kernel<Real, Loss, Model, true><<<gx, 128, 0, s>>>(b, p);
    });
}

template <typename Real, LossKind Loss>
void registerBaEvalLaunchers(VkContext& ctx) {
    regModel<Real, Loss, SnavelyModel>(ctx, "snavely");
    regModel<Real, Loss, SnavelyFModel>(ctx, "snavely_f");
    regModel<Real, Loss, PinholeRadialModel>(ctx, "pinhole_radial");
    regModel<Real, Loss, OpenCVModel>(ctx, "opencv");
    regModel<Real, Loss, SimplePinholeModel>(ctx, "simple_pinhole");
    regModel<Real, Loss, PinholeModel>(ctx, "pinhole");
    regModel<Real, Loss, FisheyeModel>(ctx, "opencv_fisheye");
    regModel<Real, Loss, FullOpenCVModel>(ctx, "full_opencv");
    regModel<Real, Loss, EquirectModel>(ctx, "equirect");
    regModel<Real, Loss, ThinPrismFisheyeModel>(ctx, "thin_prism_fisheye");
}

}  // namespace sfm_cuda
