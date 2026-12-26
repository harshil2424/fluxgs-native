// Shared CUDA BA bindings (0..70), constants, and packed-buffer accessors.
// Mirrors src/sfm/shaders/ba/ba.slang verbatim.
#pragma once

#include "sfm/cuda/CudaContext.cuh"
#include "sfm/cuda/common_real.cuh"
#include "sfm/cuda/common_linalg.cuh"

#include <cmath>
#include <cstdint>

namespace sfm_cuda {

static constexpr int kDofCompact = 12;
static constexpr int kDofMid = 14;
static constexpr int kDofWide = 18;
static constexpr int kDofRig = 24;
static constexpr int kPrecDof = kDofWide;
static constexpr uint32_t kNoMember = 0xFFFFFFFFu;

static constexpr uint32_t kCostWg = 256;
static constexpr uint32_t kPairWg = 32;
static constexpr uint32_t kPrB = 8;
static constexpr uint32_t kPrQ = 0;
static constexpr uint32_t kPrZ = 6 * kPrB;

static constexpr uint32_t kBs = 32;
static constexpr uint32_t kPitch = 33;
static constexpr uint32_t kSh2 = 32 * 32;
static constexpr uint32_t kShPool = 32 * 32 + 32 * 33 + 32;
static constexpr uint32_t kShV = kSh2 + 32 * 33;
static constexpr uint32_t kTriWg = 256;

static constexpr uint32_t kCgRho = 0;
static constexpr uint32_t kCgPAp = 1;
static constexpr uint32_t kCgAlpha = 2;
static constexpr uint32_t kCgBeta = 3;
static constexpr uint32_t kCgRR = 4;
static constexpr uint32_t kCgTol2 = 5;
static constexpr uint32_t kCgConv = 6;
static constexpr uint32_t kCgIters = 7;
static constexpr uint32_t kCgQ = 8;
static constexpr uint32_t kCgDQ = 9;
static constexpr uint32_t kCamBlk = kPrecDof * (kPrecDof + 1) / 2;
static constexpr uint32_t kTcDof = 7;

static constexpr uint32_t kShcJ = 0;
static constexpr uint32_t kShcZ = 2 * kDofRig;
static constexpr uint32_t kShcQ = 4 * kDofRig;
static constexpr uint32_t kShcY = 4 * kDofRig + 4;
static constexpr uint32_t kShcR = 4 * kDofRig + 10;
static constexpr uint32_t kShcB = 4 * kDofRig + 12;
static constexpr uint32_t kShcP = 4 * kDofRig + 15;

template <typename R>
__device__ __forceinline__ const R* B_R(const BindingTable& b, int idx) {
    return static_cast<const R*>(b.ptr[idx]);
}
template <typename R>
__device__ __forceinline__ R* B_RW(const BindingTable& b, int idx) {
    return static_cast<R*>(b.ptr[idx]);
}
__device__ __forceinline__ const uint32_t* B_U(const BindingTable& b, int idx) {
    return static_cast<const uint32_t*>(b.ptr[idx]);
}
__device__ __forceinline__ uint32_t* B_UW(const BindingTable& b, int idx) {
    return static_cast<uint32_t*>(b.ptr[idx]);
}
__device__ __forceinline__ const uint2* B_U2(const BindingTable& b, int idx) {
    return static_cast<const uint2*>(b.ptr[idx]);
}
__device__ __forceinline__ const uint4* B_U4(const BindingTable& b, int idx) {
    return static_cast<const uint4*>(b.ptr[idx]);
}

__device__ __forceinline__ uint32_t pidx(uint32_t r, uint32_t c) {
    return r * (r + 1) / 2 + c;
}

template <int MD>
__device__ __forceinline__ constexpr uint32_t bblk() {
    return uint32_t(MD * (MD + 1) / 2);
}

template <typename R>
__device__ __forceinline__ R jcAt(const BindingTable& b, uint32_t i) {
    const bool kJac32 = (b.spec[0] != 0u);
    const uint32_t kJcChunk = b.spec[1];
    if (kJcChunk == 0u || i < kJcChunk) {
        return kJac32 ? R(B_R<float>(b, 55)[i]) : B_R<R>(b, 27)[i];
    }
    const uint32_t c = i / kJcChunk, k = i - c * kJcChunk;
    if (kJac32) {
        return R(c == 1u ? B_R<float>(b, 60)[k]
                         : (c == 2u ? B_R<float>(b, 61)[k] : B_R<float>(b, 62)[k]));
    }
    return c == 1u ? B_R<R>(b, 57)[k] : (c == 2u ? B_R<R>(b, 58)[k] : B_R<R>(b, 59)[k]);
}

template <typename R>
__device__ __forceinline__ void jcPut(const BindingTable& b, uint32_t i, R v) {
    const bool kJac32 = (b.spec[0] != 0u);
    const uint32_t kJcChunk = b.spec[1];
    const uint32_t c = (kJcChunk == 0u) ? 0u : (i / kJcChunk);
    const uint32_t k = i - c * kJcChunk;
    if (kJac32) {
        const float f = static_cast<float>(v);
        if (c == 0u) B_RW<float>(b, 55)[k] = f;
        else if (c == 1u) B_RW<float>(b, 60)[k] = f;
        else if (c == 2u) B_RW<float>(b, 61)[k] = f;
        else B_RW<float>(b, 62)[k] = f;
    } else {
        if (c == 0u) B_RW<R>(b, 27)[k] = v;
        else if (c == 1u) B_RW<R>(b, 57)[k] = v;
        else if (c == 2u) B_RW<R>(b, 58)[k] = v;
        else B_RW<R>(b, 59)[k] = v;
    }
}

template <typename R>
__device__ __forceinline__ R jpAt(const BindingTable& b, uint32_t i) {
    const bool kJac32 = (b.spec[0] != 0u);
    const uint32_t kJpChunk = b.spec[2];
    if (kJpChunk == 0u || i < kJpChunk) {
        return kJac32 ? R(B_R<float>(b, 56)[i]) : B_R<R>(b, 11)[i];
    }
    const uint32_t c = i / kJpChunk, k = i - c * kJpChunk;
    if (kJac32) {
        return R(c == 1u ? B_R<float>(b, 66)[k]
                         : (c == 2u ? B_R<float>(b, 67)[k] : B_R<float>(b, 68)[k]));
    }
    return c == 1u ? B_R<R>(b, 63)[k] : (c == 2u ? B_R<R>(b, 64)[k] : B_R<R>(b, 65)[k]);
}

template <typename R>
__device__ __forceinline__ void jpPut(const BindingTable& b, uint32_t i, R v) {
    const bool kJac32 = (b.spec[0] != 0u);
    const uint32_t kJpChunk = b.spec[2];
    const uint32_t c = (kJpChunk == 0u) ? 0u : (i / kJpChunk);
    const uint32_t k = i - c * kJpChunk;
    if (kJac32) {
        const float f = static_cast<float>(v);
        if (c == 0u) B_RW<float>(b, 56)[k] = f;
        else if (c == 1u) B_RW<float>(b, 66)[k] = f;
        else if (c == 2u) B_RW<float>(b, 67)[k] = f;
        else B_RW<float>(b, 68)[k] = f;
    } else {
        if (c == 0u) B_RW<R>(b, 11)[k] = v;
        else if (c == 1u) B_RW<R>(b, 63)[k] = v;
        else if (c == 2u) B_RW<R>(b, 64)[k] = v;
        else B_RW<R>(b, 65)[k] = v;
    }
}

template <typename R>
__device__ __forceinline__ R jRound(const BindingTable& b, R v) {
    return (b.spec[0] != 0u) ? R(static_cast<float>(v)) : v;
}

template <typename R>
__device__ __forceinline__ RVec2<R> obsAt(const BindingTable& b, uint32_t o) {
    if (b.spec[3] != 0u) {
        const float* p = B_R<float>(b, 69);
        return rvec2(R(p[2 * o]), R(p[2 * o + 1]));
    }
    const R* p = B_R<R>(b, 0);
    return rvec2(p[2 * o], p[2 * o + 1]);
}

__device__ __forceinline__ uint32_t modelObs(const BindingTable& b, uint32_t i) {
    return (b.spec[4] != 0u) ? i : B_U(b, 9)[i];
}

template <typename R>
__device__ __forceinline__ R resAt(const BindingTable& b, uint32_t i) {
    return (b.spec[0] != 0u) ? R(B_R<float>(b, 70)[i]) : B_R<R>(b, 28)[i];
}

template <typename R>
__device__ __forceinline__ void resPut(const BindingTable& b, uint32_t i, R v) {
    if (b.spec[0] != 0u) B_RW<float>(b, 70)[i] = static_cast<float>(v);
    else B_RW<R>(b, 28)[i] = v;
}

template <int MD>
__device__ __forceinline__ void camCols(const BindingTable& b, uint32_t img,
                                        uint32_t& dof, uint32_t cols[MD]) {
    const uint4 ii = B_U4(b, 3)[img];
    const uint4 gi = B_U4(b, 4)[ii.z];
    #pragma unroll
    for (int i = 0; i < 6; ++i) cols[i] = 6 * ii.x + uint32_t(i);
    uint32_t k = 6;
    if (ii.y != kNoMember) {
        const uint4 mi = B_U4(b, 45)[ii.y];
        for (uint32_t i = 0; i < mi.z; ++i) cols[k + i] = mi.y + i;
        k += mi.z;
    }
    for (uint32_t i = 0; i < gi.z; ++i) cols[k + i] = gi.y + i;
    dof = k + gi.z;
}

template <int MD>
__device__ __forceinline__ void obsCamCols(const BindingTable& b, uint32_t o,
                                           uint32_t& dof, uint32_t& base,
                                           uint32_t cols[MD]) {
    camCols<MD>(b, B_U(b, 1)[o], dof, cols);
    base = B_U(b, 10)[o];
}

template <typename R>
__device__ __forceinline__ bool cgDone(const BindingTable& b) {
    return B_R<R>(b, 38)[kCgConv] > R(0.5);
}

__device__ __forceinline__ bool isFiniteR(float x) { return isfinite(x); }
__device__ __forceinline__ bool isFiniteR(double x) { return isfinite(x); }

}  // namespace sfm_cuda
