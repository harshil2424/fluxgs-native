// CUDA small vector/matrix helpers for Spirula SfM port.
// Replaces src/sfm/shaders/common/linalg.slang.
#pragma once

#include "sfm/cuda/common_real.cuh"

namespace sfm_cuda {

template <typename T>
struct RVec2 {
    T x, y;
};

template <typename T>
struct RVec3 {
    T x, y, z;
};

template <typename T>
__device__ __host__ __forceinline__ RVec2<T> rvec2(T x, T y) {
    return {x, y};
}

template <typename T>
__device__ __host__ __forceinline__ RVec3<T> rvec3(T x, T y, T z) {
    return {x, y, z};
}

template <typename T>
__device__ __host__ __forceinline__ RVec3<T> operator+(RVec3<T> a, RVec3<T> b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
template <typename T>
__device__ __host__ __forceinline__ RVec3<T> operator-(RVec3<T> a, RVec3<T> b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
template <typename T>
__device__ __host__ __forceinline__ RVec3<T> operator*(RVec3<T> a, T s) {
    return {a.x * s, a.y * s, a.z * s};
}
template <typename T>
__device__ __host__ __forceinline__ RVec2<T> operator-(RVec2<T> a, RVec2<T> b) {
    return {a.x - b.x, a.y - b.y};
}

template <typename T>
__device__ __host__ __forceinline__ T dot3(RVec3<T> a, RVec3<T> b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

template <typename T>
__device__ __host__ __forceinline__ RVec3<T> cross3(RVec3<T> a, RVec3<T> b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

template <typename T>
__device__ __host__ __forceinline__ T length3(RVec3<T> a) {
    return r_sqrt(dot3(a, a));
}

template <typename Real>
__device__ __host__ __forceinline__ void inverse3(const Real m[9], Real r[9]) {
    const Real c00 = m[4] * m[8] - m[5] * m[7];
    const Real c01 = m[5] * m[6] - m[3] * m[8];
    const Real c02 = m[3] * m[7] - m[4] * m[6];
    const Real det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    const Real inv_det = Real(1.0) / det;
    r[0] = c00 * inv_det;
    r[1] = (m[2] * m[7] - m[1] * m[8]) * inv_det;
    r[2] = (m[1] * m[5] - m[2] * m[4]) * inv_det;
    r[3] = c01 * inv_det;
    r[4] = (m[0] * m[8] - m[2] * m[6]) * inv_det;
    r[5] = (m[2] * m[3] - m[0] * m[5]) * inv_det;
    r[6] = c02 * inv_det;
    r[7] = (m[1] * m[6] - m[0] * m[7]) * inv_det;
    r[8] = (m[0] * m[4] - m[1] * m[3]) * inv_det;
}

}  // namespace sfm_cuda
