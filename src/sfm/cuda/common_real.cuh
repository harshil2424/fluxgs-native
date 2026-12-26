// CUDA scalar helpers & forward-mode dual numbers for Spirula SfM port.
// Replaces src/sfm/shaders/common/{real,dmath}.slang (float & double; df skipped).
#pragma once

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace sfm_cuda {

__device__ __host__ __forceinline__ float r_sqrt(float x) { return sqrtf(x); }
__device__ __host__ __forceinline__ double r_sqrt(double x) { return sqrt(x); }
__device__ __host__ __forceinline__ float r_exp(float x) { return expf(x); }
__device__ __host__ __forceinline__ double r_exp(double x) { return exp(x); }
__device__ __host__ __forceinline__ float r_log(float x) { return logf(x); }
__device__ __host__ __forceinline__ double r_log(double x) { return log(x); }
__device__ __host__ __forceinline__ float r_sin(float x) { return sinf(x); }
__device__ __host__ __forceinline__ double r_sin(double x) { return sin(x); }
__device__ __host__ __forceinline__ float r_cos(float x) { return cosf(x); }
__device__ __host__ __forceinline__ double r_cos(double x) { return cos(x); }
__device__ __host__ __forceinline__ float r_atan2(float y, float x) { return atan2f(y, x); }
__device__ __host__ __forceinline__ double r_atan2(double y, double x) { return atan2(y, x); }

__device__ __host__ __forceinline__ void r_sincos(float x, float& s, float& c) {
#ifdef __CUDA_ARCH__
    sincosf(x, &s, &c);
#else
    s = std::sin(x);
    c = std::cos(x);
#endif
}
__device__ __host__ __forceinline__ void r_sincos(double x, double& s, double& c) {
#ifdef __CUDA_ARCH__
    sincos(x, &s, &c);
#else
    s = std::sin(x);
    c = std::cos(x);
#endif
}

template <typename Real>
__device__ __forceinline__ void atomicAccum(Real* buf, uint32_t i, Real v) {
    atomicAdd(&buf[i], v);
}

// Forward-mode dual number for exact camera Jacobians (replaces Slang autodiff).
template <typename Real>
struct Dual {
    Real v;
    Real d;

    __device__ __host__ __forceinline__ constexpr Dual() : v(Real(0)), d(Real(0)) {}
    __device__ __host__ __forceinline__ constexpr Dual(Real val) : v(val), d(Real(0)) {}
    __device__ __host__ __forceinline__ constexpr Dual(Real val, Real der) : v(val), d(der) {}
};

template <typename R>
__device__ __host__ __forceinline__ Dual<R> operator+(Dual<R> a, Dual<R> b) {
    return {a.v + b.v, a.d + b.d};
}
template <typename R>
__device__ __host__ __forceinline__ Dual<R> operator-(Dual<R> a, Dual<R> b) {
    return {a.v - b.v, a.d - b.d};
}
template <typename R>
__device__ __host__ __forceinline__ Dual<R> operator-(Dual<R> a) {
    return {-a.v, -a.d};
}
template <typename R>
__device__ __host__ __forceinline__ Dual<R> operator*(Dual<R> a, Dual<R> b) {
    return {a.v * b.v, a.d * b.v + a.v * b.d};
}
template <typename R>
__device__ __host__ __forceinline__ Dual<R> operator/(Dual<R> a, Dual<R> b) {
    const R inv = R(1) / b.v;
    return {a.v * inv, (a.d * b.v - a.v * b.d) * inv * inv};
}
template <typename R>
__device__ __host__ __forceinline__ bool operator<=(Dual<R> a, Dual<R> b) {
    return a.v <= b.v;
}
template <typename R>
__device__ __host__ __forceinline__ bool operator>(Dual<R> a, Dual<R> b) {
    return a.v > b.v;
}
template <typename R>
__device__ __host__ __forceinline__ bool operator<(Dual<R> a, Dual<R> b) {
    return a.v < b.v;
}

template <typename R>
__device__ __host__ __forceinline__ Dual<R> r_sqrt(Dual<R> a) {
    const R s = r_sqrt(a.v);
    return {s, a.d / (R(2) * s)};
}
template <typename R>
__device__ __host__ __forceinline__ Dual<R> r_exp(Dual<R> a) {
    const R e = r_exp(a.v);
    return {e, a.d * e};
}
template <typename R>
__device__ __host__ __forceinline__ Dual<R> r_log(Dual<R> a) {
    return {r_log(a.v), a.d / a.v};
}
template <typename R>
__device__ __host__ __forceinline__ void r_sincos(Dual<R> a, Dual<R>& s, Dual<R>& c) {
    R sv, cv;
    r_sincos(a.v, sv, cv);
    s = {sv, a.d * cv};
    c = {cv, -a.d * sv};
}
template <typename R>
__device__ __host__ __forceinline__ Dual<R> r_atan2(Dual<R> y, Dual<R> x) {
    const R den = y.v * y.v + x.v * x.v;
    return {r_atan2(y.v, x.v), (x.v * y.d - y.v * x.d) / den};
}

}  // namespace sfm_cuda
