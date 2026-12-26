// CUDA camera models for Spirula SfM BA port (all 10 COLMAP/BAL models).
// Replaces src/sfm/shaders/common/camera.slang.
// Templated on scalar T so each model works for float, double, Dual<float>, Dual<double>.
#pragma once

#include "sfm/cuda/common_linalg.cuh"

namespace sfm_cuda {

static constexpr double kSmallAngle2 = 2.220446049250313e-16;

template <typename T>
__device__ __host__ __forceinline__ RVec3<T> angleAxisRotate(RVec3<T> axis, RVec3<T> p) {
    const T t2 = dot3(axis, axis);
    if (t2 <= T(kSmallAngle2)) return p + cross3(axis, p);
    const T theta = r_sqrt(t2);
    const RVec3<T> a = axis * (T(1.0) / (theta + T(1e-15)));
    T st, ct;
    r_sincos(theta, st, ct);
    return p * ct + cross3(a, p) * st + a * (dot3(a, p) * (T(1.0) - ct));
}

template <typename T>
__device__ __host__ __forceinline__ RVec3<T> applyPose(const T pose[6], RVec3<T> p_world) {
    return angleAxisRotate(rvec3(pose[0], pose[1], pose[2]), p_world) +
           rvec3(pose[3], pose[4], pose[5]);
}

// 1. BAL / Snavely (log-focal, -z forward)
struct SnavelyModel {
    static constexpr int kNumIntr = 3;
    static constexpr bool kPeriodicX = false;
    template <typename T>
    __device__ __host__ __forceinline__ static RVec2<T> project(const T v[3], RVec3<T> p) {
        const T xp = -p.x / p.z;
        const T yp = -p.y / p.z;
        const T r2 = xp * xp + yp * yp;
        const T f = r_exp(v[0]) * (T(1.0) + r2 * (v[1] + r2 * v[2]));
        return rvec2(f * xp, f * yp);
    }
};

// 2. BAL / Snavely direct focal (-z forward)
struct SnavelyFModel {
    static constexpr int kNumIntr = 3;
    static constexpr bool kPeriodicX = false;
    template <typename T>
    __device__ __host__ __forceinline__ static RVec2<T> project(const T v[3], RVec3<T> p) {
        const T xp = -p.x / p.z;
        const T yp = -p.y / p.z;
        const T r2 = xp * xp + yp * yp;
        const T fd = v[0] * (T(1.0) + r2 * (v[1] + r2 * v[2]));
        return rvec2(fd * xp, fd * yp);
    }
};

// 3. Pinhole radial (f, k1, k2, cx, cy)
struct PinholeRadialModel {
    static constexpr int kNumIntr = 5;
    static constexpr bool kPeriodicX = false;
    template <typename T>
    __device__ __host__ __forceinline__ static RVec2<T> project(const T v[5], RVec3<T> p) {
        const T xp = p.x / p.z;
        const T yp = p.y / p.z;
        const T r2 = xp * xp + yp * yp;
        const T fd = v[0] * (T(1.0) + r2 * (v[1] + r2 * v[2]));
        return rvec2(fd * xp + v[3], fd * yp + v[4]);
    }
};

// 4. COLMAP SIMPLE_PINHOLE (f, cx, cy)
struct SimplePinholeModel {
    static constexpr int kNumIntr = 3;
    static constexpr bool kPeriodicX = false;
    template <typename T>
    __device__ __host__ __forceinline__ static RVec2<T> project(const T v[3], RVec3<T> p) {
        return rvec2(v[0] * (p.x / p.z) + v[1], v[0] * (p.y / p.z) + v[2]);
    }
};

// 5. COLMAP PINHOLE (fx, fy, cx, cy)
struct PinholeModel {
    static constexpr int kNumIntr = 4;
    static constexpr bool kPeriodicX = false;
    template <typename T>
    __device__ __host__ __forceinline__ static RVec2<T> project(const T v[4], RVec3<T> p) {
        return rvec2(v[0] * (p.x / p.z) + v[2], v[1] * (p.y / p.z) + v[3]);
    }
};

// 6. COLMAP OPENCV (fx, fy, k1, k2, p1, p2, cx, cy)
struct OpenCVModel {
    static constexpr int kNumIntr = 8;
    static constexpr bool kPeriodicX = false;
    template <typename T>
    __device__ __host__ __forceinline__ static RVec2<T> project(const T v[8], RVec3<T> p) {
        const T xp = p.x / p.z;
        const T yp = p.y / p.z;
        const T r2 = xp * xp + yp * yp;
        const T radial = T(1.0) + r2 * (v[2] + r2 * v[3]);
        const T dx = xp * radial + T(2.0) * v[4] * xp * yp + v[5] * (r2 + T(2.0) * xp * xp);
        const T dy = yp * radial + v[4] * (r2 + T(2.0) * yp * yp) + T(2.0) * v[5] * xp * yp;
        return rvec2(v[0] * dx + v[6], v[1] * dy + v[7]);
    }
};

// 7. COLMAP OPENCV_FISHEYE (fx, fy, k1, k2, k3, k4, cx, cy)
struct FisheyeModel {
    static constexpr int kNumIntr = 8;
    static constexpr bool kPeriodicX = false;
    template <typename T>
    __device__ __host__ __forceinline__ static RVec2<T> project(const T v[8], RVec3<T> p) {
        const T r = r_sqrt(p.x * p.x + p.y * p.y + T(1e-24));
        const T theta = r_atan2(r, p.z);
        const T t2 = theta * theta;
        const T thd = theta * (T(1.0) + t2 * (v[2] + t2 * (v[3] + t2 * (v[4] + t2 * v[5]))));
        const T scale = thd / r;
        return rvec2(v[0] * scale * p.x + v[6], v[1] * scale * p.y + v[7]);
    }
};

// 8. COLMAP FULL_OPENCV (fx, fy, k1, k2, p1, p2, k3, k4, k5, k6, cx, cy)
struct FullOpenCVModel {
    static constexpr int kNumIntr = 12;
    static constexpr bool kPeriodicX = false;
    template <typename T>
    __device__ __host__ __forceinline__ static RVec2<T> project(const T v[12], RVec3<T> p) {
        const T xp = p.x / p.z;
        const T yp = p.y / p.z;
        const T r2 = xp * xp + yp * yp;
        const T radial = (T(1.0) + r2 * (v[2] + r2 * (v[3] + r2 * v[6]))) /
                         (T(1.0) + r2 * (v[7] + r2 * (v[8] + r2 * v[9])));
        const T dx = xp * radial + T(2.0) * v[4] * xp * yp + v[5] * (r2 + T(2.0) * xp * xp);
        const T dy = yp * radial + v[4] * (r2 + T(2.0) * yp * yp) + T(2.0) * v[5] * xp * yp;
        return rvec2(v[0] * dx + v[10], v[1] * dy + v[11]);
    }
};

// 9. COLMAP THIN_PRISM_FISHEYE (fx, fy, k1, k2, p1, p2, k3, k4, sx1, sy1, cx, cy)
struct ThinPrismFisheyeModel {
    static constexpr int kNumIntr = 12;
    static constexpr bool kPeriodicX = false;
    template <typename T>
    __device__ __host__ __forceinline__ static RVec2<T> project(const T v[12], RVec3<T> p) {
        const T r = r_sqrt(p.x * p.x + p.y * p.y + T(1e-24));
        const T theta = r_atan2(r, p.z);
        const T s = theta / r;
        const T uf = s * p.x;
        const T vf = s * p.y;
        const T rf2 = theta * theta;
        const T radial = rf2 * (v[2] + rf2 * (v[3] + rf2 * (v[6] + rf2 * v[7])));
        const T du = uf * radial + T(2.0) * v[4] * uf * vf +
                     v[5] * (rf2 + T(2.0) * uf * uf) + v[8] * rf2;
        const T dv = vf * radial + v[4] * (rf2 + T(2.0) * vf * vf) +
                     T(2.0) * v[5] * uf * vf + v[9] * rf2;
        return rvec2(v[0] * (uf + du) + v[10], v[1] * (vf + dv) + v[11]);
    }
};

// 10. COLMAP EQUIRECTANGULAR (w, h)
struct EquirectModel {
    static constexpr int kNumIntr = 2;
    static constexpr bool kPeriodicX = true;
    template <typename T>
    __device__ __host__ __forceinline__ static RVec2<T> project(const T v[2], RVec3<T> p) {
        const T horiz = r_sqrt(p.x * p.x + p.z * p.z + T(1e-24));
        const T theta = r_atan2(p.x, p.z);
        const T phi = r_atan2(-p.y, horiz);
        const T kInv2Pi = T(0.15915494309189535);
        const T kInvPi = T(0.3183098861837907);
        return rvec2((theta * kInv2Pi + T(0.5)) * v[0], (T(0.5) - phi * kInvPi) * v[1]);
    }
};

template <typename Model, typename T>
__device__ __host__ __forceinline__ RVec2<T> projectResidual(
    const T intr[Model::kNumIntr], RVec3<T> p, RVec2<T> obs) {
    RVec2<T> r = Model::project(intr, p) - obs;
    if constexpr (Model::kPeriodicX) {
        const T half = T(0.5) * intr[0];
        if (r.x > half) r.x = r.x - intr[0];
        else if (r.x < -half) r.x = r.x + intr[0];
    }
    return r;
}

template <typename Model, typename T>
__device__ __host__ __forceinline__ RVec2<T> reproject(
    const T pose[6], const T intr[Model::kNumIntr], RVec3<T> X, RVec2<T> obs) {
    return projectResidual<Model>(intr, applyPose(pose, X), obs);
}

template <typename Model, typename T>
__device__ __host__ __forceinline__ RVec2<T> reprojectRig(
    const T pose[6], const T ext[6], const T intr[Model::kNumIntr], RVec3<T> X, RVec2<T> obs) {
    return projectResidual<Model>(intr, applyPose(ext, applyPose(pose, X)), obs);
}

}  // namespace sfm_cuda
