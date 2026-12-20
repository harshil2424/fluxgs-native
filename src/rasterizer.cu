#include "rasterizer.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include <cub/cub.cuh>

namespace fluxgs {
namespace {

// Real spherical harmonic normalization constants (matching standard 3DGS basis order).
constexpr float kC0 = 0.28209479177387814f;
constexpr float kC1 = 0.4886025119029199f;
constexpr float kC2_0 = 1.0925484305920792f;
constexpr float kC2_1 = -1.0925484305920792f;
constexpr float kC2_2 = 0.31539156525252005f;
constexpr float kC2_3 = -1.0925484305920792f;
constexpr float kC2_4 = 0.5462742152960396f;
constexpr float kC3_0 = -0.5900435899266435f;
constexpr float kC3_1 = 2.890611442640554f;
constexpr float kC3_2 = -0.4570457994644658f;
constexpr float kC3_3 = 0.3731763325901154f;
constexpr float kC3_4 = -0.4570457994644658f;
constexpr float kC3_5 = 1.445305721320277f;
constexpr float kC3_6 = -0.5900435899266435f;

constexpr int kThreads = 256;
constexpr int kSSIMRadius = 5; // 11x11 Gaussian window

__device__ __forceinline__ float sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Converts unit quaternion (w, x, y, z) to row-major 3x3 rotation matrix.
__device__ __forceinline__ void quat_to_rot(
    float w, float x, float y, float z,
    float R[9]
) {
    R[0] = 1.0f - 2.0f * (y * y + z * z);
    R[1] = 2.0f * (x * y - w * z);
    R[2] = 2.0f * (x * z + w * y);
    R[3] = 2.0f * (x * y + w * z);
    R[4] = 1.0f - 2.0f * (x * x + z * z);
    R[5] = 2.0f * (y * z - w * x);
    R[6] = 2.0f * (x * z - w * y);
    R[7] = 2.0f * (y * z + w * x);
    R[8] = 1.0f - 2.0f * (x * x + y * y);
}

// Evaluates SH color for a single RGB channel (ch in 0..2).
__device__ __forceinline__ float eval_sh_channel(
    int ch,
    size_t gid,
    size_t cap,
    int active_deg,
    bool has_l23,
    float dc,
    const float* sh_l1,
    const float* sh_l23,
    float x, float y, float z
) {
    float result = kC0 * dc;
    if (active_deg >= 1) {
        const size_t base1 = static_cast<size_t>(ch * 3) * cap + gid;
        result += -kC1 * y * sh_l1[base1 + 0 * cap];
        result +=  kC1 * z * sh_l1[base1 + 1 * cap];
        result += -kC1 * x * sh_l1[base1 + 2 * cap];
    }
    if (active_deg >= 2 && has_l23 && sh_l23) {
        const float xx = x * x, yy = y * y, zz = z * z;
        const float xy = x * y, yz = y * z, xz = x * z;
        const size_t base2 = static_cast<size_t>(ch * 12) * cap + gid;
        result += kC2_0 * xy * sh_l23[base2 + 0 * cap];
        result += kC2_1 * yz * sh_l23[base2 + 1 * cap];
        result += kC2_2 * (2.0f * zz - xx - yy) * sh_l23[base2 + 2 * cap];
        result += kC2_3 * xz * sh_l23[base2 + 3 * cap];
        result += kC2_4 * (xx - yy) * sh_l23[base2 + 4 * cap];
        if (active_deg >= 3) {
            result += kC3_0 * y * (3.0f * xx - yy) * sh_l23[base2 + 5 * cap];
            result += kC3_1 * xy * z * sh_l23[base2 + 6 * cap];
            result += kC3_2 * y * (4.0f * zz - xx - yy) * sh_l23[base2 + 7 * cap];
            result += kC3_3 * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * sh_l23[base2 + 8 * cap];
            result += kC3_4 * x * (4.0f * zz - xx - yy) * sh_l23[base2 + 9 * cap];
            result += kC3_5 * z * (xx - yy) * sh_l23[base2 + 10 * cap];
            result += kC3_6 * x * (xx - 3.0f * yy) * sh_l23[base2 + 11 * cap];
        }
    }
    return result + 0.5f;
}

__device__ __forceinline__ void eval_sh_backward_channel(
    int ch,
    size_t gid,
    size_t cap,
    int active_deg,
    bool has_l23,
    float dL_dcol,
    const float* sh_l1,
    const float* sh_l23,
    float* g_sh_dc,
    float* g_sh_l1,
    float* g_sh_l23,
    float x, float y, float z,
    float& dL_dx, float& dL_dy, float& dL_dz
) {
    g_sh_dc[gid] = kC0 * dL_dcol;
    if (active_deg >= 1) {
        const size_t base1 = static_cast<size_t>(ch * 3) * cap + gid;
        const float c0 = sh_l1[base1 + 0 * cap];
        const float c1 = sh_l1[base1 + 1 * cap];
        const float c2 = sh_l1[base1 + 2 * cap];
        g_sh_l1[base1 + 0 * cap] = -kC1 * y * dL_dcol;
        g_sh_l1[base1 + 1 * cap] =  kC1 * z * dL_dcol;
        g_sh_l1[base1 + 2 * cap] = -kC1 * x * dL_dcol;

        dL_dx += -kC1 * c2 * dL_dcol;
        dL_dy += -kC1 * c0 * dL_dcol;
        dL_dz +=  kC1 * c1 * dL_dcol;
    }
    if (active_deg >= 2 && has_l23 && sh_l23 && g_sh_l23) {
        const float xx = x * x, yy = y * y, zz = z * z;
        const float xy = x * y, yz = y * z, xz = x * z;
        const size_t base2 = static_cast<size_t>(ch * 12) * cap + gid;

        const float b4 = kC2_0 * xy;
        const float b5 = kC2_1 * yz;
        const float b6 = kC2_2 * (2.0f * zz - xx - yy);
        const float b7 = kC2_3 * xz;
        const float b8 = kC2_4 * (xx - yy);

        g_sh_l23[base2 + 0 * cap] = b4 * dL_dcol;
        g_sh_l23[base2 + 1 * cap] = b5 * dL_dcol;
        g_sh_l23[base2 + 2 * cap] = b6 * dL_dcol;
        g_sh_l23[base2 + 3 * cap] = b7 * dL_dcol;
        g_sh_l23[base2 + 4 * cap] = b8 * dL_dcol;

        const float c4 = sh_l23[base2 + 0 * cap];
        const float c5 = sh_l23[base2 + 1 * cap];
        const float c6 = sh_l23[base2 + 2 * cap];
        const float c7 = sh_l23[base2 + 3 * cap];
        const float c8 = sh_l23[base2 + 4 * cap];

        dL_dx += dL_dcol * (kC2_0 * y * c4 - 2.0f * kC2_2 * x * c6 + kC2_3 * z * c7 + 2.0f * kC2_4 * x * c8);
        dL_dy += dL_dcol * (kC2_0 * x * c4 + kC2_1 * z * c5 - 2.0f * kC2_2 * y * c6 - 2.0f * kC2_4 * y * c8);
        dL_dz += dL_dcol * (kC2_1 * y * c5 + 4.0f * kC2_2 * z * c6 + kC2_3 * x * c7);

        if (active_deg >= 3) {
            const float b9  = kC3_0 * y * (3.0f * xx - yy);
            const float b10 = kC3_1 * xy * z;
            const float b11 = kC3_2 * y * (4.0f * zz - xx - yy);
            const float b12 = kC3_3 * z * (2.0f * zz - 3.0f * xx - 3.0f * yy);
            const float b13 = kC3_4 * x * (4.0f * zz - xx - yy);
            const float b14 = kC3_5 * z * (xx - yy);
            const float b15 = kC3_6 * x * (xx - 3.0f * yy);

            g_sh_l23[base2 + 5 * cap]  = b9  * dL_dcol;
            g_sh_l23[base2 + 6 * cap]  = b10 * dL_dcol;
            g_sh_l23[base2 + 7 * cap]  = b11 * dL_dcol;
            g_sh_l23[base2 + 8 * cap]  = b12 * dL_dcol;
            g_sh_l23[base2 + 9 * cap]  = b13 * dL_dcol;
            g_sh_l23[base2 + 10 * cap] = b14 * dL_dcol;
            g_sh_l23[base2 + 11 * cap] = b15 * dL_dcol;

            const float c9  = sh_l23[base2 + 5 * cap];
            const float c10 = sh_l23[base2 + 6 * cap];
            const float c11 = sh_l23[base2 + 7 * cap];
            const float c12 = sh_l23[base2 + 8 * cap];
            const float c13 = sh_l23[base2 + 9 * cap];
            const float c14 = sh_l23[base2 + 10 * cap];
            const float c15 = sh_l23[base2 + 11 * cap];

            dL_dx += dL_dcol * (
                6.0f * kC3_0 * xy * c9 +
                kC3_1 * yz * c10 -
                2.0f * kC3_2 * xy * c11 -
                6.0f * kC3_3 * xz * c12 +
                kC3_4 * (4.0f * zz - 3.0f * xx - yy) * c13 +
                2.0f * kC3_5 * xz * c14 +
                kC3_6 * (3.0f * xx - 3.0f * yy) * c15
            );
            dL_dy += dL_dcol * (
                kC3_0 * (3.0f * xx - 3.0f * yy) * c9 +
                kC3_1 * xz * c10 +
                kC3_2 * (4.0f * zz - xx - 3.0f * yy) * c11 -
                6.0f * kC3_3 * yz * c12 -
                2.0f * kC3_4 * xy * c13 -
                2.0f * kC3_5 * yz * c14 -
                6.0f * kC3_6 * xy * c15
            );
            dL_dz += dL_dcol * (
                kC3_1 * xy * c10 +
                8.0f * kC3_2 * yz * c11 +
                kC3_3 * (6.0f * zz - 3.0f * xx - 3.0f * yy) * c12 +
                8.0f * kC3_4 * xz * c13 +
                kC3_5 * (xx - yy) * c14
            );
        }
    }
}

__global__ void unpack_gt_rgb_kernel(
    const uint8_t* __restrict__ src_hwc,
    float* __restrict__ dst_chw,
    int num_pixels
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_pixels) return;
    constexpr float inv255 = 1.0f / 255.0f;
    dst_chw[idx]                  = src_hwc[idx * 3 + 0] * inv255;
    dst_chw[num_pixels + idx]     = src_hwc[idx * 3 + 1] * inv255;
    dst_chw[2 * num_pixels + idx] = src_hwc[idx * 3 + 2] * inv255;
}

__global__ void preprocess_forward_kernel(
    GaussianDeviceView g,
    CameraView cam,
    int grid_x,
    int grid_y,
    float* __restrict__ proj_x,
    float* __restrict__ proj_y,
    float* __restrict__ depths,
    float* __restrict__ conic_x,
    float* __restrict__ conic_y,
    float* __restrict__ conic_z,
    float* __restrict__ rgb_r,
    float* __restrict__ rgb_g,
    float* __restrict__ rgb_b,
    uint8_t* __restrict__ clamped_r,
    uint8_t* __restrict__ clamped_g,
    uint8_t* __restrict__ clamped_b,
    float* __restrict__ opac_act,
    int32_t* __restrict__ radii,
    uint32_t* __restrict__ tiles_touched
) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= g.count) return;

    radii[gid] = 0;
    tiles_touched[gid] = 0;

    const float px = g.pos_x[gid];
    const float py = g.pos_y[gid];
    const float pz = g.pos_z[gid];

    // Transform to camera space: p_cam = R * p_world + t.
    const float cx = cam.R[0] * px + cam.R[1] * py + cam.R[2] * pz + cam.t[0];
    const float cy = cam.R[3] * px + cam.R[4] * py + cam.R[5] * pz + cam.t[1];
    const float cz = cam.R[6] * px + cam.R[7] * py + cam.R[8] * pz + cam.t[2];

    if (cz <= 0.2f || !isfinite(cx) || !isfinite(cy) || !isfinite(cz)) {
        return;
    }

    const float inv_z = 1.0f / cz;
    const float sx = expf(fminf(fmaxf(g.scale_x[gid], -12.0f), 6.0f));
    const float sy = expf(fminf(fmaxf(g.scale_y[gid], -12.0f), 6.0f));
    const float sz = expf(fminf(fmaxf(g.scale_z[gid], -12.0f), 6.0f));

    // Normalize quaternion.
    float qw = g.rot_w[gid], qx = g.rot_x[gid], qy = g.rot_y[gid], qz = g.rot_z[gid];
    const float qnorm = rsqrtf(fmaxf(qw * qw + qx * qx + qy * qy + qz * qz, 1e-12f));
    qw *= qnorm; qx *= qnorm; qy *= qnorm; qz *= qnorm;

    float Rq[9];
    quat_to_rot(qw, qx, qy, qz, Rq);

    // M = Rq * diag(sx, sy, sz), Sigma3D = M * M^T (symmetric).
    const float m00 = Rq[0] * sx, m01 = Rq[1] * sy, m02 = Rq[2] * sz;
    const float m10 = Rq[3] * sx, m11 = Rq[4] * sy, m12 = Rq[5] * sz;
    const float m20 = Rq[6] * sx, m21 = Rq[7] * sy, m22 = Rq[8] * sz;

    const float s00 = m00 * m00 + m01 * m01 + m02 * m02;
    const float s01 = m00 * m10 + m01 * m11 + m02 * m12;
    const float s02 = m00 * m20 + m01 * m21 + m02 * m22;
    const float s11 = m10 * m10 + m11 * m11 + m12 * m12;
    const float s12 = m10 * m20 + m11 * m21 + m12 * m22;
    const float s22 = m20 * m20 + m21 * m21 + m22 * m22;

    // Clamped EWA Jacobian J (2x3).
    const float limx = 1.3f * cam.tan_fovx;
    const float limy = 1.3f * cam.tan_fovy;
    const float tx = fminf(limx, fmaxf(-limx, cx * inv_z)) * cz;
    const float ty = fminf(limy, fmaxf(-limy, cy * inv_z)) * cz;

    const float inv_z2 = inv_z * inv_z;
    const float j00 = cam.fx * inv_z;
    const float j02 = -cam.fx * tx * inv_z2;
    const float j11 = cam.fy * inv_z;
    const float j12 = -cam.fy * ty * inv_z2;

    // T = J * cam.R (2x3)
    const float t00 = j00 * cam.R[0] + j02 * cam.R[6];
    const float t01 = j00 * cam.R[1] + j02 * cam.R[7];
    const float t02 = j00 * cam.R[2] + j02 * cam.R[8];
    const float t10 = j11 * cam.R[3] + j12 * cam.R[6];
    const float t11 = j11 * cam.R[4] + j12 * cam.R[7];
    const float t12 = j11 * cam.R[5] + j12 * cam.R[8];

    // tmp = T * Sigma3D (2x3)
    const float u00 = t00 * s00 + t01 * s01 + t02 * s02;
    const float u01 = t00 * s01 + t01 * s11 + t02 * s12;
    const float u02 = t00 * s02 + t01 * s12 + t02 * s22;
    const float u10 = t10 * s00 + t11 * s01 + t12 * s02;
    const float u11 = t10 * s01 + t11 * s11 + t12 * s12;
    const float u12 = t10 * s02 + t11 * s12 + t12 * s22;

    // cov2d = T * Sigma3D * T^T + 0.3 * I (low-pass filter for anti-aliasing).
    const float a = u00 * t00 + u01 * t01 + u02 * t02 + 0.3f;
    const float b = u00 * t10 + u01 * t11 + u02 * t12;
    const float c = u10 * t10 + u11 * t11 + u12 * t12 + 0.3f;

    const float det = a * c - b * b;
    if (det <= 1e-12f || !isfinite(det)) return;
    const float inv_det = 1.0f / det;

    // Screen-space radius from max eigenvalue (3 sigma).
    const float mid = 0.5f * (a + c);
    const float disc = sqrtf(fmaxf(0.1f, mid * mid - det));
    const float lambda_max = fmaxf(mid + disc, 0.1f);
    const int32_t rad = static_cast<int32_t>(ceilf(3.0f * sqrtf(lambda_max)));
    if (rad <= 0) return;

    const float u = cam.fx * cx * inv_z + cam.cx;
    const float v = cam.fy * cy * inv_z + cam.cy;

    const int min_x = max(0, min(grid_x, static_cast<int>(floorf((u - rad) / static_cast<float>(kTileX)))));
    const int max_x = max(0, min(grid_x, static_cast<int>(floorf((u + rad + kTileX - 1) / static_cast<float>(kTileX)))));
    const int min_y = max(0, min(grid_y, static_cast<int>(floorf((v - rad) / static_cast<float>(kTileY)))));
    const int max_y = max(0, min(grid_y, static_cast<int>(floorf((v + rad + kTileY - 1) / static_cast<float>(kTileY)))));
    const int touched = (max_x - min_x) * (max_y - min_y);
    if (touched <= 0) return;

    // View direction (camera -> Gaussian) normalized.
    const float vx = px - cam.cam_pos[0];
    const float vy = py - cam.cam_pos[1];
    const float vz = pz - cam.cam_pos[2];
    const float vinv = rsqrtf(fmaxf(vx * vx + vy * vy + vz * vz, 1e-12f));
    const float dx = vx * vinv, dy = vy * vinv, dz = vz * vinv;

    const float r = eval_sh_channel(0, gid, g.capacity, g.active_sh_degree, g.has_sh_l23,
                                    g.sh_dc_r[gid], g.sh_l1, g.sh_l23, dx, dy, dz);
    const float gr = eval_sh_channel(1, gid, g.capacity, g.active_sh_degree, g.has_sh_l23,
                                     g.sh_dc_g[gid], g.sh_l1, g.sh_l23, dx, dy, dz);
    const float bl = eval_sh_channel(2, gid, g.capacity, g.active_sh_degree, g.has_sh_l23,
                                     g.sh_dc_b[gid], g.sh_l1, g.sh_l23, dx, dy, dz);

    clamped_r[gid] = (r < 0.0f) ? 1 : 0;
    clamped_g[gid] = (gr < 0.0f) ? 1 : 0;
    clamped_b[gid] = (bl < 0.0f) ? 1 : 0;
    rgb_r[gid] = fmaxf(r, 0.0f);
    rgb_g[gid] = fmaxf(gr, 0.0f);
    rgb_b[gid] = fmaxf(bl, 0.0f);

    proj_x[gid] = u;
    proj_y[gid] = v;
    depths[gid] = cz;
    conic_x[gid] =  c * inv_det;
    conic_y[gid] = -b * inv_det;
    conic_z[gid] =  a * inv_det;
    opac_act[gid] = sigmoidf(g.opacity[gid]);
    radii[gid] = rad;
    tiles_touched[gid] = static_cast<uint32_t>(touched);

    if (rad > static_cast<int32_t>(g.max_radii2d[gid])) {
        g.max_radii2d[gid] = static_cast<float>(rad);
    }
}

__global__ void duplicate_with_keys_kernel(
    size_t count,
    int grid_x,
    int grid_y,
    const float* __restrict__ proj_x,
    const float* __restrict__ proj_y,
    const float* __restrict__ depths,
    const int32_t* __restrict__ radii,
    const uint32_t* __restrict__ point_offsets,
    uint64_t* __restrict__ keys_unsorted,
    uint32_t* __restrict__ vals_unsorted
) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= count) return;
    const int32_t rad = radii[gid];
    if (rad <= 0) return;

    const float u = proj_x[gid];
    const float v = proj_y[gid];
    const int min_x = max(0, min(grid_x, static_cast<int>(floorf((u - rad) / static_cast<float>(kTileX)))));
    const int max_x = max(0, min(grid_x, static_cast<int>(floorf((u + rad + kTileX - 1) / static_cast<float>(kTileX)))));
    const int min_y = max(0, min(grid_y, static_cast<int>(floorf((v - rad) / static_cast<float>(kTileY)))));
    const int max_y = max(0, min(grid_y, static_cast<int>(floorf((v + rad + kTileY - 1) / static_cast<float>(kTileY)))));

    uint32_t off = (gid == 0) ? 0u : point_offsets[gid - 1];
    const uint32_t depth_bits = __float_as_uint(depths[gid]);
    for (int y = min_y; y < max_y; ++y) {
        for (int x = min_x; x < max_x; ++x) {
            const uint64_t tile_id = static_cast<uint64_t>(y * grid_x + x);
            keys_unsorted[off] = (tile_id << 32) | static_cast<uint64_t>(depth_bits);
            vals_unsorted[off] = static_cast<uint32_t>(gid);
            ++off;
        }
    }
}

__global__ void identify_tile_ranges_kernel(
    uint32_t num_rendered,
    const uint64_t* __restrict__ keys_sorted,
    uint2* __restrict__ tile_ranges
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_rendered) return;
    const uint32_t cur_tile = static_cast<uint32_t>(keys_sorted[idx] >> 32);
    if (idx == 0) {
        tile_ranges[cur_tile].x = 0;
    } else {
        const uint32_t prev_tile = static_cast<uint32_t>(keys_sorted[idx - 1] >> 32);
        if (cur_tile != prev_tile) {
            tile_ranges[prev_tile].y = idx;
            tile_ranges[cur_tile].x = idx;
        }
    }
    if (idx == num_rendered - 1) {
        tile_ranges[cur_tile].y = num_rendered;
    }
}

__global__ void render_forward_kernel(
    int width,
    int height,
    int grid_x,
    float bg_r, float bg_g, float bg_b,
    const uint2* __restrict__ tile_ranges,
    const uint32_t* __restrict__ vals_sorted,
    const float* __restrict__ proj_x,
    const float* __restrict__ proj_y,
    const float* __restrict__ conic_x,
    const float* __restrict__ conic_y,
    const float* __restrict__ conic_z,
    const float* __restrict__ opac_act,
    const float* __restrict__ rgb_r,
    const float* __restrict__ rgb_g,
    const float* __restrict__ rgb_b,
    float* __restrict__ out_rgb,
    float* __restrict__ final_T,
    uint32_t* __restrict__ n_contrib
) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * kTileX + tx;
    const int px = blockIdx.x * kTileX + tx;
    const int py = blockIdx.y * kTileY + ty;
    const bool inside = (px < width && py < height);
    const int num_pixels = width * height;
    const int pix_id = py * width + px;

    const float fx = static_cast<float>(px);
    const float fy = static_cast<float>(py);

    const uint2 range = tile_ranges[blockIdx.y * grid_x + blockIdx.x];
    const uint32_t rounds = (range.y > range.x) ? ((range.y - range.x + kThreads - 1) / kThreads) : 0;
    uint32_t to_do = range.y - range.x;

    __shared__ float3 s_xy_op[kThreads];
    __shared__ float3 s_conic[kThreads];
    __shared__ float3 s_rgb[kThreads];

    float T = 1.0f;
    float acc_r = 0.0f, acc_g = 0.0f, acc_b = 0.0f;
    uint32_t contributor = 0;
    uint32_t last_contributor = 0;
    bool done = !inside;

    for (uint32_t r = 0; r < rounds; ++r, to_do -= kThreads) {
        const uint32_t num_done = __syncthreads_count(done);
        if (num_done == kThreads) break;

        const uint32_t progress = r * kThreads + tid;
        if (range.x + progress < range.y) {
            const uint32_t gid = vals_sorted[range.x + progress];
            s_xy_op[tid] = make_float3(proj_x[gid], proj_y[gid], opac_act[gid]);
            s_conic[tid] = make_float3(conic_x[gid], conic_y[gid], conic_z[gid]);
            s_rgb[tid] = make_float3(rgb_r[gid], rgb_g[gid], rgb_b[gid]);
        }
        __syncthreads();

        const uint32_t batch_end = min(static_cast<uint32_t>(kThreads), to_do);
        if (!done) {
            for (uint32_t j = 0; j < batch_end; ++j) {
                ++contributor;
                const float3 xy_op = s_xy_op[j];
                const float3 con = s_conic[j];
                const float dx = xy_op.x - fx;
                const float dy = xy_op.y - fy;
                const float power = -0.5f * (con.x * dx * dx + con.z * dy * dy) - con.y * dx * dy;
                if (power > 0.0f) continue;

                const float alpha = fminf(0.99f, xy_op.z * expf(power));
                if (alpha < (1.0f / 255.0f)) continue;

                const float test_T = T * (1.0f - alpha);
                if (test_T < 0.0001f) {
                    done = true;
                    break;
                }

                const float3 col = s_rgb[j];
                const float w = alpha * T;
                acc_r += col.x * w;
                acc_g += col.y * w;
                acc_b += col.z * w;
                T = test_T;
                last_contributor = contributor;
            }
        }
    }

    if (inside) {
        final_T[pix_id] = T;
        n_contrib[pix_id] = last_contributor;
        out_rgb[pix_id]                  = acc_r + T * bg_r;
        out_rgb[num_pixels + pix_id]     = acc_g + T * bg_g;
        out_rgb[2 * num_pixels + pix_id] = acc_b + T * bg_b;
    }
}

// 11x11 normalized separable Gaussian weight (sigma = 1.5).
__device__ __constant__ float kGauss11[11] = {
    0.00102838f, 0.00759876f, 0.03600077f, 0.10936069f, 0.21300554f,
    0.26601172f,
    0.21300554f, 0.10936069f, 0.03600077f, 0.00759876f, 0.00102838f
};

__global__ void l1_ssim_forward_kernel(
    int width,
    int height,
    float lambda_dssim,
    const float* __restrict__ pred,
    const float* __restrict__ target,
    float* __restrict__ dL_dpred,
    float* __restrict__ dL_dmu,
    float* __restrict__ dL_dsig2,
    float* __restrict__ dL_dsigxy,
    double* __restrict__ loss_accum
) {
    const int px = blockIdx.x * blockDim.x + threadIdx.x;
    const int py = blockIdx.y * blockDim.y + threadIdx.y;
    const int num_pixels = width * height;
    const float inv_n = 1.0f / static_cast<float>(3 * num_pixels);
    const float c1 = 0.01f * 0.01f;
    const float c2 = 0.03f * 0.03f;

    constexpr int kTilePad = 16 + 2 * kSSIMRadius; // 26
    __shared__ float s_x[kTilePad][kTilePad];
    __shared__ float s_y[kTilePad][kTilePad];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 16 + tx;
    const int base_x = blockIdx.x * 16 - kSSIMRadius;
    const int base_y = blockIdx.y * 16 - kSSIMRadius;

    double local_l1 = 0.0;
    double local_ssim = 0.0;
    double local_mse = 0.0;

    for (int ch = 0; ch < 3; ++ch) {
        const float* p_ch = pred + ch * num_pixels;
        const float* t_ch = target + ch * num_pixels;

        for (int idx = tid; idx < kTilePad * kTilePad; idx += 256) {
            const int sy = idx / kTilePad;
            const int sx = idx % kTilePad;
            const int gx = max(0, min(width - 1, base_x + sx));
            const int gy = max(0, min(height - 1, base_y + sy));
            s_x[sy][sx] = p_ch[gy * width + gx];
            s_y[sy][sx] = t_ch[gy * width + gx];
        }
        __syncthreads();

        if (px < width && py < height) {
            const int pix = ch * num_pixels + py * width + px;
            const float x0 = s_x[ty + kSSIMRadius][tx + kSSIMRadius];
            const float y0 = s_y[ty + kSSIMRadius][tx + kSSIMRadius];
            const float diff = x0 - y0;
            local_l1 += fabs(static_cast<double>(diff));
            local_mse += static_cast<double>(diff * diff);

            // L1 gradient (subgradient 0 at diff == 0).
            const float sign = (diff > 0.0f) ? 1.0f : ((diff < 0.0f) ? -1.0f : 0.0f);
            dL_dpred[pix] = (1.0f - lambda_dssim) * sign * inv_n;

            float mu_x = 0.0f, mu_y = 0.0f;
            float e_x2 = 0.0f, e_y2 = 0.0f, e_xy = 0.0f;
            for (int dy = -kSSIMRadius; dy <= kSSIMRadius; ++dy) {
                const float wy = kGauss11[dy + kSSIMRadius];
                for (int dx = -kSSIMRadius; dx <= kSSIMRadius; ++dx) {
                    const float w = wy * kGauss11[dx + kSSIMRadius];
                    const float vx = s_x[ty + kSSIMRadius + dy][tx + kSSIMRadius + dx];
                    const float vy = s_y[ty + kSSIMRadius + dy][tx + kSSIMRadius + dx];
                    mu_x += w * vx;
                    mu_y += w * vy;
                    e_x2 += w * vx * vx;
                    e_y2 += w * vy * vy;
                    e_xy += w * vx * vy;
                }
            }

            const float sig_x2 = fmaxf(0.0f, e_x2 - mu_x * mu_x);
            const float sig_y2 = fmaxf(0.0f, e_y2 - mu_y * mu_y);
            const float sig_xy = e_xy - mu_x * mu_y;

            const float A = 2.0f * mu_x * mu_y + c1;
            const float B = 2.0f * sig_xy + c2;
            const float C = mu_x * mu_x + mu_y * mu_y + c1;
            const float D = sig_x2 + sig_y2 + c2;
            const float CD = C * D;
            const float ssim_val = (A * B) / CD;
            local_ssim += static_cast<double>(ssim_val);

            // d(loss)/d(ssim) = -lambda_dssim * inv_n
            const float g = -lambda_dssim * inv_n;
            const float dssim_dA = B / CD;
            const float dssim_dB = A / CD;
            const float dssim_dC = -(A * B) / (C * CD);
            const float dssim_dD = -(A * B) / (D * CD);

            const float dL_dmux_local = g * (2.0f * mu_y * dssim_dA + 2.0f * mu_x * dssim_dC);
            const float dL_dsigx2_local = g * dssim_dD;
            const float dL_dsigxy_local = g * 2.0f * dssim_dB;

            // Chain from central moments (sig_x2 = E[x^2] - mu_x^2, sig_xy = E[xy] - mu_x*mu_y).
            dL_dmu[pix] = dL_dmux_local - 2.0f * mu_x * dL_dsigx2_local - mu_y * dL_dsigxy_local;
            dL_dsig2[pix] = dL_dsigx2_local;
            dL_dsigxy[pix] = dL_dsigxy_local;
        }
        __syncthreads();
    }

    // Block-level reduction for scalar logging metrics.
    __shared__ double s_l1[256];
    __shared__ double s_ssim[256];
    __shared__ double s_mse[256];
    s_l1[tid] = local_l1;
    s_ssim[tid] = local_ssim;
    s_mse[tid] = local_mse;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_l1[tid] += s_l1[tid + stride];
            s_ssim[tid] += s_ssim[tid + stride];
            s_mse[tid] += s_mse[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(&loss_accum[0], s_l1[0]);
        atomicAdd(&loss_accum[1], s_ssim[0]);
        atomicAdd(&loss_accum[2], s_mse[0]);
    }
}

__global__ void ssim_backward_kernel(
    int width,
    int height,
    const float* __restrict__ pred,
    const float* __restrict__ target,
    const float* __restrict__ dL_dmu,
    const float* __restrict__ dL_dsig2,
    const float* __restrict__ dL_dsigxy,
    float* __restrict__ dL_dpred
) {
    const int px = blockIdx.x * blockDim.x + threadIdx.x;
    const int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= width || py >= height) return;
    const int num_pixels = width * height;

    for (int ch = 0; ch < 3; ++ch) {
        const int off = ch * num_pixels;
        const int pix = off + py * width + px;
        const float x = pred[pix];
        const float y = target[pix];

        float sum_mu = 0.0f;
        float sum_s2 = 0.0f;
        float sum_sxy = 0.0f;
        for (int dy = -kSSIMRadius; dy <= kSSIMRadius; ++dy) {
            const int yy = max(0, min(height - 1, py + dy));
            const float wy = kGauss11[dy + kSSIMRadius];
            for (int dx = -kSSIMRadius; dx <= kSSIMRadius; ++dx) {
                const int xx = max(0, min(width - 1, px + dx));
                const float w = wy * kGauss11[dx + kSSIMRadius];
                const int q = off + yy * width + xx;
                sum_mu += w * dL_dmu[q];
                sum_s2 += w * dL_dsig2[q];
                sum_sxy += w * dL_dsigxy[q];
            }
        }
        dL_dpred[pix] += sum_mu + 2.0f * x * sum_s2 + y * sum_sxy;
    }
}

__global__ void render_backward_kernel(
    int width,
    int height,
    int grid_x,
    float bg_r, float bg_g, float bg_b,
    const uint2* __restrict__ tile_ranges,
    const uint32_t* __restrict__ vals_sorted,
    const float* __restrict__ proj_x,
    const float* __restrict__ proj_y,
    const float* __restrict__ conic_x,
    const float* __restrict__ conic_y,
    const float* __restrict__ conic_z,
    const float* __restrict__ opac_act,
    const float* __restrict__ rgb_r,
    const float* __restrict__ rgb_g,
    const float* __restrict__ rgb_b,
    const float* __restrict__ final_T,
    const uint32_t* __restrict__ n_contrib,
    const float* __restrict__ dL_drgb,
    float* __restrict__ dL_dxy_x,
    float* __restrict__ dL_dxy_y,
    float* __restrict__ dL_dconic_x,
    float* __restrict__ dL_dconic_y,
    float* __restrict__ dL_dconic_z,
    float* __restrict__ dL_drgb_r,
    float* __restrict__ dL_drgb_g,
    float* __restrict__ dL_drgb_b,
    float* __restrict__ dL_dopac_act
) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * kTileX + tx;
    const int px = blockIdx.x * kTileX + tx;
    const int py = blockIdx.y * kTileY + ty;
    const bool inside = (px < width && py < height);
    const int num_pixels = width * height;
    const int pix_id = py * width + px;

    const float fx = static_cast<float>(px);
    const float fy = static_cast<float>(py);

    const uint2 range = tile_ranges[blockIdx.y * grid_x + blockIdx.x];
    const uint32_t rounds = (range.y > range.x) ? ((range.y - range.x + kThreads - 1) / kThreads) : 0;
    uint32_t to_do = range.y - range.x;

    __shared__ uint32_t s_id[kThreads];
    __shared__ float3 s_xy_op[kThreads];
    __shared__ float3 s_conic[kThreads];
    __shared__ float3 s_rgb[kThreads];

    float T_final = inside ? final_T[pix_id] : 0.0f;
    float T = T_final;
    uint32_t contributor = to_do;
    const uint32_t last_contributor = inside ? n_contrib[pix_id] : 0u;
    const float dL_dr = inside ? dL_drgb[pix_id] : 0.0f;
    const float dL_dg = inside ? dL_drgb[num_pixels + pix_id] : 0.0f;
    const float dL_db = inside ? dL_drgb[2 * num_pixels + pix_id] : 0.0f;
    const float dL_dT_bg = dL_dr * bg_r + dL_dg * bg_g + dL_db * bg_b;

    float accum_rec_r = 0.0f, accum_rec_g = 0.0f, accum_rec_b = 0.0f;
    float last_alpha = 0.0f;
    float last_r = 0.0f, last_g = 0.0f, last_b = 0.0f;

    bool done = !inside;

    for (uint32_t r = 0; r < rounds; ++r, to_do -= kThreads) {
        __syncthreads();
        const uint32_t progress = r * kThreads + tid;
        if (range.x + progress < range.y) {
            const uint32_t idx = range.y - 1 - progress;
            const uint32_t gid = vals_sorted[idx];
            s_id[tid] = gid;
            s_xy_op[tid] = make_float3(proj_x[gid], proj_y[gid], opac_act[gid]);
            s_conic[tid] = make_float3(conic_x[gid], conic_y[gid], conic_z[gid]);
            s_rgb[tid] = make_float3(rgb_r[gid], rgb_g[gid], rgb_b[gid]);
        }
        __syncthreads();

        const uint32_t batch_end = min(static_cast<uint32_t>(kThreads), to_do);
        if (!done) {
            for (uint32_t j = 0; j < batch_end; ++j) {
                --contributor;
                if (contributor >= last_contributor) continue;

                const float3 xy_op = s_xy_op[j];
                const float3 con = s_conic[j];
                const float dx = xy_op.x - fx;
                const float dy = xy_op.y - fy;
                const float power = -0.5f * (con.x * dx * dx + con.z * dy * dy) - con.y * dx * dy;
                if (power > 0.0f) continue;

                const float G = expf(power);
                const float alpha = fminf(0.99f, xy_op.z * G);
                if (alpha < (1.0f / 255.0f)) continue;

                T = T / (1.0f - alpha);
                const float dch_dcolor = alpha * T;
                const uint32_t gid = s_id[j];

                atomicAdd(&dL_drgb_r[gid], dch_dcolor * dL_dr);
                atomicAdd(&dL_drgb_g[gid], dch_dcolor * dL_dg);
                atomicAdd(&dL_drgb_b[gid], dch_dcolor * dL_db);

                // Standard exact back-to-front alpha gradient recurrence.
                accum_rec_r = last_alpha * last_r + (1.0f - last_alpha) * accum_rec_r;
                accum_rec_g = last_alpha * last_g + (1.0f - last_alpha) * accum_rec_g;
                accum_rec_b = last_alpha * last_b + (1.0f - last_alpha) * accum_rec_b;

                const float3 col = s_rgb[j];
                last_alpha = alpha;
                last_r = col.x; last_g = col.y; last_b = col.z;

                float dL_dalpha = (col.x - accum_rec_r) * dL_dr +
                                  (col.y - accum_rec_g) * dL_dg +
                                  (col.z - accum_rec_b) * dL_db;
                dL_dalpha *= T;
                // Background contribution: d(T_final * bg)/d(alpha) = -T_final / (1 - alpha) * bg.
                dL_dalpha += (-T_final / (1.0f - alpha)) * dL_dT_bg;

                const float dL_dG = (xy_op.z * G <= 0.99f) ? (dL_dalpha * xy_op.z) : 0.0f;
                const float dL_dpower = dL_dG * G;

                atomicAdd(&dL_dopac_act[gid], (xy_op.z * G <= 0.99f) ? (dL_dalpha * G) : 0.0f);

                const float dL_ddx = dL_dpower * (-con.x * dx - con.y * dy);
                const float dL_ddy = dL_dpower * (-con.z * dy - con.y * dx);
                atomicAdd(&dL_dxy_x[gid], dL_ddx);
                atomicAdd(&dL_dxy_y[gid], dL_ddy);

                atomicAdd(&dL_dconic_x[gid], -0.5f * dL_dpower * dx * dx);
                atomicAdd(&dL_dconic_y[gid], -1.0f * dL_dpower * dx * dy);
                atomicAdd(&dL_dconic_z[gid], -0.5f * dL_dpower * dy * dy);
            }
        }
    }
}

__global__ void preprocess_backward_kernel(
    GaussianDeviceView g,
    CameraView cam,
    const int32_t* __restrict__ radii,
    const uint8_t* __restrict__ clamped_r,
    const uint8_t* __restrict__ clamped_g,
    const uint8_t* __restrict__ clamped_b,
    const float* __restrict__ opac_act,
    const float* __restrict__ dL_dxy_x,
    const float* __restrict__ dL_dxy_y,
    const float* __restrict__ dL_dconic_x,
    const float* __restrict__ dL_dconic_y,
    const float* __restrict__ dL_dconic_z,
    const float* __restrict__ dL_drgb_r,
    const float* __restrict__ dL_drgb_g,
    const float* __restrict__ dL_drgb_b,
    const float* __restrict__ dL_dopac_act
) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= g.count) return;
    if (radii[gid] <= 0) return;

    const float px = g.pos_x[gid];
    const float py = g.pos_y[gid];
    const float pz = g.pos_z[gid];

    const float cx = cam.R[0] * px + cam.R[1] * py + cam.R[2] * pz + cam.t[0];
    const float cy = cam.R[3] * px + cam.R[4] * py + cam.R[5] * pz + cam.t[1];
    const float cz = cam.R[6] * px + cam.R[7] * py + cam.R[8] * pz + cam.t[2];
    const float inv_z = 1.0f / cz;
    const float inv_z2 = inv_z * inv_z;

    // 1) Opacity gradient (sigmoid derivative).
    const float op = opac_act[gid];
    g.g_opacity[gid] = dL_dopac_act[gid] * op * (1.0f - op);

    // 2) SH backward + view-direction gradient wrt world pos.
    const float dcol_r = clamped_r[gid] ? 0.0f : dL_drgb_r[gid];
    const float dcol_g = clamped_g[gid] ? 0.0f : dL_drgb_g[gid];
    const float dcol_b = clamped_b[gid] ? 0.0f : dL_drgb_b[gid];

    const float vx = px - cam.cam_pos[0];
    const float vy = py - cam.cam_pos[1];
    const float vz = pz - cam.cam_pos[2];
    const float vlen2 = fmaxf(vx * vx + vy * vy + vz * vz, 1e-12f);
    const float vinv = rsqrtf(vlen2);
    const float dx = vx * vinv, dy = vy * vinv, dz = vz * vinv;

    float dL_ddx = 0.0f, dL_ddy = 0.0f, dL_ddz = 0.0f;
    eval_sh_backward_channel(0, gid, g.capacity, g.active_sh_degree, g.has_sh_l23,
                             dcol_r, g.sh_l1, g.sh_l23, g.g_sh_dc_r, g.g_sh_l1, g.g_sh_l23,
                             dx, dy, dz, dL_ddx, dL_ddy, dL_ddz);
    eval_sh_backward_channel(1, gid, g.capacity, g.active_sh_degree, g.has_sh_l23,
                             dcol_g, g.sh_l1, g.sh_l23, g.g_sh_dc_g, g.g_sh_l1, g.g_sh_l23,
                             dx, dy, dz, dL_ddx, dL_ddy, dL_ddz);
    eval_sh_backward_channel(2, gid, g.capacity, g.active_sh_degree, g.has_sh_l23,
                             dcol_b, g.sh_l1, g.sh_l23, g.g_sh_dc_b, g.g_sh_l1, g.g_sh_l23,
                             dx, dy, dz, dL_ddx, dL_ddy, dL_ddz);

    // d(dir)/d(v) = (I - dir * dir^T) / |v|
    const float dot_dv = dx * dL_ddx + dy * dL_ddy + dz * dL_ddz;
    float dL_dpx = (dL_ddx - dx * dot_dv) * vinv;
    float dL_dpy = (dL_ddy - dy * dot_dv) * vinv;
    float dL_dpz = (dL_ddz - dz * dot_dv) * vinv;

    // 3) Mean 2D gradient -> camera space -> world space + densification stat.
    const float gu = dL_dxy_x[gid];
    const float gv = dL_dxy_y[gid];
    // Convert pixel-space gradient to NDC scale so standard 0.0002 threshold applies.
    const float ndc_gx = gu * (0.5f * static_cast<float>(cam.width));
    const float ndc_gy = gv * (0.5f * static_cast<float>(cam.height));
    g.xyz_grad_accum[gid] += hypotf(ndc_gx, ndc_gy);
    g.xyz_grad_denom[gid] += 1u;

    float dL_dcx = cam.fx * inv_z * gu;
    float dL_dcy = cam.fy * inv_z * gv;
    float dL_dcz = (-cam.fx * cx * inv_z2) * gu + (-cam.fy * cy * inv_z2) * gv;

    // 4) Recompute forward intermediates for cov2d inverse / Jacobian backward.
    const float sx = expf(fminf(fmaxf(g.scale_x[gid], -12.0f), 6.0f));
    const float sy = expf(fminf(fmaxf(g.scale_y[gid], -12.0f), 6.0f));
    const float sz = expf(fminf(fmaxf(g.scale_z[gid], -12.0f), 6.0f));

    const float raw_qw = g.rot_w[gid], raw_qx = g.rot_x[gid], raw_qy = g.rot_y[gid], raw_qz = g.rot_z[gid];
    const float qnorm2 = fmaxf(raw_qw * raw_qw + raw_qx * raw_qx + raw_qy * raw_qy + raw_qz * raw_qz, 1e-12f);
    const float qinv = rsqrtf(qnorm2);
    const float qw = raw_qw * qinv, qx = raw_qx * qinv, qy = raw_qy * qinv, qz = raw_qz * qinv;

    float Rq[9];
    quat_to_rot(qw, qx, qy, qz, Rq);

    const float m00 = Rq[0] * sx, m01 = Rq[1] * sy, m02 = Rq[2] * sz;
    const float m10 = Rq[3] * sx, m11 = Rq[4] * sy, m12 = Rq[5] * sz;
    const float m20 = Rq[6] * sx, m21 = Rq[7] * sy, m22 = Rq[8] * sz;

    const float s00 = m00 * m00 + m01 * m01 + m02 * m02;
    const float s01 = m00 * m10 + m01 * m11 + m02 * m12;
    const float s02 = m00 * m20 + m01 * m21 + m02 * m22;
    const float s11 = m10 * m10 + m11 * m11 + m12 * m12;
    const float s12 = m10 * m20 + m11 * m21 + m12 * m22;
    const float s22 = m20 * m20 + m21 * m21 + m22 * m22;

    const float limx = 1.3f * cam.tan_fovx;
    const float limy = 1.3f * cam.tan_fovy;
    const float txtz_raw = cx * inv_z;
    const float tytz_raw = cy * inv_z;
    const bool clamp_x = (txtz_raw < -limx || txtz_raw > limx);
    const bool clamp_y = (tytz_raw < -limy || tytz_raw > limy);
    const float tx = fminf(limx, fmaxf(-limx, txtz_raw)) * cz;
    const float ty = fminf(limy, fmaxf(-limy, tytz_raw)) * cz;

    const float j00 = cam.fx * inv_z;
    const float j02 = -cam.fx * tx * inv_z2;
    const float j11 = cam.fy * inv_z;
    const float j12 = -cam.fy * ty * inv_z2;

    const float t00 = j00 * cam.R[0] + j02 * cam.R[6];
    const float t01 = j00 * cam.R[1] + j02 * cam.R[7];
    const float t02 = j00 * cam.R[2] + j02 * cam.R[8];
    const float t10 = j11 * cam.R[3] + j12 * cam.R[6];
    const float t11 = j11 * cam.R[4] + j12 * cam.R[7];
    const float t12 = j11 * cam.R[5] + j12 * cam.R[8];

    const float u00 = t00 * s00 + t01 * s01 + t02 * s02;
    const float u01 = t00 * s01 + t01 * s11 + t02 * s12;
    const float u02 = t00 * s02 + t01 * s12 + t02 * s22;
    const float u10 = t10 * s00 + t11 * s01 + t12 * s02;
    const float u11 = t10 * s01 + t11 * s11 + t12 * s12;
    const float u12 = t10 * s02 + t11 * s12 + t12 * s22;

    const float a = u00 * t00 + u01 * t01 + u02 * t02 + 0.3f;
    const float b = u00 * t10 + u01 * t11 + u02 * t12;
    const float c = u10 * t10 + u11 * t11 + u12 * t12 + 0.3f;
    const float det = a * c - b * b;
    if (det <= 1e-12f) return;
    const float inv_det = 1.0f / det;

    // Conic C = [[icx, icy], [icy, icz]] = inv([[a, b], [b, c]]).
    const float icx =  c * inv_det;
    const float icy = -b * inv_det;
    const float icz =  a * inv_det;

    const float gcx = dL_dconic_x[gid];
    const float gcy = 0.5f * dL_dconic_y[gid];
    const float gcz = dL_dconic_z[gid];

    // G_M = -C * G_c * C
    const float cg00 = icx * gcx + icy * gcy;
    const float cg01 = icx * gcy + icy * gcz;
    const float cg10 = icy * gcx + icz * gcy;
    const float cg11 = icy * gcy + icz * gcz;

    const float dL_da = -(cg00 * icx + cg01 * icy);
    const float dL_db = -(cg00 * icy + cg01 * icz + cg10 * icx + cg11 * icy); // summed [0][1]+[1][0]
    const float dL_dc = -(cg10 * icy + cg11 * icz);

    // G_cov2d = [[dL_da, 0.5*dL_db], [0.5*dL_db, dL_dc]]
    const float g2_01 = 0.5f * dL_db;

    // dL_dT = 2 * G_cov2d * T * Sigma3D = 2 * G_cov2d * U
    const float dL_dt00 = 2.0f * (dL_da * u00 + g2_01 * u10);
    const float dL_dt01 = 2.0f * (dL_da * u01 + g2_01 * u11);
    const float dL_dt02 = 2.0f * (dL_da * u02 + g2_01 * u12);
    const float dL_dt10 = 2.0f * (g2_01 * u00 + dL_dc * u10);
    const float dL_dt11 = 2.0f * (g2_01 * u01 + dL_dc * u11);
    const float dL_dt12 = 2.0f * (g2_01 * u02 + dL_dc * u12);

    // dL_dJ from T = J * cam.R
    const float dL_dj00 = dL_dt00 * cam.R[0] + dL_dt01 * cam.R[1] + dL_dt02 * cam.R[2];
    const float dL_dj02 = dL_dt00 * cam.R[6] + dL_dt01 * cam.R[7] + dL_dt02 * cam.R[8];
    const float dL_dj11 = dL_dt10 * cam.R[3] + dL_dt11 * cam.R[4] + dL_dt12 * cam.R[5];
    const float dL_dj12 = dL_dt10 * cam.R[6] + dL_dt11 * cam.R[7] + dL_dt12 * cam.R[8];

    // dL_dp_cam from Jacobian J
    const float inv_z3 = inv_z2 * inv_z;
    if (!clamp_x) {
        dL_dcx += (-cam.fx * inv_z2) * dL_dj02;
    }
    if (!clamp_y) {
        dL_dcy += (-cam.fy * inv_z2) * dL_dj12;
    }
    const float tx_mul = clamp_x ? 1.0f : 2.0f;
    const float ty_mul = clamp_y ? 1.0f : 2.0f;
    dL_dcz += (-cam.fx * inv_z2) * dL_dj00 + (tx_mul * cam.fx * tx * inv_z3) * dL_dj02;
    dL_dcz += (-cam.fy * inv_z2) * dL_dj11 + (ty_mul * cam.fy * ty * inv_z3) * dL_dj12;

    // dL_dpos = R^T * dL_dpcam + view-dir SH term
    dL_dpx += cam.R[0] * dL_dcx + cam.R[3] * dL_dcy + cam.R[6] * dL_dcz;
    dL_dpy += cam.R[1] * dL_dcx + cam.R[4] * dL_dcy + cam.R[7] * dL_dcz;
    dL_dpz += cam.R[2] * dL_dcx + cam.R[5] * dL_dcy + cam.R[8] * dL_dcz;

    g.g_pos_x[gid] = dL_dpx;
    g.g_pos_y[gid] = dL_dpy;
    g.g_pos_z[gid] = dL_dpz;

    // dL_dSigma3D = T^T * G_cov2d * T
    // First compute W = G_cov2d * T (2x3)
    const float w00 = dL_da * t00 + g2_01 * t10;
    const float w01 = dL_da * t01 + g2_01 * t11;
    const float w02 = dL_da * t02 + g2_01 * t12;
    const float w10 = g2_01 * t00 + dL_dc * t10;
    const float w11 = g2_01 * t01 + dL_dc * t11;
    const float w12 = g2_01 * t02 + dL_dc * t12;

    const float ds00 = t00 * w00 + t10 * w10;
    const float ds01 = t00 * w01 + t10 * w11;
    const float ds02 = t00 * w02 + t10 * w12;
    const float ds11 = t01 * w01 + t11 * w11;
    const float ds12 = t01 * w02 + t11 * w12;
    const float ds22 = t02 * w02 + t12 * w12;

    // dL_dM = 2 * dL_dSigma3D * M (3x3)
    const float dm00 = 2.0f * (ds00 * m00 + ds01 * m10 + ds02 * m20);
    const float dm01 = 2.0f * (ds00 * m01 + ds01 * m11 + ds02 * m21);
    const float dm02 = 2.0f * (ds00 * m02 + ds01 * m12 + ds02 * m22);
    const float dm10 = 2.0f * (ds01 * m00 + ds11 * m10 + ds12 * m20);
    const float dm11 = 2.0f * (ds01 * m01 + ds11 * m11 + ds12 * m21);
    const float dm12 = 2.0f * (ds01 * m02 + ds11 * m12 + ds12 * m22);
    const float dm20 = 2.0f * (ds02 * m00 + ds12 * m10 + ds22 * m20);
    const float dm21 = 2.0f * (ds02 * m01 + ds12 * m11 + ds22 * m21);
    const float dm22 = 2.0f * (ds02 * m02 + ds12 * m12 + ds22 * m22);

    // Log-scale gradients: dL_d(log_s) = s * dot(dL_dM[:,c], Rq[:,c]).
    g.g_scale_x[gid] = sx * (dm00 * Rq[0] + dm10 * Rq[3] + dm20 * Rq[6]);
    g.g_scale_y[gid] = sy * (dm01 * Rq[1] + dm11 * Rq[4] + dm21 * Rq[7]);
    g.g_scale_z[gid] = sz * (dm02 * Rq[2] + dm12 * Rq[5] + dm22 * Rq[8]);

    // Rotation matrix gradient: dL_dRq[:,c] = dL_dM[:,c] * s[c].
    const float dr00 = dm00 * sx, dr01 = dm01 * sy, dr02 = dm02 * sz;
    const float dr10 = dm10 * sx, dr11 = dm11 * sy, dr12 = dm12 * sz;
    const float dr20 = dm20 * sx, dr21 = dm21 * sy, dr22 = dm22 * sz;

    // Unit quaternion gradient from quat_to_rot(qw, qx, qy, qz).
    const float gqw = 2.0f * (qz * (dr10 - dr01) + qy * (dr02 - dr20) + qx * (dr21 - dr12));
    const float gqx = 2.0f * (qy * (dr01 + dr10) + qz * (dr02 + dr20) + qw * (dr21 - dr12) - 2.0f * qx * (dr11 + dr22));
    const float gqy = 2.0f * (qx * (dr01 + dr10) + qz * (dr12 + dr21) + qw * (dr02 - dr20) - 2.0f * qy * (dr00 + dr22));
    const float gqz = 2.0f * (qx * (dr02 + dr20) + qy * (dr12 + dr21) + qw * (dr10 - dr01) - 2.0f * qz * (dr00 + dr11));

    // Backprop through quaternion normalization: dq_raw = (gq - dot(gq, q)*q) / |q_raw|.
    const float qdot = qw * gqw + qx * gqx + qy * gqy + qz * gqz;
    g.g_rot_w[gid] = (gqw - qdot * qw) * qinv;
    g.g_rot_x[gid] = (gqx - qdot * qx) * qinv;
    g.g_rot_y[gid] = (gqy - qdot * qy) * qinv;
    g.g_rot_z[gid] = (gqz - qdot * qz) * qinv;
}

__device__ __forceinline__ void adam_update_one(
    float& param, float& m, float& v, float grad,
    float lr, float beta1, float beta2, float inv_bc1, float inv_bc2, float eps
) {
    if (!isfinite(grad)) return;
    m = beta1 * m + (1.0f - beta1) * grad;
    v = beta2 * v + (1.0f - beta2) * grad * grad;
    const float m_hat = m * inv_bc1;
    const float v_hat = v * inv_bc2;
    const float next = param - lr * m_hat / (sqrtf(v_hat) + eps);
    if (isfinite(next)) {
        param = next;
    }
}

__global__ void adam_step_kernel(
    GaussianDeviceView g,
    float lr_pos,
    float lr_scale,
    float lr_rot,
    float lr_opacity,
    float lr_sh_dc,
    float lr_sh_rest,
    float beta1,
    float beta2,
    float inv_bc1,
    float inv_bc2,
    float eps
) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= g.count) return;

    adam_update_one(g.pos_x[gid], g.m_pos_x[gid], g.v_pos_x[gid], g.g_pos_x[gid], lr_pos, beta1, beta2, inv_bc1, inv_bc2, eps);
    adam_update_one(g.pos_y[gid], g.m_pos_y[gid], g.v_pos_y[gid], g.g_pos_y[gid], lr_pos, beta1, beta2, inv_bc1, inv_bc2, eps);
    adam_update_one(g.pos_z[gid], g.m_pos_z[gid], g.v_pos_z[gid], g.g_pos_z[gid], lr_pos, beta1, beta2, inv_bc1, inv_bc2, eps);

    adam_update_one(g.scale_x[gid], g.m_scale_x[gid], g.v_scale_x[gid], g.g_scale_x[gid], lr_scale, beta1, beta2, inv_bc1, inv_bc2, eps);
    adam_update_one(g.scale_y[gid], g.m_scale_y[gid], g.v_scale_y[gid], g.g_scale_y[gid], lr_scale, beta1, beta2, inv_bc1, inv_bc2, eps);
    adam_update_one(g.scale_z[gid], g.m_scale_z[gid], g.v_scale_z[gid], g.g_scale_z[gid], lr_scale, beta1, beta2, inv_bc1, inv_bc2, eps);

    adam_update_one(g.rot_w[gid], g.m_rot_w[gid], g.v_rot_w[gid], g.g_rot_w[gid], lr_rot, beta1, beta2, inv_bc1, inv_bc2, eps);
    adam_update_one(g.rot_x[gid], g.m_rot_x[gid], g.v_rot_x[gid], g.g_rot_x[gid], lr_rot, beta1, beta2, inv_bc1, inv_bc2, eps);
    adam_update_one(g.rot_y[gid], g.m_rot_y[gid], g.v_rot_y[gid], g.g_rot_y[gid], lr_rot, beta1, beta2, inv_bc1, inv_bc2, eps);
    adam_update_one(g.rot_z[gid], g.m_rot_z[gid], g.v_rot_z[gid], g.g_rot_z[gid], lr_rot, beta1, beta2, inv_bc1, inv_bc2, eps);

    adam_update_one(g.opacity[gid], g.m_opacity[gid], g.v_opacity[gid], g.g_opacity[gid], lr_opacity, beta1, beta2, inv_bc1, inv_bc2, eps);

    adam_update_one(g.sh_dc_r[gid], g.m_sh_dc_r[gid], g.v_sh_dc_r[gid], g.g_sh_dc_r[gid], lr_sh_dc, beta1, beta2, inv_bc1, inv_bc2, eps);
    adam_update_one(g.sh_dc_g[gid], g.m_sh_dc_g[gid], g.v_sh_dc_g[gid], g.g_sh_dc_g[gid], lr_sh_dc, beta1, beta2, inv_bc1, inv_bc2, eps);
    adam_update_one(g.sh_dc_b[gid], g.m_sh_dc_b[gid], g.v_sh_dc_b[gid], g.g_sh_dc_b[gid], lr_sh_dc, beta1, beta2, inv_bc1, inv_bc2, eps);

    if (g.active_sh_degree >= 1) {
        for (size_t s = 0; s < kSH_L1_FLOATS; ++s) {
            const size_t idx = s * g.capacity + gid;
            adam_update_one(g.sh_l1[idx], g.m_sh_l1[idx], g.v_sh_l1[idx], g.g_sh_l1[idx],
                            lr_sh_rest, beta1, beta2, inv_bc1, inv_bc2, eps);
        }
    }
    if (g.active_sh_degree >= 2 && g.has_sh_l23 && g.sh_l23) {
        for (size_t s = 0; s < kSH_L23_FLOATS; ++s) {
            const size_t idx = s * g.capacity + gid;
            adam_update_one(g.sh_l23[idx], g.m_sh_l23[idx], g.v_sh_l23[idx], g.g_sh_l23[idx],
                            lr_sh_rest, beta1, beta2, inv_bc1, inv_bc2, eps);
        }
    }
}

__global__ void reset_opacity_kernel(float* __restrict__ opacity, float* __restrict__ m, float* __restrict__ v, size_t n, float cap_logit) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    if (opacity[gid] > cap_logit) {
        opacity[gid] = cap_logit;
    }
    m[gid] = 0.0f;
    v[gid] = 0.0f;
}

__device__ __forceinline__ float rand_uniform(uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return (static_cast<float>(state & 0x00FFFFFFu) + 0.5f) / 16777216.0f;
}

__device__ __forceinline__ float rand_normal(uint32_t& state) {
    const float u1 = fmaxf(rand_uniform(state), 1e-6f);
    const float u2 = rand_uniform(state);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.283185307f * u2);
}

// Helper for host-driven compaction in densify_and_prune:
// dst_model has fresh buffers sized to new_cap; gathers kept indices and appends clones/splits.
__global__ void gather_copy_kernel(
    GaussianDeviceView src,
    GaussianDeviceView dst,
    const uint32_t* __restrict__ keep_idx,
    size_t num_keep,
    const uint32_t* __restrict__ clone_src_idx,
    size_t num_clone,
    const uint32_t* __restrict__ split_src_idx,
    size_t num_split,
    uint32_t seed
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total_out = num_keep + num_clone + 2 * num_split;
    if (tid >= total_out) return;

    const auto copy_sh = [&](size_t s_id, size_t d_id) {
        for (size_t k = 0; k < kSH_L1_FLOATS; ++k) {
            dst.sh_l1[k * dst.capacity + d_id] = src.sh_l1[k * src.capacity + s_id];
        }
        if (src.has_sh_l23 && dst.has_sh_l23 && src.sh_l23 && dst.sh_l23) {
            for (size_t k = 0; k < kSH_L23_FLOATS; ++k) {
                dst.sh_l23[k * dst.capacity + d_id] = src.sh_l23[k * src.capacity + s_id];
            }
        }
    };

    if (tid < num_keep) {
        const size_t s = keep_idx[tid];
        const size_t d = tid;
        dst.pos_x[d] = src.pos_x[s]; dst.m_pos_x[d] = src.m_pos_x[s]; dst.v_pos_x[d] = src.v_pos_x[s];
        dst.pos_y[d] = src.pos_y[s]; dst.m_pos_y[d] = src.m_pos_y[s]; dst.v_pos_y[d] = src.v_pos_y[s];
        dst.pos_z[d] = src.pos_z[s]; dst.m_pos_z[d] = src.m_pos_z[s]; dst.v_pos_z[d] = src.v_pos_z[s];
        dst.scale_x[d] = src.scale_x[s]; dst.m_scale_x[d] = src.m_scale_x[s]; dst.v_scale_x[d] = src.v_scale_x[s];
        dst.scale_y[d] = src.scale_y[s]; dst.m_scale_y[d] = src.m_scale_y[s]; dst.v_scale_y[d] = src.v_scale_y[s];
        dst.scale_z[d] = src.scale_z[s]; dst.m_scale_z[d] = src.m_scale_z[s]; dst.v_scale_z[d] = src.v_scale_z[s];
        dst.rot_w[d] = src.rot_w[s]; dst.m_rot_w[d] = src.m_rot_w[s]; dst.v_rot_w[d] = src.v_rot_w[s];
        dst.rot_x[d] = src.rot_x[s]; dst.m_rot_x[d] = src.m_rot_x[s]; dst.v_rot_x[d] = src.v_rot_x[s];
        dst.rot_y[d] = src.rot_y[s]; dst.m_rot_y[d] = src.m_rot_y[s]; dst.v_rot_y[d] = src.v_rot_y[s];
        dst.rot_z[d] = src.rot_z[s]; dst.m_rot_z[d] = src.m_rot_z[s]; dst.v_rot_z[d] = src.v_rot_z[s];
        dst.opacity[d] = src.opacity[s]; dst.m_opacity[d] = src.m_opacity[s]; dst.v_opacity[d] = src.v_opacity[s];
        dst.sh_dc_r[d] = src.sh_dc_r[s]; dst.m_sh_dc_r[d] = src.m_sh_dc_r[s]; dst.v_sh_dc_r[d] = src.v_sh_dc_r[s];
        dst.sh_dc_g[d] = src.sh_dc_g[s]; dst.m_sh_dc_g[d] = src.m_sh_dc_g[s]; dst.v_sh_dc_g[d] = src.v_sh_dc_g[s];
        dst.sh_dc_b[d] = src.sh_dc_b[s]; dst.m_sh_dc_b[d] = src.m_sh_dc_b[s]; dst.v_sh_dc_b[d] = src.v_sh_dc_b[s];
        for (size_t k = 0; k < kSH_L1_FLOATS; ++k) {
            const size_t si = k * src.capacity + s;
            const size_t di = k * dst.capacity + d;
            dst.sh_l1[di] = src.sh_l1[si];
            dst.m_sh_l1[di] = src.m_sh_l1[si];
            dst.v_sh_l1[di] = src.v_sh_l1[si];
        }
        if (src.has_sh_l23 && dst.has_sh_l23 && src.sh_l23 && dst.sh_l23) {
            for (size_t k = 0; k < kSH_L23_FLOATS; ++k) {
                const size_t si = k * src.capacity + s;
                const size_t di = k * dst.capacity + d;
                dst.sh_l23[di] = src.sh_l23[si];
                dst.m_sh_l23[di] = src.m_sh_l23[si];
                dst.v_sh_l23[di] = src.v_sh_l23[si];
            }
        }
    } else if (tid < num_keep + num_clone) {
        const size_t s = clone_src_idx[tid - num_keep];
        const size_t d = tid;
        dst.pos_x[d] = src.pos_x[s];
        dst.pos_y[d] = src.pos_y[s];
        dst.pos_z[d] = src.pos_z[s];
        dst.scale_x[d] = src.scale_x[s];
        dst.scale_y[d] = src.scale_y[s];
        dst.scale_z[d] = src.scale_z[s];
        dst.rot_w[d] = src.rot_w[s];
        dst.rot_x[d] = src.rot_x[s];
        dst.rot_y[d] = src.rot_y[s];
        dst.rot_z[d] = src.rot_z[s];
        dst.opacity[d] = src.opacity[s];
        dst.sh_dc_r[d] = src.sh_dc_r[s];
        dst.sh_dc_g[d] = src.sh_dc_g[s];
        dst.sh_dc_b[d] = src.sh_dc_b[s];
        copy_sh(s, d);
        // Adam m/v stay zeroed from allocate_zero.
    } else {
        const size_t split_i = tid - (num_keep + num_clone);
        const size_t s = split_src_idx[split_i >> 1];
        const size_t d = tid;

        uint32_t rng = seed ^ static_cast<uint32_t>(tid * 747796405u + 2891336453u);
        const float sx = expf(fminf(fmaxf(src.scale_x[s], -12.0f), 6.0f));
        const float sy = expf(fminf(fmaxf(src.scale_y[s], -12.0f), 6.0f));
        const float sz = expf(fminf(fmaxf(src.scale_z[s], -12.0f), 6.0f));

        float qw = src.rot_w[s], qx = src.rot_x[s], qy = src.rot_y[s], qz = src.rot_z[s];
        const float qinv = rsqrtf(fmaxf(qw * qw + qx * qx + qy * qy + qz * qz, 1e-12f));
        float Rq[9];
        quat_to_rot(qw * qinv, qx * qinv, qy * qinv, qz * qinv, Rq);

        const float rx = rand_normal(rng) * sx;
        const float ry = rand_normal(rng) * sy;
        const float rz = rand_normal(rng) * sz;

        dst.pos_x[d] = src.pos_x[s] + Rq[0] * rx + Rq[1] * ry + Rq[2] * rz;
        dst.pos_y[d] = src.pos_y[s] + Rq[3] * rx + Rq[4] * ry + Rq[5] * rz;
        dst.pos_z[d] = src.pos_z[s] + Rq[6] * rx + Rq[7] * ry + Rq[8] * rz;

        constexpr float kLogSplitFactor = 0.470003629f; // log(1.6)
        dst.scale_x[d] = src.scale_x[s] - kLogSplitFactor;
        dst.scale_y[d] = src.scale_y[s] - kLogSplitFactor;
        dst.scale_z[d] = src.scale_z[s] - kLogSplitFactor;
        dst.rot_w[d] = src.rot_w[s];
        dst.rot_x[d] = src.rot_x[s];
        dst.rot_y[d] = src.rot_y[s];
        dst.rot_z[d] = src.rot_z[s];
        dst.opacity[d] = src.opacity[s];
        dst.sh_dc_r[d] = src.sh_dc_r[s];
        dst.sh_dc_g[d] = src.sh_dc_g[s];
        dst.sh_dc_b[d] = src.sh_dc_b[s];
        copy_sh(s, d);
    }
}

} // namespace

CameraView make_camera_view(
    const ColmapCamera& cam,
    const ColmapImage& img,
    const float bg_rgb[3]
) {
    CameraView v;
    v.width = static_cast<int>(cam.width);
    v.height = static_cast<int>(cam.height);
    v.fx = cam.fx;
    v.fy = cam.fy;
    v.cx = cam.cx;
    v.cy = cam.cy;
    v.tan_fovx = (cam.fx > 0.0f) ? (0.5f * static_cast<float>(cam.width) / cam.fx) : 1.0f;
    v.tan_fovy = (cam.fy > 0.0f) ? (0.5f * static_cast<float>(cam.height) / cam.fy) : 1.0f;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            v.R[r * 3 + c] = img.R_w2c[c][r]; // GLM col-major -> row-major
        }
    }
    v.t[0] = img.tvec.x;
    v.t[1] = img.tvec.y;
    v.t[2] = img.tvec.z;
    v.cam_pos[0] = img.cam_center.x;
    v.cam_pos[1] = img.cam_center.y;
    v.cam_pos[2] = img.cam_center.z;
    v.bg[0] = bg_rgb[0];
    v.bg[1] = bg_rgb[1];
    v.bg[2] = bg_rgb[2];
    return v;
}

void Rasterizer::ensure_geometry_buffers(size_t capacity) {
    if (proj_x_.size() >= capacity) return;
    proj_x_.allocate(capacity);
    proj_y_.allocate(capacity);
    depths_.allocate(capacity);
    conic_x_.allocate(capacity);
    conic_y_.allocate(capacity);
    conic_z_.allocate(capacity);
    rgb_r_.allocate(capacity);
    rgb_g_.allocate(capacity);
    rgb_b_.allocate(capacity);
    clamped_r_.allocate(capacity);
    clamped_g_.allocate(capacity);
    clamped_b_.allocate(capacity);
    opac_act_.allocate(capacity);
    radii_.allocate(capacity);
    tiles_touched_.allocate(capacity);
    point_offsets_.allocate(capacity);

    dL_dxy_x_.allocate(capacity);
    dL_dxy_y_.allocate(capacity);
    dL_dconic_x_.allocate(capacity);
    dL_dconic_y_.allocate(capacity);
    dL_dconic_z_.allocate(capacity);
    dL_drgb_r_.allocate(capacity);
    dL_drgb_g_.allocate(capacity);
    dL_drgb_b_.allocate(capacity);
    dL_dopac_act_.allocate(capacity);
}

void Rasterizer::ensure_image_buffers(int width, int height) {
    if (width == img_w_ && height == img_h_) return;
    img_w_ = width;
    img_h_ = height;
    const size_t npix = static_cast<size_t>(width) * static_cast<size_t>(height);
    const int grid_x = (width + kTileX - 1) / kTileX;
    const int grid_y = (height + kTileY - 1) / kTileY;
    const size_t num_tiles = static_cast<size_t>(grid_x) * static_cast<size_t>(grid_y);

    gt_u8_dev_.allocate(npix * 3);
    gt_rgb_.allocate(npix * 3);
    render_rgb_.allocate(npix * 3);
    dL_drgb_.allocate(npix * 3);
    final_T_.allocate(npix);
    n_contrib_.allocate(npix);
    tile_ranges_.allocate(num_tiles);

    ssim_dL_dmu_.allocate(npix * 3);
    ssim_dL_dsig2_.allocate(npix * 3);
    ssim_dL_dsigxy_.allocate(npix * 3);

    if (!loss_accum_) {
        loss_accum_.allocate(3);
    }
}

void Rasterizer::ensure_sort_buffers(size_t num_instances) {
    if (num_instances <= sort_capacity_) return;
    sort_capacity_ = std::max<size_t>(num_instances + num_instances / 4, 65536);
    keys_unsorted_.allocate(sort_capacity_);
    keys_sorted_.allocate(sort_capacity_);
    vals_unsorted_.allocate(sort_capacity_);
    vals_sorted_.allocate(sort_capacity_);
}

Rasterizer::~Rasterizer() {
    release_scratch();
}

void Rasterizer::prefetch_gt_image(const uint8_t* host_rgb_u8, int width, int height) {
    if (!host_rgb_u8 || width <= 0 || height <= 0) return;
    const size_t nbytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 3u;
    if (!upload_stream_) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&upload_stream_, cudaStreamNonBlocking));
    }
    if (!upload_done_) {
        CUDA_CHECK(cudaEventCreateWithFlags(&upload_done_, cudaEventDisableTiming));
    }
    if (gt_u8_pinned_bytes_ < nbytes) {
        if (gt_u8_pinned_) {
            cudaFreeHost(gt_u8_pinned_);
            gt_u8_pinned_ = nullptr;
        }
        CUDA_CHECK(cudaMallocHost(&gt_u8_pinned_, nbytes));
        gt_u8_pinned_bytes_ = nbytes;
    }
    if (gt_u8_prefetch_dev_.size() < nbytes) {
        gt_u8_prefetch_dev_.allocate(nbytes);
    }
    // Wait for any previous async copy out of gt_u8_pinned_ to finish before overwriting.
    CUDA_CHECK(cudaStreamSynchronize(upload_stream_));
    std::memcpy(gt_u8_pinned_, host_rgb_u8, nbytes);
    CUDA_CHECK(cudaMemcpyAsync(
        gt_u8_prefetch_dev_.data(), gt_u8_pinned_, nbytes,
        cudaMemcpyHostToDevice, upload_stream_
    ));
    CUDA_CHECK(cudaEventRecord(upload_done_, upload_stream_));
    has_prefetched_ = true;
    prefetch_w_ = width;
    prefetch_h_ = height;
}

StepMetrics Rasterizer::forward_backward(
    GaussianModel& model,
    const CameraView& cam,
    const uint8_t* gt_rgb_u8,
    float lambda_dssim,
    bool use_prefetched
) {
    StepMetrics metrics;
    const size_t n = model.count;
    if (n == 0) return metrics;

    ensure_geometry_buffers(model.capacity);
    ensure_image_buffers(cam.width, cam.height);

    const int npix = cam.width * cam.height;
    const int grid_x = (cam.width + kTileX - 1) / kTileX;
    const int grid_y = (cam.height + kTileY - 1) / kTileY;
    const size_t num_tiles = static_cast<size_t>(grid_x) * static_cast<size_t>(grid_y);

    // Upload GT image (via async pinned prefetch when available) and unpack to float32 CHW.
    const uint8_t* d_gt_src = gt_u8_dev_.data();
    if (use_prefetched && has_prefetched_ && prefetch_w_ == cam.width && prefetch_h_ == cam.height) {
        CUDA_CHECK(cudaStreamWaitEvent(nullptr, upload_done_, 0));
        d_gt_src = gt_u8_prefetch_dev_.data();
        has_prefetched_ = false;
    } else {
        gt_u8_dev_.upload(gt_rgb_u8, static_cast<size_t>(npix) * 3);
    }
    unpack_gt_rgb_kernel<<<(npix + kThreads - 1) / kThreads, kThreads>>>(
        d_gt_src, gt_rgb_.data(), npix
    );
    CUDA_CHECK_LAST();

    model.zero_grads();
    dL_dxy_x_.zero(); dL_dxy_y_.zero();
    dL_dconic_x_.zero(); dL_dconic_y_.zero(); dL_dconic_z_.zero();
    dL_drgb_r_.zero(); dL_drgb_g_.zero(); dL_drgb_b_.zero();
    dL_dopac_act_.zero();
    tile_ranges_.zero();
    loss_accum_.zero();

    GaussianDeviceView view = model.view();
    const uint32_t blocks_g = static_cast<uint32_t>((n + kThreads - 1) / kThreads);

    // 1) Forward projection + SH eval + tile counting.
    preprocess_forward_kernel<<<blocks_g, kThreads>>>(
        view, cam, grid_x, grid_y,
        proj_x_.data(), proj_y_.data(), depths_.data(),
        conic_x_.data(), conic_y_.data(), conic_z_.data(),
        rgb_r_.data(), rgb_g_.data(), rgb_b_.data(),
        clamped_r_.data(), clamped_g_.data(), clamped_b_.data(),
        opac_act_.data(), radii_.data(), tiles_touched_.data()
    );
    CUDA_CHECK_LAST();

    // 2) Inclusive prefix sum over tiles_touched -> point_offsets.
    size_t scan_bytes = 0;
    CUDA_CHECK(cub::DeviceScan::InclusiveSum(
        nullptr, scan_bytes, tiles_touched_.data(), point_offsets_.data(), n
    ));
    if (scan_temp_.size() < scan_bytes) {
        scan_temp_.allocate(std::max<size_t>(scan_bytes, 4096));
    }
    CUDA_CHECK(cub::DeviceScan::InclusiveSum(
        scan_temp_.data(), scan_bytes, tiles_touched_.data(), point_offsets_.data(), n
    ));

    uint32_t num_rendered = 0;
    CUDA_CHECK(cudaMemcpy(&num_rendered, point_offsets_.data() + (n - 1), sizeof(uint32_t), cudaMemcpyDeviceToHost));
    metrics.num_rendered = num_rendered;

    const dim3 block_tile(kTileX, kTileY);
    const dim3 grid_tile(grid_x, grid_y);

    if (num_rendered > 0) {
        ensure_sort_buffers(num_rendered);

        // 3) Build (tile_id << 32 | depth_bits) keys and radix sort front-to-back.
        duplicate_with_keys_kernel<<<blocks_g, kThreads>>>(
            n, grid_x, grid_y,
            proj_x_.data(), proj_y_.data(), depths_.data(),
            radii_.data(), point_offsets_.data(),
            keys_unsorted_.data(), vals_unsorted_.data()
        );
        CUDA_CHECK_LAST();

        int tile_bits = 1;
        while ((1u << tile_bits) < static_cast<uint32_t>(num_tiles) && tile_bits < 32) {
            ++tile_bits;
        }
        const int end_bit = 32 + tile_bits;

        size_t sort_bytes = 0;
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
            nullptr, sort_bytes,
            keys_unsorted_.data(), keys_sorted_.data(),
            vals_unsorted_.data(), vals_sorted_.data(),
            num_rendered, 0, end_bit
        ));
        if (sort_temp_.size() < sort_bytes) {
            sort_temp_.allocate(std::max<size_t>(sort_bytes, 4096));
        }
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
            sort_temp_.data(), sort_bytes,
            keys_unsorted_.data(), keys_sorted_.data(),
            vals_unsorted_.data(), vals_sorted_.data(),
            num_rendered, 0, end_bit
        ));

        // 4) Identify [start, end) range per tile.
        identify_tile_ranges_kernel<<<(num_rendered + kThreads - 1) / kThreads, kThreads>>>(
            num_rendered, keys_sorted_.data(), tile_ranges_.data()
        );
        CUDA_CHECK_LAST();
    }

    // 5) Forward tile rasterization.
    render_forward_kernel<<<grid_tile, block_tile>>>(
        cam.width, cam.height, grid_x,
        cam.bg[0], cam.bg[1], cam.bg[2],
        tile_ranges_.data(), vals_sorted_.data(),
        proj_x_.data(), proj_y_.data(),
        conic_x_.data(), conic_y_.data(), conic_z_.data(),
        opac_act_.data(),
        rgb_r_.data(), rgb_g_.data(), rgb_b_.data(),
        render_rgb_.data(), final_T_.data(), n_contrib_.data()
    );
    CUDA_CHECK_LAST();

    // 6) L1 + D-SSIM loss forward & backward.
    l1_ssim_forward_kernel<<<grid_tile, block_tile>>>(
        cam.width, cam.height, lambda_dssim,
        render_rgb_.data(), gt_rgb_.data(),
        dL_drgb_.data(), ssim_dL_dmu_.data(), ssim_dL_dsig2_.data(), ssim_dL_dsigxy_.data(),
        loss_accum_.data()
    );
    CUDA_CHECK_LAST();

    ssim_backward_kernel<<<grid_tile, block_tile>>>(
        cam.width, cam.height,
        render_rgb_.data(), gt_rgb_.data(),
        ssim_dL_dmu_.data(), ssim_dL_dsig2_.data(), ssim_dL_dsigxy_.data(),
        dL_drgb_.data()
    );
    CUDA_CHECK_LAST();

    // 7) Backward tile rasterization & backward projection.
    if (num_rendered > 0) {
        render_backward_kernel<<<grid_tile, block_tile>>>(
            cam.width, cam.height, grid_x,
            cam.bg[0], cam.bg[1], cam.bg[2],
            tile_ranges_.data(), vals_sorted_.data(),
            proj_x_.data(), proj_y_.data(),
            conic_x_.data(), conic_y_.data(), conic_z_.data(),
            opac_act_.data(),
            rgb_r_.data(), rgb_g_.data(), rgb_b_.data(),
            final_T_.data(), n_contrib_.data(),
            dL_drgb_.data(),
            dL_dxy_x_.data(), dL_dxy_y_.data(),
            dL_dconic_x_.data(), dL_dconic_y_.data(), dL_dconic_z_.data(),
            dL_drgb_r_.data(), dL_drgb_g_.data(), dL_drgb_b_.data(),
            dL_dopac_act_.data()
        );
        CUDA_CHECK_LAST();

        preprocess_backward_kernel<<<blocks_g, kThreads>>>(
            view, cam, radii_.data(),
            clamped_r_.data(), clamped_g_.data(), clamped_b_.data(),
            opac_act_.data(),
            dL_dxy_x_.data(), dL_dxy_y_.data(),
            dL_dconic_x_.data(), dL_dconic_y_.data(), dL_dconic_z_.data(),
            dL_drgb_r_.data(), dL_drgb_g_.data(), dL_drgb_b_.data(),
            dL_dopac_act_.data()
        );
        CUDA_CHECK_LAST();
    }

    double h_loss[3] = {0.0, 0.0, 0.0};
    loss_accum_.download(h_loss, 3);
    const double denom = static_cast<double>(3 * npix);
    const double l1 = h_loss[0] / denom;
    const double ssim_mean = h_loss[1] / denom;
    const double ssim_loss = 1.0 - ssim_mean;
    const double mse = std::max(h_loss[2] / denom, 1e-10);
    metrics.l1_loss = static_cast<float>(l1);
    metrics.ssim_loss = static_cast<float>(ssim_loss);
    metrics.total_loss = static_cast<float>((1.0 - lambda_dssim) * l1 + lambda_dssim * ssim_loss);
    metrics.psnr = static_cast<float>(-10.0 * std::log10(mse));
    return metrics;
}

void Rasterizer::adam_step(
    GaussianModel& model,
    int step,
    const TrainHyperparams& hp
) {
    if (model.count == 0) return;
    constexpr float kBeta1 = 0.9f;
    constexpr float kBeta2 = 0.999f;
    constexpr float kEps = 1e-15f;

    const float t = std::clamp(static_cast<float>(step) / static_cast<float>(std::max(1, hp.total_iters)), 0.0f, 1.0f);
    const float lr_pos = hp.scene_radius * std::exp(
        std::log(hp.lr_pos_init) * (1.0f - t) + std::log(hp.lr_pos_final) * t
    );

    const float inv_bc1 = 1.0f / (1.0f - std::pow(kBeta1, static_cast<float>(step)));
    const float inv_bc2 = 1.0f / (1.0f - std::pow(kBeta2, static_cast<float>(step)));

    const uint32_t blocks = static_cast<uint32_t>((model.count + kThreads - 1) / kThreads);
    adam_step_kernel<<<blocks, kThreads>>>(
        model.view(),
        lr_pos, hp.lr_scale, hp.lr_rot, hp.lr_opacity, hp.lr_sh_dc, hp.lr_sh_rest,
        kBeta1, kBeta2, inv_bc1, inv_bc2, kEps
    );
    CUDA_CHECK_LAST();
}

void Rasterizer::reset_opacity(GaussianModel& model, float max_opacity) {
    if (model.count == 0) return;
    const float p = std::clamp(max_opacity, 1e-5f, 1.0f - 1e-5f);
    const float cap_logit = std::log(p / (1.0f - p));
    const uint32_t blocks = static_cast<uint32_t>((model.count + kThreads - 1) / kThreads);
    reset_opacity_kernel<<<blocks, kThreads>>>(
        model.opacity.data(), model.m_opacity.data(), model.v_opacity.data(),
        model.count, cap_logit
    );
    CUDA_CHECK_LAST();
}

Rasterizer::DensifyReport Rasterizer::densify_and_prune(
    GaussianModel& model,
    const TrainHyperparams& hp,
    bool prune_big_world_scale,
    uint32_t seed
) {
    DensifyReport rep;
    const size_t n = model.count;
    if (n == 0) return rep;

    std::vector<float> h_grad(n), h_op(n), h_sx(n), h_sy(n), h_sz(n);
    std::vector<uint32_t> h_denom(n);
    model.xyz_grad_accum.download(h_grad.data(), n);
    model.xyz_grad_denom.download(h_denom.data(), n);
    model.opacity.download(h_op.data(), n);
    model.scale_x.download(h_sx.data(), n);
    model.scale_y.download(h_sy.data(), n);
    model.scale_z.download(h_sz.data(), n);

    const float clone_scale_thresh = hp.percent_dense * hp.scene_radius;
    const float max_world_scale = hp.max_world_scale_ratio * hp.scene_radius;

    std::vector<uint32_t> keep_idx;
    std::vector<uint32_t> clone_idx;
    std::vector<uint32_t> split_idx;
    keep_idx.reserve(n);

    for (size_t i = 0; i < n; ++i) {
        const float op_act = 1.0f / (1.0f + std::exp(-h_op[i]));
        const float sx = std::exp(std::clamp(h_sx[i], -12.0f, 6.0f));
        const float sy = std::exp(std::clamp(h_sy[i], -12.0f, 6.0f));
        const float sz = std::exp(std::clamp(h_sz[i], -12.0f, 6.0f));
        const float max_s = std::max({sx, sy, sz});

        const bool bad_val = !std::isfinite(op_act) || !std::isfinite(max_s);
        const bool too_transparent = (op_act < hp.min_opacity);
        const bool too_big = prune_big_world_scale && (max_s > max_world_scale);
        if (bad_val || too_transparent || too_big) {
            ++rep.pruned;
            continue;
        }

        const float avg_grad = (h_denom[i] > 0) ? (h_grad[i] / static_cast<float>(h_denom[i])) : 0.0f;
        const bool can_grow = (keep_idx.size() + clone_idx.size() + 2 * split_idx.size() + 2) < hp.max_gaussians;

        if (avg_grad >= hp.grad_threshold && can_grow) {
            if (max_s <= clone_scale_thresh) {
                keep_idx.push_back(static_cast<uint32_t>(i));
                clone_idx.push_back(static_cast<uint32_t>(i));
            } else {
                // Split replaces parent with 2 smaller children.
                split_idx.push_back(static_cast<uint32_t>(i));
            }
        } else {
            keep_idx.push_back(static_cast<uint32_t>(i));
        }
    }

    rep.cloned = clone_idx.size();
    rep.split = split_idx.size();
    const size_t new_count = keep_idx.size() + clone_idx.size() + 2 * split_idx.size();
    if (new_count == 0) {
        model.reset_densify_stats();
        return rep;
    }

    // Reallocate new compact model with modest headroom.
    const size_t new_cap = std::max<size_t>(new_count + 1024, (new_count * 5) / 4);
    GaussianModel next;
    next.allocate(new_cap, model.has_sh_l23);
    next.count = new_count;
    next.active_sh_degree = model.active_sh_degree;
    next.max_sh_degree = model.max_sh_degree;

    DeviceBuffer<uint32_t> d_keep, d_clone, d_split;
    if (!keep_idx.empty()) { d_keep.allocate(keep_idx.size()); d_keep.upload(keep_idx.data(), keep_idx.size()); }
    if (!clone_idx.empty()) { d_clone.allocate(clone_idx.size()); d_clone.upload(clone_idx.data(), clone_idx.size()); }
    if (!split_idx.empty()) { d_split.allocate(split_idx.size()); d_split.upload(split_idx.data(), split_idx.size()); }

    const uint32_t blocks = static_cast<uint32_t>((new_count + kThreads - 1) / kThreads);
    gather_copy_kernel<<<blocks, kThreads>>>(
        model.view(), next.view(),
        d_keep.data(), keep_idx.size(),
        d_clone.data(), clone_idx.size(),
        d_split.data(), split_idx.size(),
        seed
    );
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    model = std::move(next);
    model.reset_densify_stats();
    return rep;
}

__global__ void pixel_l1_error_kernel(
    int num_pixels,
    const float* __restrict__ pred_chw,
    const float* __restrict__ target_chw,
    float* __restrict__ err_map
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_pixels) return;
    const float dr = fabsf(pred_chw[idx] - target_chw[idx]);
    const float dg = fabsf(pred_chw[num_pixels + idx] - target_chw[num_pixels + idx]);
    const float db = fabsf(pred_chw[2 * num_pixels + idx] - target_chw[2 * num_pixels + idx]);
    err_map[idx] = (dr + dg + db) * (1.0f / 3.0f);
}

__global__ void accumulate_alpha_error_kernel(
    int width,
    int height,
    int grid_x,
    float err_min,
    float inv_err_range,
    float loss_thresh,
    float view_weight,
    const uint2* __restrict__ tile_ranges,
    const uint32_t* __restrict__ vals_sorted,
    const float* __restrict__ proj_x,
    const float* __restrict__ proj_y,
    const float* __restrict__ conic_x,
    const float* __restrict__ conic_y,
    const float* __restrict__ conic_z,
    const float* __restrict__ opac_act,
    const float* __restrict__ err_map,
    float* __restrict__ out_importance,
    float* __restrict__ out_err
) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * kTileX + tx;
    const int px = blockIdx.x * kTileX + tx;
    const int py = blockIdx.y * kTileY + ty;
    const bool inside = (px < width && py < height);

    const float fx = static_cast<float>(px);
    const float fy = static_cast<float>(py);
    const float err_norm = inside
        ? fminf(fmaxf((err_map[py * width + px] - err_min) * inv_err_range, 0.0f), 1.0f)
        : 0.0f;
    const bool is_high_err = inside && (err_norm > loss_thresh);

    const uint2 range = tile_ranges[blockIdx.y * grid_x + blockIdx.x];
    const uint32_t rounds = (range.y > range.x) ? ((range.y - range.x + kThreads - 1) / kThreads) : 0;
    uint32_t to_do = range.y - range.x;

    __shared__ uint32_t s_id[kThreads];
    __shared__ float3 s_xy_op[kThreads];
    __shared__ float3 s_conic[kThreads];

    float T = 1.0f;
    bool done = !inside;

    for (uint32_t r = 0; r < rounds; ++r, to_do -= kThreads) {
        const uint32_t num_done = __syncthreads_count(done);
        if (num_done == kThreads) break;

        const uint32_t progress = r * kThreads + tid;
        if (range.x + progress < range.y) {
            const uint32_t gid = vals_sorted[range.x + progress];
            s_id[tid] = gid;
            s_xy_op[tid] = make_float3(proj_x[gid], proj_y[gid], opac_act[gid]);
            s_conic[tid] = make_float3(conic_x[gid], conic_y[gid], conic_z[gid]);
        }
        __syncthreads();

        const uint32_t batch_end = min(static_cast<uint32_t>(kThreads), to_do);
        if (!done) {
            for (uint32_t j = 0; j < batch_end; ++j) {
                const float3 xy_op = s_xy_op[j];
                const float3 con = s_conic[j];
                const float dx = xy_op.x - fx;
                const float dy = xy_op.y - fy;
                const float power = -0.5f * (con.x * dx * dx + con.z * dy * dy) - con.y * dx * dy;
                if (power > 0.0f) continue;

                const float alpha = fminf(0.99f, xy_op.z * expf(power));
                if (alpha < (1.0f / 255.0f)) continue;

                const float test_T = T * (1.0f - alpha);
                if (test_T < 0.0001f) {
                    done = true;
                    break;
                }

                const float w = alpha * T;
                const uint32_t gid = s_id[j];
                atomicAdd(&out_err[gid], w * view_weight * err_norm);
                if (is_high_err) {
                    atomicAdd(&out_importance[gid], w);
                }
                T = test_T;
            }
        }
    }
}

void Rasterizer::score_view_alpha_error(
    GaussianModel& model,
    const CameraView& cam,
    const uint8_t* gt_rgb_u8,
    float loss_thresh,
    DeviceBuffer<float>& out_importance,
    DeviceBuffer<float>& out_err
) {
    const size_t n = model.count;
    if (n == 0) return;

    ensure_geometry_buffers(model.capacity);
    ensure_image_buffers(cam.width, cam.height);

    const int npix = cam.width * cam.height;
    const int grid_x = (cam.width + kTileX - 1) / kTileX;
    const int grid_y = (cam.height + kTileY - 1) / kTileY;
    const size_t num_tiles = static_cast<size_t>(grid_x) * static_cast<size_t>(grid_y);

    gt_u8_dev_.upload(gt_rgb_u8, static_cast<size_t>(npix) * 3);
    unpack_gt_rgb_kernel<<<(npix + kThreads - 1) / kThreads, kThreads>>>(
        gt_u8_dev_.data(), gt_rgb_.data(), npix
    );
    CUDA_CHECK_LAST();

    tile_ranges_.zero();
    GaussianDeviceView view = model.view();
    const uint32_t blocks_g = static_cast<uint32_t>((n + kThreads - 1) / kThreads);

    preprocess_forward_kernel<<<blocks_g, kThreads>>>(
        view, cam, grid_x, grid_y,
        proj_x_.data(), proj_y_.data(), depths_.data(),
        conic_x_.data(), conic_y_.data(), conic_z_.data(),
        rgb_r_.data(), rgb_g_.data(), rgb_b_.data(),
        clamped_r_.data(), clamped_g_.data(), clamped_b_.data(),
        opac_act_.data(), radii_.data(), tiles_touched_.data()
    );
    CUDA_CHECK_LAST();

    size_t scan_bytes = 0;
    CUDA_CHECK(cub::DeviceScan::InclusiveSum(
        nullptr, scan_bytes, tiles_touched_.data(), point_offsets_.data(), n
    ));
    if (scan_temp_.size() < scan_bytes) {
        scan_temp_.allocate(std::max<size_t>(scan_bytes, 4096));
    }
    CUDA_CHECK(cub::DeviceScan::InclusiveSum(
        scan_temp_.data(), scan_bytes, tiles_touched_.data(), point_offsets_.data(), n
    ));

    uint32_t num_rendered = 0;
    CUDA_CHECK(cudaMemcpy(&num_rendered, point_offsets_.data() + (n - 1), sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (num_rendered == 0) return;

    ensure_sort_buffers(num_rendered);
    duplicate_with_keys_kernel<<<blocks_g, kThreads>>>(
        n, grid_x, grid_y,
        proj_x_.data(), proj_y_.data(), depths_.data(),
        radii_.data(), point_offsets_.data(),
        keys_unsorted_.data(), vals_unsorted_.data()
    );
    CUDA_CHECK_LAST();

    int tile_bits = 1;
    while ((1u << tile_bits) < static_cast<uint32_t>(num_tiles) && tile_bits < 32) {
        ++tile_bits;
    }
    const int end_bit = 32 + tile_bits;

    size_t sort_bytes = 0;
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
        nullptr, sort_bytes,
        keys_unsorted_.data(), keys_sorted_.data(),
        vals_unsorted_.data(), vals_sorted_.data(),
        num_rendered, 0, end_bit
    ));
    if (sort_temp_.size() < sort_bytes) {
        sort_temp_.allocate(std::max<size_t>(sort_bytes, 4096));
    }
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
        sort_temp_.data(), sort_bytes,
        keys_unsorted_.data(), keys_sorted_.data(),
        vals_unsorted_.data(), vals_sorted_.data(),
        num_rendered, 0, end_bit
    ));

    identify_tile_ranges_kernel<<<(num_rendered + kThreads - 1) / kThreads, kThreads>>>(
        num_rendered, keys_sorted_.data(), tile_ranges_.data()
    );
    CUDA_CHECK_LAST();

    const dim3 block_tile(kTileX, kTileY);
    const dim3 grid_tile(grid_x, grid_y);
    render_forward_kernel<<<grid_tile, block_tile>>>(
        cam.width, cam.height, grid_x,
        cam.bg[0], cam.bg[1], cam.bg[2],
        tile_ranges_.data(), vals_sorted_.data(),
        proj_x_.data(), proj_y_.data(),
        conic_x_.data(), conic_y_.data(), conic_z_.data(),
        opac_act_.data(),
        rgb_r_.data(), rgb_g_.data(), rgb_b_.data(),
        render_rgb_.data(), final_T_.data(), n_contrib_.data()
    );
    CUDA_CHECK_LAST();

    // Reuse ssim_dL_dmu_ (already >= npix * 3 floats) as per-pixel L1 error map.
    float* d_err_map = ssim_dL_dmu_.data();
    pixel_l1_error_kernel<<<(npix + kThreads - 1) / kThreads, kThreads>>>(
        npix, render_rgb_.data(), gt_rgb_.data(), d_err_map
    );
    CUDA_CHECK_LAST();

    // Compute min, max, and mean error on host (fast for ~1M pixels) for view normalization.
    std::vector<float> h_err(static_cast<size_t>(npix));
    CUDA_CHECK(cudaMemcpy(h_err.data(), d_err_map, static_cast<size_t>(npix) * sizeof(float), cudaMemcpyDeviceToHost));
    float err_min = h_err[0], err_max = h_err[0];
    double err_sum = 0.0;
    for (int i = 0; i < npix; ++i) {
        const float e = h_err[i];
        if (e < err_min) err_min = e;
        if (e > err_max) err_max = e;
        err_sum += static_cast<double>(e);
    }
    const float inv_range = 1.0f / std::max(err_max - err_min, 1e-6f);
    const float view_weight = std::max(static_cast<float>(err_sum / static_cast<double>(npix)), 1e-5f);

    accumulate_alpha_error_kernel<<<grid_tile, block_tile>>>(
        cam.width, cam.height, grid_x,
        err_min, inv_range, loss_thresh, view_weight,
        tile_ranges_.data(), vals_sorted_.data(),
        proj_x_.data(), proj_y_.data(),
        conic_x_.data(), conic_y_.data(), conic_z_.data(),
        opac_act_.data(), d_err_map,
        out_importance.data(), out_err.data()
    );
    CUDA_CHECK_LAST();
}

void Rasterizer::release_scratch() {
    proj_x_.free(); proj_y_.free(); depths_.free();
    conic_x_.free(); conic_y_.free(); conic_z_.free();
    rgb_r_.free(); rgb_g_.free(); rgb_b_.free();
    clamped_r_.free(); clamped_g_.free(); clamped_b_.free();
    opac_act_.free(); radii_.free(); tiles_touched_.free(); point_offsets_.free();
    dL_dxy_x_.free(); dL_dxy_y_.free();
    dL_dconic_x_.free(); dL_dconic_y_.free(); dL_dconic_z_.free();
    dL_drgb_r_.free(); dL_drgb_g_.free(); dL_drgb_b_.free();
    dL_dopac_act_.free();
    tile_ranges_.free();
    scan_temp_.free(); sort_temp_.free();
    keys_unsorted_.free(); keys_sorted_.free();
    vals_unsorted_.free(); vals_sorted_.free();
    sort_capacity_ = 0;
    if (upload_done_) {
        cudaEventDestroy(upload_done_);
        upload_done_ = nullptr;
    }
    if (upload_stream_) {
        cudaStreamDestroy(upload_stream_);
        upload_stream_ = nullptr;
    }
    if (gt_u8_pinned_) {
        cudaFreeHost(gt_u8_pinned_);
        gt_u8_pinned_ = nullptr;
        gt_u8_pinned_bytes_ = 0;
    }
    has_prefetched_ = false;
    gt_u8_prefetch_dev_.free();
    gt_u8_dev_.free(); gt_rgb_.free(); render_rgb_.free(); dL_drgb_.free();
    final_T_.free(); n_contrib_.free();
    ssim_dL_dmu_.free(); ssim_dL_dsig2_.free(); ssim_dL_dsigxy_.free();
    loss_accum_.free();
    img_w_ = img_h_ = 0;
}

size_t Rasterizer::scratch_bytes() const noexcept {
    return proj_x_.bytes() + proj_y_.bytes() + depths_.bytes() +
           conic_x_.bytes() + conic_y_.bytes() + conic_z_.bytes() +
           rgb_r_.bytes() + rgb_g_.bytes() + rgb_b_.bytes() +
           clamped_r_.bytes() + clamped_g_.bytes() + clamped_b_.bytes() +
           opac_act_.bytes() + radii_.bytes() + tiles_touched_.bytes() + point_offsets_.bytes() +
           dL_dxy_x_.bytes() + dL_dxy_y_.bytes() +
           dL_dconic_x_.bytes() + dL_dconic_y_.bytes() + dL_dconic_z_.bytes() +
           dL_drgb_r_.bytes() + dL_drgb_g_.bytes() + dL_drgb_b_.bytes() +
           dL_dopac_act_.bytes() + tile_ranges_.bytes() +
           scan_temp_.bytes() + sort_temp_.bytes() +
           keys_unsorted_.bytes() + keys_sorted_.bytes() +
           vals_unsorted_.bytes() + vals_sorted_.bytes() +
           gt_u8_dev_.bytes() + gt_rgb_.bytes() + render_rgb_.bytes() + dL_drgb_.bytes() +
           final_T_.bytes() + n_contrib_.bytes() +
           ssim_dL_dmu_.bytes() + ssim_dL_dsig2_.bytes() + ssim_dL_dsigxy_.bytes() +
           loss_accum_.bytes();
}

} // namespace fluxgs
