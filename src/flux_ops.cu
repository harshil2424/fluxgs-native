#include "flux_ops.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <numeric>
#include <random>
#include <vector>

#include <cub/cub.cuh>
#include <glm/glm.hpp>

namespace fluxgs {
namespace {

constexpr int kThreads = 256;
constexpr float kTwoPi = 6.2831853071795864769f;
constexpr float kFourPi = 12.5663706143591729538f;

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

double query_used_vram_mb_local() {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0.0;
    return static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
}

// Precomputed SH basis values for K uniform spherical sample directions:
//   Y1: [K * 3]  -> (-C1*y, C1*z, -C1*x) matching sh_l1 slot order
//   Y23: [K * 12] -> degrees 2 & 3 matching sh_l23 slot order
__global__ void mc_sh3_to_sh1_kernel(
    GaussianDeviceView g,
    int num_samples,
    const float* __restrict__ Y1,
    const float* __restrict__ Y23,
    float dc_blend,
    float l1_blend,
    double* __restrict__ stats_sum_energy,
    float* __restrict__ out_max_energy
) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= g.count) return;
    const size_t cap = g.capacity;

    // Load SH2/SH3 coefficients into registers (3 channels x 12 coeffs).
    float c23[3][12];
    for (int ch = 0; ch < 3; ++ch) {
        const size_t base = static_cast<size_t>(ch * 12) * cap + gid;
        for (int k = 0; k < 12; ++k) {
            c23[ch][k] = g.sh_l23[base + static_cast<size_t>(k) * cap];
        }
    }

    // Accumulate MC projection of positive residual max(0, SH3 - SH1) onto SH0 & SH1.
    float proj0[3] = {0.0f, 0.0f, 0.0f};
    float proj1[3][3] = {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}};
    float energy_sum = 0.0f;

    for (int s = 0; s < num_samples; ++s) {
        const float* y1 = Y1 + s * 3;
        const float* y23 = Y23 + s * 12;

        for (int ch = 0; ch < 3; ++ch) {
            float res = 0.0f;
            #pragma unroll
            for (int k = 0; k < 12; ++k) {
                res += c23[ch][k] * y23[k];
            }
            const float pos_res = fmaxf(res, 0.0f);
            energy_sum += pos_res;
            proj0[ch] += pos_res * kC0;
            proj1[ch][0] += pos_res * y1[0];
            proj1[ch][1] += pos_res * y1[1];
            proj1[ch][2] += pos_res * y1[2];
        }
    }

    const float weight = kFourPi / static_cast<float>(num_samples);
    const float max_dc_delta = 0.25f / kC0;

    g.sh_dc_r[gid] += fminf(weight * proj0[0] * dc_blend, max_dc_delta);
    g.sh_dc_g[gid] += fminf(weight * proj0[1] * dc_blend, max_dc_delta);
    g.sh_dc_b[gid] += fminf(weight * proj0[2] * dc_blend, max_dc_delta);

    for (int ch = 0; ch < 3; ++ch) {
        const size_t base1 = static_cast<size_t>(ch * 3) * cap + gid;
        for (int k = 0; k < 3; ++k) {
            g.sh_l1[base1 + static_cast<size_t>(k) * cap] += weight * proj1[ch][k] * l1_blend;
        }
    }

    const float mean_e = energy_sum / static_cast<float>(3 * num_samples);
    atomicAdd(stats_sum_energy, static_cast<double>(mean_e));
    // Non-negative float bit trick for atomic max.
    atomicMax(reinterpret_cast<unsigned int*>(out_max_energy), __float_as_uint(fmaxf(mean_e, 0.0f)));
}

__device__ __forceinline__ void quat_to_rot_flux(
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

__device__ __forceinline__ float rand_uniform_flux(uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return (static_cast<float>(state & 0x00FFFFFFu) + 0.5f) / 16777216.0f;
}

__device__ __forceinline__ float rand_normal_flux(uint32_t& state) {
    const float u1 = fmaxf(rand_uniform_flux(state), 1e-6f);
    const float u2 = rand_uniform_flux(state);
    return sqrtf(-2.0f * logf(u1)) * cosf(kTwoPi * u2);
}

glm::vec3 estimate_scene_center(const std::vector<ColmapImage>& images) {
    glm::mat3 A(0.0f);
    glm::vec3 b(0.0f);
    const glm::mat3 I(1.0f);
    for (const auto& img : images) {
        // Camera look-at ray in world space = 3rd row of R_w2c (= 3rd column of R_c2w).
        const glm::vec3 d(img.R_w2c[0][2], img.R_w2c[1][2], img.R_w2c[2][2]);
        const float dlen = glm::length(d);
        if (dlen < 1e-6f) continue;
        const glm::vec3 dn = d / dlen;
        const glm::mat3 P = I - glm::outerProduct(dn, dn);
        A += P;
        b += P * img.cam_center;
    }
    // Small ridge term guards degenerate / colinear camera trajectories.
    A += glm::mat3(1e-4f);
    const float det = glm::determinant(A);
    if (std::fabs(det) < 1e-8f || !std::isfinite(det)) {
        glm::vec3 mean(0.0f);
        for (const auto& img : images) mean += img.cam_center;
        return mean / static_cast<float>(std::max<size_t>(1, images.size()));
    }
    return glm::inverse(A) * b;
}

} // namespace

FluxAggregateReport flux_aggregate_sh3_to_sh1_mc(
    GaussianModel& model,
    int num_samples,
    float dc_blend,
    float l1_blend,
    uint32_t seed
) {
    FluxAggregateReport rep;
    rep.num_samples = num_samples;
    if (!model.has_sh_l23 || !model.sh_l23 || model.count == 0) {
        return rep;
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    rep.vram_before_mb = query_used_vram_mb_local();

    // Generate uniform spherical samples and precompute real SH basis (degrees 1..3).
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist01(0.0f, 1.0f);

    std::vector<float> h_Y1(static_cast<size_t>(num_samples) * 3);
    std::vector<float> h_Y23(static_cast<size_t>(num_samples) * 12);

    for (int s = 0; s < num_samples; ++s) {
        const float xi = dist01(rng);
        const float theta = std::acos(std::clamp(1.0f - 2.0f * xi, -1.0f, 1.0f));
        const float phi = dist01(rng) * kTwoPi;
        const float sin_t = std::sin(theta);
        const float x = sin_t * std::cos(phi);
        const float y = sin_t * std::sin(phi);
        const float z = std::cos(theta);

        const float xx = x * x, yy = y * y, zz = z * z;
        const float xy = x * y, yz = y * z, xz = x * z;

        float* y1 = h_Y1.data() + static_cast<size_t>(s) * 3;
        y1[0] = -kC1 * y;
        y1[1] =  kC1 * z;
        y1[2] = -kC1 * x;

        float* y23 = h_Y23.data() + static_cast<size_t>(s) * 12;
        y23[0]  = kC2_0 * xy;
        y23[1]  = kC2_1 * yz;
        y23[2]  = kC2_2 * (2.0f * zz - xx - yy);
        y23[3]  = kC2_3 * xz;
        y23[4]  = kC2_4 * (xx - yy);
        y23[5]  = kC3_0 * y * (3.0f * xx - yy);
        y23[6]  = kC3_1 * xy * z;
        y23[7]  = kC3_2 * y * (4.0f * zz - xx - yy);
        y23[8]  = kC3_3 * z * (2.0f * zz - 3.0f * xx - 3.0f * yy);
        y23[9]  = kC3_4 * x * (4.0f * zz - xx - yy);
        y23[10] = kC3_5 * z * (xx - yy);
        y23[11] = kC3_6 * x * (xx - 3.0f * yy);
    }

    DeviceBuffer<float> d_Y1, d_Y23, d_max_e;
    DeviceBuffer<double> d_sum_e;
    d_Y1.allocate(h_Y1.size());
    d_Y23.allocate(h_Y23.size());
    d_sum_e.allocate_zero(1);
    d_max_e.allocate_zero(1);
    d_Y1.upload(h_Y1.data(), h_Y1.size());
    d_Y23.upload(h_Y23.data(), h_Y23.size());

    const uint32_t blocks = static_cast<uint32_t>((model.count + kThreads - 1) / kThreads);
    mc_sh3_to_sh1_kernel<<<blocks, kThreads>>>(
        model.view(), num_samples, d_Y1.data(), d_Y23.data(),
        dc_blend, l1_blend, d_sum_e.data(), d_max_e.data()
    );
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    double h_sum_e = 0.0;
    float h_max_e = 0.0f;
    d_sum_e.download(&h_sum_e, 1);
    d_max_e.download(&h_max_e, 1);
    rep.mean_residual_energy = static_cast<float>(h_sum_e / static_cast<double>(model.count));
    rep.max_residual_energy = h_max_e;

    // Free temp MC buffers before measuring final model VRAM drop.
    d_Y1.free();
    d_Y23.free();
    d_sum_e.free();
    d_max_e.free();

    // Immediately cudaFree() SH2/SH3 parameter, gradient, and Adam m/v buffers.
    rep.bytes_freed_model = model.free_high_order_sh();
    CUDA_CHECK(cudaDeviceSynchronize());
    rep.vram_after_mb = query_used_vram_mb_local();

    return rep;
}

std::vector<size_t> select_stratified_cameras(
    const std::vector<ColmapImage>& images,
    int num_cams,
    int azimuth_bins,
    int elevation_bins,
    uint32_t seed
) {
    const size_t n = images.size();
    std::vector<size_t> result;
    if (n == 0 || num_cams <= 0) return result;
    if (static_cast<int>(n) <= num_cams) {
        result.resize(n);
        std::iota(result.begin(), result.end(), 0);
        return result;
    }

    const glm::vec3 center = estimate_scene_center(images);
    std::map<int, std::vector<size_t>> bins;
    constexpr float kPi = 3.14159265358979323846f;

    for (size_t i = 0; i < n; ++i) {
        const glm::vec3 rel = images[i].cam_center - center;
        const float r = glm::length(rel) + 1e-8f;
        const float az = std::atan2(rel.y, rel.x); // [-pi, pi]
        const float el = std::asin(std::clamp(rel.z / r, -1.0f, 1.0f)); // [-pi/2, pi/2]

        const int az_idx = std::clamp(
            static_cast<int>(((az + kPi) / kTwoPi) * static_cast<float>(azimuth_bins)),
            0, azimuth_bins - 1
        );
        const int el_idx = std::clamp(
            static_cast<int>(((el + 0.5f * kPi) / kPi) * static_cast<float>(elevation_bins)),
            0, elevation_bins - 1
        );
        const int bin_id = az_idx * elevation_bins + el_idx;
        bins[bin_id].push_back(i);
    }

    std::mt19937 rng(seed);
    std::vector<size_t> chosen;
    chosen.reserve(bins.size());
    for (auto& kv : bins) {
        auto& list = kv.second;
        std::uniform_int_distribution<size_t> pick(0, list.size() - 1);
        chosen.push_back(list[pick(rng)]);
    }

    // If fewer than num_cams occupied bins, top up with unused cameras.
    std::shuffle(chosen.begin(), chosen.end(), rng);
    if (static_cast<int>(chosen.size()) > num_cams) {
        chosen.resize(static_cast<size_t>(num_cams));
    } else if (static_cast<int>(chosen.size()) < num_cams) {
        std::vector<uint8_t> used(n, 0);
        for (size_t idx : chosen) used[idx] = 1;
        std::vector<size_t> rem;
        for (size_t i = 0; i < n; ++i) {
            if (!used[i]) rem.push_back(i);
        }
        std::shuffle(rem.begin(), rem.end(), rng);
        for (size_t idx : rem) {
            if (static_cast<int>(chosen.size()) >= num_cams) break;
            chosen.push_back(idx);
        }
    }

    std::sort(chosen.begin(), chosen.end());
    return chosen;
}

float compute_quantile_cub(
    const DeviceBuffer<float>& scores,
    size_t count,
    float quantile
) {
    if (count == 0) return 0.0f;
    quantile = std::clamp(quantile, 0.0f, 1.0f);

    DeviceBuffer<float> d_in, d_sorted;
    d_in.allocate(count);
    d_sorted.allocate(count);
    CUDA_CHECK(cudaMemcpy(d_in.data(), scores.data(), count * sizeof(float), cudaMemcpyDeviceToDevice));

    size_t temp_bytes = 0;
    CUDA_CHECK(cub::DeviceRadixSort::SortKeys(
        nullptr, temp_bytes, d_in.data(), d_sorted.data(), count
    ));
    DeviceBuffer<uint8_t> d_temp;
    d_temp.allocate(std::max<size_t>(temp_bytes, 4096));
    CUDA_CHECK(cub::DeviceRadixSort::SortKeys(
        d_temp.data(), temp_bytes, d_in.data(), d_sorted.data(), count
    ));

    const size_t q_idx = std::min<size_t>(
        count - 1,
        static_cast<size_t>(std::llround(quantile * static_cast<float>(count - 1)))
    );
    float val = 0.0f;
    CUDA_CHECK(cudaMemcpy(&val, d_sorted.data() + q_idx, sizeof(float), cudaMemcpyDeviceToHost));
    return val;
}

// Precomputes jittered world positions for the 2 * num_split child Gaussians into tiny
// temporary arrays (2 * num_split floats each) so pos_x/y/z can be compacted one array at a time.
__global__ void compute_split_positions_kernel(
    GaussianDeviceView src,
    const uint32_t* __restrict__ split_src_idx,
    size_t num_split,
    float* __restrict__ out_px,
    float* __restrict__ out_py,
    float* __restrict__ out_pz,
    uint32_t seed
) {
    const size_t split_i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (split_i >= 2 * num_split) return;
    const size_t s = split_src_idx[split_i >> 1];

    uint32_t rng = seed ^ static_cast<uint32_t>(split_i * 747796405u + 2891336453u);
    const float sx = expf(fminf(fmaxf(src.scale_x[s], -12.0f), 6.0f));
    const float sy = expf(fminf(fmaxf(src.scale_y[s], -12.0f), 6.0f));
    const float sz = expf(fminf(fmaxf(src.scale_z[s], -12.0f), 6.0f));
    float qw = src.rot_w[s], qx = src.rot_x[s], qy = src.rot_y[s], qz = src.rot_z[s];
    const float qinv = rsqrtf(fmaxf(qw * qw + qx * qx + qy * qy + qz * qz, 1e-12f));
    float Rq[9];
    quat_to_rot_flux(qw * qinv, qx * qinv, qy * qinv, qz * qinv, Rq);
    const float rx = rand_normal_flux(rng) * sx;
    const float ry = rand_normal_flux(rng) * sy;
    const float rz = rand_normal_flux(rng) * sz;

    out_px[split_i] = src.pos_x[s] + Rq[0] * rx + Rq[1] * ry + Rq[2] * rz;
    out_py[split_i] = src.pos_y[s] + Rq[3] * rx + Rq[4] * ry + Rq[5] * rz;
    out_pz[split_i] = src.pos_z[s] + Rq[6] * rx + Rq[7] * ry + Rq[8] * rz;
}

__global__ void compact_scalar_array_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const uint32_t* __restrict__ keep_idx,
    size_t num_keep,
    const uint32_t* __restrict__ clone_idx,
    size_t num_clone,
    const uint32_t* __restrict__ split_idx,
    size_t num_split,
    const float* __restrict__ split_override,
    float split_delta,
    bool is_moment
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = num_keep + num_clone + 2 * num_split;
    if (tid >= total) return;

    if (tid < num_keep) {
        dst[tid] = src[keep_idx[tid]];
    } else if (tid < num_keep + num_clone) {
        dst[tid] = is_moment ? 0.0f : src[clone_idx[tid - num_keep]];
    } else {
        const size_t split_i = tid - (num_keep + num_clone);
        if (is_moment) {
            dst[tid] = 0.0f;
        } else if (split_override) {
            dst[tid] = split_override[split_i];
        } else {
            dst[tid] = src[split_idx[split_i >> 1]] + split_delta;
        }
    }
}

__global__ void compact_sh_planar_kernel(
    const float* __restrict__ src,
    size_t src_cap,
    float* __restrict__ dst,
    size_t dst_cap,
    size_t num_slots,
    const uint32_t* __restrict__ keep_idx,
    size_t num_keep,
    const uint32_t* __restrict__ clone_idx,
    size_t num_clone,
    const uint32_t* __restrict__ split_idx,
    size_t num_split,
    bool is_moment
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = num_keep + num_clone + 2 * num_split;
    if (tid >= total) return;

    size_t s = 0;
    bool zero_out = false;
    if (tid < num_keep) {
        s = keep_idx[tid];
    } else if (tid < num_keep + num_clone) {
        s = clone_idx[tid - num_keep];
        zero_out = is_moment;
    } else {
        s = split_idx[(tid - (num_keep + num_clone)) >> 1];
        zero_out = is_moment;
    }

    for (size_t k = 0; k < num_slots; ++k) {
        dst[k * dst_cap + tid] = zero_out ? 0.0f : src[k * src_cap + s];
    }
}

size_t compact_model_per_array(
    GaussianModel& model,
    const std::vector<uint32_t>& keep_idx,
    const std::vector<uint32_t>& clone_idx,
    const std::vector<uint32_t>& split_idx,
    uint32_t seed,
    size_t* out_vs_clone_bytes
) {
    const size_t num_keep = keep_idx.size();
    const size_t num_clone = clone_idx.size();
    const size_t num_split = split_idx.size();
    const size_t new_count = num_keep + num_clone + 2 * num_split;
    if (new_count == 0) {
        model.count = 0;
        return 0;
    }

    const size_t old_cap = model.capacity;
    const bool need_grow = (new_count > old_cap);
    const size_t new_cap = need_grow
        ? std::max<size_t>(new_count + 1024, (new_count * 5) / 4)
        : old_cap;

    // Estimate what a full duplicate GaussianModel allocation would have temporarily cost.
    if (out_vs_clone_bytes) {
        const size_t floats_per_g = model.has_sh_l23
            ? (14 * 3 + 4 + (kSH_L1_FLOATS + kSH_L23_FLOATS) * 3)
            : (14 * 3 + 4 + kSH_L1_FLOATS * 3);
        *out_vs_clone_bytes = floats_per_g * new_cap * sizeof(float);
    }

    size_t peak_extra = 0;
    DeviceBuffer<uint32_t> d_keep, d_clone, d_split;
    if (num_keep > 0)  { d_keep.allocate(num_keep);   d_keep.upload(keep_idx.data(), num_keep); }
    if (num_clone > 0) { d_clone.allocate(num_clone); d_clone.upload(clone_idx.data(), num_clone); }
    if (num_split > 0) { d_split.allocate(num_split); d_split.upload(split_idx.data(), num_split); }
    const size_t idx_bytes = d_keep.bytes() + d_clone.bytes() + d_split.bytes();

    // Precompute jittered positions only for the 2 * num_split children (tiny vs N).
    DeviceBuffer<float> split_px, split_py, split_pz;
    if (num_split > 0) {
        const size_t n_children = 2 * num_split;
        split_px.allocate(n_children);
        split_py.allocate(n_children);
        split_pz.allocate(n_children);
        const uint32_t sb = static_cast<uint32_t>((n_children + kThreads - 1) / kThreads);
        compute_split_positions_kernel<<<sb, kThreads>>>(
            model.view(), d_split.data(), num_split,
            split_px.data(), split_py.data(), split_pz.data(), seed
        );
        CUDA_CHECK_LAST();
    }
    const size_t split_bytes = split_px.bytes() + split_py.bytes() + split_pz.bytes();

    // Single reusable scalar temp buffer (only allocated when !need_grow).
    DeviceBuffer<float> tmp;
    if (!need_grow) {
        tmp.allocate(new_count);
    }
    peak_extra = std::max(peak_extra, idx_bytes + split_bytes + (need_grow ? new_cap * sizeof(float) : tmp.bytes()));

    const uint32_t blocks = static_cast<uint32_t>((new_count + kThreads - 1) / kThreads);
    auto compact_one = [&](DeviceBuffer<float>& buf, const float* split_ov, float split_delta, bool is_moment) {
        if (need_grow) {
            DeviceBuffer<float> next_buf;
            next_buf.allocate(new_cap);
            compact_scalar_array_kernel<<<blocks, kThreads>>>(
                buf.data(), next_buf.data(),
                d_keep.data(), num_keep,
                d_clone.data(), num_clone,
                d_split.data(), num_split,
                split_ov, split_delta, is_moment
            );
            CUDA_CHECK_LAST();
            buf = std::move(next_buf);
        } else {
            compact_scalar_array_kernel<<<blocks, kThreads>>>(
                buf.data(), tmp.data(),
                d_keep.data(), num_keep,
                d_clone.data(), num_clone,
                d_split.data(), num_split,
                split_ov, split_delta, is_moment
            );
            CUDA_CHECK_LAST();
            CUDA_CHECK(cudaMemcpy(buf.data(), tmp.data(), new_count * sizeof(float), cudaMemcpyDeviceToDevice));
        }
    };

    constexpr float kNegLogSplitFactor = -0.470003629f; // -log(1.6)

    // Compact scalar parameters + Adam m/v one array at a time.
    compact_one(model.pos_x, split_px.data(), 0.0f, false);
    compact_one(model.pos_y, split_py.data(), 0.0f, false);
    compact_one(model.pos_z, split_pz.data(), 0.0f, false);
    split_px.free(); split_py.free(); split_pz.free();

    compact_one(model.m_pos_x, nullptr, 0.0f, true); compact_one(model.v_pos_x, nullptr, 0.0f, true);
    compact_one(model.m_pos_y, nullptr, 0.0f, true); compact_one(model.v_pos_y, nullptr, 0.0f, true);
    compact_one(model.m_pos_z, nullptr, 0.0f, true); compact_one(model.v_pos_z, nullptr, 0.0f, true);

    compact_one(model.scale_x, nullptr, kNegLogSplitFactor, false);
    compact_one(model.scale_y, nullptr, kNegLogSplitFactor, false);
    compact_one(model.scale_z, nullptr, kNegLogSplitFactor, false);
    compact_one(model.m_scale_x, nullptr, 0.0f, true); compact_one(model.v_scale_x, nullptr, 0.0f, true);
    compact_one(model.m_scale_y, nullptr, 0.0f, true); compact_one(model.v_scale_y, nullptr, 0.0f, true);
    compact_one(model.m_scale_z, nullptr, 0.0f, true); compact_one(model.v_scale_z, nullptr, 0.0f, true);

    compact_one(model.rot_w, nullptr, 0.0f, false);
    compact_one(model.rot_x, nullptr, 0.0f, false);
    compact_one(model.rot_y, nullptr, 0.0f, false);
    compact_one(model.rot_z, nullptr, 0.0f, false);
    compact_one(model.m_rot_w, nullptr, 0.0f, true); compact_one(model.v_rot_w, nullptr, 0.0f, true);
    compact_one(model.m_rot_x, nullptr, 0.0f, true); compact_one(model.v_rot_x, nullptr, 0.0f, true);
    compact_one(model.m_rot_y, nullptr, 0.0f, true); compact_one(model.v_rot_y, nullptr, 0.0f, true);
    compact_one(model.m_rot_z, nullptr, 0.0f, true); compact_one(model.v_rot_z, nullptr, 0.0f, true);

    compact_one(model.opacity, nullptr, 0.0f, false);
    compact_one(model.m_opacity, nullptr, 0.0f, true); compact_one(model.v_opacity, nullptr, 0.0f, true);

    compact_one(model.sh_dc_r, nullptr, 0.0f, false);
    compact_one(model.sh_dc_g, nullptr, 0.0f, false);
    compact_one(model.sh_dc_b, nullptr, 0.0f, false);
    compact_one(model.m_sh_dc_r, nullptr, 0.0f, true); compact_one(model.v_sh_dc_r, nullptr, 0.0f, true);
    compact_one(model.m_sh_dc_g, nullptr, 0.0f, true); compact_one(model.v_sh_dc_g, nullptr, 0.0f, true);
    compact_one(model.m_sh_dc_b, nullptr, 0.0f, true); compact_one(model.v_sh_dc_b, nullptr, 0.0f, true);

    // Compact planar SH buffers one slot at a time when capacity fits, or one array at a time when growing.
    auto compact_sh = [&](DeviceBuffer<float>& buf, size_t num_slots, bool is_moment) {
        if (!buf) return;
        if (!need_grow) {
            for (size_t s = 0; s < num_slots; ++s) {
                compact_scalar_array_kernel<<<blocks, kThreads>>>(
                    buf.data() + s * old_cap, tmp.data(),
                    d_keep.data(), num_keep,
                    d_clone.data(), num_clone,
                    d_split.data(), num_split,
                    nullptr, 0.0f, is_moment
                );
                CUDA_CHECK_LAST();
                CUDA_CHECK(cudaMemcpy(buf.data() + s * old_cap, tmp.data(), new_count * sizeof(float), cudaMemcpyDeviceToDevice));
            }
        } else {
            DeviceBuffer<float> next_sh;
            next_sh.allocate_zero(num_slots * new_cap);
            peak_extra = std::max(peak_extra, idx_bytes + tmp.bytes() + next_sh.bytes());
            compact_sh_planar_kernel<<<blocks, kThreads>>>(
                buf.data(), old_cap, next_sh.data(), new_cap, num_slots,
                d_keep.data(), num_keep,
                d_clone.data(), num_clone,
                d_split.data(), num_split,
                is_moment
            );
            CUDA_CHECK_LAST();
            buf = std::move(next_sh);
        }
    };

    compact_sh(model.sh_l1, kSH_L1_FLOATS, false);
    compact_sh(model.m_sh_l1, kSH_L1_FLOATS, true);
    compact_sh(model.v_sh_l1, kSH_L1_FLOATS, true);
    if (model.has_sh_l23 && model.sh_l23) {
        compact_sh(model.sh_l23, kSH_L23_FLOATS, false);
        compact_sh(model.m_sh_l23, kSH_L23_FLOATS, true);
        compact_sh(model.v_sh_l23, kSH_L23_FLOATS, true);
    }

    tmp.free();

    // Only reallocate gradient & stat buffers when capacity actually grew.
    if (need_grow) {
        model.g_pos_x.allocate_zero(new_cap); model.g_pos_y.allocate_zero(new_cap); model.g_pos_z.allocate_zero(new_cap);
        model.g_scale_x.allocate_zero(new_cap); model.g_scale_y.allocate_zero(new_cap); model.g_scale_z.allocate_zero(new_cap);
        model.g_rot_w.allocate_zero(new_cap); model.g_rot_x.allocate_zero(new_cap); model.g_rot_y.allocate_zero(new_cap); model.g_rot_z.allocate_zero(new_cap);
        model.g_opacity.allocate_zero(new_cap);
        model.g_sh_dc_r.allocate_zero(new_cap); model.g_sh_dc_g.allocate_zero(new_cap); model.g_sh_dc_b.allocate_zero(new_cap);
        model.g_sh_l1.allocate_zero(kSH_L1_FLOATS * new_cap);
        if (model.has_sh_l23) {
            model.g_sh_l23.allocate_zero(kSH_L23_FLOATS * new_cap);
        }
        model.xyz_grad_accum.allocate_zero(new_cap);
        model.xyz_grad_denom.allocate_zero(new_cap);
        model.max_radii2d.allocate_zero(new_cap);
        model.flux_view_err_accum.allocate_zero(new_cap);
        model.capacity = new_cap;
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    model.count = new_count;
    model.reset_densify_stats();
    model.reset_flux_view_errors();
    return peak_extra;
}

FluxDensifyReport flux_densify_and_prune(
    GaussianModel& model,
    const DeviceBuffer<float>& flux_importance,
    const DeviceBuffer<float>& flux_err,
    const TrainHyperparams& hp,
    float importance_quantile,
    float pruning_quantile,
    bool prune_big_world_scale,
    size_t views_scored,
    uint32_t seed
) {
    FluxDensifyReport rep;
    rep.views_scored = views_scored;
    const size_t n = model.count;
    if (n == 0) return rep;

    // Quantile thresholds computed directly on GPU via CUB RadixSort.
    rep.importance_thresh = compute_quantile_cub(flux_importance, n, importance_quantile);
    rep.prune_thresh = compute_quantile_cub(flux_err, n, pruning_quantile);

    std::vector<float> h_grad(n), h_op(n), h_sx(n), h_sy(n), h_sz(n);
    std::vector<float> h_imp(n), h_err(n);
    std::vector<uint32_t> h_denom(n);

    model.xyz_grad_accum.download(h_grad.data(), n);
    model.xyz_grad_denom.download(h_denom.data(), n);
    model.opacity.download(h_op.data(), n);
    model.scale_x.download(h_sx.data(), n);
    model.scale_y.download(h_sy.data(), n);
    model.scale_z.download(h_sz.data(), n);
    flux_importance.download(h_imp.data(), n);
    flux_err.download(h_err.data(), n);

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
        // Flux-GS multi-view alpha-guided extra prune for dim low-contribution primitives.
        const bool flux_prune = prune_big_world_scale && (op_act < 0.05f) && (h_err[i] <= rep.prune_thresh);

        if (bad_val || too_transparent || too_big || flux_prune) {
            ++rep.pruned;
            if (flux_prune && !bad_val && !too_transparent && !too_big) {
                ++rep.pruned_by_flux;
            }
            continue;
        }

        const float avg_grad = (h_denom[i] > 0) ? (h_grad[i] / static_cast<float>(h_denom[i])) : 0.0f;
        const bool high_imp = (h_imp[i] >= rep.importance_thresh) && (h_imp[i] > 0.0f);
        const bool can_grow = (keep_idx.size() + clone_idx.size() + 2 * split_idx.size() + 2) < hp.max_gaussians;

        if (avg_grad >= hp.grad_threshold && high_imp && can_grow) {
            if (max_s <= clone_scale_thresh) {
                keep_idx.push_back(static_cast<uint32_t>(i));
                clone_idx.push_back(static_cast<uint32_t>(i));
            } else {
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
        model.reset_flux_view_errors();
        return rep;
    }

    rep.compact_extra_bytes = compact_model_per_array(
        model, keep_idx, clone_idx, split_idx, seed, &rep.compact_vs_clone_bytes
    );
    return rep;
}

size_t flux_final_prune(
    GaussianModel& model,
    const DeviceBuffer<float>& flux_err,
    float min_opacity,
    float pruning_quantile
) {
    const size_t n = model.count;
    if (n == 0) return 0;
    const float q_thresh = compute_quantile_cub(flux_err, n, pruning_quantile);

    std::vector<float> h_op(n), h_err(n);
    model.opacity.download(h_op.data(), n);
    flux_err.download(h_err.data(), n);

    std::vector<uint32_t> keep_idx;
    keep_idx.reserve(n);
    size_t pruned = 0;
    for (size_t i = 0; i < n; ++i) {
        const float op_act = 1.0f / (1.0f + std::exp(-h_op[i]));
        if (!std::isfinite(op_act) || (op_act < min_opacity && h_err[i] <= q_thresh)) {
            ++pruned;
        } else {
            keep_idx.push_back(static_cast<uint32_t>(i));
        }
    }

    if (pruned == 0 || keep_idx.empty()) return 0;
    compact_model_per_array(model, keep_idx, {}, {}, 0, nullptr);
    return pruned;
}

} // namespace fluxgs
