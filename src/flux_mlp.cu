#include "flux_mlp.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace fluxgs {
namespace {

constexpr int kThreads = 256;
constexpr int kSplitK = 8; // Splits N across blocks to saturate all SMs with tiny atomic overhead.

// Offsets into packed parameter buffer [W0, b0, W1, b1, W2, b2, W3, b3].
constexpr size_t kOffW0 = 0;
constexpr size_t kOffB0 = kOffW0 + ShEnhancementMLP::kInDim * ShEnhancementMLP::kH1Dim;
constexpr size_t kOffW1 = kOffB0 + ShEnhancementMLP::kH1Dim;
constexpr size_t kOffB1 = kOffW1 + ShEnhancementMLP::kH1Dim * ShEnhancementMLP::kH2Dim;
constexpr size_t kOffW2 = kOffB1 + ShEnhancementMLP::kH2Dim;
constexpr size_t kOffB2 = kOffW2 + ShEnhancementMLP::kH2Dim * ShEnhancementMLP::kH3Dim;
constexpr size_t kOffW3 = kOffB2 + ShEnhancementMLP::kH3Dim;
constexpr size_t kOffB3 = kOffW3 + ShEnhancementMLP::kH3Dim * ShEnhancementMLP::kOutDim;

__device__ __forceinline__ float sigmoidf_mlp(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

// Forward kernel using coalesced SoA layout [dim, stride] for cached chunk activations.
__global__ void sh_mlp_forward_soa_kernel(
    GaussianDeviceView g,
    size_t start_gid,
    size_t chunk_count,
    size_t act_stride,
    const float* __restrict__ params,
    float* __restrict__ act_x,
    float* __restrict__ act_h1,
    float* __restrict__ act_h2,
    float* __restrict__ act_h3,
    float* __restrict__ out_dc_r,
    float* __restrict__ out_dc_g,
    float* __restrict__ out_dc_b,
    float* __restrict__ out_l1,
    bool save_acts,
    bool add_to_base,
    double* __restrict__ offset_l1_sum
) {
    const size_t local_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (local_idx >= chunk_count) return;
    const size_t gid = start_gid + local_idx;
    if (gid >= g.count) return;
    const size_t cap = g.capacity;

    constexpr int I = ShEnhancementMLP::kInDim;
    constexpr int H1 = ShEnhancementMLP::kH1Dim;
    constexpr int H2 = ShEnhancementMLP::kH2Dim;
    constexpr int H3 = ShEnhancementMLP::kH3Dim;
    constexpr int O = ShEnhancementMLP::kOutDim;

    // 1) Build 23-dim intrinsic feature vector matching Flux-GS SHSNN.
    float sh_raw[12];
    sh_raw[0] = g.sh_dc_r[gid];
    sh_raw[1] = g.sh_dc_g[gid];
    sh_raw[2] = g.sh_dc_b[gid];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        sh_raw[3 + k * 3 + 0] = g.sh_l1[static_cast<size_t>(0 * 3 + k) * cap + gid];
        sh_raw[3 + k * 3 + 1] = g.sh_l1[static_cast<size_t>(1 * 3 + k) * cap + gid];
        sh_raw[3 + k * 3 + 2] = g.sh_l1[static_cast<size_t>(2 * 3 + k) * cap + gid];
    }

    float sh_n2 = 1e-12f;
    #pragma unroll
    for (int i = 0; i < 12; ++i) sh_n2 += sh_raw[i] * sh_raw[i];
    const float sh_inv = rsqrtf(sh_n2);

    float x[I];
    #pragma unroll
    for (int i = 0; i < 12; ++i) x[i] = sh_raw[i] * sh_inv;

    x[12] = sigmoidf_mlp(g.opacity[gid]);

    const float sx = expf(fminf(fmaxf(g.scale_x[gid], -12.0f), 6.0f));
    const float sy = expf(fminf(fmaxf(g.scale_y[gid], -12.0f), 6.0f));
    const float sz = expf(fminf(fmaxf(g.scale_z[gid], -12.0f), 6.0f));
    const float s_inv = rsqrtf(fmaxf(sx * sx + sy * sy + sz * sz, 1e-12f));
    x[13] = sx * s_inv;
    x[14] = sy * s_inv;
    x[15] = sz * s_inv;

    x[16] = g.pos_x[gid];
    x[17] = g.pos_y[gid];
    x[18] = g.pos_z[gid];

    const float rw = g.rot_w[gid], rx = g.rot_x[gid], ry = g.rot_y[gid], rz = g.rot_z[gid];
    const float r_inv = rsqrtf(fmaxf(rw * rw + rx * rx + ry * ry + rz * rz, 1e-12f));
    x[19] = rw * r_inv;
    x[20] = rx * r_inv;
    x[21] = ry * r_inv;
    x[22] = rz * r_inv;

    if (save_acts) {
        for (int i = 0; i < I; ++i) act_x[static_cast<size_t>(i) * act_stride + local_idx] = x[i];
    }

    // 2) Layer 0: Linear(23 -> 128) + ReLU
    const float* W0 = params + kOffW0;
    const float* b0 = params + kOffB0;
    float h1[H1];
    for (int o = 0; o < H1; ++o) {
        float sum = b0[o];
        const float* row = W0 + o * I;
        #pragma unroll
        for (int i = 0; i < I; ++i) sum += row[i] * x[i];
        const float v = fmaxf(0.0f, sum);
        h1[o] = v;
        if (save_acts) act_h1[static_cast<size_t>(o) * act_stride + local_idx] = v;
    }

    // 3) Layer 1: Linear(128 -> 64) + ReLU
    const float* W1 = params + kOffW1;
    const float* b1 = params + kOffB1;
    float h2[H2];
    for (int o = 0; o < H2; ++o) {
        float sum = b1[o];
        const float* row = W1 + o * H1;
        for (int i = 0; i < H1; ++i) sum += row[i] * h1[i];
        const float v = fmaxf(0.0f, sum);
        h2[o] = v;
        if (save_acts) act_h2[static_cast<size_t>(o) * act_stride + local_idx] = v;
    }

    // 4) Layer 2: Linear(64 -> 32) + ReLU
    const float* W2 = params + kOffW2;
    const float* b2 = params + kOffB2;
    float h3[H3];
    for (int o = 0; o < H3; ++o) {
        float sum = b2[o];
        const float* row = W2 + o * H2;
        for (int i = 0; i < H2; ++i) sum += row[i] * h2[i];
        const float v = fmaxf(0.0f, sum);
        h3[o] = v;
        if (save_acts) act_h3[static_cast<size_t>(o) * act_stride + local_idx] = v;
    }

    // 5) Layer 3: Linear(32 -> 12)
    const float* W3 = params + kOffW3;
    const float* b3 = params + kOffB3;
    float out[O];
    float local_l1 = 0.0f;
    for (int o = 0; o < O; ++o) {
        float sum = b3[o];
        const float* row = W3 + o * H3;
        for (int i = 0; i < H3; ++i) sum += row[i] * h3[i];
        out[o] = isfinite(sum) ? sum : 0.0f;
        local_l1 += fabsf(out[o]);
    }

    if (add_to_base) {
        out_dc_r[gid] = sh_raw[0] + out[0];
        out_dc_g[gid] = sh_raw[1] + out[1];
        out_dc_b[gid] = sh_raw[2] + out[2];
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            out_l1[static_cast<size_t>(0 * 3 + k) * cap + gid] = sh_raw[3 + k * 3 + 0] + out[3 + k * 3 + 0];
            out_l1[static_cast<size_t>(1 * 3 + k) * cap + gid] = sh_raw[3 + k * 3 + 1] + out[3 + k * 3 + 1];
            out_l1[static_cast<size_t>(2 * 3 + k) * cap + gid] = sh_raw[3 + k * 3 + 2] + out[3 + k * 3 + 2];
        }
    }

    if (offset_l1_sum) {
        const float wr = warp_reduce_sum(local_l1);
        if ((threadIdx.x & 31) == 0) {
            atomicAdd(offset_l1_sum, static_cast<double>(wr));
        }
    }
}

// Stage A of backward: compute d_out, d_h3, d_h2, d_h1 for one chunk in coalesced SoA layout.
__global__ void sh_mlp_bwd_acts_soa_kernel(
    size_t start_gid,
    size_t chunk_count,
    size_t cap,
    size_t act_stride,
    const float* __restrict__ params,
    const float* __restrict__ act_h1,
    const float* __restrict__ act_h2,
    const float* __restrict__ act_h3,
    const float* __restrict__ g_dc_r,
    const float* __restrict__ g_dc_g,
    const float* __restrict__ g_dc_b,
    const float* __restrict__ g_l1,
    float* __restrict__ d_out_buf,
    float* __restrict__ d_h3_buf,
    float* __restrict__ d_h2_buf,
    float* __restrict__ d_h1_buf
) {
    const size_t local_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (local_idx >= chunk_count) return;
    const size_t gid = start_gid + local_idx;

    constexpr int H1 = ShEnhancementMLP::kH1Dim;
    constexpr int H2 = ShEnhancementMLP::kH2Dim;
    constexpr int H3 = ShEnhancementMLP::kH3Dim;
    constexpr int O = ShEnhancementMLP::kOutDim;

    float d_out[O];
    d_out[0] = isfinite(g_dc_r[gid]) ? g_dc_r[gid] : 0.0f;
    d_out[1] = isfinite(g_dc_g[gid]) ? g_dc_g[gid] : 0.0f;
    d_out[2] = isfinite(g_dc_b[gid]) ? g_dc_b[gid] : 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const float gr = g_l1[static_cast<size_t>(0 * 3 + k) * cap + gid];
        const float gg = g_l1[static_cast<size_t>(1 * 3 + k) * cap + gid];
        const float gb = g_l1[static_cast<size_t>(2 * 3 + k) * cap + gid];
        d_out[3 + k * 3 + 0] = isfinite(gr) ? gr : 0.0f;
        d_out[3 + k * 3 + 1] = isfinite(gg) ? gg : 0.0f;
        d_out[3 + k * 3 + 2] = isfinite(gb) ? gb : 0.0f;
    }
    for (int o = 0; o < O; ++o) d_out_buf[static_cast<size_t>(o) * act_stride + local_idx] = d_out[o];

    const float* W3 = params + kOffW3;
    float d_h3[H3];
    for (int i = 0; i < H3; ++i) {
        float sum = 0.0f;
        if (act_h3[static_cast<size_t>(i) * act_stride + local_idx] > 0.0f) {
            for (int o = 0; o < O; ++o) sum += d_out[o] * W3[o * H3 + i];
        }
        d_h3[i] = sum;
        d_h3_buf[static_cast<size_t>(i) * act_stride + local_idx] = sum;
    }

    const float* W2 = params + kOffW2;
    float d_h2[H2];
    for (int i = 0; i < H2; ++i) {
        float sum = 0.0f;
        if (act_h2[static_cast<size_t>(i) * act_stride + local_idx] > 0.0f) {
            for (int o = 0; o < H3; ++o) sum += d_h3[o] * W2[o * H2 + i];
        }
        d_h2[i] = sum;
        d_h2_buf[static_cast<size_t>(i) * act_stride + local_idx] = sum;
    }

    const float* W1 = params + kOffW1;
    for (int i = 0; i < H1; ++i) {
        float sum = 0.0f;
        if (act_h1[static_cast<size_t>(i) * act_stride + local_idx] > 0.0f) {
            for (int o = 0; o < H2; ++o) sum += d_h2[o] * W1[o * H1 + i];
        }
        d_h1_buf[static_cast<size_t>(i) * act_stride + local_idx] = sum;
    }
}

// Stage B of backward: Split-K tiled shared-memory reduction for dW = dY * X^T.
// A is dY ([out_dim, stride]), B is X ([in_dim, stride]).
// Block (bx, by, bz) computes a 16x16 tile of dW across a 1/SPLIT_K slice of [0, count),
// reducing atomicAdd traffic by ~870x vs per-warp atomics.
__global__ void sh_mlp_bwd_weight_gemm_kernel(
    int out_dim,
    int in_dim,
    size_t count,
    size_t act_stride,
    const float* __restrict__ dY,
    const float* __restrict__ X,
    float* __restrict__ dW
) {
    constexpr int TILE_M = 16; // out_dim tile
    constexpr int TILE_N = 16; // in_dim tile
    constexpr int TILE_K = 32; // reduction tile along N (coalesced!)

    const int tx = threadIdx.x; // 0..15
    const int ty = threadIdx.y; // 0..15
    const int tid = ty * 16 + tx; // 0..255

    const int o_idx = blockIdx.y * TILE_M + ty;
    const int i_idx = blockIdx.x * TILE_N + tx;

    const size_t slice_size = (count + kSplitK - 1) / kSplitK;
    const size_t k_start = static_cast<size_t>(blockIdx.z) * slice_size;
    const size_t k_end = min(count, k_start + slice_size);

    __shared__ float s_dY[TILE_M][TILE_K];
    __shared__ float s_X[TILE_N][TILE_K];

    float acc = 0.0f;
    for (size_t k_base = k_start; k_base < k_end; k_base += TILE_K) {
        // Cooperative coalesced load: 16*32 = 512 elements, 256 threads => 2 elems/thread.
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int lin = tid + e * 256;
            const int row = lin / TILE_K; // 0..15
            const int col = lin % TILE_K; // 0..31 (coalesced across warp!)
            const size_t gk = k_base + static_cast<size_t>(col);
            const bool k_ok = (gk < k_end);
            const int gy_row = blockIdx.y * TILE_M + row;
            const int gx_row = blockIdx.x * TILE_N + row;
            s_dY[row][col] = (k_ok && gy_row < out_dim) ? dY[static_cast<size_t>(gy_row) * act_stride + gk] : 0.0f;
            s_X[row][col]  = (k_ok && gx_row < in_dim)  ? X[static_cast<size_t>(gx_row) * act_stride + gk]  : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < TILE_K; ++kk) {
            acc += s_dY[ty][kk] * s_X[tx][kk];
        }
        __syncthreads();
    }

    if (o_idx < out_dim && i_idx < in_dim && acc != 0.0f) {
        atomicAdd(&dW[o_idx * in_dim + i_idx], acc);
    }
}

// Coalesced bias gradient reduction: db[o] = sum_n dY[o, n].
__global__ void sh_mlp_bwd_bias_kernel(
    int out_dim,
    size_t count,
    size_t act_stride,
    const float* __restrict__ dY,
    float* __restrict__ db
) {
    const int o = blockIdx.x;
    if (o >= out_dim) return;
    const float* row = dY + static_cast<size_t>(o) * act_stride;

    float sum = 0.0f;
    for (size_t i = threadIdx.x; i < count; i += blockDim.x) {
        sum += row[i];
    }
    sum = warp_reduce_sum(sum);

    __shared__ float s_warp[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_warp[warp] = sum;
    __syncthreads();

    if (warp == 0) {
        float val = (lane < (blockDim.x >> 5)) ? s_warp[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0 && val != 0.0f) atomicAdd(&db[o], val);
    }
}

__global__ void sh_mlp_adam_kernel(
    size_t n,
    float* __restrict__ params,
    const float* __restrict__ grads,
    float* __restrict__ m,
    float* __restrict__ v,
    float lr,
    float beta1,
    float beta2,
    float inv_bc1,
    float inv_bc2,
    float eps
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float g = grads[idx];
    if (!isfinite(g)) return;
    const float mi = beta1 * m[idx] + (1.0f - beta1) * g;
    const float vi = beta2 * v[idx] + (1.0f - beta2) * g * g;
    m[idx] = mi;
    v[idx] = vi;
    const float m_hat = mi * inv_bc1;
    const float v_hat = vi * inv_bc2;
    const float next = params[idx] - lr * m_hat / (sqrtf(v_hat) + eps);
    if (isfinite(next)) params[idx] = next;
}

} // namespace

void ShEnhancementMLP::init(uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<float> h_params(kNumParams, 0.0f);

    auto init_he = [&](size_t off, int fan_in, int fan_out) {
        const float std_dev = std::sqrt(2.0f / static_cast<float>(fan_in));
        std::normal_distribution<float> dist(0.0f, std_dev);
        for (size_t i = 0; i < static_cast<size_t>(fan_in) * static_cast<size_t>(fan_out); ++i) {
            h_params[off + i] = dist(rng);
        }
    };

    init_he(kOffW0, kInDim, kH1Dim);
    init_he(kOffW1, kH1Dim, kH2Dim);
    init_he(kOffW2, kH2Dim, kH3Dim);
    // W3 and b3 intentionally remain 0 so initial SH offset is identically 0.

    params_.allocate(kNumParams);
    grads_.allocate_zero(kNumParams);
    adam_m_.allocate_zero(kNumParams);
    adam_v_.allocate_zero(kNumParams);
    params_.upload(h_params.data(), kNumParams);
    initialized_ = true;
}

void ShEnhancementMLP::ensure_chunk_buffers(size_t model_count) {
    const size_t needed = std::min(std::max<size_t>(model_count, 1024), kChunkSize);
    if (act_stride_ >= needed) return;
    act_stride_ = needed;
    act_x_.allocate(act_stride_ * kInDim);
    act_h1_.allocate(act_stride_ * kH1Dim);
    act_h2_.allocate(act_stride_ * kH2Dim);
    act_h3_.allocate(act_stride_ * kH3Dim);
    d_out_buf_.allocate(act_stride_ * kOutDim);
    d_h3_buf_.allocate(act_stride_ * kH3Dim);
    d_h2_buf_.allocate(act_stride_ * kH2Dim);
    d_h1_buf_.allocate(act_stride_ * kH1Dim);
}

void ShEnhancementMLP::forward_to_effective(
    const GaussianModel& model,
    DeviceBuffer<float>& eff_dc_r,
    DeviceBuffer<float>& eff_dc_g,
    DeviceBuffer<float>& eff_dc_b,
    DeviceBuffer<float>& eff_l1
) {
    if (!initialized_ || model.count == 0) return;

    if (eff_dc_r.size() < model.capacity) {
        eff_dc_r.allocate(model.capacity);
        eff_dc_g.allocate(model.capacity);
        eff_dc_b.allocate(model.capacity);
        eff_l1.allocate(kSH_L1_FLOATS * model.capacity);
    }

    // No activations saved in forward: keeps forward bandwidth clean and backward VRAM flat.
    GaussianDeviceView view = const_cast<GaussianModel&>(model).view();
    const uint32_t blocks = static_cast<uint32_t>((model.count + kThreads - 1) / kThreads);
    sh_mlp_forward_soa_kernel<<<blocks, kThreads>>>(
        view, 0, model.count, 1, params_.data(),
        nullptr, nullptr, nullptr, nullptr,
        eff_dc_r.data(), eff_dc_g.data(), eff_dc_b.data(), eff_l1.data(),
        /*save_acts=*/false, /*add_to_base=*/true, /*offset_l1_sum=*/nullptr
    );
    CUDA_CHECK_LAST();
}

void ShEnhancementMLP::backward_and_step(
    const GaussianModel& model,
    int mlp_step,
    float lr
) {
    if (!initialized_ || model.count == 0) return;
    ensure_chunk_buffers(model.count);

    grads_.zero();

    GaussianDeviceView view = const_cast<GaussianModel&>(model).view();
    const dim3 blk(16, 16);

    for (size_t offset = 0; offset < model.count; offset += kChunkSize) {
        const size_t chunk_n = std::min(kChunkSize, model.count - offset);
        const uint32_t blocks_c = static_cast<uint32_t>((chunk_n + kThreads - 1) / kThreads);

        // Stage 1: recompute chunk forward activations into fixed-size scratch buffer.
        sh_mlp_forward_soa_kernel<<<blocks_c, kThreads>>>(
            view, offset, chunk_n, act_stride_, params_.data(),
            act_x_.data(), act_h1_.data(), act_h2_.data(), act_h3_.data(),
            nullptr, nullptr, nullptr, nullptr,
            /*save_acts=*/true, /*add_to_base=*/false, /*offset_l1_sum=*/nullptr
        );
        CUDA_CHECK_LAST();

        // Stage 2: compute chunk backward activations (coalesced, zero atomics).
        sh_mlp_bwd_acts_soa_kernel<<<blocks_c, kThreads>>>(
            offset, chunk_n, model.capacity, act_stride_,
            params_.data(),
            act_h1_.data(), act_h2_.data(), act_h3_.data(),
            model.g_sh_dc_r.data(), model.g_sh_dc_g.data(), model.g_sh_dc_b.data(),
            model.g_sh_l1.data(),
            d_out_buf_.data(), d_h3_buf_.data(), d_h2_buf_.data(), d_h1_buf_.data()
        );
        CUDA_CHECK_LAST();

        // Stage 3: accumulate chunk weight & bias gradients into grads_.
        auto launch_layer = [&](int out_dim, int in_dim, const float* dY, const float* X, size_t w_off, size_t b_off) {
            const dim3 grd((in_dim + 15) / 16, (out_dim + 15) / 16, kSplitK);
            sh_mlp_bwd_weight_gemm_kernel<<<grd, blk>>>(
                out_dim, in_dim, chunk_n, act_stride_, dY, X, grads_.data() + w_off
            );
            sh_mlp_bwd_bias_kernel<<<out_dim, kThreads>>>(
                out_dim, chunk_n, act_stride_, dY, grads_.data() + b_off
            );
        };

        launch_layer(kOutDim, kH3Dim, d_out_buf_.data(), act_h3_.data(), kOffW3, kOffB3);
        launch_layer(kH3Dim,  kH2Dim, d_h3_buf_.data(),  act_h2_.data(), kOffW2, kOffB2);
        launch_layer(kH2Dim,  kH1Dim, d_h2_buf_.data(),  act_h1_.data(), kOffW1, kOffB1);
        launch_layer(kH1Dim,  kInDim, d_h1_buf_.data(),  act_x_.data(),  kOffW0, kOffB0);
        CUDA_CHECK_LAST();
    }

    constexpr float kBeta1 = 0.9f;
    constexpr float kBeta2 = 0.999f;
    constexpr float kEps = 1e-8f;
    const float inv_bc1 = 1.0f / (1.0f - std::pow(kBeta1, static_cast<float>(mlp_step)));
    const float inv_bc2 = 1.0f / (1.0f - std::pow(kBeta2, static_cast<float>(mlp_step)));

    sh_mlp_adam_kernel<<<static_cast<uint32_t>((kNumParams + kThreads - 1) / kThreads), kThreads>>>(
        kNumParams, params_.data(), grads_.data(), adam_m_.data(), adam_v_.data(),
        lr, kBeta1, kBeta2, inv_bc1, inv_bc2, kEps
    );
    CUDA_CHECK_LAST();
}

float ShEnhancementMLP::bake_into_model(GaussianModel& model) {
    if (!initialized_ || model.count == 0) return 0.0f;

    DeviceBuffer<double> d_l1_sum;
    d_l1_sum.allocate_zero(1);

    GaussianDeviceView view = model.view();
    const uint32_t blocks = static_cast<uint32_t>((model.count + kThreads - 1) / kThreads);
    sh_mlp_forward_soa_kernel<<<blocks, kThreads>>>(
        view, 0, model.count, 1, params_.data(),
        nullptr, nullptr, nullptr, nullptr,
        model.sh_dc_r.data(), model.sh_dc_g.data(), model.sh_dc_b.data(), model.sh_l1.data(),
        /*save_acts=*/false, /*add_to_base=*/true, d_l1_sum.data()
    );
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    double h_l1_sum = 0.0;
    d_l1_sum.download(&h_l1_sum, 1);

    act_x_.free();
    act_h1_.free();
    act_h2_.free();
    act_h3_.free();
    d_out_buf_.free();
    d_h3_buf_.free();
    d_h2_buf_.free();
    d_h1_buf_.free();
    act_stride_ = 0;

    return static_cast<float>(h_l1_sum / static_cast<double>(model.count * kOutDim));
}

void ShEnhancementMLP::release_all() {
    params_.free();
    grads_.free();
    adam_m_.free();
    adam_v_.free();
    act_x_.free();
    act_h1_.free();
    act_h2_.free();
    act_h3_.free();
    d_out_buf_.free();
    d_h3_buf_.free();
    d_h2_buf_.free();
    d_h1_buf_.free();
    act_stride_ = 0;
    initialized_ = false;
}

} // namespace fluxgs
