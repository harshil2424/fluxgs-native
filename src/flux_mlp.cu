#include "flux_mlp.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace fluxgs {
namespace {

constexpr int kThreads = 256;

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

__device__ __forceinline__ void atomic_add_warp_reduced(float* addr, float val) {
    const float sum = warp_reduce_sum(val);
    if ((threadIdx.x & 31) == 0 && sum != 0.0f) {
        atomicAdd(addr, sum);
    }
}

__global__ void sh_mlp_forward_kernel(
    GaussianDeviceView g,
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
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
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
        float* ax = act_x + gid * I;
        for (int i = 0; i < I; ++i) ax[i] = x[i];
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
        h1[o] = fmaxf(0.0f, sum);
    }
    if (save_acts) {
        float* ah1 = act_h1 + gid * H1;
        for (int o = 0; o < H1; ++o) ah1[o] = h1[o];
    }

    // 3) Layer 1: Linear(128 -> 64) + ReLU
    const float* W1 = params + kOffW1;
    const float* b1 = params + kOffB1;
    float h2[H2];
    for (int o = 0; o < H2; ++o) {
        float sum = b1[o];
        const float* row = W1 + o * H1;
        for (int i = 0; i < H1; ++i) sum += row[i] * h1[i];
        h2[o] = fmaxf(0.0f, sum);
    }
    if (save_acts) {
        float* ah2 = act_h2 + gid * H2;
        for (int o = 0; o < H2; ++o) ah2[o] = h2[o];
    }

    // 4) Layer 2: Linear(64 -> 32) + ReLU
    const float* W2 = params + kOffW2;
    const float* b2 = params + kOffB2;
    float h3[H3];
    for (int o = 0; o < H3; ++o) {
        float sum = b2[o];
        const float* row = W2 + o * H2;
        for (int i = 0; i < H2; ++i) sum += row[i] * h2[i];
        h3[o] = fmaxf(0.0f, sum);
    }
    if (save_acts) {
        float* ah3 = act_h3 + gid * H3;
        for (int o = 0; o < H3; ++o) ah3[o] = h3[o];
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

__global__ void sh_mlp_backward_kernel(
    size_t count,
    size_t cap,
    const float* __restrict__ params,
    const float* __restrict__ act_x,
    const float* __restrict__ act_h1,
    const float* __restrict__ act_h2,
    const float* __restrict__ act_h3,
    const float* __restrict__ g_dc_r,
    const float* __restrict__ g_dc_g,
    const float* __restrict__ g_dc_b,
    const float* __restrict__ g_l1,
    float* __restrict__ grads
) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool valid = (gid < count);

    constexpr int I = ShEnhancementMLP::kInDim;
    constexpr int H1 = ShEnhancementMLP::kH1Dim;
    constexpr int H2 = ShEnhancementMLP::kH2Dim;
    constexpr int H3 = ShEnhancementMLP::kH3Dim;
    constexpr int O = ShEnhancementMLP::kOutDim;

    float d_out[O];
    if (valid) {
        d_out[0] = isfinite(g_dc_r[gid]) ? g_dc_r[gid] : 0.0f;
        d_out[1] = isfinite(g_dc_g[gid]) ? g_dc_g[gid] : 0.0f;
        d_out[2] = isfinite(g_dc_b[gid]) ? g_dc_b[gid] : 0.0f;
        for (int k = 0; k < 3; ++k) {
            const float gr = g_l1[static_cast<size_t>(0 * 3 + k) * cap + gid];
            const float gg = g_l1[static_cast<size_t>(1 * 3 + k) * cap + gid];
            const float gb = g_l1[static_cast<size_t>(2 * 3 + k) * cap + gid];
            d_out[3 + k * 3 + 0] = isfinite(gr) ? gr : 0.0f;
            d_out[3 + k * 3 + 1] = isfinite(gg) ? gg : 0.0f;
            d_out[3 + k * 3 + 2] = isfinite(gb) ? gb : 0.0f;
        }
    } else {
        for (int o = 0; o < O; ++o) d_out[o] = 0.0f;
    }

    const float* ah3 = valid ? (act_h3 + gid * H3) : nullptr;
    const float* ah2 = valid ? (act_h2 + gid * H2) : nullptr;
    const float* ah1 = valid ? (act_h1 + gid * H1) : nullptr;
    const float* ax  = valid ? (act_x  + gid * I)  : nullptr;

    // Layer 3 backward: dW3, db3, d_h3
    float d_h3[H3];
    for (int i = 0; i < H3; ++i) d_h3[i] = 0.0f;
    const float* W3 = params + kOffW3;
    for (int o = 0; o < O; ++o) {
        const float go = d_out[o];
        atomic_add_warp_reduced(grads + kOffB3 + o, go);
        const float* wrow = W3 + o * H3;
        float* grow = grads + kOffW3 + o * H3;
        for (int i = 0; i < H3; ++i) {
            const float hi = valid ? ah3[i] : 0.0f;
            atomic_add_warp_reduced(grow + i, go * hi);
            d_h3[i] += go * wrow[i];
        }
    }
    if (valid) {
        for (int i = 0; i < H3; ++i) {
            if (ah3[i] <= 0.0f) d_h3[i] = 0.0f;
        }
    }

    // Layer 2 backward: dW2, db2, d_h2
    float d_h2[H2];
    for (int i = 0; i < H2; ++i) d_h2[i] = 0.0f;
    const float* W2 = params + kOffW2;
    for (int o = 0; o < H3; ++o) {
        const float go = d_h3[o];
        atomic_add_warp_reduced(grads + kOffB2 + o, go);
        const float* wrow = W2 + o * H2;
        float* grow = grads + kOffW2 + o * H2;
        for (int i = 0; i < H2; ++i) {
            const float hi = valid ? ah2[i] : 0.0f;
            atomic_add_warp_reduced(grow + i, go * hi);
            d_h2[i] += go * wrow[i];
        }
    }
    if (valid) {
        for (int i = 0; i < H2; ++i) {
            if (ah2[i] <= 0.0f) d_h2[i] = 0.0f;
        }
    }

    // Layer 1 backward: dW1, db1, d_h1
    float d_h1[H1];
    for (int i = 0; i < H1; ++i) d_h1[i] = 0.0f;
    const float* W1 = params + kOffW1;
    for (int o = 0; o < H2; ++o) {
        const float go = d_h2[o];
        atomic_add_warp_reduced(grads + kOffB1 + o, go);
        const float* wrow = W1 + o * H1;
        float* grow = grads + kOffW1 + o * H1;
        for (int i = 0; i < H1; ++i) {
            const float hi = valid ? ah1[i] : 0.0f;
            atomic_add_warp_reduced(grow + i, go * hi);
            d_h1[i] += go * wrow[i];
        }
    }
    if (valid) {
        for (int i = 0; i < H1; ++i) {
            if (ah1[i] <= 0.0f) d_h1[i] = 0.0f;
        }
    }

    // Layer 0 backward: dW0, db0
    for (int o = 0; o < H1; ++o) {
        const float go = d_h1[o];
        atomic_add_warp_reduced(grads + kOffB0 + o, go);
        float* grow = grads + kOffW0 + o * I;
        for (int i = 0; i < I; ++i) {
            const float xi = valid ? ax[i] : 0.0f;
            atomic_add_warp_reduced(grow + i, go * xi);
        }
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

void ShEnhancementMLP::ensure_activation_buffers(size_t count) {
    if (act_x_.size() >= count * kInDim) return;
    const size_t cap = std::max<size_t>(count + count / 4, 16384);
    act_x_.allocate(cap * kInDim);
    act_h1_.allocate(cap * kH1Dim);
    act_h2_.allocate(cap * kH2Dim);
    act_h3_.allocate(cap * kH3Dim);
}

void ShEnhancementMLP::forward_to_effective(
    const GaussianModel& model,
    DeviceBuffer<float>& eff_dc_r,
    DeviceBuffer<float>& eff_dc_g,
    DeviceBuffer<float>& eff_dc_b,
    DeviceBuffer<float>& eff_l1
) {
    if (!initialized_ || model.count == 0) return;
    ensure_activation_buffers(model.count);
    cached_count_ = model.count;

    if (eff_dc_r.size() < model.capacity) {
        eff_dc_r.allocate(model.capacity);
        eff_dc_g.allocate(model.capacity);
        eff_dc_b.allocate(model.capacity);
        eff_l1.allocate(kSH_L1_FLOATS * model.capacity);
    }

    GaussianDeviceView view = const_cast<GaussianModel&>(model).view();
    const uint32_t blocks = static_cast<uint32_t>((model.count + kThreads - 1) / kThreads);
    sh_mlp_forward_kernel<<<blocks, kThreads>>>(
        view, params_.data(),
        act_x_.data(), act_h1_.data(), act_h2_.data(), act_h3_.data(),
        eff_dc_r.data(), eff_dc_g.data(), eff_dc_b.data(), eff_l1.data(),
        /*save_acts=*/true, /*add_to_base=*/true, /*offset_l1_sum=*/nullptr
    );
    CUDA_CHECK_LAST();
}

void ShEnhancementMLP::backward_and_step(
    const GaussianModel& model,
    int mlp_step,
    float lr
) {
    if (!initialized_ || cached_count_ == 0 || model.count != cached_count_) return;

    grads_.zero();
    // Round block count up cleanly so every warp has full 32 threads for __shfl_down_sync.
    const uint32_t blocks = static_cast<uint32_t>((model.count + kThreads - 1) / kThreads);
    sh_mlp_backward_kernel<<<blocks, kThreads>>>(
        model.count, model.capacity,
        params_.data(),
        act_x_.data(), act_h1_.data(), act_h2_.data(), act_h3_.data(),
        model.g_sh_dc_r.data(), model.g_sh_dc_g.data(), model.g_sh_dc_b.data(),
        model.g_sh_l1.data(),
        grads_.data()
    );
    CUDA_CHECK_LAST();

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

    // Run once per Gaussian writing directly in-place into model.sh_dc_* and model.sh_l1.
    GaussianDeviceView view = model.view();
    const uint32_t blocks = static_cast<uint32_t>((model.count + kThreads - 1) / kThreads);
    sh_mlp_forward_kernel<<<blocks, kThreads>>>(
        view, params_.data(),
        nullptr, nullptr, nullptr, nullptr,
        model.sh_dc_r.data(), model.sh_dc_g.data(), model.sh_dc_b.data(), model.sh_l1.data(),
        /*save_acts=*/false, /*add_to_base=*/true, d_l1_sum.data()
    );
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    double h_l1_sum = 0.0;
    d_l1_sum.download(&h_l1_sum, 1);

    // Free activation caches now that weights are baked into SH0+SH1.
    act_x_.free();
    act_h1_.free();
    act_h2_.free();
    act_h3_.free();
    cached_count_ = 0;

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
    cached_count_ = 0;
    initialized_ = false;
}

} // namespace fluxgs
