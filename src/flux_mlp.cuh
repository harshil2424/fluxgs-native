#pragma once

#include <cstddef>
#include <cstdint>

#include "gaussians.cuh"

namespace fluxgs {

// Flux-GS 4-layer Attribute-Conditioned SH Enhancement MLP (plain CUDA, no cuBLAS/cuDNN):
//   Input (23):  [norm(SH0+SH1) (12), sigmoid(opacity) (1), norm(exp(scale)) (3), pos (3), norm(rot) (4)]
//   Layer 0:     Linear(23  -> 128) + ReLU
//   Layer 1:     Linear(128 -> 64)  + ReLU
//   Layer 2:     Linear(64  -> 32)  + ReLU
//   Layer 3:     Linear(32  -> 12)  (zero-init so initial SH offset is identically 0)
//   Output (12): [delta_dc (3), delta_l1 (9)] added to SH0+SH1 during training
//                and statically baked into SH0+SH1 at export time (zero runtime mobile cost).
class ShEnhancementMLP {
public:
    static constexpr int kInDim = 23;
    static constexpr int kH1Dim = 128;
    static constexpr int kH2Dim = 64;
    static constexpr int kH3Dim = 32;
    static constexpr int kOutDim = 12;
    // Fixed chunk ceiling for backward recompute/activation scratch:
    //   483 floats * 65536 * 4 B = 120.75 MB max regardless of scene size (100k or 10M splats).
    static constexpr size_t kChunkSize = 65536;

    static constexpr size_t kNumParams =
        (kInDim * kH1Dim + kH1Dim) +
        (kH1Dim * kH2Dim + kH2Dim) +
        (kH2Dim * kH3Dim + kH3Dim) +
        (kH3Dim * kOutDim + kOutDim); // 13,804 floats (~54 KB)

    ShEnhancementMLP() = default;
    ~ShEnhancementMLP() = default;

    ShEnhancementMLP(const ShEnhancementMLP&) = delete;
    ShEnhancementMLP& operator=(const ShEnhancementMLP&) = delete;

    // Allocates weights/Adam state with He init for hidden layers and zero init for output layer.
    void init(uint32_t seed = 2026);

    bool is_initialized() const noexcept { return initialized_; }

    // Runs forward pass on all live Gaussians, writing effective SH0/SH1 buffers:
    //   eff_dc = model.sh_dc + mlp_offset[0..2]
    //   eff_l1 = model.sh_l1 + mlp_offset[3..11]
    // Saves activations internally for the immediately following backward() call.
    void forward_to_effective(
        const GaussianModel& model,
        DeviceBuffer<float>& eff_dc_r,
        DeviceBuffer<float>& eff_dc_g,
        DeviceBuffer<float>& eff_dc_b,
        DeviceBuffer<float>& eff_l1
    );

    // Backpropagates gradients from effective SH (model.g_sh_dc_*, model.g_sh_l1)
    // into MLP weights/biases and performs a fused Adam step.
    void backward_and_step(
        const GaussianModel& model,
        int mlp_step, // 1-indexed Adam step for MLP
        float lr = 1e-3f
    );

    // Runs the MLP once per live Gaussian and statically bakes the offset into
    // model.sh_dc_* and model.sh_l1. Frees temporary activation caches afterward.
    // Returns mean L1 magnitude of the baked SH offset across all Gaussians/coeffs.
    float bake_into_model(GaussianModel& model);

    void release_all();

    size_t param_bytes() const noexcept { return params_.bytes(); }
    size_t scratch_bytes() const noexcept {
        return act_x_.bytes() + act_h1_.bytes() + act_h2_.bytes() + act_h3_.bytes() +
               d_out_buf_.bytes() + d_h3_buf_.bytes() + d_h2_buf_.bytes() + d_h1_buf_.bytes();
    }
    size_t total_bytes() const noexcept {
        return params_.bytes() + grads_.bytes() + adam_m_.bytes() + adam_v_.bytes() +
               scratch_bytes();
    }

private:
    void ensure_chunk_buffers(size_t model_count);

    bool initialized_ = false;
    size_t act_stride_ = 0;

    // Packed weights & biases: [W0, b0, W1, b1, W2, b2, W3, b3]
    DeviceBuffer<float> params_;
    DeviceBuffer<float> grads_;
    DeviceBuffer<float> adam_m_;
    DeviceBuffer<float> adam_v_;

    // Cached forward activations for backward pass (coalesced SoA: [dim * stride]).
    DeviceBuffer<float> act_x_;
    DeviceBuffer<float> act_h1_;
    DeviceBuffer<float> act_h2_;
    DeviceBuffer<float> act_h3_;

    // Backward activation gradient buffers (owned here so release_all() frees before context exit).
    DeviceBuffer<float> d_out_buf_;
    DeviceBuffer<float> d_h3_buf_;
    DeviceBuffer<float> d_h2_buf_;
    DeviceBuffer<float> d_h1_buf_;
};

} // namespace fluxgs
