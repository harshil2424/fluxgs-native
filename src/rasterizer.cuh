#pragma once

#include <cstdint>
#include <vector>

#include "colmap_reader.hpp"
#include "gaussians.cuh"

namespace fluxgs {

constexpr int kTileX = 16;
constexpr int kTileY = 16;

// POD camera view passed by value into CUDA kernels.
struct CameraView {
    int width = 0;
    int height = 0;
    float fx = 0.0f;
    float fy = 0.0f;
    float cx = 0.0f;
    float cy = 0.0f;
    float tan_fovx = 0.0f;
    float tan_fovy = 0.0f;
    // Row-major 3x3 world-to-camera rotation and translation: p_cam = R * p_world + t.
    float R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    float t[3] = {0, 0, 0};
    // Camera center in world coordinates: C = -R^T * t.
    float cam_pos[3] = {0, 0, 0};
    // Background RGB in [0, 1].
    float bg[3] = {0, 0, 0};
};

CameraView make_camera_view(
    const ColmapCamera& cam,
    const ColmapImage& img,
    const float bg_rgb[3]
);

struct TrainHyperparams {
    int total_iters = 30000;
    float scene_radius = 1.0f;

    // Adam learning rates (standard 3DGS schedule)
    float lr_pos_init = 0.00016f;
    float lr_pos_final = 0.0000016f;
    float lr_sh_dc = 0.0025f;
    float lr_sh_rest = 0.0025f / 20.0f;
    float lr_opacity = 0.05f;
    float lr_scale = 0.005f;
    float lr_rot = 0.001f;

    // Loss weights & robustness (Spirula-style tiers)
    float lambda_dssim = 0.2f;
    float distraction_beta = 0.0f;    // 0 = off; >0 downweights high-residual outlier pixels
    float floater_opacity_reg = 0.0f; // 0 = off; >0 gentle opacity decay to suppress floaters

    // Densification thresholds
    float grad_threshold = 0.0002f;
    float min_opacity = 0.005f;
    float percent_dense = 0.01f;
    float max_world_scale_ratio = 0.1f;
    size_t max_gaussians = 1000000;
};

struct StepMetrics {
    float total_loss = 0.0f;
    float l1_loss = 0.0f;
    float ssim_loss = 0.0f;
    float psnr = 0.0f;
    uint32_t num_rendered = 0;
};

// Reusable GPU scratch buffers owned by the rasterizer across training iterations.
class Rasterizer {
public:
    Rasterizer() = default;
    ~Rasterizer();

    Rasterizer(const Rasterizer&) = delete;
    Rasterizer& operator=(const Rasterizer&) = delete;

    // Asynchronously uploads the next training image into a double-buffered pinned host
    // staging slot and starts an async H2D copy on a dedicated transfer stream.
    void prefetch_gt_image(const uint8_t* host_rgb_u8, int width, int height);

    // Runs forward rasterization, L1+D-SSIM loss, backward pass, and fills model.g_* gradients.
    // gt_rgb_u8 is HWC uint8 RGB on host (width * height * 3 bytes).
    // gt_mask_u8 is optional HW uint8 mask (255=keep, 0=ignore), or nullptr if unmasked.
    // exposure_wb is optional 6-float affine color transform [sr, sg, sb, br, bg, bb] applied to pred before loss.
    // If out_exposure_grad != nullptr, writes the 6-float gradient [dL/dsr, dL/dsg, dL/dsb, dL/dbr, dL/dbg, dL/dbb].
    // If use_prefetched is true, waits on the async upload event instead of doing a blocking copy.
    StepMetrics forward_backward(
        GaussianModel& model,
        const CameraView& cam,
        const uint8_t* gt_rgb_u8,
        float lambda_dssim,
        bool use_prefetched = false,
        const uint8_t* gt_mask_u8 = nullptr,
        float distraction_beta = 0.0f,
        const float* exposure_wb = nullptr,
        float* out_exposure_grad = nullptr
    );

    // Runs fused Adam update on all live Gaussians.
    void adam_step(
        GaussianModel& model,
        int step, // 1-indexed Adam step
        const TrainHyperparams& hp
    );

    // Clones small high-grad Gaussians, splits large high-grad Gaussians, and prunes dead ones.
    // Returns (num_cloned, num_split, num_pruned).
    struct DensifyReport {
        size_t cloned = 0;
        size_t split = 0;
        size_t pruned = 0;
    };

    DensifyReport densify_and_prune(
        GaussianModel& model,
        const TrainHyperparams& hp,
        bool prune_big_world_scale,
        uint32_t seed
    );

    // Caps opacity of all Gaussians to at most max_opacity (in [0, 1]) and resets opacity Adam state.
    void reset_opacity(GaussianModel& model, float max_opacity = 0.01f);

    // Runs forward-only render for a view and accumulates per-Gaussian alpha-weighted
    // normalized L1 error (`out_err`) and high-error importance (`out_importance`).
    // Used by Flux-GS 6-view alpha-guided densification & pruning.
    void score_view_alpha_error(
        GaussianModel& model,
        const CameraView& cam,
        const uint8_t* gt_rgb_u8,
        float loss_thresh,
        DeviceBuffer<float>& out_importance,
        DeviceBuffer<float>& out_err
    );

    // Frees internal scratch buffers.
    void release_scratch();

    size_t scratch_bytes() const noexcept;

private:
    void ensure_geometry_buffers(size_t capacity);
    void ensure_image_buffers(int width, int height);
    void ensure_sort_buffers(size_t num_instances);

    // Per-Gaussian projected geometry buffers
    DeviceBuffer<float> proj_x_, proj_y_, depths_;
    DeviceBuffer<float> conic_x_, conic_y_, conic_z_;
    DeviceBuffer<float> rgb_r_, rgb_g_, rgb_b_;
    DeviceBuffer<uint8_t> clamped_r_, clamped_g_, clamped_b_;
    DeviceBuffer<float> opac_act_;
    DeviceBuffer<int32_t> radii_;
    DeviceBuffer<uint32_t> tiles_touched_;
    DeviceBuffer<uint32_t> point_offsets_;

    // Per-Gaussian intermediate backward gradients from tile rasterizer
    DeviceBuffer<float> dL_dxy_x_, dL_dxy_y_;
    DeviceBuffer<float> dL_dconic_x_, dL_dconic_y_, dL_dconic_z_;
    DeviceBuffer<float> dL_drgb_r_, dL_drgb_g_, dL_drgb_b_;
    DeviceBuffer<float> dL_dopac_act_;

    // Tile range buffer
    DeviceBuffer<uint2> tile_ranges_;

    // CUB temp storage & sort buffers
    DeviceBuffer<uint8_t> scan_temp_;
    DeviceBuffer<uint8_t> sort_temp_;
    DeviceBuffer<uint64_t> keys_unsorted_, keys_sorted_;
    DeviceBuffer<uint32_t> vals_unsorted_, vals_sorted_;
    size_t sort_capacity_ = 0;

    // Image-sized buffers (planar [3, W*H] or [W*H])
    int img_w_ = 0;
    int img_h_ = 0;
    DeviceBuffer<uint8_t> gt_u8_dev_;
    DeviceBuffer<uint8_t> gt_u8_prefetch_dev_;
    uint8_t* gt_u8_pinned_ = nullptr;
    size_t gt_u8_pinned_bytes_ = 0;
    cudaStream_t upload_stream_ = nullptr;
    cudaEvent_t upload_done_ = nullptr;
    bool has_prefetched_ = false;
    int prefetch_w_ = 0;
    int prefetch_h_ = 0;
    DeviceBuffer<float> gt_rgb_;     // 3 * W * H
    DeviceBuffer<uint8_t> gt_mask_dev_; // W * H (optional)
    DeviceBuffer<float> render_rgb_; // 3 * W * H
    DeviceBuffer<float> dL_drgb_;    // 3 * W * H
    DeviceBuffer<float> final_T_;    // W * H
    DeviceBuffer<uint32_t> n_contrib_; // W * H

    // SSIM backward intermediate maps (3 * W * H)
    DeviceBuffer<float> ssim_dL_dmu_;
    DeviceBuffer<float> ssim_dL_dsig2_;
    DeviceBuffer<float> ssim_dL_dsigxy_;

    // Scalar loss accumulators [0]=l1, [1]=ssim_sum, [2]=mse_sum
    DeviceBuffer<double> loss_accum_;

    // Optional per-view exposure/WB buffers
    DeviceBuffer<float> pred_wb_rgb_; // 3 * W * H (only allocated when exposure_wb != nullptr)
    DeviceBuffer<float> wb_grad_dev_; // 6 floats: dL/ds[3], dL/db[3]
};

} // namespace fluxgs
