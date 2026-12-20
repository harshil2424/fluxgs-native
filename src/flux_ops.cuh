#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "colmap_reader.hpp"
#include "gaussians.cuh"
#include "rasterizer.cuh"

namespace fluxgs {

struct FluxAggregateReport {
    int num_samples = 0;
    size_t bytes_freed_model = 0;
    double vram_before_mb = 0.0;
    double vram_after_mb = 0.0;
    float mean_residual_energy = 0.0f;
    float max_residual_energy = 0.0f;
};

// Flux-GS Step-3000 Monte Carlo SH3 -> SH1 Energy Aggregation:
// - Uniformly samples `num_samples` directions on the unit sphere (S^2).
// - Evaluates high-order residual max(0, SH3(d) - SH1(d)) per Gaussian & RGB channel.
// - Projects the positive specular energy residual onto SH0/SH1 via MC integration
//   (4*pi / K) * sum_k pos_res(d_k) * Y_m(d_k) and folds it into sh_dc / sh_l1.
// - Immediately calls model.free_high_order_sh() to cudaFree() sh_l23, g_sh_l23,
//   m_sh_l23, and v_sh_l23, dropping peak VRAM for all remaining iterations.
FluxAggregateReport flux_aggregate_sh3_to_sh1_mc(
    GaussianModel& model,
    int num_samples = 2048,
    float dc_blend = 0.5f,
    float l1_blend = 1.0f,
    uint32_t seed = 1337
);

// Stratifies cameras into (azimuth_bins x elevation_bins) around the least-squares
// look-ray intersection center and returns up to `num_cams` spatially diverse views.
std::vector<size_t> select_stratified_cameras(
    const std::vector<ColmapImage>& images,
    int num_cams = 6,
    int azimuth_bins = 12,
    int elevation_bins = 6,
    uint32_t seed = 42
);

// Computes a quantile threshold in [0, 1] on a GPU float buffer using CUB DeviceRadixSort.
float compute_quantile_cub(
    const DeviceBuffer<float>& scores,
    size_t count,
    float quantile
);

struct FluxDensifyReport {
    size_t cloned = 0;
    size_t split = 0;
    size_t pruned = 0;
    size_t pruned_by_flux = 0;
    float importance_thresh = 0.0f;
    float prune_thresh = 0.0f;
    size_t views_scored = 0;
    size_t compact_extra_bytes = 0;
    size_t compact_vs_clone_bytes = 0;
};

// Per-array compaction helper shared by Flux-GS and vanilla densification/pruning.
// Eliminates the 2.25x full-model VRAM spike by compacting one SoA array at a time
// (reusing existing capacity when new_count <= model.capacity).
// Returns peak extra bytes temporarily allocated.
size_t compact_model_per_array(
    GaussianModel& model,
    const std::vector<uint32_t>& keep_idx,
    const std::vector<uint32_t>& clone_idx,
    const std::vector<uint32_t>& split_idx,
    uint32_t seed,
    size_t* out_vs_clone_bytes = nullptr
);

// Flux-GS 6-view alpha-guided densification & pruning:
// - Uses `flux_importance` (alpha-weighted high-error score across 6 views) + CUB quantile
//   to gate clone/split so primitive count stays compact.
// - Uses `flux_err` (alpha-weighted normalized error across 6 views) + CUB quantile to
//   prune redundant/low-opacity primitives.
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
);

// Late-stage Flux-GS compact pruning (opacity < min_opacity && flux_err >= prune_quantile).
size_t flux_final_prune(
    GaussianModel& model,
    const DeviceBuffer<float>& flux_err,
    float min_opacity,
    float pruning_quantile
);

} // namespace fluxgs
