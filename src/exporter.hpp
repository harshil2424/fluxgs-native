#pragma once

#include <filesystem>

#include "gaussians.cuh"

namespace fluxgs {

// Writes a standard binary little-endian 3DGS .ply compatible with SuperSplat, Blender, etc.
// Automatically adapts f_rest_* count based on model.has_sh_l23 (45 floats for SH3, 9 for SH1).
void export_ply(const GaussianModel& model, const std::filesystem::path& output_path);

// Writes a self-contained, Morton-sorted, quantized binary-headered scene.json
// using the [uint32_le json_len][UTF-8 JSON][4-byte-aligned binary blobs] framing
// compatible with Flux-GS WebGL's parseMobileGSFile() (zero external tmc3/GPCC needed).
// Returns bytes written.
size_t export_scene_json(
    const GaussianModel& model,
    const std::filesystem::path& output_path,
    bool mlp_baked = false
);

} // namespace fluxgs
