#pragma once

#include <filesystem>

#include "gaussians.cuh"

namespace fluxgs {

// Writes a standard binary little-endian 3DGS .ply compatible with SuperSplat, Blender, etc.
// Automatically adapts f_rest_* count based on model.has_sh_l23 (45 floats for SH3, 9 for SH1).
void export_ply(const GaussianModel& model, const std::filesystem::path& output_path);

} // namespace fluxgs
