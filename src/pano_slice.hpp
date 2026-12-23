#pragma once

#include <cstdint>
#include <filesystem>

namespace fluxgs {

// Minimal zero-dependency uncompressed PNG writer (channels = 1 or 3).
void write_png_raw(
    const std::filesystem::path& path,
    int w,
    int h,
    int channels,
    const uint8_t* data
);

// Runs the `fluxgs slice` subcommand:
// Converts 2:1 equirectangular panoramas (+ optional matching masks) into a
// 6-camera tilted-cube pinhole rig (cam0..cam5, 100 deg FOV, tilt = asin(1/sqrt(3))),
// matching Spirula Studio's Pano360.cpp geometry.
//
// Usage:
//   fluxgs slice --input <images_equirect> --output <out_dir>
//                [--masks <masks_equirect>] [--fov <deg>] [--side <px>]
int run_slice_command(int argc, char** argv);

} // namespace fluxgs
