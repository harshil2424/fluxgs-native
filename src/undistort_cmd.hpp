#pragma once

namespace fluxgs {

// Runs the `fluxgs undistort` subcommand:
// Remaps distorted COLMAP cameras (OPENCV, SIMPLE_RADIAL, RADIAL, OPENCV_FISHEYE,
// FULL_OPENCV, SIMPLE_RADIAL_FISHEYE, RADIAL_FISHEYE) into distortion-free PINHOLE
// images + sparse/0/{cameras,images,points3D}.bin for the fluxgs trainer.
//
// Usage:
//   fluxgs undistort --input <colmap_scene> --output <out_scene>
//                    [--images <override_images_dir>] [--masks <masks_dir>]
//                    [--quality 95] [--threads 0]
int run_undistort_command(int argc, char** argv);

} // namespace fluxgs
