#pragma once

namespace fluxgs {

// Runs the `fluxgs extract` subcommand (Spirula-style adaptive sharpness-based frame extraction).
// Uses system `ffprobe` + piped `ffmpeg` rawvideo decoding (Option B: zero new binary dependencies).
//
// Usage:
//   fluxgs extract <video_path> -o <out_dir> [-s <window>] [--adaptive]
//                  [--dup-thresh <mad>] [--max-frames <n>]
int run_extract_command(int argc, char** argv);

} // namespace fluxgs
