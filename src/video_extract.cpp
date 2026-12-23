#include "video_extract.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "pano_slice.hpp"

#ifdef _WIN32
#define fluxgs_popen _popen
#define fluxgs_pclose _pclose
#define FLUXGS_POPEN_READ "rb"
#else
#define fluxgs_popen popen
#define fluxgs_pclose pclose
#define FLUXGS_POPEN_READ "r"
#endif

namespace fluxgs {
namespace {

struct VideoInfo {
    int width = 0;
    int height = 0;
};

std::string shell_quote(const std::string& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') {
            out += "'\\''";
        } else {
            out.push_back(c);
        }
    }
    out.push_back('\'');
    return out;
}

VideoInfo probe_video(const std::string& video_path) {
    const std::string cmd =
        "ffprobe -v error -select_streams v:0 "
        "-show_entries stream=width,height -of csv=s=x:p=0 " +
        shell_quote(video_path);

    FILE* p = fluxgs_popen(cmd.c_str(), "r");
    if (!p) {
        throw std::runtime_error("Failed to launch ffprobe. Ensure ffmpeg/ffprobe is installed on PATH.");
    }
    char buf[128] = {};
    const bool got = (std::fgets(buf, sizeof(buf), p) != nullptr);
    const int rc = fluxgs_pclose(p);
    if (rc != 0 || !got) {
        throw std::runtime_error(
            "ffprobe failed on '" + video_path + "' (exit=" + std::to_string(rc) +
            "). Ensure ffmpeg/ffprobe is installed and the video file is valid."
        );
    }

    int w = 0, h = 0;
    if (std::sscanf(buf, "%dx%d", &w, &h) != 2 || w <= 0 || h <= 0) {
        throw std::runtime_error(std::string("Unexpected ffprobe output: ") + buf);
    }
    return VideoInfo{w, h};
}

// Fast variance-of-Laplacian sharpness score on a subsampled grayscale grid.
double compute_sharpness_laplacian(const uint8_t* rgb, int w, int h, int stride) {
    const int sw = std::max(1, w / stride);
    const int sh = std::max(1, h / stride);
    if (sw < 3 || sh < 3) {
        return 0.0;
    }

    auto luma_at = [&](int gx, int gy) -> double {
        const int x = gx * stride;
        const int y = gy * stride;
        const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3u;
        return 0.299 * rgb[idx] + 0.587 * rgb[idx + 1] + 0.114 * rgb[idx + 2];
    };

    double sum = 0.0;
    double sum_sq = 0.0;
    int count = 0;
    for (int gy = 1; gy < sh - 1; ++gy) {
        for (int gx = 1; gx < sw - 1; ++gx) {
            const double c = luma_at(gx, gy);
            const double lap = luma_at(gx - 1, gy) + luma_at(gx + 1, gy) +
                               luma_at(gx, gy - 1) + luma_at(gx, gy + 1) - 4.0 * c;
            sum += lap;
            sum_sq += lap * lap;
            ++count;
        }
    }
    if (count == 0) return 0.0;
    const double mean = sum / count;
    return std::max(0.0, (sum_sq / count) - mean * mean);
}

// Fast mean absolute difference (0..255) on a subsampled grid for near-duplicate detection.
double compute_mad(const uint8_t* a, const uint8_t* b, int w, int h, int stride) {
    double acc = 0.0;
    int count = 0;
    for (int y = 0; y < h; y += stride) {
        const size_t row = static_cast<size_t>(y) * static_cast<size_t>(w) * 3u;
        for (int x = 0; x < w; x += stride) {
            const size_t idx = row + static_cast<size_t>(x) * 3u;
            acc += std::abs(static_cast<int>(a[idx]) - static_cast<int>(b[idx]));
            acc += std::abs(static_cast<int>(a[idx + 1]) - static_cast<int>(b[idx + 1]));
            acc += std::abs(static_cast<int>(a[idx + 2]) - static_cast<int>(b[idx + 2]));
            count += 3;
        }
    }
    return count > 0 ? (acc / count) : 255.0;
}

} // namespace

int run_extract_command(int argc, char** argv) {
    std::string video_path;
    std::string output_dir;
    int window = 30;
    bool adaptive = false;
    double dup_thresh = 2.0;      // Skip frames with mean abs diff < dup_thresh vs last saved frame
    double motion_flush = 22.0;   // In --adaptive mode, flush best frame early when scene shifts rapidly
    int max_frames = 0;           // 0 = unlimited

    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                throw std::runtime_error(std::string("Missing value for argument: ") + name);
            }
            return argv[++i];
        };

        if (arg == "--input" || arg == "-i") {
            video_path = need_val("--input");
        } else if (arg == "--output" || arg == "-o") {
            output_dir = need_val("--output");
        } else if (arg == "-s" || arg == "--stride" || arg == "--window") {
            window = std::max(1, std::atoi(need_val("-s")));
        } else if (arg == "--adaptive") {
            adaptive = true;
        } else if (arg == "--dup-thresh") {
            dup_thresh = std::max(0.0, std::strtod(need_val("--dup-thresh"), nullptr));
        } else if (arg == "--motion-flush") {
            motion_flush = std::max(0.0, std::strtod(need_val("--motion-flush"), nullptr));
        } else if (arg == "--max-frames") {
            max_frames = std::max(0, std::atoi(need_val("--max-frames")));
        } else if (arg == "--help" || arg == "-h") {
            std::printf(
                "Usage: %s extract <video_path> -o <out_dir> [-s 30] [--adaptive] [--dup-thresh 2.0] [--motion-flush 22.0] [--max-frames 0]\n",
                argv[0]
            );
            return 0;
        } else if (arg.empty() || arg[0] != '-') {
            if (video_path.empty()) {
                video_path = arg;
            } else {
                throw std::runtime_error("Unexpected positional argument: " + arg);
            }
        } else {
            throw std::runtime_error("Unknown extract argument: " + arg);
        }
    }

    if (video_path.empty() || output_dir.empty()) {
        throw std::runtime_error("fluxgs extract requires <video_path> (or --input) and -o/--output.");
    }

    const VideoInfo info = probe_video(video_path);
    const std::filesystem::path out_path(output_dir);
    std::filesystem::create_directories(out_path);

    const size_t frame_bytes = static_cast<size_t>(info.width) * static_cast<size_t>(info.height) * 3u;
    const int score_stride = std::max(1, std::max(info.width, info.height) / 320);

    std::printf(
        "[extract] Video=%s (%dx%d) | mode=%s window=%d dup_thresh=%.2f | out=%s\n",
        video_path.c_str(), info.width, info.height,
        adaptive ? "adaptive" : "fixed-window", window, dup_thresh, output_dir.c_str()
    );

    const std::string ff_cmd =
        "ffmpeg -v error -i " + shell_quote(video_path) + " -f rawvideo -pix_fmt rgb24 -";
    FILE* pipe = fluxgs_popen(ff_cmd.c_str(), FLUXGS_POPEN_READ);
    if (!pipe) {
        throw std::runtime_error("Failed to launch ffmpeg. Ensure ffmpeg is installed on PATH.");
    }

    std::vector<uint8_t> cur_frame(frame_bytes);
    std::vector<uint8_t> best_frame(frame_bytes);
    std::vector<uint8_t> last_saved;

    bool has_best = false;
    double best_score = -1.0;
    int best_idx = -1;
    int in_window = 0;
    int decoded = 0;
    int saved = 0;
    double sum_sel_sharp = 0.0;
    double sum_skip_sharp = 0.0;
    int skip_count = 0;

    auto flush_best = [&]() {
        if (!has_best) return;
        if (max_frames > 0 && saved >= max_frames) {
            has_best = false;
            best_score = -1.0;
            in_window = 0;
            return;
        }
        bool is_dup = false;
        if (adaptive && !last_saved.empty() && dup_thresh > 0.0) {
            const double mad = compute_mad(best_frame.data(), last_saved.data(), info.width, info.height, score_stride * 2);
            if (mad < dup_thresh) {
                is_dup = true;
            }
        }
        if (!is_dup) {
            ++saved;
            char fname[64];
            std::snprintf(fname, sizeof(fname), "frame_%06d.png", saved);
            write_png_raw(out_path / fname, info.width, info.height, 3, best_frame.data());
            last_saved = best_frame;
            sum_sel_sharp += best_score;
            std::printf("  [extract] saved %s (src_frame=%d sharpness=%.1f)\n", fname, best_idx, best_score);
        } else {
            sum_skip_sharp += best_score;
            ++skip_count;
        }
        has_best = false;
        best_score = -1.0;
        in_window = 0;
    };

    while (std::fread(cur_frame.data(), 1, frame_bytes, pipe) == frame_bytes) {
        const double sharp = compute_sharpness_laplacian(cur_frame.data(), info.width, info.height, score_stride);

        if (adaptive && has_best && !last_saved.empty() && motion_flush > 0.0) {
            // Only flush early on high motion if the current window candidate is reasonably sharp
            // relative to previously saved frames; otherwise keep searching the window for a sharper frame.
            const double avg_saved_sharp = saved > 0 ? (sum_sel_sharp / saved) : 0.0;
            const bool sharp_enough = (saved == 0) || (avg_saved_sharp <= 0.0) || (best_score >= 0.35 * avg_saved_sharp);
            if (sharp_enough && in_window >= std::max(2, window / 3)) {
                const double mad = compute_mad(cur_frame.data(), last_saved.data(), info.width, info.height, score_stride * 2);
                if (mad > motion_flush) {
                    flush_best();
                }
            }
        }

        if (!has_best || sharp > best_score) {
            if (has_best) {
                sum_skip_sharp += best_score;
                ++skip_count;
            }
            best_frame.swap(cur_frame);
            best_score = sharp;
            best_idx = decoded;
            has_best = true;
        } else {
            sum_skip_sharp += sharp;
            ++skip_count;
        }

        ++decoded;
        ++in_window;

        if (in_window >= window) {
            flush_best();
            if (max_frames > 0 && saved >= max_frames) {
                break;
            }
        }
    }
    flush_best();

    const int rc = fluxgs_pclose(pipe);
    if (decoded == 0 || (rc != 0 && saved == 0)) {
        throw std::runtime_error("ffmpeg decoded 0 frames from '" + video_path + "'.");
    }

    const double avg_sel = saved > 0 ? (sum_sel_sharp / saved) : 0.0;
    const double avg_skip = skip_count > 0 ? (sum_skip_sharp / skip_count) : 0.0;
    std::printf(
        "[extract] Done: decoded=%d saved=%d | avg_sharpness selected=%.1f vs skipped=%.1f | out=%s\n",
        decoded, saved, avg_sel, avg_skip, output_dir.c_str()
    );
    return 0;
}

} // namespace fluxgs
