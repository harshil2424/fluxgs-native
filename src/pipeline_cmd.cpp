#include "pipeline_cmd.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "pano_slice.hpp"
#include "sfm_cmd.hpp"
#include "undistort_cmd.hpp"
#include "video_extract.hpp"

namespace fluxgs {
namespace {

namespace fs = std::filesystem;

struct PipelineOptions {
    std::string video_path;
    std::string images_dir;
    std::string output_dir;
    std::string masks_dir;
    std::string preset = "balanced";
    std::string extract_window = "30";
    std::string max_frames = "0";
    std::string max_res = "1280";
    std::string iters;
    std::string sfm_quality = "high";
    bool is_360 = false;
    bool skip_undistort = false;
    bool skip_train = false;
};

int call_sub(int (*fn)(int, char**), const std::vector<std::string>& args) {
    std::vector<char*> argv;
    argv.reserve(args.size());
    for (const auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
    return fn(static_cast<int>(argv.size()), argv.data());
}

void print_pipeline_usage(const char* argv0) {
    std::printf(
        "Usage: %s pipeline (--video <file> | --images <dir>) --output <out_dir> [options]\n"
        "\nEnd-to-end single-command pipeline:\n"
        "  Normal video: extract -> sfm (opencv) -> undistort (pinhole) -> train -> scene.ply\n"
        "  360 video:    extract -> slice (cube) -> sfm (pinhole) -> train -> scene.ply\n"
        "\nOptions:\n"
        "  --video <file>          Input video file (normal or 360 equirectangular)\n"
        "  --images <dir>          Skip extraction and start from an existing image folder\n"
        "  --output <dir>          Output directory (writes work/ + scene.ply + scene.json)\n"
        "  --masks <dir>           Optional grayscale masks directory\n"
        "  --360                   Treat input as 2:1 equirectangular 360 (runs `slice` + pinhole SfM)\n"
        "  --preset <name>         Trainer preset: compact | balanced | quality (default: balanced)\n"
        "  --iters <int>           Override training iteration count\n"
        "  --max-res <int>         Trainer max image dimension (default: 1280)\n"
        "  --extract-window <int>  Frame extraction window size (default: 30)\n"
        "  --max-frames <int>      Max frames to extract, 0 = unlimited (default: 0)\n"
        "  --sfm-quality <name>    SfM quality preset: low | medium | high | extreme (default: high)\n"
        "  --skip-undistort        Skip undistortion on normal video/images\n"
        "  --skip-train            Stop after SfM (+ undistort) without training\n",
        argv0
    );
}

bool parse_pipeline_args(int argc, char** argv, PipelineOptions& opts) {
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* name) -> const char* {
            if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + name);
            return argv[++i];
        };
        if (a == "--video") opts.video_path = need("--video");
        else if (a == "--images") opts.images_dir = need("--images");
        else if (a == "--output" || a == "-o") opts.output_dir = need("--output");
        else if (a == "--masks") opts.masks_dir = need("--masks");
        else if (a == "--360") opts.is_360 = true;
        else if (a == "--preset") opts.preset = need("--preset");
        else if (a == "--iters") opts.iters = need("--iters");
        else if (a == "--max-res") opts.max_res = need("--max-res");
        else if (a == "--extract-window") opts.extract_window = need("--extract-window");
        else if (a == "--max-frames") opts.max_frames = need("--max-frames");
        else if (a == "--sfm-quality") opts.sfm_quality = need("--sfm-quality");
        else if (a == "--skip-undistort") opts.skip_undistort = true;
        else if (a == "--skip-train") opts.skip_train = true;
        else if (a == "--help" || a == "-h") {
            print_pipeline_usage(argv[0]);
            return false;
        } else {
            throw std::runtime_error("Unknown pipeline argument: " + a);
        }
    }
    if (opts.output_dir.empty()) {
        throw std::runtime_error("--output is required for `pipeline`.");
    }
    if (opts.video_path.empty() == opts.images_dir.empty()) {
        throw std::runtime_error("Provide exactly one of --video or --images for `pipeline`.");
    }
    return true;
}

} // namespace

int run_pipeline_command(int argc, char** argv, std::vector<std::string>& out_train_argv) {
    out_train_argv.clear();
    try {
        PipelineOptions opts;
        if (!parse_pipeline_args(argc, argv, opts)) return 0;

        const std::string prog = argv[0];
        const fs::path out_dir(opts.output_dir);
        const fs::path work = out_dir / "work";
        fs::create_directories(work);

        fs::path cur_images = opts.images_dir.empty() ? fs::path() : fs::path(opts.images_dir);
        fs::path cur_masks = opts.masks_dir.empty() ? fs::path() : fs::path(opts.masks_dir);

        // Stage 1: video frame extraction (when --video is given).
        if (!opts.video_path.empty()) {
            cur_images = work / (opts.is_360 ? "frames_equirect" : "frames");
            std::printf("\n[pipeline 1/4] Extracting frames from %s -> %s\n",
                        opts.video_path.c_str(), cur_images.string().c_str());
            std::vector<std::string> ex_args = {
                prog, "extract", opts.video_path,
                "-o", cur_images.string(),
                "-s", opts.extract_window,
                "--adaptive",
                "--max-frames", opts.max_frames,
            };
            const int rc = call_sub(run_extract_command, ex_args);
            if (rc != 0) return rc;
        }

        // Stage 2 (360 only): slice equirectangular frames into 6-cam pinhole cube faces.
        if (opts.is_360) {
            const fs::path sliced_dir = work / "sliced";
            std::printf("\n[pipeline 2/4] Slicing 360 equirectangular images -> %s\n",
                        sliced_dir.string().c_str());
            std::vector<std::string> sl_args = {
                prog, "slice",
                "--input", cur_images.string(),
                "--output", sliced_dir.string(),
            };
            if (!cur_masks.empty()) {
                sl_args.push_back("--masks");
                sl_args.push_back(cur_masks.string());
            }
            const int rc = call_sub(run_slice_command, sl_args);
            if (rc != 0) return rc;
            cur_images = sliced_dir / "images";
            if (!cur_masks.empty()) cur_masks = sliced_dir / "masks";
        }

        // Stage 3: Pure-CUDA SfM.
        const fs::path sfm_dir = work / "sfm";
        const std::string cam_model = opts.is_360 ? "pinhole" : "opencv";
        std::printf("\n[pipeline 3/4] Running pure-CUDA SfM (camera-model=%s, quality=%s) -> %s\n",
                    cam_model.c_str(), opts.sfm_quality.c_str(), sfm_dir.string().c_str());
        std::vector<std::string> sfm_args = {
            prog, "sfm", "auto",
            cur_images.string(),
            "-o", sfm_dir.string(),
            "--camera-model", cam_model,
            "--quality", opts.sfm_quality,
        };
        if (!cur_masks.empty()) {
            sfm_args.push_back("--masks");
            sfm_args.push_back(cur_masks.string());
        }
        const int rc_sfm = call_sub(run_sfm_command, sfm_args);
        if (rc_sfm != 0) return rc_sfm;

        // Stage 4 (normal video/images only): Undistort to clean PINHOLE for trainer.
        fs::path train_input = sfm_dir;
        fs::path train_masks = cur_masks;
        if (!opts.is_360 && !opts.skip_undistort) {
            const fs::path undist_dir = work / "undistorted";
            std::printf("\n[pipeline 3b/4] Undistorting images to PINHOLE -> %s\n",
                        undist_dir.string().c_str());
            std::vector<std::string> u_args = {
                prog, "undistort",
                "--input", sfm_dir.string(),
                "--images", cur_images.string(),
                "--output", undist_dir.string(),
            };
            if (!cur_masks.empty()) {
                u_args.push_back("--masks");
                u_args.push_back(cur_masks.string());
            }
            const int rc_u = call_sub(run_undistort_command, u_args);
            if (rc_u != 0) return rc_u;
            train_input = undist_dir;
            if (!cur_masks.empty()) train_masks = undist_dir / "masks";
        } else {
            // Ensure train_input/images exists for colmap_reader.
            const fs::path img_link = sfm_dir / "images";
            if (!fs::exists(img_link)) {
                fs::create_directory_symlink(cur_images, img_link);
            }
        }

        if (opts.skip_train) {
            std::printf("\n[pipeline] --skip-train set. Ready COLMAP scene at: %s\n",
                        train_input.string().c_str());
            return 0;
        }

        std::printf("\n[pipeline 4/4] Handing off to Flux-GS trainer -> %s\n",
                    out_dir.string().c_str());
        out_train_argv = {
            prog,
            "--input", train_input.string(),
            "--output", out_dir.string(),
            "--preset", opts.preset,
            "--max-res", opts.max_res,
        };
        if (!opts.iters.empty()) {
            out_train_argv.push_back("--iters");
            out_train_argv.push_back(opts.iters);
        }
        if (!train_masks.empty() && fs::is_directory(train_masks)) {
            out_train_argv.push_back("--masks");
            out_train_argv.push_back(train_masks.string());
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[pipeline] FATAL: %s\n", e.what());
        return 1;
    }
}

} // namespace fluxgs
