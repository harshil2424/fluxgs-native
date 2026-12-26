#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "colmap_reader.hpp"
#include "exporter.hpp"
#include "flux_mlp.cuh"
#include "flux_ops.cuh"
#include "gaussians.cuh"
#include "pano_slice.hpp"
#include "rasterizer.cuh"
#ifdef FLUXGS_HAVE_SFM
#include "pipeline_cmd.hpp"
#include "sfm_cmd.hpp"
#include "undistort_cmd.hpp"
#endif
#include "video_extract.hpp"

namespace {

struct CliOptions {
    std::string input_dir;
    std::string output_dir;
    std::string masks_dir;
    std::string preset = "default";
    std::string floater_suppression = "none";
    std::string distraction_robustness = "none";
    int iters = 30000;
    int max_res = 1280;
    uint32_t seed = 42;
    int log_every = 250;
    int densify_from = 500;
    int densify_until = 15000;
    int densify_every = 500;
    int opacity_reset_every = 3000;
    int max_gaussians = 1000000;
    float grad_threshold = 0.0002f;
    float percent_dense = 0.01f;
    float min_opacity = 0.005f;
    float lambda_dssim = 0.2f;
    // Flux-GS parameters
    int mc_iter = 3000;
    int mc_samples = 2048;
    int flux_views = 6;
    float loss_thresh = 0.1f;
    float imp_quantile = 0.6f;
    float prune_quantile = 0.1f;
    float mlp_lr = 1e-3f;
    bool enable_mlp = true;
    bool export_json = true;
    bool exposure_wb = false;
    float exposure_lr = 0.05f;
    float exposure_reg = 0.01f;
    bool quiet = false;
    bool white_bg = false;
};

void apply_preset(const std::string& preset, CliOptions& opts) {
    if (preset == "default" || preset.empty()) {
        return;
    } else if (preset == "compact") {
        opts.iters = 4000;
        opts.percent_dense = 0.01f;
        opts.densify_every = 500;
        opts.imp_quantile = 0.6f;
        opts.prune_quantile = 0.1f;
        opts.mc_iter = 3000;
    } else if (preset == "balanced") {
        opts.iters = 15000;
        opts.percent_dense = 0.004f;
        opts.densify_every = 350;
        opts.imp_quantile = 0.5f;
        opts.prune_quantile = 0.08f;
        opts.mc_iter = 7000;
    } else if (preset == "quality") {
        opts.iters = 15000;
        opts.percent_dense = 0.003f;
        opts.densify_every = 250;
        opts.imp_quantile = 0.35f;
        opts.prune_quantile = 0.05f;
        opts.mc_iter = 7000;
    } else {
        throw std::runtime_error("Unknown --preset value: " + preset + " (expected compact|balanced|quality)");
    }
}

void print_usage(const char* argv0) {
    std::printf(
        "Usage: %s [slice <args> | --input <colmap_scene_dir> --output <out_dir> [options]]\n"
        "\nSubcommands:\n"
        "  extract                      Adaptive sharpness-based video frame extraction (uses ffmpeg)\n"
        "  slice                        Slice 2:1 equirectangular images (+ masks) into 6-cam tilted-cube rig\n"
#ifdef FLUXGS_HAVE_SFM
        "  sfm                          Pure-CUDA SfM (images -> COLMAP sparse/0/*.bin)\n"
        "  undistort                    Undistort COLMAP OPENCV/FISHEYE images to clean PINHOLE\n"
        "  pipeline                     End-to-end video/images -> sfm -> [undistort] -> train -> PLY\n"
#endif
        "\nOptions:\n"
        "  --input <path>               COLMAP scene directory (images/ + sparse/0/*.bin)\n"
        "  --output <path>              Output directory for scene.ply (and scene.json in Phase 3)\n"
        "  --masks <path>               Optional grayscale mask directory (white=keep, black=ignore)\n"
        "  --preset <name>              Training preset: compact | balanced | quality\n"
        "  --floater-suppression <lvl>  Floater suppression: none | mild | moderate | strong (default: none)\n"
        "  --distraction-robustness <l> Robust loss for moving objects: none | mild | moderate | strong (default: none)\n"
        "  --iters <int>                Training iterations (default: 30000)\n"
        "  --max-res <int>              Max image dimension, 0 = native (default: 1280)\n"
        "  --seed <uint>                RNG seed (default: 42)\n"
        "  --log-every <int>            Log interval in iterations (default: 250)\n"
        "  --densify-from <int>         Start densification iter (default: 500)\n"
        "  --densify-until <int>        Stop densification iter (default: 15000)\n"
        "  --densify-every <int>        Densify interval (default: 500)\n"
        "  --opacity-reset-every <int>  Opacity reset interval (default: 3000)\n"
        "  --max-gaussians <int>        Max Gaussian primitive cap (default: 1000000)\n"
        "  --grad-thresh <float>        Densify NDC grad threshold (default: 0.0002)\n"
        "  --dense <float>              Clone/split scale threshold ratio (default: 0.01)\n"
        "  --mc-iter <int>              Flux-GS SH3->SH1 aggregation iter, 0=off (default: 3000)\n"
        "  --mc-samples <int>           Monte Carlo spherical samples (default: 2048)\n"
        "  --flux-views <int>           Stratified views for Flux-GS scoring, 0=vanilla (default: 6)\n"
        "  --loss-thresh <float>        Normalized pixel error threshold (default: 0.1)\n"
        "  --imp-quantile <float>       Densify importance quantile (default: 0.6)\n"
        "  --prune-quantile <float>     Pruning error quantile (default: 0.1)\n"
        "  --mlp-lr <float>             4-layer SH MLP learning rate (default: 0.001)\n"
        "  --no-mlp                     Disable attribute-conditioned SH enhancement MLP\n"
        "  --no-json                    Skip mobile quantized scene.json export\n"
        "  --exposure-wb                Enable per-view affine exposure & white-balance correction\n"
        "  --exposure-lr <float>        Per-view exposure/WB learning rate (default: 0.05)\n"
        "  --exposure-reg <float>       Identity regularization for exposure/WB (default: 0.01)\n"
        "  --quiet                      Print only milestones and final summary\n"
        "  --white-bg                   Use white background instead of black\n"
        "  --help                       Show this message\n",
        argv0
    );
}

bool parse_args(int argc, char** argv, CliOptions& opts) {
    // First pass: apply --preset so explicit CLI flags always override preset defaults regardless of order.
    for (int i = 1; i < argc - 1; ++i) {
        if (std::strcmp(argv[i], "--preset") == 0) {
            opts.preset = argv[i + 1];
            apply_preset(opts.preset, opts);
            break;
        }
    }

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                throw std::runtime_error(std::string("Missing value for argument: ") + name);
            }
            return argv[++i];
        };

        if (arg == "--input" || arg == "-i") {
            opts.input_dir = need_val("--input");
        } else if (arg == "--output" || arg == "-o") {
            opts.output_dir = need_val("--output");
        } else if (arg == "--masks") {
            opts.masks_dir = need_val("--masks");
        } else if (arg == "--preset") {
            (void)need_val("--preset"); // Already applied in first pass
        } else if (arg == "--floater-suppression") {
            opts.floater_suppression = need_val("--floater-suppression");
        } else if (arg == "--distraction-robustness") {
            opts.distraction_robustness = need_val("--distraction-robustness");
        } else if (arg == "--iters") {
            opts.iters = std::atoi(need_val("--iters"));
        } else if (arg == "--max-res") {
            opts.max_res = std::atoi(need_val("--max-res"));
        } else if (arg == "--seed") {
            opts.seed = static_cast<uint32_t>(std::strtoul(need_val("--seed"), nullptr, 10));
        } else if (arg == "--log-every") {
            opts.log_every = std::max(1, std::atoi(need_val("--log-every")));
        } else if (arg == "--densify-from") {
            opts.densify_from = std::atoi(need_val("--densify-from"));
        } else if (arg == "--densify-until") {
            opts.densify_until = std::atoi(need_val("--densify-until"));
        } else if (arg == "--densify-every") {
            opts.densify_every = std::max(1, std::atoi(need_val("--densify-every")));
        } else if (arg == "--opacity-reset-every") {
            opts.opacity_reset_every = std::max(0, std::atoi(need_val("--opacity-reset-every")));
        } else if (arg == "--max-gaussians") {
            opts.max_gaussians = std::max(1000, std::atoi(need_val("--max-gaussians")));
        } else if (arg == "--grad-thresh") {
            opts.grad_threshold = std::strtof(need_val("--grad-thresh"), nullptr);
        } else if (arg == "--dense") {
            opts.percent_dense = std::strtof(need_val("--dense"), nullptr);
        } else if (arg == "--mc-iter") {
            opts.mc_iter = std::atoi(need_val("--mc-iter"));
        } else if (arg == "--mc-samples") {
            opts.mc_samples = std::max(64, std::atoi(need_val("--mc-samples")));
        } else if (arg == "--flux-views") {
            opts.flux_views = std::max(0, std::atoi(need_val("--flux-views")));
        } else if (arg == "--loss-thresh") {
            opts.loss_thresh = std::strtof(need_val("--loss-thresh"), nullptr);
        } else if (arg == "--imp-quantile") {
            opts.imp_quantile = std::strtof(need_val("--imp-quantile"), nullptr);
        } else if (arg == "--prune-quantile") {
            opts.prune_quantile = std::strtof(need_val("--prune-quantile"), nullptr);
        } else if (arg == "--mlp-lr") {
            opts.mlp_lr = std::strtof(need_val("--mlp-lr"), nullptr);
        } else if (arg == "--no-mlp") {
            opts.enable_mlp = false;
        } else if (arg == "--no-json") {
            opts.export_json = false;
        } else if (arg == "--exposure-wb") {
            opts.exposure_wb = true;
        } else if (arg == "--exposure-lr") {
            opts.exposure_lr = std::strtof(need_val("--exposure-lr"), nullptr);
        } else if (arg == "--exposure-reg") {
            opts.exposure_reg = std::strtof(need_val("--exposure-reg"), nullptr);
        } else if (arg == "--quiet") {
            opts.quiet = true;
        } else if (arg == "--white-bg") {
            opts.white_bg = true;
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return false;
        } else {
            throw std::runtime_error("Unknown argument: " + arg);
        }
    }

    if (opts.input_dir.empty() || opts.output_dir.empty()) {
        throw std::runtime_error("Both --input and --output are required. Use --help for usage.");
    }
    if (opts.iters <= 0) {
        throw std::runtime_error("--iters must be > 0.");
    }
    return true;
}

double query_used_vram_mb() {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        return 0.0;
    }
    return static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
}

std::string format_duration(double seconds) {
    if (!std::isfinite(seconds) || seconds < 0.0) return "--:--";
    const long total = static_cast<long>(std::llround(seconds));
    const long h = total / 3600;
    const long m = (total % 3600) / 60;
    const long s = total % 60;
    char buf[32];
    if (h > 0) {
        std::snprintf(buf, sizeof(buf), "%ld:%02ld:%02ld", h, m, s);
    } else {
        std::snprintf(buf, sizeof(buf), "%02ld:%02ld", m, s);
    }
    return std::string(buf);
}

struct LoadedView {
    fluxgs::CameraView cam;
    fluxgs::ImageRGB image;
    fluxgs::ImageMask mask;
};

float parse_tier_floater(const std::string& tier) {
    if (tier == "none" || tier.empty()) return 0.0f;
    if (tier == "mild") return 0.0005f;
    if (tier == "moderate") return 0.0015f;
    if (tier == "strong") return 0.003f;
    throw std::runtime_error("Unknown --floater-suppression value: " + tier + " (expected none|mild|moderate|strong)");
}

float parse_tier_distraction(const std::string& tier) {
    if (tier == "none" || tier.empty()) return 0.0f;
    if (tier == "mild") return 2.0f;
    if (tier == "moderate") return 5.0f;
    if (tier == "strong") return 10.0f;
    throw std::runtime_error("Unknown --distraction-robustness value: " + tier + " (expected none|mild|moderate|strong)");
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 2 && std::strcmp(argv[1], "extract") == 0) {
            return fluxgs::run_extract_command(argc, argv);
        }
        if (argc >= 2 && std::strcmp(argv[1], "slice") == 0) {
            return fluxgs::run_slice_command(argc, argv);
        }
#ifdef FLUXGS_HAVE_SFM
        if (argc >= 2 && std::strcmp(argv[1], "sfm") == 0) {
            return fluxgs::run_sfm_command(argc, argv);
        }
        if (argc >= 2 && std::strcmp(argv[1], "undistort") == 0) {
            return fluxgs::run_undistort_command(argc, argv);
        }
        std::vector<std::string> pipeline_train_args;
        std::vector<char*> pipeline_train_argv;
        if (argc >= 2 && std::strcmp(argv[1], "pipeline") == 0) {
            const int prc = fluxgs::run_pipeline_command(argc, argv, pipeline_train_args);
            if (prc != 0 || pipeline_train_args.empty()) {
                return prc;
            }
            pipeline_train_argv.reserve(pipeline_train_args.size());
            for (auto& s : pipeline_train_args) {
                pipeline_train_argv.push_back(s.data());
            }
            argc = static_cast<int>(pipeline_train_argv.size());
            argv = pipeline_train_argv.data();
        }
#endif

        CliOptions opts;
        if (!parse_args(argc, argv, opts)) {
            return 0;
        }

        const auto t_start = std::chrono::steady_clock::now();

        // Query GPU device properties.
        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
        std::printf(
            "[fluxgs] Device %d: %s (sm_%d%d, %.1f GB VRAM)\n",
            device,
            prop.name,
            prop.major,
            prop.minor,
            static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0)
        );
        std::printf(
            "[fluxgs] Config: input=%s output=%s iters=%d max_res=%d seed=%u\n",
            opts.input_dir.c_str(), opts.output_dir.c_str(), opts.iters, opts.max_res, opts.seed
        );

        // 1) Load COLMAP scene metadata and sparse point cloud.
        fluxgs::ColmapScene scene = fluxgs::load_colmap_scene(opts.input_dir);

        // 2) Preload training images (compact uint8 RGB HWC on host).
        const float bg[3] = {
            opts.white_bg ? 1.0f : 0.0f,
            opts.white_bg ? 1.0f : 0.0f,
            opts.white_bg ? 1.0f : 0.0f
        };
        std::vector<LoadedView> views;
        views.reserve(scene.images.size());
        size_t total_img_bytes = 0;
        size_t masks_loaded = 0;
        for (const auto& img_meta : scene.images) {
            const auto& base_cam = scene.cameras.at(img_meta.camera_id);
            fluxgs::ImageRGB rgb = fluxgs::load_image_rgb(img_meta.full_path, opts.max_res);
            fluxgs::ImageMask mask = fluxgs::load_image_mask(opts.masks_dir, img_meta.name, rgb.width, rgb.height);
            if (!mask.pixels.empty()) {
                ++masks_loaded;
            }
            const fluxgs::ColmapCamera scaled_cam = fluxgs::scale_camera_to_size(base_cam, rgb.width, rgb.height);
            total_img_bytes += rgb.pixels.size() + mask.pixels.size();
            views.push_back(LoadedView{fluxgs::make_camera_view(scaled_cam, img_meta, bg), std::move(rgb), std::move(mask)});
        }
        std::printf(
            "[data] Preloaded %zu views (%.1f MB host RAM) | sample res=%dx%d | masks=%zu/%zu | decoder=%s\n",
            views.size(),
            static_cast<double>(total_img_bytes) / (1024.0 * 1024.0),
            views[0].image.width,
            views[0].image.height,
            masks_loaded,
            views.size(),
#ifdef FLUXGS_HAVE_TURBOJPEG
            "libjpeg-turbo(static)+stb"
#else
            "stb"
#endif
        );

        // 3) Compute initial Gaussian scales and initialize GPU SoA buffers.
        const auto log_scales = fluxgs::compute_initial_scales_log(scene.points3d);
        const size_t n_init = scene.points3d.size();
        std::vector<float> px(n_init), py(n_init), pz(n_init);
        std::vector<float> cr(n_init), cg(n_init), cb(n_init);
        for (size_t i = 0; i < n_init; ++i) {
            px[i] = scene.points3d[i].xyz.x;
            py[i] = scene.points3d[i].xyz.y;
            pz[i] = scene.points3d[i].xyz.z;
            cr[i] = scene.points3d[i].rgb.r;
            cg[i] = scene.points3d[i].rgb.g;
            cb[i] = scene.points3d[i].rgb.b;
        }

        fluxgs::GaussianModel model;
        model.init_from_host(px, py, pz, log_scales, cr, cg, cb, 0.1f);
        std::printf(
            "[model] Initialized %zu Gaussians (cap=%zu, SH0..%d, model_vram=%.1f MB, total_vram=%.1f MB)\n",
            model.count,
            model.capacity,
            model.max_sh_degree,
            static_cast<double>(model.total_bytes()) / (1024.0 * 1024.0),
            query_used_vram_mb()
        );

        fluxgs::TrainHyperparams hp;
        hp.total_iters = opts.iters;
        hp.scene_radius = scene.scene_radius;
        hp.lambda_dssim = opts.lambda_dssim;
        hp.floater_opacity_reg = parse_tier_floater(opts.floater_suppression);
        hp.distraction_beta = parse_tier_distraction(opts.distraction_robustness);
        hp.grad_threshold = opts.grad_threshold;
        hp.percent_dense = opts.percent_dense;
        hp.min_opacity = opts.min_opacity;
        hp.max_gaussians = static_cast<size_t>(opts.max_gaussians);
        if (hp.floater_opacity_reg > 0.0f) {
            hp.min_opacity = std::max(hp.min_opacity, 0.005f + 2.0f * hp.floater_opacity_reg);
        }
        if (opts.preset != "default" || hp.floater_opacity_reg > 0.0f || hp.distraction_beta > 0.0f) {
            std::printf(
                "[fluxgs] Preset=%s | floater_suppression=%s (reg=%.4f min_opac=%.4f) | distraction_robustness=%s (beta=%.1f)\n",
                opts.preset.c_str(),
                opts.floater_suppression.c_str(), hp.floater_opacity_reg, hp.min_opacity,
                opts.distraction_robustness.c_str(), hp.distraction_beta
            );
        }

        fluxgs::Rasterizer rasterizer;
        fluxgs::ShEnhancementMLP sh_mlp;
        fluxgs::DeviceBuffer<float> eff_dc_r, eff_dc_g, eff_dc_b, eff_l1;
        fluxgs::DeviceBuffer<float> flux_importance;
        int mlp_step = 0;

        auto swap_effective_sh = [&]() {
            std::swap(model.sh_dc_r, eff_dc_r);
            std::swap(model.sh_dc_g, eff_dc_g);
            std::swap(model.sh_dc_b, eff_dc_b);
            std::swap(model.sh_l1, eff_l1);
        };

        std::mt19937 rng(opts.seed);
        std::vector<size_t> order(views.size());
        std::iota(order.begin(), order.end(), 0);
        size_t cursor = order.size();

        auto next_view_index = [&]() -> size_t {
            if (cursor >= order.size()) {
                std::shuffle(order.begin(), order.end(), rng);
                cursor = 0;
            }
            return order[cursor++];
        };

        double ema_loss = 0.0;
        double ema_psnr = 0.0;
        double peak_vram_mb = query_used_vram_mb();
        bool ema_init = false;
        bool did_opacity_reset = false;

        // Prefetch first training image asynchronously on pinned host staging buffer.
        size_t cur_vid = next_view_index();
        rasterizer.prefetch_gt_image(
            views[cur_vid].image.pixels.data(),
            views[cur_vid].image.width,
            views[cur_vid].image.height
        );

        // Optional per-view affine exposure / white-balance parameters: [sr, sg, sb, br, bg, bb] per view.
        std::vector<float> wb_params;
        if (opts.exposure_wb) {
            wb_params.resize(views.size() * 6u, 0.0f);
            for (size_t i = 0; i < views.size(); ++i) {
                wb_params[i * 6u + 0] = 1.0f;
                wb_params[i * 6u + 1] = 1.0f;
                wb_params[i * 6u + 2] = 1.0f;
            }
            std::printf(
                "[fluxgs] Exposure/WB correction enabled (%zu views, lr=%.4g, reg=%.4g)\n",
                views.size(), opts.exposure_lr, opts.exposure_reg
            );
        }

        const auto t_train_start = std::chrono::steady_clock::now();

        // 4) Main training loop.
        for (int iter = 1; iter <= opts.iters; ++iter) {
            const LoadedView& view = views[cur_vid];
            const size_t next_vid = (iter < opts.iters) ? next_view_index() : cur_vid;

            // Progressive SH degree ramp: reach SH3 well before Flux-GS step-3000 MC aggregation.
            const int sh_ramp_step = (opts.mc_iter > 0) ? std::max(250, opts.mc_iter / 4) : 1000;
            if (iter % sh_ramp_step == 0 && model.active_sh_degree < model.max_sh_degree) {
                ++model.active_sh_degree;
            }

            const uint8_t* cur_mask = view.mask.pixels.empty() ? nullptr : view.mask.pixels.data();
            const float* cur_wb = opts.exposure_wb ? (wb_params.data() + cur_vid * 6u) : nullptr;
            float wb_grad[6] = {0, 0, 0, 0, 0, 0};
            fluxgs::StepMetrics m;
            if (sh_mlp.is_initialized()) {
                sh_mlp.forward_to_effective(model, eff_dc_r, eff_dc_g, eff_dc_b, eff_l1);
                swap_effective_sh();
                m = rasterizer.forward_backward(
                    model, view.cam, view.image.pixels.data(), hp.lambda_dssim, /*use_prefetched=*/true,
                    cur_mask, hp.distraction_beta, cur_wb, opts.exposure_wb ? wb_grad : nullptr
                );
                swap_effective_sh();
                // Overlap next image H2D transfer with MLP backward + Adam step.
                if (iter < opts.iters) {
                    rasterizer.prefetch_gt_image(
                        views[next_vid].image.pixels.data(),
                        views[next_vid].image.width,
                        views[next_vid].image.height
                    );
                }
                sh_mlp.backward_and_step(model, ++mlp_step, opts.mlp_lr);
            } else {
                m = rasterizer.forward_backward(
                    model, view.cam, view.image.pixels.data(), hp.lambda_dssim, /*use_prefetched=*/true,
                    cur_mask, hp.distraction_beta, cur_wb, opts.exposure_wb ? wb_grad : nullptr
                );
                if (iter < opts.iters) {
                    rasterizer.prefetch_gt_image(
                        views[next_vid].image.pixels.data(),
                        views[next_vid].image.width,
                        views[next_vid].image.height
                    );
                }
            }
            if (opts.exposure_wb) {
                float* p = wb_params.data() + cur_vid * 6u;
                for (int c = 0; c < 3; ++c) {
                    p[c]     = std::clamp(p[c]     - opts.exposure_lr * (wb_grad[c]     + opts.exposure_reg * (p[c] - 1.0f)), 0.25f, 4.0f);
                    p[3 + c] = std::clamp(p[3 + c] - opts.exposure_lr * (wb_grad[3 + c] + opts.exposure_reg * p[3 + c]), -0.5f, 0.5f);
                }
            }
            rasterizer.adam_step(model, iter, hp);
            cur_vid = next_vid;

            if (!ema_init) {
                ema_loss = m.total_loss;
                ema_psnr = m.psnr;
                ema_init = true;
            } else {
                ema_loss = 0.9 * ema_loss + 0.1 * m.total_loss;
                ema_psnr = 0.9 * ema_psnr + 0.1 * m.psnr;
            }

            // Densification & pruning (Flux-GS 6-view alpha-guided, or vanilla fallback).
            if (iter < opts.densify_until && iter > opts.densify_from && iter % opts.densify_every == 0) {
                if (opts.flux_views > 0) {
                    const auto cam_ids = fluxgs::select_stratified_cameras(
                        scene.images, opts.flux_views, 12, 6, opts.seed + static_cast<uint32_t>(iter)
                    );
                    if (flux_importance.size() < model.capacity) {
                        flux_importance.allocate(model.capacity);
                    }
                    flux_importance.zero();
                    model.reset_flux_view_errors();
                    for (size_t cid : cam_ids) {
                        rasterizer.score_view_alpha_error(
                            model, views[cid].cam, views[cid].image.pixels.data(),
                            opts.loss_thresh, flux_importance, model.flux_view_err_accum
                        );
                    }
                    const auto rep = fluxgs::flux_densify_and_prune(
                        model, flux_importance, model.flux_view_err_accum,
                        hp, opts.imp_quantile, opts.prune_quantile,
                        did_opacity_reset, cam_ids.size(),
                        opts.seed + static_cast<uint32_t>(iter)
                    );
                    std::printf(
                        "  [flux-densify @ %d] %zuv imp_q=%.4f prune_q=%.4f | +%zu cloned, %zu split, -%zu pruned (flux=%zu) -> %zu | compact_extra=%.1fMB (vs %.1fMB clone)\n",
                        iter, rep.views_scored, rep.importance_thresh, rep.prune_thresh,
                        rep.cloned, rep.split, rep.pruned, rep.pruned_by_flux, model.count,
                        static_cast<double>(rep.compact_extra_bytes) / (1024.0 * 1024.0),
                        static_cast<double>(rep.compact_vs_clone_bytes) / (1024.0 * 1024.0)
                    );
                } else {
                    const auto rep = rasterizer.densify_and_prune(
                        model, hp, did_opacity_reset, opts.seed + static_cast<uint32_t>(iter)
                    );
                    std::printf(
                        "  [densify @ %d] +%zu cloned, %zu split, -%zu pruned -> %zu Gaussians\n",
                        iter, rep.cloned, rep.split, rep.pruned, model.count
                    );
                }
            }

            // Flux-GS late-stage compact pruning (> 15,000 iters, every 3,000 iters).
            if (opts.flux_views > 0 && iter > 15000 && iter < opts.iters && iter % 3000 == 0) {
                const auto cam_ids = fluxgs::select_stratified_cameras(
                    scene.images, opts.flux_views, 12, 6, opts.seed + static_cast<uint32_t>(iter)
                );
                if (flux_importance.size() < model.capacity) {
                    flux_importance.allocate(model.capacity);
                }
                flux_importance.zero();
                model.reset_flux_view_errors();
                for (size_t cid : cam_ids) {
                    rasterizer.score_view_alpha_error(
                        model, views[cid].cam, views[cid].image.pixels.data(),
                        opts.loss_thresh, flux_importance, model.flux_view_err_accum
                    );
                }
                const size_t pruned = fluxgs::flux_final_prune(
                    model, model.flux_view_err_accum, 0.1f, opts.prune_quantile
                );
                std::printf(
                    "  [flux-prune @ %d] -%zu low-opacity/low-error Gaussians -> %zu Gaussians\n",
                    iter, pruned, model.count
                );
            }

            // Opacity reset (Flux-GS stops resetting opacity once SH3->SH1 aggregation fires).
            const bool allow_reset = (opts.mc_iter <= 0) || (iter < opts.mc_iter);
            if (opts.opacity_reset_every > 0 && allow_reset && iter < opts.iters && iter % opts.opacity_reset_every == 0) {
                rasterizer.reset_opacity(model, 0.01f);
                did_opacity_reset = true;
                std::printf("  [opacity reset @ %d] capped opacity to 0.01\n", iter);
            }

            // Flux-GS Step-3000 Monte Carlo SH3 -> SH1 Energy Aggregation & SH2/SH3 cudaFree().
            if (opts.mc_iter > 0 && iter == opts.mc_iter && model.has_sh_l23) {
                const auto mc = fluxgs::flux_aggregate_sh3_to_sh1_mc(
                    model, opts.mc_samples, 0.5f, 1.0f, opts.seed + 1000u
                );
                const double freed_mb = static_cast<double>(mc.bytes_freed_model) / (1024.0 * 1024.0);
                std::printf(
                    "  [flux-mc @ %d] SH3->SH1 (K=%d) | mean_res=%.5f max_res=%.5f | freed_sh23=%.2f MB | VRAM %.1f MB -> %.1f MB (delta %.1f MB) | model=%.1f MB\n",
                    iter, mc.num_samples,
                    mc.mean_residual_energy, mc.max_residual_energy,
                    freed_mb,
                    mc.vram_before_mb, mc.vram_after_mb, mc.vram_after_mb - mc.vram_before_mb,
                    static_cast<double>(model.total_bytes()) / (1024.0 * 1024.0)
                );
                if (opts.enable_mlp && !sh_mlp.is_initialized()) {
                    sh_mlp.init(opts.seed + 2026u);
                    std::printf(
                        "  [flux-mlp @ %d] Enabled chunked 4-layer SH MLP (%zu params, chunk=%zu, max_scratch=%.1fMB, lr=%.4g)\n",
                        iter, fluxgs::ShEnhancementMLP::kNumParams,
                        fluxgs::ShEnhancementMLP::kChunkSize,
                        static_cast<double>(fluxgs::ShEnhancementMLP::kChunkSize * (23 + 128 + 64 + 32 + 12 + 32 + 64 + 128) * sizeof(float)) / (1024.0 * 1024.0),
                        opts.mlp_lr
                    );
                }
                std::fflush(stdout);
            }

            const double cur_vram_mb = query_used_vram_mb();
            if (cur_vram_mb > peak_vram_mb) peak_vram_mb = cur_vram_mb;

            if (!opts.quiet && (iter == 1 || iter % opts.log_every == 0 || iter == opts.iters)) {
                const double train_sec = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t_train_start
                ).count();
                const double it_per_s = static_cast<double>(iter) / std::max(train_sec, 1e-6);
                const double eta_sec = (iter < opts.iters && it_per_s > 0.0)
                    ? static_cast<double>(opts.iters - iter) / it_per_s
                    : 0.0;
                std::printf(
                    "[%5d/%d] loss=%.4f (l1=%.4f ssim=%.4f) psnr=%.2fdB ema=%.2fdB n=%zu sh=%d vram=%.0fMB %.1fit/s eta=%s\n",
                    iter, opts.iters,
                    m.total_loss, m.l1_loss, m.ssim_loss, m.psnr, ema_psnr,
                    model.count, model.active_sh_degree,
                    cur_vram_mb, it_per_s, format_duration(eta_sec).c_str()
                );
                std::fflush(stdout);
            }
        }

        CUDA_CHECK(cudaDeviceSynchronize());
        const double train_total_sec = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_train_start
        ).count();

        // 5) Statically bake 4-layer SH enhancement MLP into SH0+SH1 before export.
        bool mlp_baked = false;
        if (sh_mlp.is_initialized()) {
            const float mean_off = sh_mlp.bake_into_model(model);
            mlp_baked = true;
            std::printf(
                "[flux-mlp] Statically baked SH1 offset (mean |delta| = %.6f) — zero runtime mobile cost\n",
                mean_off
            );
            sh_mlp.release_all();
            eff_dc_r.free(); eff_dc_g.free(); eff_dc_b.free(); eff_l1.free();
        }

        // 6) Export scene.ply and quantized mobile scene.json.
        const std::filesystem::path out_dir(opts.output_dir);
        std::filesystem::create_directories(out_dir);
        fluxgs::export_ply(model, out_dir / "scene.ply");
        if (opts.export_json) {
            fluxgs::export_scene_json(model, out_dir / "scene.json", mlp_baked);
        }

        if (opts.exposure_wb && !wb_params.empty()) {
            float min_s = 1e9f, max_s = -1e9f, min_b = 1e9f, max_b = -1e9f;
            for (size_t i = 0; i < views.size(); ++i) {
                for (int c = 0; c < 3; ++c) {
                    min_s = std::min(min_s, wb_params[i * 6u + c]);
                    max_s = std::max(max_s, wb_params[i * 6u + c]);
                    min_b = std::min(min_b, wb_params[i * 6u + 3 + c]);
                    max_b = std::max(max_b, wb_params[i * 6u + 3 + c]);
                }
            }
            std::printf(
                "[exposure-wb] Final learned affine range: scale=[%.3f, %.3f] bias=[%.3f, %.3f]\n",
                min_s, max_s, min_b, max_b
            );
        }

        const double total_sec = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_start
        ).count();
        const double avg_it_s = static_cast<double>(opts.iters) / std::max(train_total_sec, 1e-6);
        std::printf(
            "[fluxgs] Done in %s (train=%s, %.1fit/s) | peak_vram=%.1fMB | ema_loss=%.4f ema_psnr=%.2fdB | gaussians=%zu\n",
            format_duration(total_sec).c_str(),
            format_duration(train_total_sec).c_str(),
            avg_it_s, peak_vram_mb, ema_loss, ema_psnr, model.count
        );
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[fluxgs] FATAL: %s\n", e.what());
        return 1;
    }
}
