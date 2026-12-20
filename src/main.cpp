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
#include "gaussians.cuh"
#include "rasterizer.cuh"

namespace {

struct CliOptions {
    std::string input_dir;
    std::string output_dir;
    int iters = 30000;
    int max_res = 1280;
    uint32_t seed = 42;
    int log_every = 250;
    int densify_from = 500;
    int densify_until = 15000;
    int densify_every = 100;
    int opacity_reset_every = 3000;
    int max_gaussians = 1000000;
    float grad_threshold = 0.0002f;
    float min_opacity = 0.005f;
    float lambda_dssim = 0.2f;
    bool white_bg = false;
};

void print_usage(const char* argv0) {
    std::printf(
        "Usage: %s --input <colmap_scene_dir> --output <out_dir> [options]\n"
        "\nOptions:\n"
        "  --input <path>               COLMAP scene directory (images/ + sparse/0/*.bin)\n"
        "  --output <path>              Output directory for scene.ply (and scene.json in Phase 3)\n"
        "  --iters <int>                Training iterations (default: 30000)\n"
        "  --max-res <int>              Max image dimension, 0 = native (default: 1280)\n"
        "  --seed <uint>                RNG seed (default: 42)\n"
        "  --log-every <int>            Log interval in iterations (default: 250)\n"
        "  --densify-from <int>         Start densification iter (default: 500)\n"
        "  --densify-until <int>        Stop densification iter (default: 15000)\n"
        "  --densify-every <int>        Densify interval (default: 100)\n"
        "  --opacity-reset-every <int>  Opacity reset interval (default: 3000)\n"
        "  --max-gaussians <int>        Max Gaussian primitive cap (default: 1000000)\n"
        "  --grad-thresh <float>        Densify NDC grad threshold (default: 0.0002)\n"
        "  --white-bg                   Use white background instead of black\n"
        "  --help                       Show this message\n",
        argv0
    );
}

bool parse_args(int argc, char** argv, CliOptions& opts) {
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

struct LoadedView {
    fluxgs::CameraView cam;
    fluxgs::ImageRGB image;
};

} // namespace

int main(int argc, char** argv) {
    try {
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
        for (const auto& img_meta : scene.images) {
            const auto& base_cam = scene.cameras.at(img_meta.camera_id);
            fluxgs::ImageRGB rgb = fluxgs::load_image_rgb(img_meta.full_path, opts.max_res);
            const fluxgs::ColmapCamera scaled_cam = fluxgs::scale_camera_to_size(base_cam, rgb.width, rgb.height);
            total_img_bytes += rgb.pixels.size();
            views.push_back(LoadedView{fluxgs::make_camera_view(scaled_cam, img_meta, bg), std::move(rgb)});
        }
        std::printf(
            "[data] Preloaded %zu views (%.1f MB host RAM) | sample res=%dx%d\n",
            views.size(),
            static_cast<double>(total_img_bytes) / (1024.0 * 1024.0),
            views[0].image.width,
            views[0].image.height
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
        hp.grad_threshold = opts.grad_threshold;
        hp.min_opacity = opts.min_opacity;
        hp.max_gaussians = static_cast<size_t>(opts.max_gaussians);

        fluxgs::Rasterizer rasterizer;
        std::mt19937 rng(opts.seed);
        std::vector<size_t> order(views.size());
        std::iota(order.begin(), order.end(), 0);
        size_t cursor = order.size();

        double ema_loss = 0.0;
        double ema_psnr = 0.0;
        bool ema_init = false;
        bool did_opacity_reset = false;

        // 4) Main training loop.
        for (int iter = 1; iter <= opts.iters; ++iter) {
            if (cursor >= order.size()) {
                std::shuffle(order.begin(), order.end(), rng);
                cursor = 0;
            }
            const LoadedView& view = views[order[cursor++]];

            // Progressive SH degree ramp: +1 every 1,000 iterations up to max_sh_degree.
            if (iter % 1000 == 0 && model.active_sh_degree < model.max_sh_degree) {
                ++model.active_sh_degree;
            }

            const fluxgs::StepMetrics m = rasterizer.forward_backward(
                model, view.cam, view.image.pixels.data(), hp.lambda_dssim
            );
            rasterizer.adam_step(model, iter, hp);

            if (!ema_init) {
                ema_loss = m.total_loss;
                ema_psnr = m.psnr;
                ema_init = true;
            } else {
                ema_loss = 0.9 * ema_loss + 0.1 * m.total_loss;
                ema_psnr = 0.9 * ema_psnr + 0.1 * m.psnr;
            }

            // Densification & pruning (standard 3DGS baseline in Phase 1).
            if (iter < opts.densify_until && iter > opts.densify_from && iter % opts.densify_every == 0) {
                const auto rep = rasterizer.densify_and_prune(
                    model, hp, did_opacity_reset, opts.seed + static_cast<uint32_t>(iter)
                );
                if (iter % opts.log_every == 0) {
                    std::printf(
                        "  [densify @ %d] +%zu cloned, %zu split, -%zu pruned -> %zu Gaussians\n",
                        iter, rep.cloned, rep.split, rep.pruned, model.count
                    );
                }
            }

            // Opacity reset (skip if it lands on the very last iteration).
            if (opts.opacity_reset_every > 0 && iter < opts.iters && iter % opts.opacity_reset_every == 0) {
                rasterizer.reset_opacity(model, 0.01f);
                did_opacity_reset = true;
                std::printf("  [opacity reset @ %d] capped opacity to 0.01\n", iter);
            }

            if (iter == 1 || iter % opts.log_every == 0 || iter == opts.iters) {
                const double elapsed = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t_start
                ).count();
                const double it_per_s = static_cast<double>(iter) / std::max(elapsed, 1e-6);
                std::printf(
                    "[%5d/%d] loss=%.4f (l1=%.4f ssim=%.4f) psnr=%.2fdB ema_psnr=%.2fdB n=%zu sh=%d rend=%u vram=%.1fMB %.1fit/s %.1fs\n",
                    iter, opts.iters,
                    m.total_loss, m.l1_loss, m.ssim_loss, m.psnr, ema_psnr,
                    model.count, model.active_sh_degree, m.num_rendered,
                    query_used_vram_mb(), it_per_s, elapsed
                );
                std::fflush(stdout);
            }
        }

        CUDA_CHECK(cudaDeviceSynchronize());

        // 5) Export scene.ply.
        const std::filesystem::path out_dir(opts.output_dir);
        std::filesystem::create_directories(out_dir);
        fluxgs::export_ply(model, out_dir / "scene.ply");

        const double total_sec = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_start
        ).count();
        std::printf(
            "[fluxgs] Done in %.2fs | final ema_loss=%.4f ema_psnr=%.2fdB | gaussians=%zu\n",
            total_sec, ema_loss, ema_psnr, model.count
        );
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[fluxgs] FATAL: %s\n", e.what());
        return 1;
    }
}
