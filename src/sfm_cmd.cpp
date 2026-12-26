#include "sfm_cmd.hpp"

#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "sfm/Pipeline.h"
#include "sfm/core/Resume.h"
#include "sfm/core/WorkspaceLock.h"

namespace fluxgs {

int run_sfm_command(int argc, char** argv) {
    try {
        std::vector<std::string> args;
        // Skip argv[0] ("fluxgs") and argv[1] ("sfm").
        for (int i = 2; i < argc; ++i) {
            args.emplace_back(argv[i]);
        }
        // Allow optional leading "auto" subcommand for CLI compatibility.
        if (!args.empty() && args[0] == "auto") {
            args.erase(args.begin());
        }

        sfm::AutoRequest req;
        std::string err = sfm::parse_auto_args(args, req);
        if (!err.empty()) {
            std::fprintf(stderr, "[fluxgs-sfm] %s\n", err.c_str());
            return 1;
        }
        if (req.wants_help) {
            std::printf(
                "Usage: %s sfm [auto] <image_dir> -o <workspace> [options]\n"
                "\nPure-CUDA SfM (SIFT + DP4A matching + incremental/bottom-up mapping + GPU BA).\n"
                "Writes COLMAP binary output to <workspace>/sparse/0/{cameras,images,points3D}.bin.\n"
                "\nTips for fluxgs training:\n"
                "  - 360 sliced cube faces: pass --camera-model pinhole (zero lens distortion).\n"
                "  - Normal / wide-angle video: default --camera-model opencv gives accurate poses.\n",
                argv[0]
            );
            return 0;
        }

        sfm::RunContext rctx;
        sfm::resume::WorkspaceLock lock(req.workspace);
        const sfm::AutoResult res = sfm::run_auto(req.cfg, req.in, lock);
        std::printf(
            "[fluxgs-sfm] exit=%d registered=%lld/%lld points=%lld models=%lld "
            "mean_reproj=%.4f median_reproj=%.4f\n",
            res.exit_code,
            static_cast<long long>(res.registered),
            static_cast<long long>(res.images),
            static_cast<long long>(res.points),
            static_cast<long long>(res.models),
            res.mean_reproj,
            res.median_reproj
        );
        return res.exit_code;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[fluxgs-sfm] FATAL: %s\n", e.what());
        return 1;
    }
}

} // namespace fluxgs
