// Phase 5 standalone end-to-end CUDA SfM CLI wrapper calling sfm::parse_auto_args + run_auto.
#include <cstdio>
#include <string>
#include <vector>

#include "sfm/Pipeline.h"
#include "sfm/core/Resume.h"
#include "sfm/core/WorkspaceLock.h"

int main(int argc, char** argv) {
    try {
        std::vector<std::string> args;
        for (int i = 1; i < argc; ++i) args.emplace_back(argv[i]);
        // Allow optional leading "auto" subcommand for CLI compatibility.
        if (!args.empty() && args[0] == "auto") args.erase(args.begin());

        sfm::AutoRequest req;
        std::string err = sfm::parse_auto_args(args, req);
        if (!err.empty()) {
            std::fprintf(stderr, "parse_auto_args error: %s\n", err.c_str());
            return 1;
        }
        if (req.wants_help) {
            std::printf("Usage: %s [auto] <image_dir> -o <workspace> [options]\n", argv[0]);
            return 0;
        }
        sfm::RunContext rctx;
        sfm::resume::WorkspaceLock lock(req.workspace);
        const sfm::AutoResult res = sfm::run_auto(req.cfg, req.in, lock);
        std::printf("[cuda-sfm] exit=%d registered=%lld/%lld points=%lld models=%lld mean_reproj=%.4f median_reproj=%.4f\n",
                    res.exit_code,
                    static_cast<long long>(res.registered),
                    static_cast<long long>(res.images),
                    static_cast<long long>(res.points),
                    static_cast<long long>(res.models),
                    res.mean_reproj,
                    res.median_reproj);
        return res.exit_code;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[cuda-sfm] FATAL: %s\n", e.what());
        return 1;
    }
}
