// Phase 3 SIFT parity harness: runs CUDA SiftExtractor on a directory of images
// and prints per-image feature count + total + elapsed time to compare directly
// against the golden Vulkan baseline (playroom 25 views: 79,572 features / 3.752s).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "sfm/core/Image.h"
#include "sfm/feature/Sift.h"

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <images_dir> [count=25] [max_image_size=2400]\n", argv[0]);
        return 1;
    }
    const fs::path dir(argv[1]);
    const int limit = (argc >= 3) ? std::atoi(argv[2]) : 25;
    const int max_sz = (argc >= 4) ? std::atoi(argv[3]) : 2400;

    std::vector<fs::path> paths;
    for (const auto& e : fs::directory_iterator(dir)) {
        if (!e.is_regular_file()) continue;
        const std::string ext = e.path().extension().string();
        if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" ||
            ext == ".JPG" || ext == ".JPEG" || ext == ".PNG") {
            paths.push_back(e.path());
        }
    }
    std::sort(paths.begin(), paths.end());
    if (limit > 0 && static_cast<int>(paths.size()) > limit) {
        paths.resize(static_cast<size_t>(limit));
    }
    if (paths.empty()) {
        std::fprintf(stderr, "No images found in %s\n", dir.string().c_str());
        return 1;
    }

    sfm::SiftOptions opt;
    opt.max_num_features = 8192;
    opt.num_octaves = 4;
    opt.verbose = false;
    sfm::SiftExtractor extractor(opt);

    const auto t0 = std::chrono::steady_clock::now();
    size_t total_feats = 0;
    for (size_t i = 0; i < paths.size(); ++i) {
        sfm::GrayImage img = sfm::loadGrayImage(paths[i].string(), max_sz);
        sfm::FeatureSet fs_out = extractor.extract(img);
        total_feats += fs_out.keypoints.size();
        std::printf("[cuda-sift] %2zu/%zu  %s  features=%zu\n",
                    i + 1, paths.size(), paths[i].filename().string().c_str(), fs_out.keypoints.size());
    }
    const double sec = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
    std::printf("[cuda-sift] TOTAL  images=%zu  features=%zu  time=%.3fs\n",
                paths.size(), total_feats, sec);
    return 0;
}
