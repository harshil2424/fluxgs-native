// Phase 4 matcher parity harness: runs CUDA SIFT + CUDA BruteForceMatcher
// (all exhaustive pairs) on playroom 25 views and reports total pairs with
// putative matches, total putative matches, and wall-clock time.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "sfm/core/Image.h"
#include "sfm/feature/Matcher.h"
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
    if (paths.size() < 2) {
        std::fprintf(stderr, "Need >=2 images in %s\n", dir.string().c_str());
        return 1;
    }

    // Extract SIFT on CUDA
    sfm::SiftOptions sopt;
    sopt.max_num_features = 8192;
    sopt.num_octaves = 4;
    sopt.verbose = false;
    sfm::SiftExtractor extractor(sopt);
    std::vector<sfm::FeatureSet> feats;
    feats.reserve(paths.size());
    size_t total_feats = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (const auto& p : paths) {
        sfm::GrayImage img = sfm::loadGrayImage(p.string(), max_sz);
        feats.push_back(extractor.extract(img));
        total_feats += feats.back().keypoints.size();
    }
    const double t_ext = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();

    // Exhaustive pairs: N*(N-1)/2 (300 for 25 images)
    std::vector<std::pair<uint32_t, uint32_t>> pairs;
    for (uint32_t i = 0; i < feats.size(); ++i) {
        for (uint32_t j = i + 1; j < feats.size(); ++j) {
            pairs.emplace_back(i, j);
        }
    }

    sfm::MatchOptions mopt;
    sfm::BruteForceMatcher matcher(mopt);
    std::vector<std::vector<sfm::FeatureMatch>> matches;
    const auto t1 = std::chrono::steady_clock::now();
    matcher.matchBatch(feats, pairs, 0, pairs.size(), matches);
    const double t_mat = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t1).count();

    size_t total_matches = 0;
    size_t nonempty_pairs = 0;
    size_t pairs_ge15 = 0;
    for (const auto& m : matches) {
        total_matches += m.size();
        if (!m.empty()) ++nonempty_pairs;
        if (m.size() >= 15) ++pairs_ge15;
    }

    // Spot-check self-match symmetry / exact diagonal check using a fresh matcher
    // (BruteForceMatcher caches resident_[img_id] per matcher instance).
    sfm::BruteForceMatcher self_matcher(mopt);
    auto self_m = self_matcher.match(feats[0], feats[0]);
    const size_t self_expected = feats[0].keypoints.size();
    size_t self_exact = 0;
    for (const auto& m : self_m) {
        if (m.idx1 == m.idx2) ++self_exact;
    }

    std::printf("[cuda-match] extract: images=%zu features=%zu time=%.3fs\n",
                paths.size(), total_feats, t_ext);
    std::printf("[cuda-match] match:   pairs=%zu nonempty=%zu pairs_ge15=%zu total_matches=%zu time=%.3fs\n",
                pairs.size(), nonempty_pairs, pairs_ge15, total_matches, t_mat);
    std::printf("[cuda-match] self-check image0: %zu/%zu exact diagonal matches (self_returned=%zu)\n",
                self_exact, self_expected, self_m.size());
    if (total_matches == 0 || self_exact < self_expected / 2) {
        std::fprintf(stderr, "FAIL: unexpected matcher result\n");
        return 1;
    }
    std::printf("PASS: sfm_match_parity\n");
    return 0;
}
