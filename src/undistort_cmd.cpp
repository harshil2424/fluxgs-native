#include "undistort_cmd.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "external/stb_image.h"
#include "external/stb_image_write.h"

namespace fluxgs {
namespace {

namespace fs = std::filesystem;

struct UndistortOptions {
    std::string input_dir;
    std::string output_dir;
    std::string images_dir; // optional override (e.g. when SfM workspace doesn't contain images/)
    std::string masks_dir;
    int quality = 95;
    int threads = 0; // 0 = auto
};

struct CamRecord {
    uint32_t camera_id = 0;
    int32_t model_id = 0;
    uint64_t width = 0;
    uint64_t height = 0;
    std::vector<double> params;
    double fx = 0, fy = 0, cx = 0, cy = 0;
};

struct ImgRecord {
    uint32_t camera_id = 0;
    std::string name;
};

template <typename T>
T read_pod(std::ifstream& in, const std::string& p) {
    T v{};
    in.read(reinterpret_cast<char*>(&v), sizeof(T));
    if (!in) throw std::runtime_error("Unexpected EOF reading " + p);
    return v;
}

template <typename T>
void write_pod(std::ofstream& out, T v) {
    out.write(reinterpret_cast<const char*>(&v), sizeof(T));
}

int num_cam_params(int32_t model_id) {
    switch (model_id) {
        case 0:  return 3;  // SIMPLE_PINHOLE
        case 1:  return 4;  // PINHOLE
        case 2:  return 4;  // SIMPLE_RADIAL
        case 3:  return 5;  // RADIAL
        case 4:  return 8;  // OPENCV
        case 5:  return 8;  // OPENCV_FISHEYE
        case 6:  return 12; // FULL_OPENCV
        case 7:  return 5;  // FOV
        case 8:  return 4;  // SIMPLE_RADIAL_FISHEYE
        case 9:  return 5;  // RADIAL_FISHEYE
        case 10: return 12; // THIN_PRISM_FISHEYE
        default: throw std::runtime_error("Unsupported COLMAP camera model_id: " + std::to_string(model_id));
    }
}

const char* cam_model_name(int32_t model_id) {
    switch (model_id) {
        case 0:  return "SIMPLE_PINHOLE";
        case 1:  return "PINHOLE";
        case 2:  return "SIMPLE_RADIAL";
        case 3:  return "RADIAL";
        case 4:  return "OPENCV";
        case 5:  return "OPENCV_FISHEYE";
        case 6:  return "FULL_OPENCV";
        case 7:  return "FOV";
        case 8:  return "SIMPLE_RADIAL_FISHEYE";
        case 9:  return "RADIAL_FISHEYE";
        case 10: return "THIN_PRISM_FISHEYE";
        default: return "UNKNOWN";
    }
}

bool is_pinhole(int32_t model_id) {
    return model_id == 0 || model_id == 1;
}

std::unordered_map<uint32_t, CamRecord> read_cameras_bin(const fs::path& path) {
    const std::string p = path.string();
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Failed to open " + p);
    const uint64_t n = read_pod<uint64_t>(in, p);
    std::unordered_map<uint32_t, CamRecord> cams;
    for (uint64_t i = 0; i < n; ++i) {
        CamRecord c;
        c.camera_id = read_pod<uint32_t>(in, p);
        c.model_id = read_pod<int32_t>(in, p);
        c.width = read_pod<uint64_t>(in, p);
        c.height = read_pod<uint64_t>(in, p);
        const int np = num_cam_params(c.model_id);
        c.params.resize(static_cast<size_t>(np));
        in.read(reinterpret_cast<char*>(c.params.data()), static_cast<std::streamsize>(np * sizeof(double)));
        if (!in) throw std::runtime_error("Failed reading params in " + p);
        if (c.model_id == 0 || c.model_id == 2 || c.model_id == 3 || c.model_id == 8 || c.model_id == 9) {
            c.fx = c.fy = c.params[0];
            c.cx = c.params[1];
            c.cy = c.params[2];
        } else {
            c.fx = c.params[0];
            c.fy = c.params[1];
            c.cx = c.params[2];
            c.cy = c.params[3];
        }
        cams[c.camera_id] = std::move(c);
    }
    return cams;
}

void write_pinhole_cameras_bin(const fs::path& path, const std::unordered_map<uint32_t, CamRecord>& cams) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Failed to write " + path.string());
    write_pod<uint64_t>(out, static_cast<uint64_t>(cams.size()));
    std::vector<uint32_t> ids;
    ids.reserve(cams.size());
    for (const auto& kv : cams) ids.push_back(kv.first);
    std::sort(ids.begin(), ids.end());
    for (uint32_t id : ids) {
        const CamRecord& c = cams.at(id);
        write_pod<uint32_t>(out, c.camera_id);
        write_pod<int32_t>(out, 1); // PINHOLE
        write_pod<uint64_t>(out, c.width);
        write_pod<uint64_t>(out, c.height);
        write_pod<double>(out, c.fx);
        write_pod<double>(out, c.fy);
        write_pod<double>(out, c.cx);
        write_pod<double>(out, c.cy);
    }
}

std::vector<ImgRecord> read_image_list_bin(const fs::path& path) {
    const std::string p = path.string();
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Failed to open " + p);
    const uint64_t n = read_pod<uint64_t>(in, p);
    std::vector<ImgRecord> out;
    out.reserve(static_cast<size_t>(n));
    for (uint64_t i = 0; i < n; ++i) {
        (void)read_pod<uint32_t>(in, p); // image_id
        for (int k = 0; k < 7; ++k) (void)read_pod<double>(in, p); // qvec + tvec
        ImgRecord rec;
        rec.camera_id = read_pod<uint32_t>(in, p);
        char ch = 0;
        while (in.get(ch) && ch != '\0') rec.name.push_back(ch);
        const uint64_t np2d = read_pod<uint64_t>(in, p);
        in.seekg(static_cast<std::streamoff>(np2d) * 24, std::ios::cur);
        if (!in) throw std::runtime_error("Failed reading " + p);
        out.push_back(std::move(rec));
    }
    return out;
}

// Given an undistorted normalized pinhole ray (x, y), compute distorted source pixel (su, sv).
inline void distort_to_pixel(const CamRecord& c, double x, double y, double& su, double& sv) {
    double xd = x, yd = y;
    const auto& p = c.params;
    const double r2 = x * x + y * y;
    const double r4 = r2 * r2;
    const double r6 = r4 * r2;

    switch (c.model_id) {
        case 0: // SIMPLE_PINHOLE
        case 1: // PINHOLE
            break;
        case 2: { // SIMPLE_RADIAL: f, cx, cy, k1
            const double d = 1.0 + p[3] * r2;
            xd = x * d;
            yd = y * d;
            break;
        }
        case 3: { // RADIAL: f, cx, cy, k1, k2
            const double d = 1.0 + p[3] * r2 + p[4] * r4;
            xd = x * d;
            yd = y * d;
            break;
        }
        case 4: { // OPENCV: fx, fy, cx, cy, k1, k2, p1, p2
            const double k1 = p[4], k2 = p[5], p1 = p[6], p2 = p[7];
            const double rad = 1.0 + k1 * r2 + k2 * r4;
            xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
            yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
            break;
        }
        case 5: { // OPENCV_FISHEYE: fx, fy, cx, cy, k1, k2, k3, k4
            const double r = std::sqrt(r2);
            if (r > 1e-12) {
                const double th = std::atan(r);
                const double th2 = th * th;
                const double thd = th * (1.0 + p[4] * th2 + p[5] * th2 * th2 +
                                         p[6] * th2 * th2 * th2 + p[7] * th2 * th2 * th2 * th2);
                const double s = thd / r;
                xd = x * s;
                yd = y * s;
            }
            break;
        }
        case 6: { // FULL_OPENCV: fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6
            const double k1 = p[4], k2 = p[5], p1 = p[6], p2 = p[7];
            const double k3 = p[8], k4 = p[9], k5 = p[10], k6 = p[11];
            const double rad = (1.0 + k1 * r2 + k2 * r4 + k3 * r6) /
                               std::max(1e-12, 1.0 + k4 * r2 + k5 * r4 + k6 * r6);
            xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
            yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
            break;
        }
        case 8: { // SIMPLE_RADIAL_FISHEYE: f, cx, cy, k1
            const double r = std::sqrt(r2);
            if (r > 1e-12) {
                const double th = std::atan(r);
                const double thd = th * (1.0 + p[3] * th * th);
                const double s = thd / r;
                xd = x * s;
                yd = y * s;
            }
            break;
        }
        case 9: { // RADIAL_FISHEYE: f, cx, cy, k1, k2
            const double r = std::sqrt(r2);
            if (r > 1e-12) {
                const double th = std::atan(r);
                const double th2 = th * th;
                const double thd = th * (1.0 + p[3] * th2 + p[4] * th2 * th2);
                const double s = thd / r;
                xd = x * s;
                yd = y * s;
            }
            break;
        }
        default:
            break;
    }

    su = c.fx * xd + c.cx;
    sv = c.fy * yd + c.cy;
}

bool has_ext_ci(const fs::path& p, const char* ext) {
    std::string s = p.extension().string();
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return s == ext;
}

void write_image_auto(const fs::path& dst, int w, int h, int ch, const uint8_t* data, int quality) {
    if (has_ext_ci(dst, ".png")) {
        if (!stbi_write_png(dst.string().c_str(), w, h, ch, data, w * ch)) {
            throw std::runtime_error("Failed writing PNG: " + dst.string());
        }
    } else {
        if (!stbi_write_jpg(dst.string().c_str(), w, h, ch, data, quality)) {
            throw std::runtime_error("Failed writing JPEG: " + dst.string());
        }
    }
}

void print_undistort_usage(const char* argv0) {
    std::printf(
        "Usage: %s undistort --input <colmap_scene> --output <out_scene> [options]\n"
        "\nRemaps distorted COLMAP images (OPENCV, SIMPLE_RADIAL, RADIAL, FISHEYE, etc.)\n"
        "to clean PINHOLE images + sparse/0/{cameras,images,points3D}.bin.\n"
        "\nOptions:\n"
        "  --input <dir>       COLMAP scene directory (expects sparse/0/ and images/)\n"
        "  --output <dir>      Output undistorted COLMAP scene directory\n"
        "  --images <dir>      Optional override path for source images directory\n"
        "  --masks <dir>       Optional mask directory to undistort with nearest-neighbor\n"
        "  --quality <int>     JPEG output quality 1..100 (default: 95)\n"
        "  --threads <int>     Worker threads, 0 = auto (default: 0)\n",
        argv0
    );
}

bool parse_undistort_args(int argc, char** argv, UndistortOptions& opts) {
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* name) -> const char* {
            if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + name);
            return argv[++i];
        };
        if (a == "--input" || a == "-i") opts.input_dir = need("--input");
        else if (a == "--output" || a == "-o") opts.output_dir = need("--output");
        else if (a == "--images") opts.images_dir = need("--images");
        else if (a == "--masks") opts.masks_dir = need("--masks");
        else if (a == "--quality") opts.quality = std::clamp(std::atoi(need("--quality")), 1, 100);
        else if (a == "--threads") opts.threads = std::max(0, std::atoi(need("--threads")));
        else if (a == "--help" || a == "-h") {
            print_undistort_usage(argv[0]);
            return false;
        } else {
            throw std::runtime_error("Unknown undistort argument: " + a);
        }
    }
    if (opts.input_dir.empty() || opts.output_dir.empty()) {
        throw std::runtime_error("Both --input and --output are required for `undistort`.");
    }
    return true;
}

} // namespace

int run_undistort_command(int argc, char** argv) {
    try {
        UndistortOptions opts;
        if (!parse_undistort_args(argc, argv, opts)) return 0;

        const fs::path in_root(opts.input_dir);
        fs::path in_sparse = in_root / "sparse" / "0";
        if (!fs::is_regular_file(in_sparse / "cameras.bin")) {
            in_sparse = in_root / "sparse";
        }
        if (!fs::is_regular_file(in_sparse / "cameras.bin")) {
            throw std::runtime_error("Could not find sparse/0/cameras.bin under " + opts.input_dir);
        }
        const fs::path in_images = opts.images_dir.empty() ? (in_root / "images") : fs::path(opts.images_dir);
        if (!fs::is_directory(in_images)) {
            throw std::runtime_error("Images directory not found: " + in_images.string());
        }

        const fs::path out_root(opts.output_dir);
        const fs::path out_sparse = out_root / "sparse" / "0";
        const fs::path out_images = out_root / "images";
        const fs::path out_masks = out_root / "masks";
        fs::create_directories(out_sparse);
        fs::create_directories(out_images);
        if (!opts.masks_dir.empty()) fs::create_directories(out_masks);

        const auto cams = read_cameras_bin(in_sparse / "cameras.bin");
        const auto imgs = read_image_list_bin(in_sparse / "images.bin");

        size_t distorted_cams = 0;
        for (const auto& kv : cams) {
            if (!is_pinhole(kv.second.model_id)) ++distorted_cams;
            std::printf("[undistort] Camera %u: %s %llux%llu (fx=%.1f fy=%.1f cx=%.1f cy=%.1f) -> PINHOLE\n",
                        kv.second.camera_id, cam_model_name(kv.second.model_id),
                        static_cast<unsigned long long>(kv.second.width),
                        static_cast<unsigned long long>(kv.second.height),
                        kv.second.fx, kv.second.fy, kv.second.cx, kv.second.cy);
        }

        // Copy images.bin and points3D.bin verbatim (colmap_reader skips 2D points).
        fs::copy_file(in_sparse / "images.bin", out_sparse / "images.bin", fs::copy_options::overwrite_existing);
        fs::copy_file(in_sparse / "points3D.bin", out_sparse / "points3D.bin", fs::copy_options::overwrite_existing);
        write_pinhole_cameras_bin(out_sparse / "cameras.bin", cams);

        if (distorted_cams == 0) {
            std::printf("[undistort] All cameras are already pinhole; copying %zu images verbatim.\n", imgs.size());
            for (const auto& rec : imgs) {
                const fs::path src = in_images / rec.name;
                const fs::path dst = out_images / rec.name;
                fs::create_directories(dst.parent_path());
                fs::copy_file(src, dst, fs::copy_options::overwrite_existing);
            }
            return 0;
        }

        const unsigned nthreads = (opts.threads > 0)
            ? static_cast<unsigned>(opts.threads)
            : std::max(1u, std::thread::hardware_concurrency());
        std::printf("[undistort] Remapping %zu images on %u thread(s) (quality=%d)...\n",
                    imgs.size(), nthreads, opts.quality);

        // Precompute float remap tables per camera_id so all images sharing a camera reuse them.
        struct RemapLUT {
            int w = 0, h = 0;
            std::vector<float> sx, sy;
        };
        std::unordered_map<uint32_t, RemapLUT> luts;
        for (const auto& kv : cams) {
            const CamRecord& c = kv.second;
            if (is_pinhole(c.model_id)) continue;
            RemapLUT lut;
            lut.w = static_cast<int>(c.width);
            lut.h = static_cast<int>(c.height);
            const size_t n = static_cast<size_t>(lut.w) * static_cast<size_t>(lut.h);
            lut.sx.resize(n);
            lut.sy.resize(n);
            for (int y = 0; y < lut.h; ++y) {
                const double yn = (static_cast<double>(y) + 0.5 - c.cy) / c.fy;
                for (int x = 0; x < lut.w; ++x) {
                    const double xn = (static_cast<double>(x) + 0.5 - c.cx) / c.fx;
                    double su = 0.0, sv = 0.0;
                    distort_to_pixel(c, xn, yn, su, sv);
                    const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(lut.w) + static_cast<size_t>(x);
                    lut.sx[idx] = static_cast<float>(su - 0.5);
                    lut.sy[idx] = static_cast<float>(sv - 0.5);
                }
            }
            luts[c.camera_id] = std::move(lut);
        }

        std::atomic<size_t> next_idx{0};
        std::atomic<size_t> done_cnt{0};
        std::atomic<bool> failed{false};
        std::string first_err;

        auto worker = [&]() {
            try {
                std::vector<uint8_t> dst_buf;
                std::vector<uint8_t> mask_buf;
                while (!failed.load(std::memory_order_relaxed)) {
                    const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (i >= imgs.size()) break;
                    const ImgRecord& rec = imgs[i];
                    const CamRecord& cam = cams.at(rec.camera_id);
                    const fs::path src = in_images / rec.name;
                    const fs::path dst = out_images / rec.name;
                    fs::create_directories(dst.parent_path());

                    if (is_pinhole(cam.model_id)) {
                        fs::copy_file(src, dst, fs::copy_options::overwrite_existing);
                    } else {
                        int w = 0, h = 0, ch = 0;
                        uint8_t* raw = stbi_load(src.string().c_str(), &w, &h, &ch, 3);
                        if (!raw) {
                            throw std::runtime_error("Failed to decode " + src.string() + ": " + stbi_failure_reason());
                        }
                        const RemapLUT& lut = luts.at(rec.camera_id);
                        const double scale_x = static_cast<double>(w) / static_cast<double>(lut.w);
                        const double scale_y = static_cast<double>(h) / static_cast<double>(lut.h);
                        dst_buf.assign(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u, 0);

                        for (int y = 0; y < h; ++y) {
                            const int ly = std::clamp(static_cast<int>(y / scale_y), 0, lut.h - 1);
                            for (int x = 0; x < w; ++x) {
                                const int lx = std::clamp(static_cast<int>(x / scale_x), 0, lut.w - 1);
                                const size_t lidx = static_cast<size_t>(ly) * static_cast<size_t>(lut.w) + static_cast<size_t>(lx);
                                const float fx = lut.sx[lidx] * static_cast<float>(scale_x);
                                const float fy = lut.sy[lidx] * static_cast<float>(scale_y);
                                if (fx < 0.0f || fy < 0.0f || fx >= static_cast<float>(w - 1) || fy >= static_cast<float>(h - 1)) {
                                    continue;
                                }
                                const int x0 = static_cast<int>(fx);
                                const int y0 = static_cast<int>(fy);
                                const float tx = fx - static_cast<float>(x0);
                                const float ty = fy - static_cast<float>(y0);
                                const float w00 = (1.0f - tx) * (1.0f - ty);
                                const float w10 = tx * (1.0f - ty);
                                const float w01 = (1.0f - tx) * ty;
                                const float w11 = tx * ty;
                                const uint8_t* p00 = raw + (static_cast<size_t>(y0) * w + x0) * 3u;
                                const uint8_t* p10 = p00 + 3u;
                                const uint8_t* p01 = p00 + static_cast<size_t>(w) * 3u;
                                const uint8_t* p11 = p01 + 3u;
                                uint8_t* o = dst_buf.data() + (static_cast<size_t>(y) * w + x) * 3u;
                                for (int c = 0; c < 3; ++c) {
                                    const float v = w00 * p00[c] + w10 * p10[c] + w01 * p01[c] + w11 * p11[c];
                                    o[c] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(v)), 0, 255));
                                }
                            }
                        }
                        stbi_image_free(raw);
                        write_image_auto(dst, w, h, 3, dst_buf.data(), opts.quality);
                    }

                    if (!opts.masks_dir.empty()) {
                        const fs::path msrc = fs::path(opts.masks_dir) / rec.name;
                        if (fs::is_regular_file(msrc)) {
                            const fs::path mdst = out_masks / rec.name;
                            fs::create_directories(mdst.parent_path());
                            if (is_pinhole(cam.model_id)) {
                                fs::copy_file(msrc, mdst, fs::copy_options::overwrite_existing);
                            } else {
                                int mw = 0, mh = 0, mc = 0;
                                uint8_t* mraw = stbi_load(msrc.string().c_str(), &mw, &mh, &mc, 1);
                                if (mraw) {
                                    const RemapLUT& lut = luts.at(rec.camera_id);
                                    const double sx = static_cast<double>(mw) / static_cast<double>(lut.w);
                                    const double sy = static_cast<double>(mh) / static_cast<double>(lut.h);
                                    mask_buf.assign(static_cast<size_t>(mw) * static_cast<size_t>(mh), 0);
                                    for (int y = 0; y < mh; ++y) {
                                        const int ly = std::clamp(static_cast<int>(y / sy), 0, lut.h - 1);
                                        for (int x = 0; x < mw; ++x) {
                                            const int lx = std::clamp(static_cast<int>(x / sx), 0, lut.w - 1);
                                            const size_t lidx = static_cast<size_t>(ly) * static_cast<size_t>(lut.w) + static_cast<size_t>(lx);
                                            const int ix = static_cast<int>(std::lround(lut.sx[lidx] * sx));
                                            const int iy = static_cast<int>(std::lround(lut.sy[lidx] * sy));
                                            if (ix >= 0 && iy >= 0 && ix < mw && iy < mh) {
                                                mask_buf[static_cast<size_t>(y) * mw + x] = mraw[static_cast<size_t>(iy) * mw + ix];
                                            }
                                        }
                                    }
                                    stbi_image_free(mraw);
                                    write_image_auto(mdst, mw, mh, 1, mask_buf.data(), opts.quality);
                                }
                            }
                        }
                    }

                    const size_t d = done_cnt.fetch_add(1, std::memory_order_relaxed) + 1;
                    if (d % 50 == 0 || d == imgs.size()) {
                        std::printf("[undistort] %zu/%zu images written\n", d, imgs.size());
                    }
                }
            } catch (const std::exception& e) {
                if (!failed.exchange(true)) first_err = e.what();
            }
        };

        std::vector<std::thread> pool;
        pool.reserve(nthreads);
        for (unsigned t = 0; t < nthreads; ++t) pool.emplace_back(worker);
        for (auto& th : pool) th.join();
        if (failed.load()) throw std::runtime_error(first_err);

        std::printf("[undistort] Done -> %s (PINHOLE)\n", out_root.string().c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[undistort] FATAL: %s\n", e.what());
        return 1;
    }
}

} // namespace fluxgs
