#include "colmap_reader.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <glm/gtc/matrix_transform.hpp>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#ifdef FLUXGS_HAVE_TURBOJPEG
#include <turbojpeg.h>
#endif

namespace fluxgs {
namespace {

struct CameraModelInfo {
    const char* name;
    int num_params;
};

CameraModelInfo get_camera_model_info(int32_t model_id) {
    switch (model_id) {
        case 0:  return {"SIMPLE_PINHOLE", 3};
        case 1:  return {"PINHOLE", 4};
        case 2:  return {"SIMPLE_RADIAL", 4};
        case 3:  return {"RADIAL", 5};
        case 4:  return {"OPENCV", 8};
        case 5:  return {"OPENCV_FISHEYE", 8};
        case 6:  return {"FULL_OPENCV", 12};
        case 7:  return {"FOV", 5};
        case 8:  return {"SIMPLE_RADIAL_FISHEYE", 4};
        case 9:  return {"RADIAL_FISHEYE", 5};
        case 10: return {"THIN_PRISM_FISHEYE", 12};
        default:
            throw std::runtime_error("Unsupported COLMAP camera model_id: " + std::to_string(model_id));
    }
}

template <typename T>
T read_pod(std::ifstream& in, const std::string& path) {
    T val{};
    in.read(reinterpret_cast<char*>(&val), sizeof(T));
    if (!in) {
        throw std::runtime_error("Unexpected EOF while reading binary file: " + path);
    }
    return val;
}

std::string read_cstr(std::ifstream& in, const std::string& path) {
    std::string out;
    char c = 0;
    while (in.get(c)) {
        if (c == '\0') {
            return out;
        }
        out.push_back(c);
    }
    throw std::runtime_error("Unexpected EOF while reading null-terminated string in: " + path);
}

void parse_cameras_bin(
    const std::filesystem::path& file_path,
    std::unordered_map<uint32_t, ColmapCamera>& out_cameras
) {
    const std::string p = file_path.string();
    std::ifstream in(file_path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open cameras.bin: " + p);
    }

    const uint64_t num_cameras = read_pod<uint64_t>(in, p);
    out_cameras.clear();
    out_cameras.reserve(static_cast<size_t>(num_cameras));

    bool warned_distortion = false;
    for (uint64_t i = 0; i < num_cameras; ++i) {
        ColmapCamera cam;
        cam.camera_id = read_pod<uint32_t>(in, p);
        cam.model_id = read_pod<int32_t>(in, p);
        cam.width = read_pod<uint64_t>(in, p);
        cam.height = read_pod<uint64_t>(in, p);

        const CameraModelInfo info = get_camera_model_info(cam.model_id);
        cam.model_name = info.name;
        cam.params.resize(static_cast<size_t>(info.num_params));
        in.read(
            reinterpret_cast<char*>(cam.params.data()),
            static_cast<std::streamsize>(info.num_params * sizeof(double))
        );
        if (!in) {
            throw std::runtime_error("Failed reading camera parameters in: " + p);
        }

        // Extract pinhole intrinsics (fx, fy, cx, cy).
        if (cam.model_id == 0 || cam.model_id == 2 || cam.model_id == 3 ||
            cam.model_id == 8 || cam.model_id == 9) {
            // f, cx, cy, [distortion...]
            cam.fx = static_cast<float>(cam.params[0]);
            cam.fy = static_cast<float>(cam.params[0]);
            cam.cx = static_cast<float>(cam.params[1]);
            cam.cy = static_cast<float>(cam.params[2]);
        } else {
            // fx, fy, cx, cy, [distortion...]
            cam.fx = static_cast<float>(cam.params[0]);
            cam.fy = static_cast<float>(cam.params[1]);
            cam.cx = static_cast<float>(cam.params[2]);
            cam.cy = static_cast<float>(cam.params[3]);
        }

        if (cam.model_id != 0 && cam.model_id != 1 && !warned_distortion) {
            std::fprintf(
                stderr,
                "[colmap] Warning: camera model %s has lens distortion; using pinhole approximation (fx, fy, cx, cy). "
                "Undistorted images are recommended for best quality.\n",
                cam.model_name.c_str()
            );
            warned_distortion = true;
        }

        out_cameras[cam.camera_id] = std::move(cam);
    }
}

void parse_images_bin(
    const std::filesystem::path& file_path,
    const std::filesystem::path& images_dir,
    std::vector<ColmapImage>& out_images
) {
    const std::string p = file_path.string();
    std::ifstream in(file_path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open images.bin: " + p);
    }

    const uint64_t num_images = read_pod<uint64_t>(in, p);
    out_images.clear();
    out_images.reserve(static_cast<size_t>(num_images));

    for (uint64_t i = 0; i < num_images; ++i) {
        ColmapImage img;
        img.image_id = read_pod<uint32_t>(in, p);

        const double qw = read_pod<double>(in, p);
        const double qx = read_pod<double>(in, p);
        const double qy = read_pod<double>(in, p);
        const double qz = read_pod<double>(in, p);
        const double tx = read_pod<double>(in, p);
        const double ty = read_pod<double>(in, p);
        const double tz = read_pod<double>(in, p);

        img.camera_id = read_pod<uint32_t>(in, p);
        img.name = read_cstr(in, p);

        // Skip 2D point array: (x: double, y: double, point3D_id: int64) = 24 bytes each.
        const uint64_t num_points2d = read_pod<uint64_t>(in, p);
        constexpr std::streamoff kPoint2DBytes = 24;
        in.seekg(static_cast<std::streamoff>(num_points2d) * kPoint2DBytes, std::ios::cur);
        if (!in) {
            throw std::runtime_error("Failed skipping 2D points in: " + p);
        }

        // Normalize Hamilton quaternion and build world-to-camera matrix.
        const glm::quat q_raw(
            static_cast<float>(qw),
            static_cast<float>(qx),
            static_cast<float>(qy),
            static_cast<float>(qz)
        );
        img.qvec = glm::normalize(q_raw);
        img.tvec = glm::vec3(static_cast<float>(tx), static_cast<float>(ty), static_cast<float>(tz));
        img.R_w2c = glm::mat3_cast(img.qvec);
        img.cam_center = -glm::transpose(img.R_w2c) * img.tvec;

        img.view_matrix = glm::mat4(1.0f);
        for (int c = 0; c < 3; ++c) {
            for (int r = 0; r < 3; ++r) {
                img.view_matrix[c][r] = img.R_w2c[c][r];
            }
        }
        img.view_matrix[3][0] = img.tvec.x;
        img.view_matrix[3][1] = img.tvec.y;
        img.view_matrix[3][2] = img.tvec.z;

        const std::filesystem::path candidate = images_dir / img.name;
        img.full_path = candidate.string();

        out_images.push_back(std::move(img));
    }

    // Sort deterministically by filename so train/eval splits are reproducible.
    std::sort(out_images.begin(), out_images.end(), [](const ColmapImage& a, const ColmapImage& b) {
        return a.name < b.name;
    });
}

void parse_points3d_bin(
    const std::filesystem::path& file_path,
    std::vector<ColmapPoint3D>& out_points
) {
    const std::string p = file_path.string();
    std::ifstream in(file_path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open points3D.bin: " + p);
    }

    const uint64_t num_points = read_pod<uint64_t>(in, p);
    out_points.clear();
    out_points.reserve(static_cast<size_t>(num_points));

    for (uint64_t i = 0; i < num_points; ++i) {
        ColmapPoint3D pt;
        pt.point_id = read_pod<uint64_t>(in, p);
        const double x = read_pod<double>(in, p);
        const double y = read_pod<double>(in, p);
        const double z = read_pod<double>(in, p);
        const uint8_t r = read_pod<uint8_t>(in, p);
        const uint8_t g = read_pod<uint8_t>(in, p);
        const uint8_t b = read_pod<uint8_t>(in, p);
        const double err = read_pod<double>(in, p);

        const uint64_t track_len = read_pod<uint64_t>(in, p);
        // Each track entry is (image_id: uint32, point2D_idx: uint32) = 8 bytes.
        constexpr std::streamoff kTrackEntryBytes = 8;
        in.seekg(static_cast<std::streamoff>(track_len) * kTrackEntryBytes, std::ios::cur);
        if (!in) {
            throw std::runtime_error("Failed skipping track entries in: " + p);
        }

        pt.xyz = glm::vec3(static_cast<float>(x), static_cast<float>(y), static_cast<float>(z));
        pt.rgb = glm::vec3(r / 255.0f, g / 255.0f, b / 255.0f);
        pt.error = static_cast<float>(err);
        out_points.push_back(pt);
    }
}

struct CellKey {
    int32_t x, y, z;
    bool operator==(const CellKey& o) const noexcept {
        return x == o.x && y == o.y && z == o.z;
    }
};

struct CellKeyHash {
    size_t operator()(const CellKey& k) const noexcept {
        size_t h = static_cast<size_t>(k.x) * 73856093u;
        h ^= static_cast<size_t>(k.y) * 19349663u;
        h ^= static_cast<size_t>(k.z) * 83492791u;
        return h;
    }
};

} // namespace

ColmapScene load_colmap_scene(const std::filesystem::path& scene_dir) {
    ColmapScene scene;
    scene.root_dir = scene_dir.string();

    std::filesystem::path sparse_dir = scene_dir / "sparse" / "0";
    if (!std::filesystem::is_directory(sparse_dir)) {
        sparse_dir = scene_dir / "sparse";
    }
    if (!std::filesystem::is_directory(sparse_dir)) {
        throw std::runtime_error("Could not find sparse/0 or sparse directory under: " + scene_dir.string());
    }

    const std::filesystem::path images_dir = scene_dir / "images";
    if (!std::filesystem::is_directory(images_dir)) {
        throw std::runtime_error("Could not find images/ directory under: " + scene_dir.string());
    }

    parse_cameras_bin(sparse_dir / "cameras.bin", scene.cameras);
    parse_images_bin(sparse_dir / "images.bin", images_dir, scene.images);
    parse_points3d_bin(sparse_dir / "points3D.bin", scene.points3d);

    // Filter out images whose camera_id is missing or whose file does not exist.
    std::vector<ColmapImage> valid_images;
    valid_images.reserve(scene.images.size());
    for (auto& img : scene.images) {
        if (scene.cameras.find(img.camera_id) == scene.cameras.end()) {
            std::fprintf(stderr, "[colmap] Skipping image %s (missing camera_id %u)\n",
                         img.name.c_str(), img.camera_id);
            continue;
        }
        if (!std::filesystem::is_regular_file(img.full_path)) {
            std::fprintf(stderr, "[colmap] Skipping missing image file: %s\n", img.full_path.c_str());
            continue;
        }
        valid_images.push_back(std::move(img));
    }
    scene.images = std::move(valid_images);

    if (scene.images.empty()) {
        throw std::runtime_error("No valid images found in COLMAP scene: " + scene_dir.string());
    }
    if (scene.points3d.empty()) {
        throw std::runtime_error("No 3D points found in points3D.bin: " + sparse_dir.string());
    }

    // Compute scene center and camera extent radius (standard 3DGS NeRF++ normalization).
    glm::vec3 center(0.0f);
    for (const auto& img : scene.images) {
        center += img.cam_center;
    }
    center /= static_cast<float>(scene.images.size());
    scene.scene_center = center;

    float max_dist = 0.0f;
    for (const auto& img : scene.images) {
        const float d = glm::length(img.cam_center - center);
        if (d > max_dist) {
            max_dist = d;
        }
    }
    scene.scene_radius = std::max(max_dist * 1.1f, 1e-3f);

    std::printf(
        "[colmap] Loaded %zu cameras, %zu images, %zu points3D | scene_radius = %.3f\n",
        scene.cameras.size(),
        scene.images.size(),
        scene.points3d.size(),
        scene.scene_radius
    );
    return scene;
}

static bool is_jpeg_path(const std::string& path) {
    if (path.size() < 4) return false;
    auto ends_ci = [&](const char* suffix, size_t n) {
        if (path.size() < n) return false;
        for (size_t i = 0; i < n; ++i) {
            const char a = static_cast<char>(std::tolower(static_cast<unsigned char>(path[path.size() - n + i])));
            if (a != suffix[i]) return false;
        }
        return true;
    };
    return ends_ci(".jpg", 4) || ends_ci(".jpeg", 5);
}

#ifdef FLUXGS_HAVE_TURBOJPEG
static bool decode_jpeg_turbo(const std::string& path, std::vector<uint8_t>& out_rgb, int& out_w, int& out_h) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    const std::streamsize sz = in.tellg();
    if (sz <= 0) return false;
    in.seekg(0, std::ios::beg);
    std::vector<unsigned char> jbuf(static_cast<size_t>(sz));
    if (!in.read(reinterpret_cast<char*>(jbuf.data()), sz)) return false;

    tjhandle h = tjInitDecompress();
    if (!h) return false;
    int w = 0, hh = 0, subsamp = 0, cs = 0;
    if (tjDecompressHeader3(h, jbuf.data(), static_cast<unsigned long>(jbuf.size()), &w, &hh, &subsamp, &cs) != 0) {
        tjDestroy(h);
        return false;
    }
    out_rgb.resize(static_cast<size_t>(w) * static_cast<size_t>(hh) * 3u);
    const int rc = tjDecompress2(
        h, jbuf.data(), static_cast<unsigned long>(jbuf.size()),
        out_rgb.data(), w, 0, hh, TJPF_RGB, TJFLAG_FASTDCT
    );
    tjDestroy(h);
    if (rc != 0) return false;
    out_w = w;
    out_h = hh;
    return true;
}
#endif

ImageRGB load_image_rgb(
    const std::string& path,
    int max_resolution,
    float* out_scale_x,
    float* out_scale_y
) {
    int w = 0, h = 0, c = 0;
    unsigned char* raw = nullptr;
    std::vector<uint8_t> turbo_buf;
#ifdef FLUXGS_HAVE_TURBOJPEG
    if (is_jpeg_path(path) && decode_jpeg_turbo(path, turbo_buf, w, h)) {
        raw = turbo_buf.data();
    }
#endif
    const bool from_stb = (raw == nullptr);
    if (from_stb) {
        raw = stbi_load(path.c_str(), &w, &h, &c, 3);
        if (!raw) {
            throw std::runtime_error(
                std::string("stb_image failed to load '") + path + "': " + stbi_failure_reason()
            );
        }
    }

    ImageRGB img;
    if (max_resolution > 0 && std::max(w, h) > max_resolution) {
        const float scale = static_cast<float>(max_resolution) / static_cast<float>(std::max(w, h));
        const int new_w = std::max(1, static_cast<int>(std::lround(w * scale)));
        const int new_h = std::max(1, static_cast<int>(std::lround(h * scale)));

        img.width = new_w;
        img.height = new_h;
        img.pixels.resize(static_cast<size_t>(new_w) * static_cast<size_t>(new_h) * 3u);

        // Area/box filter downsample for clean anti-aliased training targets.
        const float sx = static_cast<float>(w) / static_cast<float>(new_w);
        const float sy = static_cast<float>(h) / static_cast<float>(new_h);
        for (int dy = 0; dy < new_h; ++dy) {
            const int y0 = std::clamp(static_cast<int>(std::floor(dy * sy)), 0, h - 1);
            const int y1 = std::clamp(static_cast<int>(std::ceil((dy + 1) * sy)), y0 + 1, h);
            for (int dx = 0; dx < new_w; ++dx) {
                const int x0 = std::clamp(static_cast<int>(std::floor(dx * sx)), 0, w - 1);
                const int x1 = std::clamp(static_cast<int>(std::ceil((dx + 1) * sx)), x0 + 1, w);
                uint32_t acc_r = 0, acc_g = 0, acc_b = 0, count = 0;
                for (int yy = y0; yy < y1; ++yy) {
                    const size_t row_off = static_cast<size_t>(yy) * static_cast<size_t>(w) * 3u;
                    for (int xx = x0; xx < x1; ++xx) {
                        const size_t idx = row_off + static_cast<size_t>(xx) * 3u;
                        acc_r += raw[idx + 0];
                        acc_g += raw[idx + 1];
                        acc_b += raw[idx + 2];
                        ++count;
                    }
                }
                const size_t dst = (static_cast<size_t>(dy) * static_cast<size_t>(new_w) +
                                    static_cast<size_t>(dx)) * 3u;
                img.pixels[dst + 0] = static_cast<uint8_t>(acc_r / count);
                img.pixels[dst + 1] = static_cast<uint8_t>(acc_g / count);
                img.pixels[dst + 2] = static_cast<uint8_t>(acc_b / count);
            }
        }
        if (out_scale_x) *out_scale_x = static_cast<float>(new_w) / static_cast<float>(w);
        if (out_scale_y) *out_scale_y = static_cast<float>(new_h) / static_cast<float>(h);
    } else {
        img.width = w;
        img.height = h;
        const size_t nbytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 3u;
        img.pixels.assign(raw, raw + nbytes);
        if (out_scale_x) *out_scale_x = 1.0f;
        if (out_scale_y) *out_scale_y = 1.0f;
    }

    if (from_stb) {
        stbi_image_free(raw);
    }
    return img;
}

ImageMask load_image_mask(
    const std::filesystem::path& masks_dir,
    const std::string& image_rel_name,
    int target_w,
    int target_h
) {
    ImageMask out;
    if (masks_dir.empty() || target_w <= 0 || target_h <= 0) {
        return out;
    }

    const std::filesystem::path rel(image_rel_name);
    const std::filesystem::path rel_no_ext = rel.parent_path() / rel.stem();
    std::filesystem::path found;
    for (const auto& cand : {
             masks_dir / rel,
             masks_dir / (rel_no_ext.string() + ".png"),
             masks_dir / (rel_no_ext.string() + ".jpg"),
             masks_dir / (rel_no_ext.string() + ".jpeg"),
         }) {
        if (std::filesystem::exists(cand)) {
            found = cand;
            break;
        }
    }
    if (found.empty()) {
        return out;
    }

    int w = 0, h = 0, c = 0;
    unsigned char* raw = stbi_load(found.string().c_str(), &w, &h, &c, 1);
    if (!raw) {
        throw std::runtime_error(
            std::string("stb_image failed to load mask '") + found.string() + "': " + stbi_failure_reason()
        );
    }

    out.width = target_w;
    out.height = target_h;
    out.pixels.resize(static_cast<size_t>(target_w) * static_cast<size_t>(target_h));

    if (w == target_w && h == target_h) {
        out.pixels.assign(raw, raw + out.pixels.size());
    } else {
        const float sx = static_cast<float>(w) / static_cast<float>(target_w);
        const float sy = static_cast<float>(h) / static_cast<float>(target_h);
        for (int dy = 0; dy < target_h; ++dy) {
            const int y0 = std::clamp(static_cast<int>(std::floor(dy * sy)), 0, h - 1);
            const int y1 = std::clamp(static_cast<int>(std::ceil((dy + 1) * sy)), y0 + 1, h);
            for (int dx = 0; dx < target_w; ++dx) {
                const int x0 = std::clamp(static_cast<int>(std::floor(dx * sx)), 0, w - 1);
                const int x1 = std::clamp(static_cast<int>(std::ceil((dx + 1) * sx)), x0 + 1, w);
                uint32_t acc = 0, count = 0;
                for (int yy = y0; yy < y1; ++yy) {
                    const size_t row_off = static_cast<size_t>(yy) * static_cast<size_t>(w);
                    for (int xx = x0; xx < x1; ++xx) {
                        acc += raw[row_off + static_cast<size_t>(xx)];
                        ++count;
                    }
                }
                out.pixels[static_cast<size_t>(dy) * static_cast<size_t>(target_w) + static_cast<size_t>(dx)] =
                    static_cast<uint8_t>(acc / count);
            }
        }
    }

    stbi_image_free(raw);
    return out;
}

ColmapCamera scale_camera_to_size(const ColmapCamera& cam, int new_w, int new_h) {
    ColmapCamera out = cam;
    if (cam.width == 0 || cam.height == 0) {
        return out;
    }
    const float sx = static_cast<float>(new_w) / static_cast<float>(cam.width);
    const float sy = static_cast<float>(new_h) / static_cast<float>(cam.height);
    out.width = static_cast<uint64_t>(new_w);
    out.height = static_cast<uint64_t>(new_h);
    out.fx = cam.fx * sx;
    out.fy = cam.fy * sy;
    out.cx = cam.cx * sx;
    out.cy = cam.cy * sy;
    return out;
}

std::vector<float> compute_initial_scales_log(const std::vector<ColmapPoint3D>& points) {
    const size_t n = points.size();
    std::vector<float> log_scales(n, std::log(0.01f));
    if (n < 2) {
        return log_scales;
    }

    // Compute robust bounding box using 1st/99th percentile? Fast AABB + density cell size.
    glm::vec3 pmin(std::numeric_limits<float>::max());
    glm::vec3 pmax(std::numeric_limits<float>::lowest());
    for (const auto& pt : points) {
        pmin = glm::min(pmin, pt.xyz);
        pmax = glm::max(pmax, pt.xyz);
    }
    const glm::vec3 ext = glm::max(pmax - pmin, glm::vec3(1e-3f));
    const float volume = ext.x * ext.y * ext.z;
    // Target ~8 points per spatial hash cell on average.
    float cell_size = std::cbrt((volume * 8.0f) / static_cast<float>(n));
    cell_size = std::max(cell_size, glm::length(ext) * 1e-4f);
    const float inv_cell = 1.0f / cell_size;

    std::unordered_map<CellKey, std::vector<uint32_t>, CellKeyHash> grid;
    grid.reserve(n / 2 + 1);
    for (size_t i = 0; i < n; ++i) {
        const glm::vec3& p = points[i].xyz;
        const CellKey key{
            static_cast<int32_t>(std::floor((p.x - pmin.x) * inv_cell)),
            static_cast<int32_t>(std::floor((p.y - pmin.y) * inv_cell)),
            static_cast<int32_t>(std::floor((p.z - pmin.z) * inv_cell)),
        };
        grid[key].push_back(static_cast<uint32_t>(i));
    }

    const float fallback_dist2 = cell_size * cell_size * 0.25f;
    for (size_t i = 0; i < n; ++i) {
        const glm::vec3& p = points[i].xyz;
        const int32_t cx = static_cast<int32_t>(std::floor((p.x - pmin.x) * inv_cell));
        const int32_t cy = static_cast<int32_t>(std::floor((p.y - pmin.y) * inv_cell));
        const int32_t cz = static_cast<int32_t>(std::floor((p.z - pmin.z) * inv_cell));

        std::array<float, 3> best = {
            std::numeric_limits<float>::max(),
            std::numeric_limits<float>::max(),
            std::numeric_limits<float>::max()
        };
        int found = 0;

        for (int radius = 1; radius <= 2 && found < 3; ++radius) {
            const int r_lo = (radius == 1) ? -1 : -2;
            const int r_hi = (radius == 1) ? 1 : 2;
            for (int dz = r_lo; dz <= r_hi; ++dz) {
                for (int dy = r_lo; dy <= r_hi; ++dy) {
                    for (int dx = r_lo; dx <= r_hi; ++dx) {
                        if (radius == 2 && std::abs(dx) <= 1 && std::abs(dy) <= 1 && std::abs(dz) <= 1) {
                            continue;
                        }
                        auto it = grid.find(CellKey{cx + dx, cy + dy, cz + dz});
                        if (it == grid.end()) continue;
                        for (uint32_t j : it->second) {
                            if (j == i) continue;
                            const glm::vec3 diff = p - points[j].xyz;
                            const float d2 = glm::dot(diff, diff);
                            if (d2 < 1e-12f) continue;
                            if (d2 < best[2]) {
                                best[2] = d2;
                                if (best[2] < best[1]) std::swap(best[2], best[1]);
                                if (best[1] < best[0]) std::swap(best[1], best[0]);
                                if (found < 3) ++found;
                            }
                        }
                    }
                }
            }
        }

        float mean_d2 = 0.0f;
        if (found > 0) {
            for (int k = 0; k < found; ++k) {
                mean_d2 += best[k];
            }
            mean_d2 /= static_cast<float>(found);
        } else {
            mean_d2 = fallback_dist2;
        }
        const float dist = std::clamp(std::sqrt(mean_d2), 1e-5f, 10.0f);
        log_scales[i] = std::log(dist);
    }

    return log_scales;
}

} // namespace fluxgs
