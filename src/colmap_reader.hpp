#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

namespace fluxgs {

struct ColmapCamera {
    uint32_t camera_id = 0;
    int32_t model_id = 0;
    std::string model_name;
    uint64_t width = 0;
    uint64_t height = 0;
    float fx = 0.0f;
    float fy = 0.0f;
    float cx = 0.0f;
    float cy = 0.0f;
    std::vector<double> params;
};

struct ColmapImage {
    uint32_t image_id = 0;
    uint32_t camera_id = 0;
    // COLMAP stores world-to-camera Hamilton quaternion (w, x, y, z) and translation.
    glm::quat qvec{1.0f, 0.0f, 0.0f, 0.0f};
    glm::vec3 tvec{0.0f};
    glm::mat3 R_w2c{1.0f};
    glm::vec3 cam_center{0.0f};
    glm::mat4 view_matrix{1.0f}; // p_cam = view_matrix * p_world (forward +Z)
    std::string name;
    std::string full_path;
};

struct ColmapPoint3D {
    uint64_t point_id = 0;
    glm::vec3 xyz{0.0f};
    glm::vec3 rgb{0.5f}; // Normalized [0, 1]
    float error = 0.0f;
};

struct ImageRGB {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> pixels; // HWC interleaved RGB, 3 bytes per pixel
};

struct ImageMask {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> pixels; // HW grayscale: 255 = keep, 0 = ignore
};

struct ColmapScene {
    std::string root_dir;
    std::unordered_map<uint32_t, ColmapCamera> cameras;
    std::vector<ColmapImage> images;
    std::vector<ColmapPoint3D> points3d;
    glm::vec3 scene_center{0.0f};
    float scene_radius = 1.0f;
};

// Loads cameras.bin, images.bin, points3D.bin from <scene_dir>/sparse/0 (or <scene_dir>/sparse).
ColmapScene load_colmap_scene(const std::filesystem::path& scene_dir);

// Loads an RGB image as uint8 HWC. If max_resolution > 0 and max(w, h) > max_resolution,
// downsamples with a box filter and outputs the X/Y scale factors applied to intrinsics.
ImageRGB load_image_rgb(
    const std::string& path,
    int max_resolution = 0,
    float* out_scale_x = nullptr,
    float* out_scale_y = nullptr
);

// Loads a grayscale mask (white=keep, black=ignore) matching image_rel_name inside masks_dir,
// resized to (target_w, target_h). Returns empty pixels if no matching mask file exists.
ImageMask load_image_mask(
    const std::filesystem::path& masks_dir,
    const std::string& image_rel_name,
    int target_w,
    int target_h
);

// Scales a camera's intrinsics/dimensions to match a resized image.
ColmapCamera scale_camera_to_size(const ColmapCamera& cam, int new_w, int new_h);

// Fast approximate 3-nearest-neighbor mean squared distance (clamped) for initial Gaussian scales.
std::vector<float> compute_initial_scales_log(const std::vector<ColmapPoint3D>& points);

} // namespace fluxgs
