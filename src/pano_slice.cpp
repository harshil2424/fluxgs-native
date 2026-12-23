#include "pano_slice.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "stb_image.h"

namespace fluxgs {
namespace {

constexpr double kPi = 3.14159265358979323846;

uint32_t crc32_update(uint32_t crc, const uint8_t* data, size_t len) {
    crc = ~crc;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1) ^ (0xEDB88320u & -(crc & 1u));
        }
    }
    return ~crc;
}

uint32_t adler32_calc(const uint8_t* data, size_t len) {
    uint32_t a = 1, b = 0;
    for (size_t i = 0; i < len; ++i) {
        a = (a + data[i]) % 65521u;
        b = (b + a) % 65521u;
    }
    return (b << 16) | a;
}

void write_be32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
}

void write_png_chunk(std::ofstream& f, const char type[4], const std::vector<uint8_t>& payload) {
    std::vector<uint8_t> hdr;
    hdr.reserve(4);
    write_be32(hdr, static_cast<uint32_t>(payload.size()));
    f.write(reinterpret_cast<const char*>(hdr.data()), 4);
    f.write(type, 4);
    if (!payload.empty()) {
        f.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    }
    uint32_t crc = crc32_update(0, reinterpret_cast<const uint8_t*>(type), 4);
    if (!payload.empty()) {
        crc = crc32_update(crc, payload.data(), payload.size());
    }
    std::vector<uint8_t> crc_b;
    write_be32(crc_b, crc);
    f.write(reinterpret_cast<const char*>(crc_b.data()), 4);
}

} // namespace

// Minimal zero-dependency uncompressed (zlib-stored) PNG writer (channels = 1 or 3).
void write_png_raw(const std::filesystem::path& path, int w, int h, int channels, const uint8_t* data) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("Failed to open output PNG for writing: " + path.string());
    }

    static constexpr uint8_t kSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    f.write(reinterpret_cast<const char*>(kSig), 8);

    std::vector<uint8_t> ihdr;
    write_be32(ihdr, static_cast<uint32_t>(w));
    write_be32(ihdr, static_cast<uint32_t>(h));
    ihdr.push_back(8); // bit depth
    ihdr.push_back(channels == 1 ? 0 : 2); // color type: 0=gray, 2=RGB
    ihdr.push_back(0); // compression
    ihdr.push_back(0); // filter
    ihdr.push_back(0); // interlace
    write_png_chunk(f, "IHDR", ihdr);

    const size_t row_bytes = static_cast<size_t>(w) * static_cast<size_t>(channels);
    const size_t raw_size = static_cast<size_t>(h) * (1u + row_bytes);
    std::vector<uint8_t> raw(raw_size);
    for (int y = 0; y < h; ++y) {
        const size_t dst = static_cast<size_t>(y) * (1u + row_bytes);
        raw[dst] = 0; // filter type: None
        const uint8_t* src_row = data + static_cast<size_t>(y) * row_bytes;
        std::copy(src_row, src_row + row_bytes, raw.data() + dst + 1);
    }

    // Wrap raw scanlines in a valid zlib stream using uncompressed DEFLATE blocks (<= 65535 bytes each).
    std::vector<uint8_t> zdata;
    zdata.reserve(raw_size + (raw_size / 65535u + 2u) * 5u + 6u);
    zdata.push_back(0x78);
    zdata.push_back(0x01);

    size_t offset = 0;
    while (offset < raw_size) {
        const size_t chunk = std::min<size_t>(65535u, raw_size - offset);
        const bool is_final = (offset + chunk == raw_size);
        zdata.push_back(is_final ? 0x01 : 0x00);
        const uint16_t len = static_cast<uint16_t>(chunk);
        const uint16_t nlen = static_cast<uint16_t>(~len);
        zdata.push_back(static_cast<uint8_t>(len & 0xFFu));
        zdata.push_back(static_cast<uint8_t>((len >> 8) & 0xFFu));
        zdata.push_back(static_cast<uint8_t>(nlen & 0xFFu));
        zdata.push_back(static_cast<uint8_t>((nlen >> 8) & 0xFFu));
        zdata.insert(zdata.end(), raw.data() + offset, raw.data() + offset + chunk);
        offset += chunk;
    }
    write_be32(zdata, adler32_calc(raw.data(), raw.size()));
    write_png_chunk(f, "IDAT", zdata);
    write_png_chunk(f, "IEND", {});
}

namespace {

bool is_image_ext(const std::filesystem::path& p) {
    const std::string ext = p.extension().string();
    return ext == ".jpg" || ext == ".JPG" || ext == ".jpeg" || ext == ".JPEG" ||
           ext == ".png" || ext == ".PNG";
}

struct FaceMap {
    std::vector<int> u;
    std::vector<int> v;
};

std::vector<FaceMap> build_tilted_cube_maps(int eq_w, int eq_h, int side, float fov_deg) {
    const double fov_rad = static_cast<double>(fov_deg) * (kPi / 180.0);
    const double focal = (side * 0.5) / std::tan(fov_rad * 0.5);
    const double tilt = std::asin(1.0 / std::sqrt(3.0));

    std::vector<FaceMap> maps(6);
    const size_t n_pix = static_cast<size_t>(side) * static_cast<size_t>(side);
    for (int k = 0; k < 6; ++k) {
        maps[k].u.resize(n_pix);
        maps[k].v.resize(n_pix);

        const double up = (k % 2) ? -tilt : tilt;
        const double az = (60.0 * k) * (kPi / 180.0);
        const double ez[3] = {
            std::cos(up) * std::sin(az),
            -std::sin(up),
            std::cos(up) * std::cos(az)
        };
        const double n = std::sqrt(ez[0] * ez[0] + ez[2] * ez[2]);
        const double ex[3] = {ez[2] / n, 0.0, -ez[0] / n};
        const double ey[3] = {
            ez[1] * ex[2] - ez[2] * ex[1],
            ez[2] * ex[0] - ez[0] * ex[2],
            ez[0] * ex[1] - ez[1] * ex[0]
        };

        for (int y = 0; y < side; ++y) {
            const double yc = (y + 0.5 - side * 0.5) / focal;
            for (int x = 0; x < side; ++x) {
                const double xc = (x + 0.5 - side * 0.5) / focal;
                const double dx = xc * ex[0] + yc * ey[0] + ez[0];
                const double dy = xc * ex[1] + yc * ey[1] + ez[1];
                const double dz = xc * ex[2] + yc * ey[2] + ez[2];
                const double len = std::sqrt(dx * dx + dy * dy + dz * dz);
                const double lon = std::atan2(dx / len, dz / len);
                const double lat = std::asin(std::clamp(dy / len, -1.0, 1.0));

                const int u = std::clamp(static_cast<int>((lon / (2.0 * kPi) + 0.5) * eq_w), 0, eq_w - 1);
                const int v = std::clamp(static_cast<int>((lat / kPi + 0.5) * eq_h), 0, eq_h - 1);
                const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(side) + static_cast<size_t>(x);
                maps[k].u[idx] = u;
                maps[k].v[idx] = v;
            }
        }
    }
    return maps;
}

} // namespace

int run_slice_command(int argc, char** argv) {
    std::string input_dir;
    std::string output_dir;
    std::string masks_dir;
    float fov_deg = 100.0f;
    int side_override = 0;

    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                throw std::runtime_error(std::string("Missing value for argument: ") + name);
            }
            return argv[++i];
        };
        if (arg == "--input" || arg == "-i") {
            input_dir = need_val("--input");
        } else if (arg == "--output" || arg == "-o") {
            output_dir = need_val("--output");
        } else if (arg == "--masks") {
            masks_dir = need_val("--masks");
        } else if (arg == "--fov") {
            fov_deg = std::strtof(need_val("--fov"), nullptr);
        } else if (arg == "--side") {
            side_override = std::atoi(need_val("--side"));
        } else if (arg == "--help" || arg == "-h") {
            std::printf(
                "Usage: %s slice --input <images_equirect> --output <out_dir> [--masks <masks_equirect>] [--fov 100] [--side 0]\n",
                argv[0]
            );
            return 0;
        } else {
            throw std::runtime_error("Unknown slice argument: " + arg);
        }
    }

    if (input_dir.empty() || output_dir.empty()) {
        throw std::runtime_error("fluxgs slice requires --input and --output.");
    }

    std::vector<std::filesystem::path> inputs;
    for (const auto& entry : std::filesystem::directory_iterator(input_dir)) {
        if (entry.is_regular_file() && is_image_ext(entry.path())) {
            inputs.push_back(entry.path());
        }
    }
    std::sort(inputs.begin(), inputs.end());
    if (inputs.empty()) {
        throw std::runtime_error("No images found in: " + input_dir);
    }

    const std::filesystem::path out_root(output_dir);
    for (int k = 0; k < 6; ++k) {
        std::filesystem::create_directories(out_root / "images" / ("cam" + std::to_string(k)));
        if (!masks_dir.empty()) {
            std::filesystem::create_directories(out_root / "masks" / ("cam" + std::to_string(k)));
        }
    }

    int cached_w = 0, cached_h = 0, side = 0;
    std::vector<FaceMap> maps;
    std::vector<uint8_t> face_rgb;
    std::vector<uint8_t> face_mask;
    size_t sliced_imgs = 0;
    size_t sliced_masks = 0;

    for (const auto& img_path : inputs) {
        int w = 0, h = 0, c = 0;
        unsigned char* raw = stbi_load(img_path.string().c_str(), &w, &h, &c, 3);
        if (!raw) {
            throw std::runtime_error("Failed to load equirectangular image: " + img_path.string());
        }

        if (w != cached_w || h != cached_h) {
            cached_w = w;
            cached_h = h;
            side = (side_override > 0) ? side_override : std::max(1, w / 4);
            maps = build_tilted_cube_maps(w, h, side, fov_deg);
            face_rgb.resize(static_cast<size_t>(side) * static_cast<size_t>(side) * 3u);
            face_mask.resize(static_cast<size_t>(side) * static_cast<size_t>(side));
        }

        const std::string stem = img_path.stem().string();
        const size_t n_pix = static_cast<size_t>(side) * static_cast<size_t>(side);
        for (int k = 0; k < 6; ++k) {
            for (size_t i = 0; i < n_pix; ++i) {
                const size_t src = (static_cast<size_t>(maps[k].v[i]) * static_cast<size_t>(w) +
                                    static_cast<size_t>(maps[k].u[i])) * 3u;
                face_rgb[i * 3 + 0] = raw[src + 0];
                face_rgb[i * 3 + 1] = raw[src + 1];
                face_rgb[i * 3 + 2] = raw[src + 2];
            }
            const auto dst = out_root / "images" / ("cam" + std::to_string(k)) / (stem + ".png");
            write_png_raw(dst, side, side, 3, face_rgb.data());
            ++sliced_imgs;
        }
        stbi_image_free(raw);

        if (!masks_dir.empty()) {
            const std::filesystem::path mroot(masks_dir);
            std::filesystem::path mpath;
            for (const auto& cand : {
                     mroot / (stem + ".png"),
                     mroot / (stem + ".jpg"),
                     mroot / (stem + ".jpeg"),
                 }) {
                if (std::filesystem::exists(cand)) {
                    mpath = cand;
                    break;
                }
            }
            if (!mpath.empty()) {
                int mw = 0, mh = 0, mc = 0;
                unsigned char* mraw = stbi_load(mpath.string().c_str(), &mw, &mh, &mc, 1);
                if (mraw) {
                    for (int k = 0; k < 6; ++k) {
                        for (size_t i = 0; i < n_pix; ++i) {
                            const int mu = std::clamp((maps[k].u[i] * mw) / w, 0, mw - 1);
                            const int mv = std::clamp((maps[k].v[i] * mh) / h, 0, mh - 1);
                            face_mask[i] = mraw[static_cast<size_t>(mv) * static_cast<size_t>(mw) + static_cast<size_t>(mu)];
                        }
                        const auto mdst = out_root / "masks" / ("cam" + std::to_string(k)) / (stem + ".png");
                        write_png_raw(mdst, side, side, 1, face_mask.data());
                        ++sliced_masks;
                    }
                    stbi_image_free(mraw);
                }
            }
        }
    }

    std::printf(
        "[slice] Sliced %zu panoramas -> %zu pinhole views (%dx%d, fov=%.1f) | %zu masks written to %s\n",
        inputs.size(), sliced_imgs, side, side, fov_deg, sliced_masks, output_dir.c_str()
    );
    return 0;
}

} // namespace fluxgs
