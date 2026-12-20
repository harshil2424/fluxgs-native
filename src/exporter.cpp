#include "exporter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "json.hpp"

namespace fluxgs {
namespace {

uint64_t split_by_3_u21(uint32_t a) {
    uint64_t x = static_cast<uint64_t>(a & 0x1FFFFFu);
    x = (x | (x << 32)) & 0x1F00000000FFFFull;
    x = (x | (x << 16)) & 0x1F0000FF0000FFull;
    x = (x | (x << 8))  & 0x100F00F00F00F00Full;
    x = (x | (x << 4))  & 0x10C30C30C30C30C3ull;
    x = (x | (x << 2))  & 0x1249249249249249ull;
    return x;
}

uint64_t morton_encode_u16(uint16_t x, uint16_t y, uint16_t z) {
    return split_by_3_u21(x) | (split_by_3_u21(y) << 1) | (split_by_3_u21(z) << 2);
}

struct QuantRange {
    float vmin = 0.0f;
    float vmax = 1.0f;
    float scale = 1.0f;
};

QuantRange compute_minmax_range(const float* data, size_t n) {
    QuantRange r;
    if (n == 0) return r;
    float mn = std::numeric_limits<float>::max();
    float mx = std::numeric_limits<float>::lowest();
    for (size_t i = 0; i < n; ++i) {
        const float v = std::isfinite(data[i]) ? data[i] : 0.0f;
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    if (mx - mn < 1e-8f) mx = mn + 1e-8f;
    r.vmin = mn;
    r.vmax = mx;
    r.scale = mx - mn;
    return r;
}

QuantRange compute_percentile_range(std::vector<float> vals, float lo_q = 0.001f, float hi_q = 0.999f) {
    QuantRange r;
    if (vals.empty()) return r;
    for (float& v : vals) {
        if (!std::isfinite(v)) v = 0.0f;
    }
    const size_t n = vals.size();
    const size_t i_lo = std::min(n - 1, static_cast<size_t>(lo_q * static_cast<float>(n - 1)));
    const size_t i_hi = std::min(n - 1, static_cast<size_t>(hi_q * static_cast<float>(n - 1)));
    std::nth_element(vals.begin(), vals.begin() + static_cast<ptrdiff_t>(i_lo), vals.end());
    r.vmin = vals[i_lo];
    std::nth_element(vals.begin() + static_cast<ptrdiff_t>(i_lo), vals.begin() + static_cast<ptrdiff_t>(i_hi), vals.end());
    r.vmax = vals[i_hi];
    if (r.vmax - r.vmin < 1e-6f) r.vmax = r.vmin + 1e-6f;
    r.scale = r.vmax - r.vmin;
    return r;
}

inline uint8_t quantize_u8(float v, float vmin, float inv_scale) {
    const float t = std::isfinite(v) ? ((v - vmin) * inv_scale) : 0.0f;
    return static_cast<uint8_t>(std::clamp(std::lround(t * 255.0f), 0l, 255l));
}

inline uint16_t quantize_u16(float v, float vmin, float inv_scale) {
    const float t = std::isfinite(v) ? ((v - vmin) * inv_scale) : 0.0f;
    return static_cast<uint16_t>(std::clamp(std::lround(t * 65535.0f), 0l, 65535l));
}

struct BlobPacker {
    std::vector<uint8_t> payload;

    nlohmann::json add_ndarray(
        const void* data,
        size_t num_bytes,
        const std::string& dtype,
        const std::vector<size_t>& shape
    ) {
        const size_t offset = payload.size();
        const uint8_t* ptr = reinterpret_cast<const uint8_t*>(data);
        payload.insert(payload.end(), ptr, ptr + num_bytes);
        const size_t pad = (4 - (num_bytes % 4)) % 4;
        payload.insert(payload.end(), pad, 0u);

        return nlohmann::json{
            {"_type", "ndarray"},
            {"dtype", dtype},
            {"shape", shape},
            {"offset", offset},
            {"length", num_bytes}
        };
    }
};

} // namespace

void export_ply(const GaussianModel& model, const std::filesystem::path& output_path) {
    const size_t n = model.count;
    const size_t cap = model.capacity;
    const size_t rest_per_ch = model.has_sh_l23 ? (kSH_L1_PER_CH + kSH_L23_PER_CH) : kSH_L1_PER_CH;
    const size_t num_f_rest = 3 * rest_per_ch; // 45 for SH3, 9 for SH1

    if (!output_path.parent_path().empty()) {
        std::filesystem::create_directories(output_path.parent_path());
    }

    // Download SoA parameter arrays from GPU.
    std::vector<float> px(n), py(n), pz(n);
    std::vector<float> sx(n), sy(n), sz(n);
    std::vector<float> rw(n), rx(n), ry(n), rz(n);
    std::vector<float> op(n);
    std::vector<float> dc_r(n), dc_g(n), dc_b(n);

    model.pos_x.download(px.data(), n);
    model.pos_y.download(py.data(), n);
    model.pos_z.download(pz.data(), n);
    model.scale_x.download(sx.data(), n);
    model.scale_y.download(sy.data(), n);
    model.scale_z.download(sz.data(), n);
    model.rot_w.download(rw.data(), n);
    model.rot_x.download(rx.data(), n);
    model.rot_y.download(ry.data(), n);
    model.rot_z.download(rz.data(), n);
    model.opacity.download(op.data(), n);
    model.sh_dc_r.download(dc_r.data(), n);
    model.sh_dc_g.download(dc_g.data(), n);
    model.sh_dc_b.download(dc_b.data(), n);

    std::vector<std::vector<float>> sh_l1_slots(kSH_L1_FLOATS, std::vector<float>(n));
    for (size_t s = 0; s < kSH_L1_FLOATS; ++s) {
        model.sh_l1.download(sh_l1_slots[s].data(), n, s * cap);
    }

    std::vector<std::vector<float>> sh_l23_slots;
    if (model.has_sh_l23 && model.sh_l23) {
        sh_l23_slots.resize(kSH_L23_FLOATS, std::vector<float>(n));
        for (size_t s = 0; s < kSH_L23_FLOATS; ++s) {
            model.sh_l23.download(sh_l23_slots[s].data(), n, s * cap);
        }
    }

    std::ofstream out(output_path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Failed to open output PLY for writing: " + output_path.string());
    }

    out << "ply\n";
    out << "format binary_little_endian 1.0\n";
    out << "element vertex " << n << "\n";
    out << "property float x\n";
    out << "property float y\n";
    out << "property float z\n";
    out << "property float nx\n";
    out << "property float ny\n";
    out << "property float nz\n";
    out << "property float f_dc_0\n";
    out << "property float f_dc_1\n";
    out << "property float f_dc_2\n";
    for (size_t i = 0; i < num_f_rest; ++i) {
        out << "property float f_rest_" << i << "\n";
    }
    out << "property float opacity\n";
    out << "property float scale_0\n";
    out << "property float scale_1\n";
    out << "property float scale_2\n";
    out << "property float rot_0\n";
    out << "property float rot_1\n";
    out << "property float rot_2\n";
    out << "property float rot_3\n";
    out << "end_header\n";

    const size_t floats_per_vertex = 3 + 3 + 3 + num_f_rest + 1 + 3 + 4;
    std::vector<float> row(floats_per_vertex, 0.0f);

    for (size_t i = 0; i < n; ++i) {
        size_t o = 0;
        row[o++] = px[i];
        row[o++] = py[i];
        row[o++] = pz[i];
        row[o++] = 0.0f;
        row[o++] = 0.0f;
        row[o++] = 0.0f;
        row[o++] = dc_r[i];
        row[o++] = dc_g[i];
        row[o++] = dc_b[i];

        for (size_t ch = 0; ch < 3; ++ch) {
            for (size_t k = 0; k < kSH_L1_PER_CH; ++k) {
                row[o++] = sh_l1_slots[ch * kSH_L1_PER_CH + k][i];
            }
            if (model.has_sh_l23) {
                for (size_t k = 0; k < kSH_L23_PER_CH; ++k) {
                    row[o++] = sh_l23_slots[ch * kSH_L23_PER_CH + k][i];
                }
            }
        }

        row[o++] = op[i];
        row[o++] = sx[i];
        row[o++] = sy[i];
        row[o++] = sz[i];
        row[o++] = rw[i];
        row[o++] = rx[i];
        row[o++] = ry[i];
        row[o++] = rz[i];

        out.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(o * sizeof(float)));
    }

    if (!out) {
        throw std::runtime_error("I/O error while writing PLY file: " + output_path.string());
    }

    const uintmax_t bytes = std::filesystem::file_size(output_path);
    std::printf(
        "[export] Wrote %s (%zu Gaussians, SH%d, %.2f MB)\n",
        output_path.string().c_str(),
        n,
        model.has_sh_l23 ? 3 : 1,
        static_cast<double>(bytes) / (1024.0 * 1024.0)
    );
}

size_t export_scene_json(
    const GaussianModel& model,
    const std::filesystem::path& output_path,
    bool mlp_baked
) {
    const size_t n = model.count;
    const size_t cap = model.capacity;

    if (!output_path.parent_path().empty()) {
        std::filesystem::create_directories(output_path.parent_path());
    }

    // Download SoA parameter arrays.
    std::vector<float> px(n), py(n), pz(n);
    std::vector<float> sx(n), sy(n), sz(n);
    std::vector<float> rw(n), rx(n), ry(n), rz(n);
    std::vector<float> op(n);
    std::vector<float> dc_r(n), dc_g(n), dc_b(n);

    model.pos_x.download(px.data(), n);
    model.pos_y.download(py.data(), n);
    model.pos_z.download(pz.data(), n);
    model.scale_x.download(sx.data(), n);
    model.scale_y.download(sy.data(), n);
    model.scale_z.download(sz.data(), n);
    model.rot_w.download(rw.data(), n);
    model.rot_x.download(rx.data(), n);
    model.rot_y.download(ry.data(), n);
    model.rot_z.download(rz.data(), n);
    model.opacity.download(op.data(), n);
    model.sh_dc_r.download(dc_r.data(), n);
    model.sh_dc_g.download(dc_g.data(), n);
    model.sh_dc_b.download(dc_b.data(), n);

    std::vector<std::vector<float>> sh_l1_slots(kSH_L1_FLOATS, std::vector<float>(n));
    for (size_t s = 0; s < kSH_L1_FLOATS; ++s) {
        model.sh_l1.download(sh_l1_slots[s].data(), n, s * cap);
    }

    // Raw global xyz bounds (for q1 vs q2 quantization precision comparison logging).
    const QuantRange rx_raw = compute_minmax_range(px.data(), n);
    const QuantRange ry_raw = compute_minmax_range(py.data(), n);
    const QuantRange rz_raw = compute_minmax_range(pz.data(), n);

    // Outlier-clamped (0.1%-99.9%) bounds for clean Morton Z-order spatial sorting.
    const QuantRange rx_q = compute_percentile_range(px, 0.001f, 0.999f);
    const QuantRange ry_q = compute_percentile_range(py, 0.001f, 0.999f);
    const QuantRange rz_q = compute_percentile_range(pz, 0.001f, 0.999f);

    std::vector<float> all_scales;
    all_scales.reserve(n * 3);
    for (size_t i = 0; i < n; ++i) {
        all_scales.push_back(std::clamp(sx[i], -12.0f, 6.0f));
        all_scales.push_back(std::clamp(sy[i], -12.0f, 6.0f));
        all_scales.push_back(std::clamp(sz[i], -12.0f, 6.0f));
    }
    const QuantRange s_q = compute_percentile_range(std::move(all_scales), 0.001f, 0.999f);

    std::vector<float> all_sh1;
    all_sh1.reserve(n * kSH_L1_FLOATS);
    for (size_t s = 0; s < kSH_L1_FLOATS; ++s) {
        all_sh1.insert(all_sh1.end(), sh_l1_slots[s].begin(), sh_l1_slots[s].end());
    }
    const QuantRange sh1_q = compute_percentile_range(std::move(all_sh1), 0.001f, 0.999f);

    // Morton 3D Z-order sort on outlier-clamped 16-bit positions for tight chunk locality.
    const float inv_rx = 1.0f / rx_q.scale;
    const float inv_ry = 1.0f / ry_q.scale;
    const float inv_rz = 1.0f / rz_q.scale;
    const float inv_s = 1.0f / s_q.scale;
    const float inv_sh1 = 1.0f / sh1_q.scale;

    std::vector<uint64_t> morton(n);
    std::vector<uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    for (size_t i = 0; i < n; ++i) {
        const uint16_t qx = quantize_u16(px[i], rx_q.vmin, inv_rx);
        const uint16_t qy = quantize_u16(py[i], ry_q.vmin, inv_ry);
        const uint16_t qz = quantize_u16(pz[i], rz_q.vmin, inv_rz);
        morton[i] = morton_encode_u16(qx, qy, qz);
    }
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return morton[a] < morton[b];
    });

    // Tiled block-local xyz quantization: group Morton-sorted splats into chunks of 4096.
    constexpr size_t kChunkSize = 4096;
    const size_t num_chunks = (n + kChunkSize - 1) / kChunkSize;
    std::vector<float> chunk_bounds(num_chunks * 6, 0.0f); // [min_x, min_y, min_z, scale_x, scale_y, scale_z]
    std::vector<float> chunk_max_steps;
    chunk_max_steps.reserve(num_chunks);

    // Quantized interleaved buffers (26 bytes / Gaussian + 24 bytes / chunk).
    std::vector<uint16_t> q_xyz(n * 3);
    std::vector<uint8_t> q_scale(n * 3);
    std::vector<uint8_t> q_rot(n * 4);
    std::vector<uint8_t> q_opacity(n);
    std::vector<uint8_t> q_dc(n * 3);
    std::vector<uint8_t> q_sh1(n * kSH_L1_FLOATS);

    for (size_t c = 0; c < num_chunks; ++c) {
        const size_t c_start = c * kChunkSize;
        const size_t c_end = std::min(n, c_start + kChunkSize);

        float mn_x = std::numeric_limits<float>::max(), mx_x = std::numeric_limits<float>::lowest();
        float mn_y = std::numeric_limits<float>::max(), mx_y = std::numeric_limits<float>::lowest();
        float mn_z = std::numeric_limits<float>::max(), mx_z = std::numeric_limits<float>::lowest();
        for (size_t dst = c_start; dst < c_end; ++dst) {
            const size_t i = order[dst];
            const float vx = std::isfinite(px[i]) ? px[i] : 0.0f;
            const float vy = std::isfinite(py[i]) ? py[i] : 0.0f;
            const float vz = std::isfinite(pz[i]) ? pz[i] : 0.0f;
            if (vx < mn_x) mn_x = vx;
            if (vx > mx_x) mx_x = vx;
            if (vy < mn_y) mn_y = vy;
            if (vy > mx_y) mx_y = vy;
            if (vz < mn_z) mn_z = vz;
            if (vz > mx_z) mx_z = vz;
        }
        const float sc_x = std::max(mx_x - mn_x, 1e-6f);
        const float sc_y = std::max(mx_y - mn_y, 1e-6f);
        const float sc_z = std::max(mx_z - mn_z, 1e-6f);

        chunk_bounds[c * 6 + 0] = mn_x;
        chunk_bounds[c * 6 + 1] = mn_y;
        chunk_bounds[c * 6 + 2] = mn_z;
        chunk_bounds[c * 6 + 3] = sc_x;
        chunk_bounds[c * 6 + 4] = sc_y;
        chunk_bounds[c * 6 + 5] = sc_z;
        chunk_max_steps.push_back(std::max({sc_x, sc_y, sc_z}) / 65535.0f);

        const float inv_cx = 1.0f / sc_x;
        const float inv_cy = 1.0f / sc_y;
        const float inv_cz = 1.0f / sc_z;

        for (size_t dst = c_start; dst < c_end; ++dst) {
            const size_t i = order[dst];

            q_xyz[dst * 3 + 0] = quantize_u16(px[i], mn_x, inv_cx);
            q_xyz[dst * 3 + 1] = quantize_u16(py[i], mn_y, inv_cy);
            q_xyz[dst * 3 + 2] = quantize_u16(pz[i], mn_z, inv_cz);

            q_scale[dst * 3 + 0] = quantize_u8(std::clamp(sx[i], -12.0f, 6.0f), s_q.vmin, inv_s);
            q_scale[dst * 3 + 1] = quantize_u8(std::clamp(sy[i], -12.0f, 6.0f), s_q.vmin, inv_s);
            q_scale[dst * 3 + 2] = quantize_u8(std::clamp(sz[i], -12.0f, 6.0f), s_q.vmin, inv_s);

            const float qlen = std::sqrt(std::max(
                rw[i] * rw[i] + rx[i] * rx[i] + ry[i] * ry[i] + rz[i] * rz[i], 1e-12f
            ));
            const float inv_q = 1.0f / qlen;
            q_rot[dst * 4 + 0] = static_cast<uint8_t>(std::clamp(std::lround((rw[i] * inv_q * 0.5f + 0.5f) * 255.0f), 0l, 255l));
            q_rot[dst * 4 + 1] = static_cast<uint8_t>(std::clamp(std::lround((rx[i] * inv_q * 0.5f + 0.5f) * 255.0f), 0l, 255l));
            q_rot[dst * 4 + 2] = static_cast<uint8_t>(std::clamp(std::lround((ry[i] * inv_q * 0.5f + 0.5f) * 255.0f), 0l, 255l));
            q_rot[dst * 4 + 3] = static_cast<uint8_t>(std::clamp(std::lround((rz[i] * inv_q * 0.5f + 0.5f) * 255.0f), 0l, 255l));

            const float op_act = 1.0f / (1.0f + std::exp(-std::clamp(op[i], -16.0f, 16.0f)));
            q_opacity[dst] = static_cast<uint8_t>(std::clamp(std::lround(op_act * 255.0f), 0l, 255l));

            q_dc[dst * 3 + 0] = static_cast<uint8_t>(std::clamp(std::lround((dc_r[i] * kSH_C0 + 0.5f) * 255.0f), 0l, 255l));
            q_dc[dst * 3 + 1] = static_cast<uint8_t>(std::clamp(std::lround((dc_g[i] * kSH_C0 + 0.5f) * 255.0f), 0l, 255l));
            q_dc[dst * 3 + 2] = static_cast<uint8_t>(std::clamp(std::lround((dc_b[i] * kSH_C0 + 0.5f) * 255.0f), 0l, 255l));

            for (size_t s = 0; s < kSH_L1_FLOATS; ++s) {
                q_sh1[dst * kSH_L1_FLOATS + s] = quantize_u8(sh_l1_slots[s][i], sh1_q.vmin, inv_sh1);
            }
        }
    }

    // Precision stats (global q1 step vs median chunk-local q2 step).
    const float q1_step_mm = (std::max({rx_raw.scale, ry_raw.scale, rz_raw.scale}) / 65535.0f) * 1000.0f;
    float q2_med_step_mm = q1_step_mm;
    if (!chunk_max_steps.empty()) {
        std::nth_element(chunk_max_steps.begin(), chunk_max_steps.begin() + static_cast<ptrdiff_t>(chunk_max_steps.size() / 2), chunk_max_steps.end());
        q2_med_step_mm = chunk_max_steps[chunk_max_steps.size() / 2] * 1000.0f;
    }

    // Pack into Flux-GS WebGL binary-headered container:
    //   [uint32_le json_len][UTF-8 JSON][4-byte-aligned raw binary blobs]
    BlobPacker packer;
    nlohmann::json meta;
    meta["format"] = "fluxgs-native-q2";
    meta["version"] = 2;
    meta["compression"] = "morton-tiled-q2";
    meta["num_gaussians"] = n;
    meta["chunk_size"] = kChunkSize;
    meta["num_chunks"] = num_chunks;
    meta["sh_degree"] = 1;
    meta["sh_c0"] = kSH_C0;
    meta["mlp_baked"] = mlp_baked;
    meta["bytes_per_gaussian"] = 26;
    meta["quant"] = {
        {"xyz", {
            {"min", {rx_q.vmin, ry_q.vmin, rz_q.vmin}},
            {"max", {rx_q.vmax, ry_q.vmax, rz_q.vmax}},
            {"scale", {rx_q.scale, ry_q.scale, rz_q.scale}}
        }},
        {"xyz_raw", {
            {"min", {rx_raw.vmin, ry_raw.vmin, rz_raw.vmin}},
            {"max", {rx_raw.vmax, ry_raw.vmax, rz_raw.vmax}},
            {"scale", {rx_raw.scale, ry_raw.scale, rz_raw.scale}}
        }},
        {"scale_log", {
            {"min", s_q.vmin},
            {"max", s_q.vmax},
            {"scale", s_q.scale}
        }},
        {"sh_l1", {
            {"min", sh1_q.vmin},
            {"max", sh1_q.vmax},
            {"scale", sh1_q.scale}
        }}
    };

    meta["chunk_bounds"] = packer.add_ndarray(chunk_bounds.data(), chunk_bounds.size() * sizeof(float), "float32", {num_chunks, 6});
    meta["xyz"]          = packer.add_ndarray(q_xyz.data(),        q_xyz.size() * sizeof(uint16_t),    "uint16",  {n, 3});
    meta["scale"]        = packer.add_ndarray(q_scale.data(),      q_scale.size(),                       "uint8",   {n, 3});
    meta["rotation"]     = packer.add_ndarray(q_rot.data(),        q_rot.size(),                         "uint8",   {n, 4});
    meta["opacity"]      = packer.add_ndarray(q_opacity.data(),    q_opacity.size(),                     "uint8",   {n, 1});
    meta["sh_dc"]        = packer.add_ndarray(q_dc.data(),         q_dc.size(),                          "uint8",   {n, 3});
    meta["sh_l1"]        = packer.add_ndarray(q_sh1.data(),        q_sh1.size(),                         "uint8",   {n, kSH_L1_FLOATS});

    const std::string json_str = meta.dump();
    const uint32_t json_len = static_cast<uint32_t>(json_str.size());

    std::ofstream out(output_path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Failed to open output scene.json for writing: " + output_path.string());
    }
    out.write(reinterpret_cast<const char*>(&json_len), sizeof(uint32_t));
    out.write(json_str.data(), static_cast<std::streamsize>(json_str.size()));
    out.write(reinterpret_cast<const char*>(packer.payload.data()), static_cast<std::streamsize>(packer.payload.size()));
    if (!out) {
        throw std::runtime_error("I/O error while writing scene.json: " + output_path.string());
    }

    const size_t total_bytes = sizeof(uint32_t) + json_str.size() + packer.payload.size();
    std::printf(
        "[export] Wrote %s (q2, %zu Gaussians, %zu chunks, mlp_baked=%s, %.2f MB | xyz_step: raw=%.3fmm -> tiled_med=%.3fmm, %.1fx finer)\n",
        output_path.string().c_str(),
        n,
        num_chunks,
        mlp_baked ? "true" : "false",
        static_cast<double>(total_bytes) / (1024.0 * 1024.0),
        q1_step_mm,
        q2_med_step_mm,
        q1_step_mm / std::max(q2_med_step_mm, 1e-6f)
    );
    return total_bytes;
}

} // namespace fluxgs
