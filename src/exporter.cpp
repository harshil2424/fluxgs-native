#include "exporter.hpp"

#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fluxgs {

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

    // Download planar SH slots (only first n live Gaussians per slot).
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

    // Standard 3DGS PLY header.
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
        row[o++] = 0.0f; // nx
        row[o++] = 0.0f; // ny
        row[o++] = 0.0f; // nz
        row[o++] = dc_r[i];
        row[o++] = dc_g[i];
        row[o++] = dc_b[i];

        // Channel-major f_rest order matching standard 3DGS viewers:
        // R: [L1(3), L23(12)], G: [L1(3), L23(12)], B: [L1(3), L23(12)].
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

} // namespace fluxgs
