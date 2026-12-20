# fluxgs-native

Standalone single-binary **Linux x86_64** trainer implementing **Flux-GS** (*Monte Carlo Energy Aggregation for Mobile 3D Gaussian Splatting*) cleanly in **C++20 + CUDA C++**.

- **Zero runtime dependencies**: Requires only a standard NVIDIA display driver (`libcuda.so.1`) — no Python, Conda, PyTorch, cuml, tmc3, COLMAP, or CUDA Toolkit.
- **Strictly statically linked**: `-cudart static`, `-static-libstdc++`, `-static-libgcc`. Verified with `ldd` to depend only on `libc.so.6`, `libm.so.6`, and `ld-linux-x86-64.so.2`.
- **Clean-room implementation**: Apache-2.0 / MIT friendly (no GPL or non-commercial dependencies).

## Usage

```bash
./fluxgs --input ./my_scene --output ./out --iters 30000
```

Input: Standard COLMAP folder (`images/` + `sparse/0/{cameras,images,points3D}.bin`).
Outputs:
- `out/scene.ply` — Standard 3DGS binary little-endian PLY (SuperSplat, Blender, etc.).
- `out/scene.json` — Compact, Morton-sorted, quantized binary-headered container (`~26 bytes/Gaussian`, zero external `tmc3`).

### CLI Flags

| Flag | Default | Description |
|---|---:|---|
| `--input <path>` | *(required)* | COLMAP scene folder |
| `--output <path>` | *(required)* | Output directory |
| `--iters <int>` | `30000` | Training iterations |
| `--max-res <int>` | `1280` | Max image dimension (`0` = native) |
| `--mc-iter <int>` | `3000` | Flux-GS SH3→SH1 Monte Carlo aggregation step (`0` = off) |
| `--mc-samples <int>` | `2048` | Uniform spherical samples for SH aggregation |
| `--flux-views <int>` | `6` | Stratified views for alpha-guided densify/prune (`0` = vanilla) |
| `--loss-thresh <float>` | `0.1` | Normalized pixel error threshold |
| `--imp-quantile <float>` | `0.6` | CUB-sorted densify importance quantile |
| `--prune-quantile <float>` | `0.1` | CUB-sorted pruning error quantile |
| `--mlp-lr <float>` | `0.001` | 4-layer attribute-conditioned SH enhancement MLP learning rate |
| `--no-mlp` | off | Disable SH enhancement MLP |
| `--no-json` | off | Skip `scene.json` export |
| `--quiet` | off | Print only milestones and final summary |
| `--white-bg` | off | White background instead of black |

## Build

Requires CMake ≥ 3.24, GCC (C++20), and CUDA Toolkit (12.8+ recommended for RTX 50xx `sm_120`). All other dependencies are header-only inside `third_party/`.

```bash
# Fast dev build (single GPU arch, e.g. T4 = 75)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build -j$(nproc)

# Multi-RTX release build (75;80;86;89 + 120 on CUDA >= 12.8 + PTX fallback)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)

# Verify static linking
ldd build/fluxgs
```

## `scene.json` Binary Format (`fluxgs-native-q1`)

Uses the `[uint32_le json_len][UTF-8 JSON header][4-byte-aligned raw binary blobs]` framing compatible with Flux-GS WebGL's `parseMobileGSFile()`:

- `xyz`: `uint16[N, 3]` Morton 3D Z-order sorted with `quant.xyz.{min, max, scale}` (6 B/Gaussian)
- `scale`: `uint8[N, 3]` percentile-clamped log-scale with `quant.scale_log.{min, max, scale}` (3 B/Gaussian)
- `rotation`: `uint8[N, 4]` unit quaternion `(w,x,y,z)` mapped via `q * 0.5 + 0.5` (4 B/Gaussian)
- `opacity`: `uint8[N, 1]` activated sigmoid opacity in `[0, 255]` (1 B/Gaussian)
- `sh_dc`: `uint8[N, 3]` `dc * SH_C0 + 0.5` in `[0, 255]` (3 B/Gaussian)
- `sh_l1`: `uint8[N, 9]` channel-major SH1 with `quant.sh_l1.{min, max, scale}` (9 B/Gaussian, MLP-baked when enabled)
