# fluxgs-native

Standalone single-binary **Linux x86_64** pipeline for **video / images → 3D Gaussian Splatting (`scene.ply` + quantized `scene.json`)**, written in **C++20 / C++17 + pure CUDA**.

- **Zero runtime dependencies:** Requires only a standard NVIDIA driver (`libcuda.so.1`) — no Python, Conda, PyTorch, COLMAP, Vulkan, or `slangc`.
- **Strictly statically linked:** `-cudart static`, `-static-libstdc++`, `-static-libgcc`. Verified with `ldd` to depend only on `libm.so.6`, `libc.so.6`, and `ld-linux-x86-64.so.2`.
- **End-to-end video → PLY in one command:** Supports both **normal video** (with automatic `OPENCV → PINHOLE` undistortion) and **360° equirectangular video** (6-camera tilted-cube slicing + pinhole SfM).
- **Pure-CUDA SfM:** Hand-ported GPU SIFT, unsigned DP4A feature matching (with batched pair selection), and GPU bundle adjustment (`float`/`double` × `trivial`/`huber`/`cauchy`) — matching or beating Vulkan on every stage.
- **License:** **GPL-3.0** (see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

---

## Quick Start

```bash
# Normal video -> scene.ply + scene.json (extract -> sfm -> undistort -> train)
./fluxgs pipeline --video clip.mp4 --output ./out --preset balanced

# 360° equirectangular video -> scene.ply + scene.json (extract -> slice -> sfm -> train)
./fluxgs pipeline --video clip_360.mp4 --360 --output ./out --preset balanced

# Existing COLMAP scene (images/ + sparse/0/*.bin) -> train only
./fluxgs --input ./my_scene --output ./out --preset balanced
```

## Subcommands

| Command | Purpose |
| :--- | :--- |
| `fluxgs pipeline` | End-to-end single-command pipeline (`extract` → [`slice`] → `sfm` → [`undistort`] → train) |
| `fluxgs extract` | Adaptive sharpness-based video frame extraction (via system `ffmpeg` / `ffprobe`) |
| `fluxgs slice` | Slice 2:1 equirectangular 360° images (+ masks) into a 6-camera pinhole cube rig |
| `fluxgs sfm` | Pure-CUDA SfM (`images` → COLMAP `sparse/0/{cameras,images,points3D}.bin`) |
| `fluxgs undistort` | Remap distorted COLMAP cameras (`OPENCV`, `SIMPLE_RADIAL`, `RADIAL`, fisheye) to clean `PINHOLE` |
| `fluxgs` *(default)* | Standalone CUDA 3DGS trainer with Monte Carlo SH3→SH1 aggregation and optional SH MLP |

### Outputs
- `scene.ply` — Standard 3DGS binary little-endian PLY (compatible with SuperSplat, Blender, etc.).
- `scene.json` — Compact, Morton-sorted, quantized container (`fluxgs-native-q2`, viewable in `viewer/index.html`).

---

## Performance (Tesla T4, 225 views `db/playroom`)

### Pure-CUDA SfM (`fluxgs sfm`) vs Vulkan Reference
| Stage | Vulkan (cold) | **CUDA (integrated)** | Speedup |
| :--- | :---: | :---: | :---: |
| Pair selection (57,514 pairs) | `2.625 s` | **`1.350–1.439 s`** | **1.82–1.94× faster** |
| Matching total | `31.761 s` | **`29.593–31.274 s`** | **1.02–1.07× faster** |
| Mapping (incl. GPU BA) | `24.543 s` | **`12.176–12.527 s`** | **1.96–2.02× faster** |
| Total (cold OS page cache) | `77.983 s` | **`65.004–65.780 s`** | **1.19–1.20× faster** |
| Accuracy | `225/225` reg, `73,572` pts, `0.480/0.355 px` | **`225/225` reg, `73,555` pts, `0.480/0.355 px`** | Parity |

### Full `fluxgs pipeline` Smoke Test (`db/playroom`, 225 views, `compact`, 1k iters, `640×421`)
- SfM: `65.00 s` (cold) → `undistort`: ~`10 s` (4 CPU threads, `OPENCV → PINHOLE`) → Train: `10 s` (`98.9 it/s`, `272.9 MB` peak VRAM, zero distortion warning).
- Total wall time: **`98.21 s`** → `scene.ply` (`18.69 MB`) + `scene.json` (`1.96 MB`).

---

## Trainer CLI Flags

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--input <path>` | *(required)* | COLMAP scene folder (`images/` + `sparse/0/*.bin`) |
| `--output <path>` | *(required)* | Output directory |
| `--masks <path>` | *(none)* | Optional grayscale masks (white=keep, black=ignore) |
| `--preset <name>` | `default` | `compact` \| `balanced` \| `quality` |
| `--iters <int>` | `30000` | Training iterations |
| `--max-res <int>` | `1280` | Max image dimension (`0` = native) |
| `--floater-suppression <lvl>` | `none` | `none` \| `mild` \| `moderate` \| `strong` |
| `--distraction-robustness <lvl>` | `none` | `none` \| `mild` \| `moderate` \| `strong` |
| `--mc-iter <int>` | `3000` | Flux-GS SH3→SH1 Monte Carlo aggregation step (`0` = off) |
| `--mc-samples <int>` | `2048` | Uniform spherical samples for SH aggregation |
| `--flux-views <int>` | `6` | Stratified views for alpha-guided densify/prune (`0` = vanilla) |
| `--loss-thresh <float>` | `0.1` | Normalized pixel error threshold |
| `--imp-quantile <float>` | `0.6` | Densify importance quantile |
| `--prune-quantile <float>` | `0.1` | Pruning error quantile |
| `--mlp-lr <float>` | `0.001` | 4-layer SH enhancement MLP learning rate |
| `--no-mlp` | off | Disable SH enhancement MLP |
| `--no-json` | off | Skip `scene.json` export |
| `--exposure-wb` | off | Enable per-view affine exposure & white-balance correction |
| `--quiet` | off | Print only milestones and final summary |
| `--white-bg` | off | White background instead of black |

---

## Build

Requires **CMake ≥ 3.24**, **GCC** (C++20), **Ninja** (recommended), and **CUDA Toolkit** (`12.8+` recommended for RTX 50xx `sm_120`).

```bash
# Single GPU architecture (e.g. T4 = 75)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build -j$(nproc) --target fluxgs

# Multi-RTX release build (75;80;86;89 + 120 on CUDA >= 12.8 + PTX fallback)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc) --target fluxgs

# Verify static linking
ldd build/fluxgs
```

### Build Options
| Option | Default | Description |
| :--- | :---: | :--- |
| `-DFLUXGS_BUILD_SFM` | `ON` | Build integrated pure-CUDA SfM, `undistort`, and `pipeline` commands |
| `-DFLUXGS_ENABLE_TURBOJPEG` | `ON` | Statically link `libjpeg-turbo` for fast JPEG preloading |

---

## Credits & License

- **License:** Distributed under the **GNU General Public License v3.0 (GPL-3.0)** — see [LICENSE](LICENSE).
- The CUDA Gaussian Splatting trainer, undistortion pass, video extraction/slicing, and end-to-end `pipeline` CLI are original implementations.
- `src/sfm/` is adapted from [`spirula-studio`](https://github.com/harry7557558/spirula-studio) (**GPL-3.0**), with its Vulkan + Slang GPU backend ported to pure CUDA (`src/sfm/cuda/`).
- See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for all vendored library licenses.
