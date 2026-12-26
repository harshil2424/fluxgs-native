# fluxgs-native — Complete Feature & Parameter Reference

Machine- and agent-readable reference for every feature, subcommand, CLI parameter, build option, export format, and internal component in **fluxgs-native**.

---

## 1. Overview & Constraints

- **Binary**: Single static Linux x86_64 executable (`fluxgs`), clean-room **C++20 + CUDA C++**.
- **Runtime dependencies**: Only `libcuda.so.1` (NVIDIA driver), `libc.so.6`, `libm.so.6`, and `ld-linux-x86-64.so.2`. Verified via `ldd`.
  - No Python, Conda, PyTorch, cuml, tmc3, COLMAP, or CUDA Toolkit at runtime.
  - Exception: `fluxgs extract` invokes system `ffprobe` and `ffmpeg` via pipe for video decoding; all other subcommands and training are strictly zero-dependency.
- **Static linking**: `-DCMAKE_CUDA_RUNTIME_LIBRARY=Static`, `-static-libstdc++`, `-static-libgcc`, links only `pthread dl rt` (plus optional static `libturbojpeg.a`).
- **Header-only deps (`third_party/`)**: `stb_image.h`, `json.hpp`, `glm/`.
- **Default build target**: `75-real;80-real;86-real;89-real;89-virtual` (+ `120-real;120-virtual` on CUDA ≥ 12.8).
- **Source tree**:
  - `src/main.cpp` — CLI dispatcher (`extract`, `slice`, training loop, presets, ETA & VRAM logging)
  - `src/video_extract.hpp/.cpp` — `fluxgs extract`
  - `src/pano_slice.hpp/.cpp` — `fluxgs slice` + zero-dependency uncompressed PNG writer (`write_png_raw`)
  - `src/colmap_reader.hpp/.cpp` — binary COLMAP loader, image/mask loading, box-filter downsampling, kNN scale init
  - `src/gaussians.cuh` — SoA GPU buffers (`GaussianModel`, `GaussianDeviceView`, SH0/SH1 vs SH2/SH3 split)
  - `src/rasterizer.cuh/.cu` — differentiable 16×16 tile 3DGS rasterizer, SSIM+L1/robust loss, masks, exposure/WB, Adam, densify/prune
  - `src/flux_ops.cuh/.cu` — MC SH3→SH1 energy aggregation, stratified view selection, CUB radix-sort quantile densify/prune
  - `src/flux_mlp.cuh/.cu` — 4-layer plain-CUDA SH enhancement MLP (`23→128→64→32→12`), split-K GEMM backward, static baking
  - `src/exporter.hpp/.cpp` — binary `scene.ply` and quantized `scene.json` (`fluxgs-native-q1`)
  - `viewer/index.html` — zero-dependency single-file WebGL2 viewer for `scene.json`

---

## 2. Subcommands

`fluxgs` dispatches based on `argv[1]`:

```text
fluxgs extract <video_path> -o <out_dir> [extract options]
fluxgs slice --input <images_equirect> --output <out_dir> [slice options]
fluxgs --input <colmap_scene_dir> --output <out_dir> [training options]
```

---

## 3. Feature: Video Frame Extraction (`fluxgs extract`)

Implemented in `src/video_extract.hpp/.cpp`. Decodes video frames by piping `ffmpeg -f rawvideo -pix_fmt rgb24 -` after probing dimensions with `ffprobe`. Scores each frame with **variance of Laplacian** on a subsampled grayscale grid (`score_stride = max(1, max(W, H) / 320)`). Writes uncompressed RGB PNGs named `frame_000001.png`, `frame_000002.png`, ….

### Parameters

| Flag | Alias | Type | Default | Description |
|---|---|---|---:|---|
| `<video_path>` | `--input`, `-i` | `string` | *(required)* | Input video file (`.mp4`, `.mov`, etc.). |
| `--output <dir>` | `-o` | `string` | *(required)* | Output directory for extracted `frame_XXXXXX.png` files (created if missing). |
| `-s <int>` | `--stride`, `--window` | `int` | `30` | Sharpness selection window size in decoded frames (minimum `1`). Picks the highest-Laplacian-variance frame in each window. |
| `--adaptive` | — | `bool` | `false` | Enables motion-adaptive extraction: (1) skips candidate frames whose MAD vs. the last saved frame is `< --dup-thresh`; (2) flushes the current window early when scene motion MAD `> --motion-flush` **and** `in_window >= max(2, window / 3)` **and** candidate sharpness `>= 0.35 * avg_saved_sharp`. |
| `--dup-thresh <double>` | — | `double` | `2.0` | Mean absolute pixel difference threshold (`0..255`, sampled at `score_stride * 2`) below which an `--adaptive` frame is skipped as a near-duplicate. `0` disables duplicate skipping. |
| `--motion-flush <double>` | — | `double` | `22.0` | MAD threshold (`0..255`) that triggers an early window flush in `--adaptive` mode when the candidate is sharp enough (`>= 0.35 * avg_saved_sharp`). `0` disables early motion flush. |
| `--max-frames <int>` | — | `int` | `0` | Maximum number of frames to save (`0` = unlimited). Stops decoding once reached. |
| `--help` | `-h` | — | — | Prints `extract` usage and exits `0`. |

### Sharpness & Motion Metrics
- **Sharpness**: Subsampled luma (`0.299R + 0.587G + 0.114B`) → 4-neighbor discrete Laplacian (`N + S + E + W - 4C`) → variance over interior grid points.
- **MAD**: Mean absolute RGB difference across `score_stride * 2` subsampled grid points (`0` = identical, `255` = max difference).
- **Early-flush sharpness gate**: Prevents sudden pans or cuts from flushing a motion-blurred frame before a sharper frame arrives in the same window. First frame saved always passes the gate.

---

## 4. Feature: Equirectangular → 6-Camera Tilted-Cube Slicer (`fluxgs slice`)

Implemented in `src/pano_slice.hpp/.cpp`. Converts 2:1 equirectangular panoramas (and optional stem-matched masks) into a 6-camera tilted-cube pinhole rig (`cam0..cam5`) suitable for SfM and 3DGS training without equirectangular distortion.

- **Geometry**: 6 perspective faces at azimuths `60° * k` (`k = 0..5`), alternating tilt `±asin(1 / sqrt(3))` (`±35.264°`).
- **Output layout**:
  - `<out_dir>/images/cam0/<stem>.png` … `cam5/<stem>.png`
  - `<out_dir>/masks/cam0/<stem>.png` … `cam5/<stem>.png` (if `--masks` provided)
- **Supported input extensions**: `.jpg`, `.jpeg`, `.png` (case-insensitive).

### Parameters

| Flag | Alias | Type | Default | Description |
|---|---|---|---:|---|
| `--input <dir>` | `-i` | `string` | *(required)* | Directory of 2:1 equirectangular images. |
| `--output <dir>` | `-o` | `string` | *(required)* | Output root directory (`images/cam0..cam5/` and optional `masks/cam0..cam5/`). |
| `--masks <dir>` | — | `string` | `""` | Optional directory of grayscale equirectangular masks matched by filename stem (`.png`, `.jpg`, `.jpeg`). |
| `--fov <float>` | — | `float` | `100.0` | Horizontal/vertical pinhole field of view in degrees for each cube face. |
| `--side <int>` | — | `int` | `0` | Output square face size in pixels. `0` = automatic `W / 4`. |
| `--help` | `-h` | — | — | Prints `slice` usage and exits `0`. |

---

## 5. Feature: 3DGS / Flux-GS Trainer (`fluxgs --input ... --output ...`)

### 5.1 Input / Output & General Options

| Flag | Alias | Type | Default | Description |
|---|---|---|---:|---|
| `--input <dir>` | `-i` | `string` | *(required)* | COLMAP scene root containing `images/` and `sparse/0/{cameras,images,points3D}.bin` (or `sparse/`). |
| `--output <dir>` | `-o` | `string` | *(required)* | Output directory for `scene.ply` and (unless `--no-json`) `scene.json`. |
| `--masks <dir>` | — | `string` | `""` | Optional grayscale mask directory aligned to `images/` (including subdirectories such as `cam0..cam5/`). White (`>0`) = keep, black (`0`) = ignore pixel in loss/gradients. |
| `--preset <name>` | — | `string` | `"default"` | Applies tested hyperparameter bundle **before** explicit CLI flags (explicit flags always override preset values). See table below. |
| `--iters <int>` | — | `int` | `30000` | Total training iterations (`> 0`). |
| `--max-res <int>` | — | `int` | `1280` | Max image dimension after box-filter downsampling (`0` = native resolution). |
| `--seed <uint32>` | — | `uint32` | `42` | RNG seed for view shuffling and initialization. |
| `--log-every <int>` | — | `int` | `250` | Iteration interval for stdout progress logs (loss, PSNR, EMA PSNR, Gaussian count, SH degree, VRAM, it/s, ETA). |
| `--no-json` | — | `bool` | `false` | Skip exporting quantized mobile `scene.json` (still exports `scene.ply`). |
| `--quiet` | — | `bool` | `false` | Print only milestones and final summary. |
| `--white-bg` | — | `bool` | `false` | Render against white background `(1,1,1)` instead of black `(0,0,0)`. |
| `--help` | `-h` | — | — | Prints CLI usage and exits `0`. |

### 5.2 Presets (`--preset`)

| Preset | `iters` | `dense` (`percent_dense`) | `densify_every` | `imp_quantile` | `prune_quantile` | `mc_iter` | Typical Result (`db/playroom`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `default` | `30000` | `0.01` | `500` | `0.60` | `0.10` | `3000` | Baseline Flux-GS defaults |
| `compact` | `4000` | `0.01` | `500` | `0.60` | `0.10` | `3000` | ~113k splats, ~2.8 MB `scene.json`, ~33.2 dB final |
| `balanced` | `15000` | `0.004` | `350` | `0.50` | `0.08` | `7000` | Middle ground quality vs. size |
| `quality` | `15000` | `0.003` | `250` | `0.35` | `0.05` | `7000` | ~614k splats, ~15.2 MB `scene.json`, ~32.9 dB EMA |

### 5.3 Densification & Pruning Options

| Flag | Type | Default | Description |
|---|---|---:|---|
| `--densify-from <int>` | `int` | `500` | First iteration eligible for clone/split/prune. |
| `--densify-until <int>` | `int` | `15000` | Last iteration eligible for densification. |
| `--densify-every <int>` | `int` | `500` | Interval (in iterations) between densify/prune steps (min `1`). |
| `--opacity-reset-every <int>` | `int` | `3000` | Reset Gaussian opacities every N iterations (`0` = disabled). |
| `--max-gaussians <int>` | `int` | `1000000` | Hard cap on total Gaussian primitives (min `1000`). |
| `--grad-thresh <float>` | `float` | `0.0002` | NDC view-space positional gradient threshold for densification. |
| `--dense <float>` | `float` | `0.01` | Ratio of `scene_radius` separating clone (small) vs. split (large) Gaussians. Lower = denser geometry. |

### 5.4 Robustness & Appearance Options

| Flag | Type | Default | Description |
|---|---|---:|---|
| `--floater-suppression <tier>` | `enum` | `"none"` | Adds opacity/scale regularization to suppress semi-transparent floaters. Tier weights: `none=0.0`, `mild=0.0005`, `moderate=0.0015`, `strong=0.003`. |
| `--distraction-robustness <tier>` | `enum` | `"none"` | Robust pixel loss downweighting high-residual outliers (moving people, reflections, transient objects). Tier strengths: `none=0.0`, `mild=2.0`, `moderate=5.0`, `strong=10.0`. |
| `--exposure-wb` | `bool` | `false` | Enables learnable per-view affine color transform (`3` RGB scale + `3` RGB bias per camera, identity-initialized) to handle auto-exposure and white-balance shifts across views. |
| `--exposure-lr <float>` | `float` | `0.05` | Learning rate for per-view affine exposure/WB parameters. |
| `--exposure-reg <float>` | `float` | `0.01` | Identity regularization weight pulling per-view scale→`1` and bias→`0` to prevent global color drift. |

### 5.5 Flux-GS Specific Options (MC Aggregation, Stratified Scoring, SH MLP)

| Flag | Type | Default | Description |
|---|---|---:|---|
| `--mc-iter <int>` | `int` | `3000` | Iteration at which Monte Carlo SH3→SH1 energy aggregation runs and `free_high_order_sh()` immediately `cudaFree()`s SH2/SH3 buffers + Adam states (`0` = keep SH3). |
| `--mc-samples <int>` | `int` | `2048` | Number of uniform spherical samples `K` used for MC SH3→SH1 energy aggregation (min `64`). |
| `--flux-views <int>` | `int` | `6` | Number of azimuth/elevation stratified views used for alpha-guided densify/prune scoring (`0` = vanilla 3DGS densify/prune). |
| `--loss-thresh <float>` | `float` | `0.1` | Normalized pixel error threshold used by `score_view_alpha_error`. |
| `--imp-quantile <float>` | `float` | `0.6` | CUB radix-sort importance quantile threshold for Flux-GS densification. |
| `--prune-quantile <float>` | `float` | `0.1` | CUB radix-sort error quantile threshold for Flux-GS pruning. |
| `--mlp-lr <float>` | `float` | `0.001` | Learning rate for the 4-layer plain-CUDA SH enhancement MLP (`23→128→64→32→12`, 13,804 params, zero-init head, split-K tiled shared-mem GEMM backward). |
| `--no-mlp` | `bool` | `false` | Disables the attribute-conditioned SH enhancement MLP (when enabled, it is statically baked into SH0/SH1 at export for zero runtime mobile cost). |

---

## 6. Performance & Build Features

### Static `libjpeg-turbo` Preload
- Controlled by CMake option `FLUXGS_ENABLE_TURBOJPEG` (default `ON`).
- Clones and builds `libjpeg-turbo` `3.0.4` statically (`libturbojpeg.a`) via `ExternalProject_Add` inside `CMakeLists.txt`.
- Uses SIMD automatically when `nasm` is present on the build host; falls back to portable C static decoder otherwise.
- Zero runtime shared library dependency (`libturbojpeg.so` is never linked).

### Async H2D Image Prefetch
- Uses pinned host memory + a non-blocking CUDA stream to prefetch the next training view onto the GPU while the current iteration executes.

### Build Flags (CMake)
| Option / Variable | Default | Description |
|---|---|---|
| `CMAKE_BUILD_TYPE` | `Release` | `Release` (`-O3 -DNDEBUG`) or `Debug` (`-O0 -g`). |
| `CMAKE_CUDA_ARCHITECTURES` | `75;80;86;89` (+`120` on CUDA≥12.8) | Target SM architectures (e.g. `75` for Tesla T4). |
| `FLUXGS_ENABLE_TURBOJPEG` | `ON` | Build and statically link `libturbojpeg.a`. |

---

## 7. Export Formats

### `scene.ply`
Standard binary little-endian 3DGS PLY compatible with SuperSplat, Blender, etc.
- SH3 (when `--mc-iter 0` or before aggregation): 62 float properties per Gaussian.
- SH1 (after MC SH3→SH1 aggregation): 26 float properties per Gaussian.

### `scene.json` (`fluxgs-native-q1`)
Self-contained binary-headered container (~**26.01 bytes/Gaussian**, zero external `tmc3`, no VQ/Huffman, no runtime MLP). Uses `[uint32_le json_len][UTF-8 JSON header][4-byte-aligned raw binary blobs]` framing compatible with Flux-GS WebGL `parseMobileGSFile()`:

| Field | Format | Bytes / Gaussian | Encoding |
|---|---|---:|---|
| `xyz` | `uint16[N, 3]` | 6 | Morton 3D Z-order sorted, min/max quantized (`quant.xyz.{min,max,scale}`). |
| `scale` | `uint8[N, 3]` | 3 | Log-scale, `0.1%–99.9%` percentile clamped (`quant.scale_log.{min,max,scale}`). |
| `rotation` | `uint8[N, 4]` | 4 | Unit quaternion `(w,x,y,z) * 0.5 + 0.5`. |
| `opacity` | `uint8[N, 1]` | 1 | Activated sigmoid opacity in `[0, 255]`. |
| `sh_dc` | `uint8[N, 3]` | 3 | `dc * SH_C0 + 0.5` in `[0, 255]`. |
| `sh_l1` | `uint8[N, 9]` | 9 | Channel-major R/G/B, percentile clamped, MLP-baked when enabled (`quant.sh_l1.{min,max,scale}`). |

---

## 8. Companion Tools

- **`viewer/index.html`**: Zero-dependency single-file WebGL2 viewer for `fluxgs-native-q1` `scene.json` (drag/drop or `?scene=<url>`, EWA cov2d, SH1 shading, 16-bit bucket depth sort, orbit/pan/zoom, safe `Uint16Array` alignment via `arrayBuffer.slice()`).
- **`kaggle_runner/runner.py`**: Automated Kaggle GPU build, `ldd` static-linking gate, Phase C synthetic `extract` test, and `nvidia-smi` monitoring. Configurable via `FLUXGS_ITERS`, `FLUXGS_CUDA_ARCH`, `FLUXGS_RELEASE_BUILD`, `FLUXGS_EXTRA_ARGS`, `FLUXGS_BRANCH`.
- **`.github/workflows/release.yml`**: Multi-RTX Linux release build (`nvidia/cuda:13.0.0-devel-ubuntu24.04`) with automated `ldd` gate.
