# fluxgs-native — Project Progress & Context

Compact handoff doc for new chats. Keep terse and factual.

## Goal & Constraints
- **Product**: Single static Linux x86_64 binary (`fluxgs`) implementing **Flux-GS** (clean-room C++20 + CUDA, Apache-2.0/MIT friendly).
- **Zero runtime deps**: Only `libcuda.so.1`, `libc.so.6`, `libm.so.6`, `ld-linux-x86-64.so.2` (no Python, Conda, PyTorch, cuml, tmc3, COLMAP, CUDA Toolkit).
- **Build rules**: CMake >= 3.24, `CMAKE_CUDA_RUNTIME_LIBRARY Static`, `-static-libstdc++ -static-libgcc`, link only `pthread dl rt`. Header-only deps in `third_party/` (`stb_image.h`, `json.hpp`, `glm/`).
- **Local PC**: No GPU, slow CPU — **never** build locally or install CUDA locally. All builds/tests run on Kaggle T4 (`-DCMAKE_CUDA_ARCHITECTURES=75`).
- **Git**: Work on `dev` branch (`https://github.com/harshil2424/fluxgs-native.git`, public). Push once per milestone.
- **Kaggle**: CLI v2.2.5 OAuth authenticated as `harshilpatel2424`. Kernel: `harshilpatel2424/fluxgs-native`. Dataset: `mojahidmahin/tandt-db` → mounts at `/kaggle/input/datasets/mojahidmahin/tandt-db/db/playroom` (225 views, `1264x832` @ `--max-res 1280`, 37,005 points3D, `scene_radius=8.442`).
- **Kaggle env**: 2x Tesla T4 (15360 MiB, `sm_75`), driver `580.178.04`, **CUDA 13.0** (`V13.0.88`), g++ 13.3.0, CMake 3.31.10, 4 cores, 20 GB disk. Note: Kaggle batch CLI does not stream `/kaggle/working/*.log` while `RUNNING`.

## Architecture (File Map)
- `CMakeLists.txt` — static CUDA/libstdc++/libgcc build + static `libjpeg-turbo 3.0.4` via `ExternalProject_Add` (`FLUXGS_ENABLE_TURBOJPEG=ON`); defaults to `75-real;80-real;86-real;89-real;120-real;120-virtual` on CUDA >= 12.8; `-diag-suppress=20012` for GLM.
- `src/colmap_reader.hpp/.cpp` — binary parser (`cameras.bin`, `images.bin`, `points3D.bin`), fast static `libjpeg-turbo` JPEG decode with `stb_image.h` fallback, grayscale `--masks` loader (`ImageMask`), box-filter downsampling, O(N) spatial-hash kNN log-scale init.
- `src/pano_slice.hpp/.cpp` — `fluxgs slice` equirectangular → 6-camera tilted-cube pinhole rig (`cam0..cam5`, 100° FOV, `Pano360.cpp` geometry) + optional mask slicing; exports shared zero-dep `write_png_raw()`.
- `src/video_extract.hpp/.cpp` — `fluxgs extract` Spirula-style adaptive sharpness-based video frame extraction (Option B: `ffprobe` + piped `ffmpeg` rawvideo, variance-of-Laplacian scoring, MAD duplicate skip, sharpness-gated `--motion-flush`).
- `src/gaussians.cuh` — SoA GPU buffers (`DeviceBuffer<T>`, `GaussianModel`, `GaussianDeviceView`); SH0/SH1 separate from SH2/SH3 + grads/Adam `m,v` so `free_high_order_sh()` immediately `cudaFree()`s SH2/SH3.
- `src/rasterizer.cuh/.cu` — 16x16 tile differentiable 3DGS rasterizer (EWA cov2d, SH0-3 fwd/bwd, `cub::DeviceScan` + `DeviceRadixSort`, exact 11x11 Gaussian SSIM + L1 fwd/bwd with optional pixel masking & distraction-robustness outlier downweighting, optional per-view affine exposure/WB correction kernels, fused Adam, clone/split/prune, opacity reset, `score_view_alpha_error`, pinned host buffer + non-blocking CUDA stream async H2D prefetch).
- `src/flux_ops.cuh/.cu` — Step-N MC SH3→SH1 energy aggregation (`K=2048` uniform sphere samples) + `free_high_order_sh()`; least-squares scene center + azimuth/elevation stratified 6-view selection; CUB radix-sort quantile densify/prune + late-stage pruning.
- `src/flux_mlp.cuh/.cu` — 4-layer plain-CUDA attribute-conditioned SH enhancement MLP (`23->128->64->32->12`, 13,804 params, zero-init head, no cuBLAS/cuDNN). Coalesced SoA activations, 2-stage backward with split-K (`kSplitK=8`) tiled shared-mem GEMM (`dW`) + warp-reduced bias grads (`db`). Statically baked into SH0/SH1 at export (zero runtime mobile cost).
- `src/exporter.hpp/.cpp` — exports standard binary little-endian `scene.ply` (auto SH3 62 props / SH1 26 props) and self-contained quantized `scene.json` (`fluxgs-native-q1`).
- `src/main.cpp` — CLI trainer & subcommand dispatcher (`extract`, `slice`, `--input`, `--output`, `--masks`, `--preset compact|balanced|quality`, `--floater-suppression`, `--distraction-robustness`, `--exposure-wb`, `--exposure-lr`, `--exposure-reg`, `--iters`, `--max-res`, `--seed`, `--log-every`, `--densify-from/until/every`, `--opacity-reset-every`, `--max-gaussians`, `--grad-thresh`, `--dense`, `--mc-iter`, `--mc-samples`, `--flux-views`, `--loss-thresh`, `--imp-quantile`, `--prune-quantile`, `--mlp-lr`, `--no-mlp`, `--no-json`, `--quiet`, `--white-bg`), async prefetch, ETA & peak VRAM logging.
- `kaggle_runner/kernel-metadata.json`, `kaggle_runner/runner.py` — automated Kaggle build/test runner (`FLUXGS_ITERS`, `FLUXGS_CUDA_ARCH`, `FLUXGS_RELEASE_BUILD`, `FLUXGS_EXTRA_ARGS`, 30s `nvidia-smi` `gpu.log`).
- `.github/workflows/release.yml` — multi-RTX Linux release build (`nvidia/cuda:13.0.0-devel-ubuntu24.04`) with automated `ldd` gate.
- `viewer/index.html` — zero-dep single-file WebGL2 viewer for `fluxgs-native-q1` `scene.json` (drag/drop, `?scene=`, EWA cov2d, SH1, 16-bit bucket depth sort, orbit/pan/zoom).
- `README.md` — usage, CLI flags, build commands, `fluxgs-native-q1` format spec.

## `scene.json` Format (`fluxgs-native-q1`)
Outer framing matches Flux-GS WebGL `parseMobileGSFile()`: `[uint32_le json_len][UTF-8 JSON][4-byte-aligned raw binary blobs]`.
No external `tmc3`/G-PCC, no VQ/Huffman, no runtime MLP. **26.01 bytes/Gaussian**, Morton 3D Z-order sorted:
- `xyz`: `uint16[N,3]` (min/max)
- `scale`: `uint8[N,3]` (log-scale, 0.1%-99.9% percentile clamped)
- `rotation`: `uint8[N,4]` (unit quat `(w,x,y,z) * 0.5 + 0.5`)
- `opacity`: `uint8[N,1]` (sigmoid opacity)
- `sh_dc`: `uint8[N,3]` (`dc * SH_C0 + 0.5`)
- `sh_l1`: `uint8[N,9]` (channel-major R/G/B, percentile clamped, MLP-baked)

External viewer note: Also patched `D:\flux-gs-project\render_shared\main.js` (outside this repo) to recognize `"fluxgs-native-q1"`, fix `uint8`/`uint16` check order in `parseMobileGSFile()`, and skip `tmc3.wasm` wait.

## Version & Benchmark History (`db/playroom`, `1264x832`, Tesla T4)
| Ver / Commit | What Changed | Iters | Splats | Peak VRAM | Time | Speed | PSNR (final/EMA) | Outputs |
|---|---|---:|---:|---:|---:|---:|---:|---|
| v2 `6d4477c` | **Phase 1**: Vanilla 3DGS skeleton, SH3, PLY only, static `ldd` clean (3 minor warnings) | 3,000 | 646,907 | 1,218.9 MB | 02:41 | 18.7 it/s | 30.16 / 29.35 dB | `scene.ply` 153.00 MB |
| v3 `8c4399f` | **Phase 2**: MC SH3→SH1 (`-64 MB` VRAM @ 3k), 6-view alpha-guided densify/prune, 0 warnings | 4,000 | 113,636 | 378.9 MB | 03:03 | 21.8 it/s | 33.00 / 28.73 dB | `scene.ply` 11.27 MB |
| v4 `59bada4` | **Phase 3**: 4-layer CUDA SH MLP (baked @ export, `mean |delta|=0.010`), quantized `scene.json` | 4,000 | 113,301 | 456.9 MB | 05:05 | 13.1 it/s | 33.23 / 28.90 dB | `ply` 11.24 MB, `json` 2.81 MB |
| v5 `8d208e6` | **Phase 4**: SoA split-K GEMM MLP bwd (2.9x faster MLP steps), async pinned H2D stream, ETA, CI workflow, README | 4,000 | 113,764 | 562.9 MB | 03:13 | 23.6 it/s | 33.19 / 28.75 dB | `ply` 11.28 MB, `json` 2.82 MB |
| `e2fea40` | Added zero-dep `viewer/index.html` | — | — | — | — | — | — | — |
| v6 `32dc725` | Added `--dense` flag + `gpu.log` monitor. Run: `--dense 0.003 --densify-every 250 --imp-quantile 0.35 --mc-iter 7000` (`-280 MB` VRAM @ 7k, GPU0 99–100%) | 15,000 | 613,932 | 1,968.9 MB | 26:54 | 9.4 it/s | 32.28 / **32.91 dB** (peak 35.35) | `ply` 60.89 MB, `json` 15.22 MB |
| `b45db5a` | Fixed `Uint16Array` odd-header alignment in `viewer/index.html` using `arrayBuffer.slice()` | — | — | — | — | — | — | — |
| v9 `dec4e20` | **Spirula Phase A**: `--preset`, `--masks`, `--floater-suppression`, `--distraction-robustness`, `fluxgs slice` (6-cam tilted-cube rig + masks). All 4 smoke tests passed (`masks=10/225`, `slice` 6× `128x128`) | 600 | 37,005 | 304.9 MB | 00:22 | 26.8 it/s | 20.14 / 21.54 dB (mild: 20.20 / 21.52) | `ply` 8.75 MB |
| v11 `3e61d22` | **Spirula Phase B**: static `libjpeg-turbo 3.0.4` (`ExternalProject_Add`) + `--exposure-wb` (`scale=[0.989,1.021] bias=[-0.050,0.051]`, L1 `0.0731→0.0714`) | 600 | 37,005 | 318.9 MB | 00:24 | 25.3 it/s | 20.25 / 21.48 dB (base: 20.07 / 21.45) | `ply` 8.75 MB |
| v14 `a5caa58` | **Spirula Phase C**: `fluxgs extract --adaptive` (piped `ffmpeg` + Laplacian sharpness + MAD dup skip). Fixed POSIX `popen("r")`. Sharp vs blur: `10609.1` vs `45.6` (`selected=5327.3 vs skipped=234.3`, 4/60 saved) | — | — | — | — | — | — | 4 PNGs (`320x240`) |
| v15 `a5caa58` | Re-verified Phase C on Kaggle T4 (0 warnings in `fluxgs`, `ldd` clean); noticed early `--motion-flush` grabbed blurred frames (`20`, `52`) on abrupt synthetic checkerboard shifts | — | — | — | — | — | — | 4 PNGs (`320x240`) |
| v16 `777acf7` | **Phase C tune**: Gated `--adaptive` early motion flush on candidate sharpness (`>= 0.35 * avg_saved_sharp`). Eliminated bogus blurred early flush (`20`); synthetic `shift=35/70` on 16px checkerboard correctly deduped `30`/`50`; `saved=2` (`10`, tail `51`), `ldd` clean | — | — | — | — | — | — | 2 PNGs (`320x240`) |

All builds v2–v16: **0 errors** (0 warnings in `fluxgs` sources; v11+ has 1 benign upstream warning in `libjpeg-turbo`'s `jchuff.c`). `ldd` verified clean every time: only `libm.so.6`, `libc.so.6`, `ld-linux-x86-64.so.2`.

## Current Status
- Core Flux-GS (Phases 1–4) + Spirula-inspired pipeline upgrades (Phases A, B, C + v16 flush tuning) are complete, verified on T4, and pushed to `origin/dev` (`777acf7`).
- Full feature & parameter reference added in `features.md`.
- Binary size: ~`4.6 MB` static Linux x86_64 (`libcuda.so.1` loaded dynamically at runtime; `ffmpeg`/`ffprobe` only needed when invoking `fluxgs extract`).
- Quality/size tradeoff confirmed: v3/v5 (`113k` splats, `2.8 MB` json) are ultra-compact; v6 (`614k` splats, `15.2 MB` json, `32.91 dB` EMA PSNR) is much sharper. Presets: `--preset compact | balanced | quality`.

## Optional Next Steps
- Merge `dev` → `main` and tag `v0.1.0` to trigger `.github/workflows/release.yml` multi-RTX binary.
- Run end-to-end 360° video test (`fluxgs extract --adaptive` → masking → `fluxgs slice` → SfM → `fluxgs --masks --floater-suppression mild --distraction-robustness mild --exposure-wb`).
- Test full 15k/30k-iter benchmark comparing `--preset balanced` and `--preset quality` on another COLMAP scene.


## Planned Feature Roadmap (From `spirula-studio` + `notebook.py` Review)
Status: **Planning stage only (no code written yet).**
Reviewed `harry7557558/spirula-studio` and user's Marimo notebook (`d:\Downloads\notebook.py`, Insta360 360° video → 3DGS on RTX PRO 6000).
- **Used from Spirula in `notebook.py`**: `sam devices`, `sam extract -s 30 --adaptive --sync --lut auto`, `sfm auto --data-type video`, `train 3dgs --floater-suppression mild --distraction-robustness mild`.
- **Bypassed in `notebook.py`**: AI masking (used PyTorch Grounding DINO + SAM 2.1 instead) and equirectangular→cubemap slicing (used custom PyTorch tilted-cube `cam0..cam5`, 100° FOV).
- **Approved to add to `fluxgs-native`** (all feasible while keeping static Linux x86_64 binary):
  - **Phase A (zero new deps)**:
    1. `--masks <dir>` support (grayscale keep/ignore masks in `colmap_reader.cpp` + `rasterizer.cu` L1/SSIM loss & grads, supports `cam0..cam5`).
    2. `--floater-suppression` (`none|mild|strong`) & `--distraction-robustness` (`none|mild|strong`) via opacity/scale reg, tighter low-alpha pruning, and robust pixel loss.
    3. `--preset compact|balanced|quality` (explicit flags still override).
    4. `fluxgs slice` (equirectangular → 6-camera tilted-cube rig `cam0..cam5`, 100° FOV, slices aligned `masks_equirect/` if present).
  - **Phase B**:
    5. Per-view exposure / white-balance correction (small learnable affine color transform per camera, identity-regularized).
    6. Statically linked `libjpeg-turbo` (`libturbojpeg.a`) for fast preload on 1,000+ view datasets.
  - **Phase C**:
    7. `fluxgs extract --adaptive` (adaptive sharpness-based frame selection). **Open decision**: Option A (static `libav*` — strictly zero runtime deps, larger binary) vs Option B (pipe raw frames from system `ffmpeg` — lean binary, fast build).
- **Explicitly skipped (keep external)**: bundled AI masking (Grounding DINO / SAM 2.1 / GGML), full custom SfM (`sparse/0`), desktop GUI, mesh extraction.
