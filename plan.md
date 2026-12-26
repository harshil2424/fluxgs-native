# Plan: Direct CUDA Port of Spirula SfM into `fluxgs-native`

> Supersedes the earlier Vulkan-only `fluxgs-sfm` plan. Detailed implementation checklist and live progress live in [sfm_progress.md](file:///d:/fluxgs-native/sfm_progress.md).

## 1. Goal & Hard Constraints

- Port `harry7557558/spirula-studio`'s self-contained SfM module (`src/sfm/`, pinned commit `a0bbf346f879f51718ec4958deb63f86d9472077`) from **Vulkan + Slang** to **pure C++20 + CUDA 13.0**.
- Unblocks environments where Vulkan is unavailable (e.g., gVisor / MoLab RTX PRO 6000) and keeps `fluxgs` as a single static Linux x86_64 binary (`libcuda.so.1`, `libc.so.6`, `libm.so.6`, `ld-linux-x86-64.so.2`).
- **Training code stays untouched**: do not edit `src/rasterizer.*`, `src/flux_ops.*`, `src/flux_mlp.*`, `src/gaussians.cuh`, `src/colmap_reader.*`, `src/exporter.*`, `src/pano_slice.*`, `src/video_extract.*`, `src/main.cpp` (without asking first), or `kaggle_runner/runner.py`.
- **Parity oracle**: dedicated private Kaggle notebook `harshilpatel2424/fluxgs-sfm-parity` using prebuilt `/kaggle/input/notebooks/harshilpatel2424/colamap-caspar/spirula_vulkan_t4.tar.gz` with headless NVIDIA Vulkan ICD on Tesla T4.

## 2. Isolation Layout

- Git branch: `sfm-cuda` (off `dev` `777acf7`)
- Read-only upstream clone: `D:\_ref\spirula-studio` (outside repo)
- Ported SfM host code: `src/sfm/` (Phase 1+)
- CUDA backend shim & kernels: `src/sfm/cuda/` (replacing `src/sfm/vk/` and `.slang` shaders)
- Minimal upstream shims: `src/sfm/compat/`
- Optional CMake gate: `-DFLUXGS_BUILD_SFM=OFF` (default `OFF` during bring-up)
- Separate Kaggle runner: `kaggle_runner/sfm_parity/`

## 3. Phases

1. **Phase 0**: Branch + clone + audit + Kaggle Vulkan baseline (`playroom` 25 views).
2. **Phase 1**: Vendor host C++ `src/sfm/` + `compat/` + stub `CudaContext` + `src/sfm/CMakeLists.txt`.
3. **Phase 2**: Implement `CudaContext.cuh/.cu` + `common_*.cuh`.
4. **Phase 3**: Port `sift.slang` (568 lines, 8 kernels) → `sift_kernels.cu` + parity vs Vulkan `extract`.
5. **Phase 4**: Port `bruteforce.slang` (214 lines, 4 kernels, native `__dp4a`) → `match_kernels.cu` + parity vs Vulkan `match`.
6. **Phase 5**: Port `ba/{ba,cg,cholesky,prior}.slang` (1,949 lines) → `ba_*.cu` (`float`/`double` × `trivial`/`huber`/`cauchy`) + parity vs Vulkan `map` (25 & 225 views).
7. **Phase 6**: Port `global_position.slang` (295 lines, optional) + ask user before adding `fluxgs sfm` hook in `src/main.cpp` + end-to-end `sfm` → `train` check.
