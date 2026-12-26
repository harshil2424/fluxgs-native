# fluxgs-native — CUDA SfM Port Progress Log

Dedicated tracking document for porting `spirula-studio`'s Vulkan + Slang SfM (`src/sfm/`) to pure C++20 + CUDA inside `fluxgs-native`.

> **Isolation Rule (Hard Constraint):**
> Do **not** modify any existing `fluxgs-native` training files (`src/rasterizer.*`, `src/flux_ops.*`, `src/flux_mlp.*`, `src/gaussians.cuh`, `src/colmap_reader.*`, `src/exporter.*`, `src/pano_slice.*`, `src/video_extract.*`, `src/main.cpp` training path, `kaggle_runner/runner.py`) without explicitly asking first.

---

## Where Everything Lives

| Purpose | Path / Identifier | Notes |
| --- | --- | --- |
| Working branch | `sfm-cuda` (in `d:\fluxgs-native`) | Branched off `dev` at `777acf7`. `dev` remains intact. |
| Read-only upstream reference | `D:\_ref\spirula-studio` | Shallow clone pinned at `a0bbf346f879f51718ec4958deb63f86d9472077` (`a0bbf34`). Outside repo so no stray files can be committed. |
| Ported host SfM *(Phase 1+)* | `d:\fluxgs-native\src\sfm\` | Not yet copied. Will hold `core/`, `feature/`, `geometry/`, `optim/`, `map/`, `ba/`, `Pipeline.*`, `SfmConfig.*`. |
| CUDA backend shim *(Phase 2+)* | `d:\fluxgs-native\src\sfm\cuda\` | Replaces `src/sfm/vk/` (`VkContext.h` + `EmbeddedSpirv.h`). |
| Upstream compat shims *(Phase 1+)* | `d:\fluxgs-native\src\sfm\compat\` | Minimal subset outside `src/sfm/` required by `cmake/SsSfm.cmake`. |
| Kaggle parity notebook | `harshilpatel2424/fluxgs-sfm-parity` | Private script kernel (`kaggle_runner/sfm_parity/`). Separate from `harshilpatel2424/fluxgs-native`. |
| Kaggle reference binary input | `harshilpatel2424/spirula-vulkan-ref` | Private dataset uploaded from `D:\Downloads\spirula_vulkan_t4.tar.gz` (`67.8 MB`, real binary; `colamap-caspar`'s copy was an empty 881 B placeholder). |
| Kaggle dataset input | `mojahidmahin/tandt-db` | Mounts `db/playroom` (225 views). |
| Kaggle log-box dataset | `harshilpatel2424/fluxgs-sfm-logs` | Private dataset where Colab/Kaggle interactive runs upload logs; pulled locally via `kaggle datasets download`. |
| Kaggle SfM source dataset | `harshilpatel2424/fluxgs-sfm-src` | Private dataset holding `src/sfm/` tarball (`1.51 MB`) for builds without pushing GPLv3 code to public `origin`. |
| Local parity script | `d:\fluxgs-native\kaggle_runner\sfm_parity\parity_runner.py` | Installs Vulkan ICD, extracts `spirula_vulkan_t4.tar.gz`, runs baseline/parity. |
| Local comparison script | `d:\fluxgs-native\kaggle_runner\sfm_parity\compare_sfm.py` | Reads COLMAP `images.bin` / `points3D.bin` and reports parity JSON. |
| Local downloaded logs | `d:\fluxgs-native\kaggle_logs\sfm_v<N>\` | Gitignored. Stores `ref_vk_summary.json`, `spirula_vk_auto.log`, `gpu.log`, `build.log`, `parity.json`. |
| Main plan doc | `d:\fluxgs-native\plan.md` | Updated to reflect direct CUDA port (supersedes old Vulkan-only plan). |

---

## Decisions Locked (Phase 0)

- **Approach**: Direct port (reusing host C++ SfM nearly verbatim; hand-porting Slang kernels to native `.cu` — no `slangc` dependency).
- **Project folder**: Stay in `d:\fluxgs-native` on branch `sfm-cuda` with optional CMake flag `-DFLUXGS_BUILD_SFM=OFF` during bring-up.
- **v1 scope**: `extract` (SIFT) + `match` (brute-force `__dp4a`) + `map` (incremental & bottom-up) + BA (`float`/`double` × `trivial`/`huber`/`cauchy`). Defer `global_position.slang` (`--mapper global`) to Phase 6.
- **Git push target**: Keep `sfm-cuda` local until ready; `origin` (`harshil2424/fluxgs-native`) is public.
- **AI/learned matchers**: Disabled (`SS_HAVE_ALIKED=0 SS_HAVE_LOMA=0 SS_HAVE_FLEXGLUE=0`).

---

## Upstream `src/sfm/` Audit (`spirula-studio` @ `a0bbf34`)

### Folder Sizes
| Folder | Files | Size (KB) | Port Action |
| --- | ---: | ---: | --- |
| `shaders/` | 13 | 170.1 | Hand-port to native `.cu`/`.cuh` (`df.slang` skipped) |
| `vk/` | 2 | 58.7 | Replace with `src/sfm/cuda/CudaContext.cuh/.cu` |
| `ba/` | 12 | 322.1 | Reuse host C++; swap `Solver.h` include to `CudaContext` |
| `core/` | 50 | 612.0 | Reuse host C++ |
| `feature/` | 13 | 164.6 | Reuse host C++; swap `Sift.h`/`Matcher.h` include to `CudaContext` |
| `geometry/` | 13 | 141.2 | Reuse host C++ verbatim |
| `map/` | 34 | 1,000.9 | Reuse host C++; swap `Atoms.h`/`Mapper.h`/`GlobalPositionGpu.cpp` include |
| `optim/` | 1 | 8.0 | Reuse host C++ verbatim |
| `slam/` | 16 | 316.9 | Only `Trajectory.h` & `TrackRig.h` referenced outside `slam/` — audit in Phase 1 |
| `tests/` | 59 | 1,109.4 | Exclude from `fluxgs`; build selected tests under `-DFLUXGS_SFM_TESTS=ON` |

### Slang Shader LOC (Total: 3,931 lines)
| Shader | Lines | KB | CUDA Target |
| --- | ---: | ---: | --- |
| `sift/sift.slang` | 568 | 26.3 | `src/sfm/cuda/sift_kernels.cu` (8 kernels) |
| `match/bruteforce.slang` | 214 | 10.3 | `src/sfm/cuda/match_kernels.cu` (4 kernels, native `__dp4a`) |
| `position/global_position.slang` | 295 | 11.9 | `src/sfm/cuda/global_position_kernels.cu` (Phase 6, 7 kernels) |
| `ba/ba.slang` | 886 | 41.3 | `src/sfm/cuda/ba_eval.cu` + `ba_schur.cu` |
| `ba/cg.slang` | 760 | 32.9 | `src/sfm/cuda/ba_cg.cu` |
| `ba/cholesky.slang` | 233 | 9.0 | `src/sfm/cuda/ba_chol.cu` |
| `ba/prior.slang` | 70 | 3.0 | `src/sfm/cuda/ba_schur.cu` |
| `common/camera.slang` | 307 | 12.8 | `src/sfm/cuda/common_camera.cuh` |
| `common/dmath.slang` | 112 | 4.2 | `src/sfm/cuda/common_real.cuh` |
| `common/linalg.slang` | 66 | 2.9 | `src/sfm/cuda/common_linalg.cuh` |
| `common/loss.slang` | 55 | 1.8 | `src/sfm/cuda/common_loss.cuh` |
| `common/real.slang` | 119 | 4.8 | `src/sfm/cuda/common_real.cuh` |
| `common/df.slang` | 246 | 9.0 | *Skipped* (upstream defaults to `float;double` only) |

### Files Touching `VkContext.h` / `EmbeddedSpirv.h`
- **Both `VkContext.h` + `EmbeddedSpirv.h` (4 files):** `ba/Solver.h`, `feature/Matcher.h`, `feature/Sift.h`, `map/GlobalPositionGpu.cpp`
- **`VkContext.h` only (3 files):** `map/Atoms.h`, `map/Mapper.h`, `SfmConfig.cpp`
- **External includes outside `src/sfm/` (30 headers):**
  - `core/`: `AtomicFile.h`, `BufferedFile.h`, `ColmapBinaryExtent.h`, `ColorSpace.h`, `CrashNotes.h`, `Env.h`, `FileLock.h`, `GraphCut.h`, `HardwareThreads.h`, `HostMemory.h`, `ImageFile.h`, `ImageOrient.h`, `KandaoBox.h`, `MappedFile.h`, `RelativePath.h`, `SceneAlign.h`, `SourcePath.h`, `SubmitBudget.h`, `VulkanDeviceSelection.h`, `VulkanMemoryBudget.h`
  - `data/`: `ImageColors.h`, `ImageDiscovery.h`, `Yaml.h`
  - `external/`: `stb_image.h`, `stb_image_write.h`
  - `i18n/`: `Message.h`, `TimeFormat.h`, `catalog/Sfm.h`, `catalog/SfmFields.h`, `catalog/SfmOptions.h`
  - Optional AI headers (`aliked/`, `flexglue/`, `loma/`) disabled via `SS_HAVE_*=0`.

---

## Phase Checklist & Log

- [x] **Phase 0**: Branch `sfm-cuda`, clone `D:\_ref\spirula-studio`, audit `src/sfm/`, create `fluxgs-sfm-parity` notebook, run Vulkan baseline on T4 (`sfm_v12` **PASSED**)
- [x] **Phase 1**: Vendor host C++ `src/sfm/` + `compat/` + stub `CudaContext` + `src/sfm/CMakeLists.txt` (`sfm_v15c` **PASSED** — `43/43` 0 warnings/0 errors, `ldd` clean, 4/4 CPU tests pass)
- [x] **Phase 2**: Implement `CudaContext` + `common_*.cuh` (`sfm_v16` **PASSED** — `47/47` 0 warnings/0 errors, `atomicAccum f64` err `0.000e+00`, `Dual<double>` OpenCV res_err `0.000e+00`)
- [x] **Phase 3**: Port `sift_kernels.cu` + parity vs `spirula_vulkan` `extract` (`sfm_v17b` **PASSED** — `79,571` vs `79,572` features, 24/25 images exact, `3.736s` vs `3.752s`!)
- [x] **Phase 4**: Port `match_kernels.cu` + parity vs `spirula_vulkan` `match` (`sfm_v18b` **PASSED** — `42,859` vs `42,763` putative matches, `0.501s`, `2637/2637` exact self-match diagonal!)
- [x] **Phase 5**: Port `ba_*.cu` + parity vs `spirula_vulkan` `map` (`sfm_v22b` **BIT-EXACT 100% PARITY — `25/25`, `10,098` pts, `29,034/42,763` inliers, `27,587` obs, `0.290/0.201 px`, `7.632s` vs `25.173s` Vulkan = `3.30× faster`!**)
- [x] **Phase 6 (benchmark)**: Full 225-view `db/playroom` Vulkan vs CUDA head-to-head (`sfm_v23_225v` **PASSED** — `225/225` registered, `73,555` vs `73,572` pts, `0.480/0.355 px` exact, `66.12s` vs `77.98s` = **`1.18× faster overall`**, `5.54×` faster extract, `1.89×` faster BA/map)
- [ ] **Phase 6b (optional)**: Wire `fluxgs sfm` into `src/main.cpp` + root `CMakeLists.txt` (behind `-DFLUXGS_BUILD_SFM=OFF` default — ask before editing)

---

## Optional Future Add-Ons (Not Required for v1)

- **`global_position.slang` (`--mapper global`)**: `src/sfm/shaders/position/global_position.slang` (`295` lines, 7 kernels: `gp_linearize`, `gp_nodes`, `gp_points`, `gp_scale_update`, `gp_vector`, `gp_reduce`, `gp_cg_scalar`).
  - **What it does**: Experimental GPU global positioning initialization (similar to GLOMAP) that solves camera positions simultaneously before Bundle Adjustment.
  - **Why deferred**: Does **not** improve final splat quality (both mappers feed the same BA/assembly stages), skips planar/panoramic geometries, and is **not** used in `D:\Downloads\notebook.py` (`spirula sfm auto ... --data-type video`). Can be ported later (~15–20 min) if `--mapper global` is ever needed on huge unordered photo sets.

---

## Benchmark & Parity Runs

| Run | Phase / Commit | Dataset | Backend | Registered | Points3D | Mean Err (px) | Time | Peak VRAM | Notes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `sfm_v12` | Phase 0 baseline | `playroom` (25) | Spirula Vulkan T4 | `25/25` | `10,098` | `0.290` (med `0.201`) | `25.17s` (`ext 3.75s / mat 6.54s / map 14.88s`) | `324.0 MB` | `79,572` feats, `194/298` pairs, `29,034/42,763` inliers, focal `1048 px`, `27,587` obs |
| `sfm_v15c` | Phase 1 host build | CPU unit tests | CUDA 13.0 stub (`sm_75`) | — | — | — | `173.99s` build | — | `43/43` **0 errors / 0 warnings**, `ldd` clean (`libm`, `libc`, `ld-linux`), `essential`/`ransac`/`geometry`/`ba_cpu` **PASS** (`cholesky` rc=2 waiting for Phase 5 GPU kernel) |
| `sfm_v16` | Phase 2 CUDA math | `sfm_cuda_smoke_test` + 4 CPU tests | CUDA 13.0 (`sm_75`) | — | — | — | `175.86s` build | — | `47/47` **0 errors / 0 warnings**, `ldd` clean, `caps: f64=1 f32_atom=1 f64_atom=1 i64_atom=1 dp4a=1`, `atomicAccum f64` err `0.000e+00`, `OpenCV Dual<double>` res_err `0.000e+00` (`dx_err=3.81e-7`, `dy_err=1.21e-7`) |
| `sfm_v17b` | Phase 3 GPU SIFT | `playroom` (25) `extract` | CUDA 13.0 (`sm_75`) | — | — | — | **`3.736s`** (vs `3.752s` Vk) | — | **`79,571` vs `79,572` features (`-0.001%`, 24/25 images exact)**, `50/50` 0 errors / 0 warnings, `ldd` clean |
| `sfm_v18b` | Phase 4 GPU Match | `playroom` (25) `match` | CUDA 13.0 (`sm_75`) | — | — | — | **`0.501s`** (`300` pairs) | — | **`42,859` vs `42,763` putative matches**, `2637/2637` exact self-match diagonal (16 dup-descriptor ties skipped by ratio test), `ext` warm `0.982s`, 0 errors / 0 warnings, `ldd` clean |
| `sfm_v19d` | Phase 5 GPU BA + full `auto` | `playroom` (25) `auto` | CUDA 13.0 (`sm_75`) | `19/25` | `5,340` | **`0.290`** (med **`0.199`**) | **`6.914s`** (`ext 0.58s / mat 5.22s / map 1.12s`) | — | **9/9 tests PASS** (incl. `sfm_cholesky_test`), **3.64× faster than Vulkan (`25.17s`)**, `42,764` vs `42,763` putative matches, bisecting `118/298` vs `194/298` kept pairs |
| `sfm_v22b` | **Phase 5 EXACT PARITY** | `playroom` (25) `auto` | CUDA 13.0 (`sm_75`) | **`25/25`** | **`10,098`** | **`0.290`** (med **`0.201`**) | **`7.632s`** (`ext 0.62s / mat 5.14s / map 1.87s`) | — | **EXACT PARITY WITH VULKAN (`0` diff on pairs `194/298`, inliers `29,034/42,763`, obs `27,587`, pp `626.3,413.1`, scale `0.4573`, BA cost `2.376e+03`)**, **3.30× faster**, `9/9` PASS, `0` errors/`0` warnings, `ldd` clean! Fixed persistent 64 MB pinned `stagingDl_` |
| `sfm_v23_225v` | Full 225v ref | `playroom` (225) `auto` | Spirula Vulkan T4 | `225/225` | `73,572` | `0.480` (med `0.355`) | `77.98s` (`ext 21.68s / mat 31.76s / map 24.54s`) | `675.0 MB` | Output `/kaggle/working/out_vulkan_225/`, `3,871/4,497` pairs, `552,865/748,426` inliers, `292,483` obs, BA cost `5.965e+04`, scale `0.4459` |
| `sfm_v23_225v` | **Full 225v CUDA** | `playroom` (225) `auto` | CUDA 13.0 (`sm_75`) | **`225/225`** | **`73,555`** | **`0.480`** (med **`0.355`**) | **`66.12s`** (`ext 3.91s / mat 49.22s / map 12.99s`) | `763.0 MB` | Output `/kaggle/working/out_cuda_225/`, **`3,871/4,497` pairs (0 diff)**, `552,845/748,422` inliers, `292,442` obs, BA cost **`5.965e+04`**, scale **`0.4459`**, **`1.18× faster overall`** (`5.54×` extract, `1.89×` map/BA) |
| `sfm_v24_opt` | **Full 225v CUDA (opt match)** | `playroom` (225) `auto` | CUDA 13.0 (`sm_75`) | **`225/225`** | **`73,555`** | **`0.480`** (med **`0.355`**) | **`69.14s` cold** (`ext 24.87s / mat 31.75s / map 12.52s`) | `765.0 MB` | Output `/kaggle/working/out_cuda_225_opt/`, logs in `d:\fluxgs-native\kaggle_logs\sfm_v24_opt\`. **Batched `match_rows` + compact `MatchArgs` + `sNorm` + `uint4` loads**: `pair selection` **`19.834s -> 1.439s` (13.78× faster, 1.82× faster than Vulkan `2.625s`)**, `Matching` **`49.215s -> 31.753s` (1.55× faster, beats Vulkan `31.761s`)**, `Mapping` **`12.517s` (1.96× faster than Vulkan `24.543s`)**. 0 diff vs `v23` (`3,871/4,497` pairs, `552,845/748,422` inliers, `292,442` obs, BA cost `5.965e+04`, scale `0.4459`, pp `629.7,410.2`). Cold cache matches Vulkan's cold run (`77.98s`); warm-cache total equivalent ~`48.18s` (**1.62× faster than Vulkan**). |
