# Third-Party Notices

This repository is licensed under the **GNU General Public License v3.0 (GPL-3.0)** (see [LICENSE](LICENSE)).

## Upstream Attribution

### `spirula-studio` (GPL-3.0)
- **Scope:** `src/sfm/` (host C++ SfM pipeline, feature extraction/matching orchestration, geometry, mapping, bundle adjustment, and minimal compatibility shims under `src/sfm/compat/`), plus the native CUDA kernel ports in `src/sfm/cuda/` adapted from upstream `.slang` shaders.
- **Original project:** `harry7557558/spirula-studio` (pinned commit `a0bbf346f879f51718ec4958deb63f86d9472077`).
- **Modifications:** Replaced the Vulkan + Slang runtime with a pure-CUDA backend (`src/sfm/cuda/`), added batched `match_rows` launches, vectorized descriptor loads, shared-memory norm caching, and integrated `fluxgs sfm` into the single `fluxgs` binary.

## Vendored & Optional Libraries

| Library | Location | License |
| :--- | :--- | :--- |
| **stb_image** (`v2.34` / `v2.30`) | `third_party/stb_image.h`, `src/sfm/compat/external/stb_image.h` | Public Domain / MIT |
| **stb_image_write** | `src/sfm/compat/external/stb_image_write.h` | Public Domain / MIT |
| **miniz** | `src/sfm/compat/external/miniz.{c,h}` | MIT |
| **nlohmann/json** | `third_party/json.hpp` | MIT |
| **GLM** | `third_party/glm/` | MIT / The Happy Bunny License |
| **libjpeg-turbo** *(optional build-time static dep via CMake `ExternalProject_Add`)* | Fetched at configure time when `-DFLUXGS_ENABLE_TURBOJPEG=ON` | BSD-3-Clause / IJG / zlib |

All original copyright notices remain in their respective source files and headers.
