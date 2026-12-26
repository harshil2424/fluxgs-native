#!/usr/bin/env python3
"""Kaggle T4 runner for Spirula Vulkan SfM baseline & CUDA side-by-side parity.

Modes (env SFM_MODE):
  baseline  (Phase 0 default): install Vulkan ICD, extract spirula_vulkan_t4.tar.gz,
                               run stage-by-stage SfM on playroom subset, record timings/VRAM.
  parity    (Phases 1-6):      also build fluxgs (-DFLUXGS_BUILD_SFM=ON) and compare.
"""

import json
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

WORK_DIR = Path(
    "/kaggle/working" if Path("/kaggle/working").is_dir() else "/content/sfm_work"
)
INPUT_ROOT = Path("/kaggle/input")
VK_ICD_PATH = Path("/etc/vulkan/icd.d/nvidia_icd.json")
VK_ENV = {"VK_DRIVER_FILES": str(VK_ICD_PATH)}
SPIRULA_TAR_DEFAULT = INPUT_ROOT / "notebooks" / "harshilpatel2424" / "colamap-caspar" / "spirula_vulkan_t4.tar.gz"
SPIRULA_BIN = WORK_DIR / "spirula_vulkan" / "spirula"
SCENE_SUBPATH = os.environ.get("SFM_SCENE_SUBPATH", "db/playroom")
SUBSET_COUNT = int(os.environ.get("SFM_SUBSET", "25"))
SFM_MODE = os.environ.get("SFM_MODE", "cuda_225_final")

WORK_DIR.mkdir(parents=True, exist_ok=True)
REF_DIR = WORK_DIR / "ref_vk"
SUBSET_DIR = WORK_DIR / f"playroom_{SUBSET_COUNT}"
GPU_LOG = WORK_DIR / "gpu.log"
SUMMARY_JSON = WORK_DIR / "ref_vk_summary.json"


def run_cmd(cmd, cwd=None, env_extra=None, log_path=None, check=True):
    print(f"\n>>> $ {cmd}", flush=True)
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    proc = subprocess.Popen(
        cmd,
        shell=True,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    lf = open(log_path, "w", encoding="utf-8", errors="replace") if log_path else None
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if lf:
                lf.write(line)
        rc = proc.wait()
    finally:
        if lf:
            lf.close()
    if check and rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {cmd}")
    return rc


class GpuMonitor:
    def __init__(self, log_path: Path, interval_sec: float = 1.0):
        self.log_path = log_path
        self.interval_sec = interval_sec
        self.stop_event = threading.Event()
        self.peak_mem_mb = 0.0
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self) -> float:
        self.stop_event.set()
        self.thread.join(timeout=5.0)
        return self.peak_mem_mb

    def _run(self):
        with open(self.log_path, "a", encoding="utf-8") as f:
            while not self.stop_event.is_set():
                try:
                    out = subprocess.check_output(
                        [
                            "nvidia-smi",
                            "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                            "--format=csv,noheader,nounits",
                        ],
                        text=True,
                        stderr=subprocess.DEVNULL,
                    ).strip()
                    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
                    for line in out.splitlines():
                        f.write(f"{ts},{line}\n")
                        parts = [p.strip() for p in line.split(",")]
                        if len(parts) >= 3 and parts[0] == "0":
                            try:
                                mem = float(parts[2])
                                if mem > self.peak_mem_mb:
                                    self.peak_mem_mb = mem
                            except ValueError:
                                pass
                    f.flush()
                except Exception:
                    pass
                self.stop_event.wait(self.interval_sec)


def read_colmap_counts(sparse_dir: Path) -> dict:
    info = {"exists": False, "cameras": 0, "images": 0, "points3d": 0}
    cam_f = sparse_dir / "cameras.bin"
    img_f = sparse_dir / "images.bin"
    pts_f = sparse_dir / "points3D.bin"
    if not (cam_f.is_file() and img_f.is_file() and pts_f.is_file()):
        return info
    info["exists"] = True
    with open(cam_f, "rb") as f:
        info["cameras"] = struct.unpack("<Q", f.read(8))[0]
    with open(img_f, "rb") as f:
        info["images"] = struct.unpack("<Q", f.read(8))[0]
    with open(pts_f, "rb") as f:
        info["points3d"] = struct.unpack("<Q", f.read(8))[0]
    return info


def find_tarball() -> Path:
    # Prefer non-empty spirula_vulkan_t4.tar.gz (>1 MB) or unpacked spirula binary.
    candidates = []
    col_path = globals().get("harshilpatel2424_colamap_caspar_path")
    if col_path:
        candidates.extend(Path(col_path).rglob("spirula_vulkan_t4.tar.gz"))
    candidates.extend(INPUT_ROOT.rglob("spirula_vulkan_t4.tar.gz"))
    real = [p for p in candidates if p.is_file() and p.stat().st_size > 1_000_000]
    if real:
        # Sort largest first to avoid any empty placeholder tarball.
        real.sort(key=lambda p: p.stat().st_size, reverse=True)
        return real[0]
    raise FileNotFoundError(
        f"No valid (>1MB) spirula_vulkan_t4.tar.gz found under {INPUT_ROOT}"
    )


def find_scene_images(preferred_subpath: str) -> Path:
    roots = []
    ds_path = globals().get("mojahidmahin_tandt_db_path")
    if ds_path:
        roots.append(Path(ds_path))
    roots.append(INPUT_ROOT)
    for r in roots:
        candidates = [
            r / preferred_subpath / "images",
            *r.glob(f"*/{preferred_subpath}/images"),
            *r.glob(f"*/*/{preferred_subpath}/images"),
            *r.glob(f"*/*/*/{preferred_subpath}/images"),
        ]
        for c in candidates:
            if c.is_dir() and any(c.iterdir()):
                return c
    raise FileNotFoundError(f"Could not find {preferred_subpath}/images under {roots}")


def setup_vulkan():
    print("\n=== Setting up headless NVIDIA Vulkan ===", flush=True)
    run_cmd("apt-get update -y -qq", check=True)
    run_cmd(
        "apt-get install -y --no-install-recommends "
        "libvulkan-dev libvulkan1 vulkan-tools libegl1 libglvnd0 "
        "git cmake ninja-build build-essential libomp-dev libgomp1 ffmpeg curl",
        check=True,
    )
    VK_ICD_PATH.parent.mkdir(parents=True, exist_ok=True)
    VK_ICD_PATH.write_text(
        "{\n"
        '    "file_format_version" : "1.0.0",\n'
        '    "ICD": {\n'
        '        "library_path": "libEGL_nvidia.so.0",\n'
        '        "api_version" : "1.3.280"\n'
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    run_cmd(
        'vulkaninfo --summary | grep -E "deviceName|deviceType|driverInfo"',
        env_extra=VK_ENV,
        check=True,
    )


def setup_spirula():
    global SPIRULA_BIN
    print("\n=== Locating Spirula Vulkan Reference Binary ===", flush=True)
    run_cmd('find /kaggle/input/datasets/harshilpatel2424 -maxdepth 4 -ls', check=False)
    extract_dir = WORK_DIR / "spirula_ref"
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)

    # Case 1: Kaggle auto-extracted the uploaded .tar.gz into /kaggle/input/datasets/.../spirula
    unpacked = [
        p for p in INPUT_ROOT.rglob("spirula")
        if p.is_file() and p.stat().st_size > 1_000_000
    ]
    if unpacked:
        unpacked.sort(key=lambda p: p.stat().st_size, reverse=True)
        src_bin = unpacked[0]
        dst_bin = extract_dir / "spirula"
        print(f"Found unpacked Spirula binary: {src_bin} ({src_bin.stat().st_size} bytes)", flush=True)
        shutil.copy2(src_bin, dst_bin)
        SPIRULA_BIN = dst_bin
    else:
        # Case 2: Non-empty spirula_vulkan_t4.tar.gz tarball (>1 MB)
        tar_path = find_tarball()
        print(f"Found tarball: {tar_path} ({tar_path.stat().st_size} bytes)", flush=True)
        run_cmd(f'tar -tzf "{tar_path}" | head -n 30', check=False)
        run_cmd(f'tar -xzf "{tar_path}" -C "{extract_dir}"', check=True)
        run_cmd(f'find "{extract_dir}" -maxdepth 3 -ls', check=False)
        found = None
        for name in ("spirula", "spirula-sfm"):
            hits = [p for p in extract_dir.rglob(name) if p.is_file()]
            if hits:
                found = hits[0]
                break
        if found is None:
            raise FileNotFoundError(f"Could not find spirula binary inside {extract_dir}")
        SPIRULA_BIN = found

    print(f"Using Spirula binary: {SPIRULA_BIN}", flush=True)
    run_cmd(f'chmod +x "{SPIRULA_BIN}"', check=True)
    run_cmd(f'"{SPIRULA_BIN}" sfm --help | head -n 40', env_extra=VK_ENV, check=False)


def prepare_subset(src_images: Path, dst_root: Path, count: int) -> int:
    if dst_root.exists():
        shutil.rmtree(dst_root)
    dst_images = dst_root / "images"
    dst_images.mkdir(parents=True, exist_ok=True)
    exts = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
    all_imgs = sorted(p for p in src_images.iterdir() if p.is_file() and p.suffix in exts)
    selected = all_imgs if count <= 0 or count >= len(all_imgs) else all_imgs[:count]
    for p in selected:
        os.symlink(p, dst_images / p.name)
    print(
        f"Prepared subset {dst_root}: {len(selected)}/{len(all_imgs)} images "
        f"(first={selected[0].name}, last={selected[-1].name})",
        flush=True,
    )
    return len(selected)


def locate_sfm_src() -> Path:
    # Prefer kagglehub so interactive sessions always pull the newest uploaded version.
    try:
        import kagglehub  # type: ignore

        dl = Path(kagglehub.dataset_download("harshilpatel2424/fluxgs-sfm-src"))
        for cm in dl.rglob("sfm/CMakeLists.txt"):
            return cm.parent
        for tb in dl.rglob("fluxgs_sfm_src.tar.gz"):
            dst = WORK_DIR / "src_unpack"
            if dst.exists():
                shutil.rmtree(dst)
            dst.mkdir(parents=True, exist_ok=True)
            run_cmd(f'tar -xzf "{tb}" -C "{dst}"', check=True)
            return dst / "sfm"
    except Exception as e:
        print(f"kagglehub download fallback ({e})", flush=True)
    # Fallback: mounted /kaggle/input
    for cm in INPUT_ROOT.rglob("sfm/CMakeLists.txt"):
        if "fluxgs-sfm-src" in str(cm):
            return cm.parent
    for tb in INPUT_ROOT.rglob("fluxgs_sfm_src.tar.gz"):
        dst = WORK_DIR / "src_unpack"
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True, exist_ok=True)
        run_cmd(f'tar -xzf "{tb}" -C "{dst}"', check=True)
        return dst / "sfm"
    raise FileNotFoundError(f"Could not find fluxgs-sfm-src under {INPUT_ROOT}")


def run_phase1_build(summary: dict):
    print("\n=== Phase 1: Building standalone fluxgs_sfm (CUDA 13.0, sm_75) ===", flush=True)
    run_cmd("nvcc --version", check=False)
    run_cmd("cmake --version", check=False)
    run_cmd("g++ --version", check=False)

    src_sfm = locate_sfm_src()
    print(f"Found SFM source tree: {src_sfm}", flush=True)
    build_src = WORK_DIR / "src_build" / "sfm"
    build_dir = WORK_DIR / "build_sfm"
    if build_src.parent.exists():
        shutil.rmtree(build_src.parent)
    build_src.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_sfm, build_src)
    if build_dir.exists():
        shutil.rmtree(build_dir)

    t0 = time.perf_counter()
    cfg_cmd = (
        f'cmake -S "{build_src}" -B "{build_dir}" -G Ninja '
        f'-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 '
        f'-DFLUXGS_SFM_CPU_TESTS=ON'
    )
    bld_cmd = f'cmake --build "{build_dir}" -j$(nproc) -- -k 0'
    rc_cfg = run_cmd(cfg_cmd, log_path=WORK_DIR / "build.log", check=False)
    rc_bld = -1
    if rc_cfg == 0:
        # Append build output to build.log
        proc = subprocess.Popen(
            bld_cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )
        with open(WORK_DIR / "build.log", "a", encoding="utf-8", errors="replace") as lf:
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                lf.write(line)
        rc_bld = proc.wait()
    elapsed = time.perf_counter() - t0

    tests_res = {}
    for t in ("sfm_cuda_smoke_test", "sfm_essential_test", "sfm_ransac_test", "sfm_geometry_test", "sfm_ba_cpu_test", "sfm_cholesky_test"):
        exe = build_dir / t
        if exe.is_file():
            rc_t = run_cmd(f'"{exe}"', check=False)
            tests_res[t] = rc_t
        else:
            tests_res[t] = "missing"

    sample_exe = build_dir / "sfm_cholesky_test"
    if sample_exe.is_file():
        run_cmd(f'ldd "{sample_exe}"', log_path=WORK_DIR / "ldd.log", check=False)

    # Phase 3: run CUDA SIFT parity on playroom 25 views if binary built cleanly.
    sift_exe = build_dir / "sfm_sift_parity"
    if sift_exe.is_file():
        try:
            src_images = find_scene_images(SCENE_SUBPATH)
            run_cmd(
                f'"{sift_exe}" "{src_images}" {SUBSET_COUNT} 2400',
                log_path=WORK_DIR / "sift_cuda.log",
                check=False,
            )
            tests_res["sfm_sift_parity"] = 0
        except Exception as e:
            print(f"sfm_sift_parity skipped/failed: {e}", flush=True)
            tests_res["sfm_sift_parity"] = -1

    # Phase 4: run CUDA matcher parity on playroom 25 views if built cleanly.
    match_exe = build_dir / "sfm_match_parity"
    if match_exe.is_file():
        try:
            src_images = find_scene_images(SCENE_SUBPATH)
            rc_m = run_cmd(
                f'"{match_exe}" "{src_images}" {SUBSET_COUNT} 2400',
                log_path=WORK_DIR / "match_cuda.log",
                check=False,
            )
            tests_res["sfm_match_parity"] = rc_m
        except Exception as e:
            print(f"sfm_match_parity skipped/failed: {e}", flush=True)
            tests_res["sfm_match_parity"] = -1

    # Phase 5: run full end-to-end CUDA SfM auto on playroom 25 views!
    cli_exe = build_dir / "sfm_cli_main"
    if cli_exe.is_file():
        try:
            src_images = find_scene_images(SCENE_SUBPATH)
            n_imgs = prepare_subset(src_images, SUBSET_DIR, SUBSET_COUNT)
            out_cuda = WORK_DIR / "out_cuda"
            if out_cuda.exists():
                shutil.rmtree(out_cuda)
            out_cuda.mkdir(parents=True, exist_ok=True)
            t_sfm0 = time.perf_counter()
            rc_cli = run_cmd(
                f'"{cli_exe}" auto "{SUBSET_DIR / "images"}" -o "{out_cuda}"',
                log_path=WORK_DIR / "sfm_cuda_auto.log",
                check=False,
            )
            t_sfm = time.perf_counter() - t_sfm0
            sp = out_cuda / "sparse" / "0"
            if not sp.is_dir() and (out_cuda / "sparse").is_dir():
                sp = out_cuda / "sparse"
            summary["stages"]["cuda_auto"] = {
                "rc": rc_cli,
                "num_images": n_imgs,
                "elapsed_sec": round(t_sfm, 3),
                "colmap": read_colmap_counts(sp),
            }
            tests_res["sfm_cli_main"] = rc_cli

            # Bisect: run Spirula Vulkan `match` on our CUDA `features/` to isolate SIFT vs Match/Verify.
            try:
                setup_vulkan()
                setup_spirula()
                bis_dir = WORK_DIR / "bisect_cuda_feat_vk_match"
                if bis_dir.exists():
                    shutil.rmtree(bis_dir)
                bis_dir.mkdir(parents=True, exist_ok=True)
                shutil.copytree(out_cuda / "features", bis_dir / "features")
                run_cmd(
                    f'"{SPIRULA_BIN}" sfm match "{bis_dir / "features"}" -o "{bis_dir}"',
                    env_extra=VK_ENV,
                    log_path=WORK_DIR / "bisect_vk_match_on_cuda_feat.log",
                    check=False,
                )
                # Diff first feature file (ref Vulkan extract vs our CUDA extract).
                ref_ext = WORK_DIR / "ref_vk_ext"
                if ref_ext.exists():
                    shutil.rmtree(ref_ext)
                ref_ext.mkdir(parents=True, exist_ok=True)
                run_cmd(
                    f'"{SPIRULA_BIN}" sfm extract "{SUBSET_DIR / "images"}" -o "{ref_ext}"',
                    env_extra=VK_ENV,
                    log_path=WORK_DIR / "ref_vk_extract.log",
                    check=False,
                )
                # Compare header + first 5 keypoints + descriptor L1 diff for DSC05572.
                diff_py = (
                    "import pathlib, struct\n"
                    "rdir = pathlib.Path('/kaggle/working/ref_vk_ext')\n"
                    "cdir = pathlib.Path('/kaggle/working/out_cuda/features')\n"
                    "rf = sorted(rdir.rglob('DSC05572*.bin'))\n"
                    "cf = sorted(cdir.rglob('DSC05572*.bin'))\n"
                    "print('ref files:', [str(p) for p in rf], 'cuda files:', [str(p) for p in cf])\n"
                    "if rf and cf:\n"
                    "    rb = rf[0].read_bytes(); cb = cf[0].read_bytes()\n"
                    "    print('size ref=', len(rb), 'cuda=', len(cb))\n"
                    "    print('hdr ref =', rb[:64].hex())\n"
                    "    print('hdr cuda=', cb[:64].hex())\n"
                    "    n = min(len(rb), len(cb))\n"
                    "    same = sum(1 for a,b in zip(rb[:n],cb[:n]) if a==b)\n"
                    "    print('byte match:', same, '/', n, f'({100*same/max(1,n):.2f}%)')\n"
                    "    # Also locate first 20 diffs and check keypoint/descriptor region\n"
                    "    diffs = [(i,rb[i],cb[i]) for i in range(n) if rb[i]!=cb[i]]\n"
                    "    print('total diff bytes:', len(diffs), 'first 15:', diffs[:15])\n"
                    "    if diffs:\n"
                    "        print('diff offset range:', diffs[0][0], '..', diffs[-1][0])\n"
                    "        # Sample 10 diffs around first diff offset as floats if aligned\n"
                    "        o0 = (diffs[0][0] // 4) * 4\n"
                    "        for off in range(o0, min(o0 + 40, n - 3), 4):\n"
                    "            fr = struct.unpack('<f', rb[off:off+4])[0]\n"
                    "            fc = struct.unpack('<f', cb[off:off+4])[0]\n"
                    "            print(f'  off {off}: ref={fr:.5f} cuda={fc:.5f} (bytes {rb[off:off+4].hex()} vs {cb[off:off+4].hex()})')\n"
                )
                run_cmd(
                    f'python3 -c "{diff_py}"',
                    log_path=WORK_DIR / "feat_diff.log",
                    check=False,
                )
            except Exception as e:
                print(f"bisect failed: {e}", flush=True)
        except Exception as e:
            print(f"sfm_cli_main skipped/failed: {e}", flush=True)
            tests_res["sfm_cli_main"] = -1

    summary["stages"]["phase1_build"] = {
        "cfg_rc": rc_cfg,
        "build_rc": rc_bld,
        "elapsed_sec": round(elapsed, 2),
        "tests": tests_res,
    }
    if rc_cfg != 0 or rc_bld != 0:
        summary["status"] = "failed"
        summary["error"] = f"Phase 1 build failed (cfg_rc={rc_cfg}, build_rc={rc_bld}); see build.log"
    else:
        summary["status"] = "ok" if all(v == 0 for v in tests_res.values()) else "tests_failed"


def run_full_225_parity(summary: dict):
    print("\n=== Full 225-view Head-to-Head Parity: Spirula Vulkan vs Pure CUDA ===", flush=True)
    src_images = find_scene_images(SCENE_SUBPATH)
    n_images = prepare_subset(src_images, WORK_DIR / "playroom_all", 0)
    summary["num_images"] = n_images
    img_dir = WORK_DIR / "playroom_all" / "images"

    # 1) Ensure CUDA sfm_cli_main binary is available (reuse existing build if present).
    build_src = WORK_DIR / "src_build" / "sfm"
    build_dir = WORK_DIR / "build_sfm"
    cli_exe = build_dir / "sfm_cli_main"
    if cli_exe.is_file() and os.environ.get("SFM_REBUILD", "0") != "1":
        print(f"Reusing existing CUDA binary: {cli_exe}", flush=True)
    else:
        src_sfm = locate_sfm_src()
        if build_src.parent.exists():
            shutil.rmtree(build_src.parent)
        build_src.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src_sfm, build_src)
        if build_dir.exists():
            shutil.rmtree(build_dir)
        run_cmd(
            f'cmake -S "{build_src}" -B "{build_dir}" -G Ninja '
            f'-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 '
            f'-DFLUXGS_SFM_CPU_TESTS=ON',
            log_path=WORK_DIR / "build.log",
            check=True,
        )
        run_cmd(
            f'cmake --build "{build_dir}" -j$(nproc) --target sfm_cli_main',
            log_path=WORK_DIR / "build.log",
            check=True,
        )

    # 2) Ensure Vulkan ICD + Spirula reference binary are ready.
    setup_vulkan()
    setup_spirula()

    out_vk = WORK_DIR / "out_vulkan_225"
    out_cuda = WORK_DIR / "out_cuda_225"
    for d in (out_vk, out_cuda):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    # 3) Run Spirula Vulkan (all views) -> /kaggle/working/out_vulkan_225/
    vk_gpu_log = WORK_DIR / "gpu_vk_225.log"
    if vk_gpu_log.exists():
        vk_gpu_log.unlink()
    print(f"\n--- [1/2] Running Spirula VULKAN on {n_images} views -> {out_vk} ---", flush=True)
    mon_vk = GpuMonitor(vk_gpu_log, interval_sec=1.0)
    mon_vk.start()
    t0 = time.perf_counter()
    rc_vk = run_cmd(
        f'"{SPIRULA_BIN}" sfm auto "{img_dir}" -o "{out_vk}"',
        env_extra=VK_ENV,
        log_path=WORK_DIR / "vk_225.log",
        check=False,
    )
    t_vk = time.perf_counter() - t0
    vram_vk = mon_vk.stop()
    sp_vk = out_vk / "sparse" / "0"
    if not sp_vk.is_dir() and (out_vk / "sparse").is_dir():
        sp_vk = out_vk / "sparse"
    summary["stages"]["vulkan_225"] = {
        "rc": rc_vk,
        "elapsed_sec": round(t_vk, 3),
        "peak_vram_mb": round(vram_vk, 1),
        "output_dir": str(out_vk),
        "colmap": read_colmap_counts(sp_vk),
    }

    # 4) Run Pure CUDA port (all views) -> /kaggle/working/out_cuda_225/
    cu_gpu_log = WORK_DIR / "gpu_cuda_225.log"
    if cu_gpu_log.exists():
        cu_gpu_log.unlink()
    print(f"\n--- [2/2] Running Pure CUDA on {n_images} views -> {out_cuda} ---", flush=True)
    mon_cu = GpuMonitor(cu_gpu_log, interval_sec=1.0)
    mon_cu.start()
    t1 = time.perf_counter()
    rc_cu = run_cmd(
        f'"{cli_exe}" auto "{img_dir}" -o "{out_cuda}"',
        log_path=WORK_DIR / "cuda_225.log",
        check=False,
    )
    t_cu = time.perf_counter() - t1
    vram_cu = mon_cu.stop()
    sp_cu = out_cuda / "sparse" / "0"
    if not sp_cu.is_dir() and (out_cuda / "sparse").is_dir():
        sp_cu = out_cuda / "sparse"
    summary["stages"]["cuda_225"] = {
        "rc": rc_cu,
        "elapsed_sec": round(t_cu, 3),
        "peak_vram_mb": round(vram_cu, 1),
        "output_dir": str(out_cuda),
        "colmap": read_colmap_counts(sp_cu),
    }

    # 5) Quick Python sparse comparison (images.bin + points3D.bin counts & mean reproj err).
    def _pts_summary(sp_dir: Path):
        pf = sp_dir / "points3D.bin"
        if not pf.is_file():
            return None
        errs = []
        with open(pf, "rb") as f:
            (cnt,) = struct.unpack("<Q", f.read(8))
            for _ in range(cnt):
                f.read(8 + 24 + 3)
                (err,) = struct.unpack("<d", f.read(8))
                errs.append(err)
                (tlen,) = struct.unpack("<Q", f.read(8))
                f.seek(tlen * 8, 1)
        return {"count": cnt, "mean_reproj_px": round(sum(errs) / max(1, len(errs)), 4)}

    parity = {
        "num_images": n_images,
        "vulkan": {
            "rc": rc_vk,
            "elapsed_sec": round(t_vk, 3),
            "peak_vram_mb": round(vram_vk, 1),
            "output_dir": str(out_vk),
            "points3d": _pts_summary(sp_vk),
            "colmap": summary["stages"]["vulkan_225"]["colmap"],
        },
        "cuda": {
            "rc": rc_cu,
            "elapsed_sec": round(t_cu, 3),
            "peak_vram_mb": round(vram_cu, 1),
            "output_dir": str(out_cuda),
            "points3d": _pts_summary(sp_cu),
            "colmap": summary["stages"]["cuda_225"]["colmap"],
        },
        "speedup_cuda_vs_vk": round(t_vk / max(t_cu, 1e-6), 3),
    }
    (WORK_DIR / "parity_225.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")
    print(f"\n=== 225-view Parity Report ===\n{json.dumps(parity, indent=2)}", flush=True)
    summary["status"] = "ok" if (rc_vk == 0 and rc_cu == 0) else "failed"
    if summary["status"] != "ok":
        summary["error"] = f"rc_vk={rc_vk}, rc_cu={rc_cu}"


def run_cuda_225_final(summary: dict):
    print("\n=== Final 225-view CUDA-only Test (Optimized Matching) ===", flush=True)
    src_images = find_scene_images(SCENE_SUBPATH)
    n_images = prepare_subset(src_images, WORK_DIR / "playroom_all", 0)
    summary["num_images"] = n_images
    img_dir = WORK_DIR / "playroom_all" / "images"

    # Always pull latest source and rebuild sfm_cli_main for the new CUDA matcher.
    build_src = WORK_DIR / "src_build" / "sfm"
    build_dir = WORK_DIR / "build_sfm"
    src_sfm = locate_sfm_src()
    if build_src.parent.exists():
        shutil.rmtree(build_src.parent)
    build_src.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_sfm, build_src)
    if build_dir.exists():
        shutil.rmtree(build_dir)

    t_b0 = time.perf_counter()
    run_cmd(
        f'cmake -S "{build_src}" -B "{build_dir}" -G Ninja '
        f'-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 '
        f'-DFLUXGS_SFM_CPU_TESTS=ON',
        log_path=WORK_DIR / "build.log",
        check=True,
    )
    run_cmd(
        f'cmake --build "{build_dir}" -j$(nproc) --target sfm_cli_main',
        log_path=WORK_DIR / "build.log",
        check=True,
    )
    build_sec = round(time.perf_counter() - t_b0, 2)
    cli_exe = build_dir / "sfm_cli_main"

    out_cuda = WORK_DIR / "out_cuda_225_opt"
    if out_cuda.exists():
        shutil.rmtree(out_cuda)
    out_cuda.mkdir(parents=True, exist_ok=True)

    cu_gpu_log = WORK_DIR / "gpu_cuda_225_opt.log"
    if cu_gpu_log.exists():
        cu_gpu_log.unlink()

    print(f"\n--- Running Optimized Pure CUDA SfM on {n_images} views -> {out_cuda} ---", flush=True)
    mon_cu = GpuMonitor(cu_gpu_log, interval_sec=1.0)
    mon_cu.start()
    t1 = time.perf_counter()
    rc_cu = run_cmd(
        f'"{cli_exe}" auto "{img_dir}" -o "{out_cuda}"',
        log_path=WORK_DIR / "cuda_225_opt.log",
        check=False,
    )
    t_cu = time.perf_counter() - t1
    vram_cu = mon_cu.stop()
    sp_cu = out_cuda / "sparse" / "0"
    if not sp_cu.is_dir() and (out_cuda / "sparse").is_dir():
        sp_cu = out_cuda / "sparse"

    def _pts_summary(sp_dir: Path):
        pf = sp_dir / "points3D.bin"
        if not pf.is_file():
            return None
        errs = []
        with open(pf, "rb") as f:
            (cnt,) = struct.unpack("<Q", f.read(8))
            for _ in range(cnt):
                f.read(8 + 24 + 3)
                (err,) = struct.unpack("<d", f.read(8))
                errs.append(err)
                (tlen,) = struct.unpack("<Q", f.read(8))
                f.seek(tlen * 8, 1)
        return {"count": cnt, "mean_reproj_px": round(sum(errs) / max(1, len(errs)), 4)}

    summary["stages"]["build"] = {"elapsed_sec": build_sec}
    summary["stages"]["cuda_225_opt"] = {
        "rc": rc_cu,
        "elapsed_sec": round(t_cu, 3),
        "peak_vram_mb": round(vram_cu, 1),
        "output_dir": str(out_cuda),
        "points3d": _pts_summary(sp_cu),
        "colmap": read_colmap_counts(sp_cu),
    }
    print(f"\n=== CUDA-only Optimized 225-view Summary ===\n{json.dumps(summary['stages']['cuda_225_opt'], indent=2)}", flush=True)
    summary["status"] = "ok" if rc_cu == 0 else "failed"
    if rc_cu != 0:
        summary["error"] = f"rc_cu={rc_cu}"


def main():
    cell_log = WORK_DIR / "cell_run.log"
    orig_stdout = sys.stdout
    orig_stderr = sys.stderr

    class _Tee:
        def __init__(self, a, b):
            self.a = a
            self.b = b
        def write(self, data):
            self.a.write(data)
            self.b.write(data)
            return len(data)
        def flush(self):
            self.a.flush()
            self.b.flush()

    log_fp = open(cell_log, "w", encoding="utf-8", errors="replace")
    sys.stdout = _Tee(orig_stdout, log_fp)
    sys.stderr = _Tee(orig_stderr, log_fp)

    summary = {
        "mode": SFM_MODE,
        "scene_subpath": SCENE_SUBPATH,
        "num_images": 0,
        "status": "unknown",
        "error": None,
        "stages": {},
    }
    try:
        print("=== System Info ===", flush=True)
        run_cmd("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv", check=False)
        run_cmd("nproc", check=False)
        run_cmd("df -h /kaggle/working", check=False)
        run_cmd(f"ls -la {INPUT_ROOT}", check=False)

        if SFM_MODE == "cuda_225_final":
            run_cuda_225_final(summary)
            return
        if SFM_MODE == "full_225_parity":
            run_full_225_parity(summary)
            return
        if SFM_MODE == "phase1_build":
            run_phase1_build(summary)
            return

        setup_vulkan()
        setup_spirula()

        src_images = find_scene_images(SCENE_SUBPATH)
        n_images = prepare_subset(src_images, SUBSET_DIR, SUBSET_COUNT)
        summary["num_images"] = n_images

        # Probe exact subcommand help text so logs capture all CLI flags for Phase 1-6 parity.
        for sub in ("auto", "extract", "match", "map"):
            run_cmd(
                f'"{SPIRULA_BIN}" sfm {sub} --help | head -n 30',
                env_extra=VK_ENV,
                log_path=WORK_DIR / f"spirula_help_{sub}.log",
                check=False,
            )

        if REF_DIR.exists():
            shutil.rmtree(REF_DIR)
        REF_DIR.mkdir(parents=True, exist_ok=True)

        if GPU_LOG.exists():
            GPU_LOG.unlink()

        print(f"\n=== Running Spirula Vulkan Baseline (auto, {n_images} images) ===", flush=True)
        mon = GpuMonitor(GPU_LOG, interval_sec=1.0)
        mon.start()
        t0 = time.perf_counter()
        rc = run_cmd(
            f'"{SPIRULA_BIN}" sfm auto --images "{SUBSET_DIR / "images"}" --output "{REF_DIR}"',
            env_extra=VK_ENV,
            log_path=WORK_DIR / "spirula_vk_auto.log",
            check=False,
        )
        if rc != 0:
            # Fallback if CLI expects positional arg or -i/-o style flags.
            print(f"auto returned rc={rc}; trying positional images/output form...", flush=True)
            t0 = time.perf_counter()
            rc = run_cmd(
                f'"{SPIRULA_BIN}" sfm auto "{SUBSET_DIR / "images"}" -o "{REF_DIR}"',
                env_extra=VK_ENV,
                log_path=WORK_DIR / "spirula_vk_auto.log",
                check=False,
            )
        elapsed = time.perf_counter() - t0
        peak_vram = mon.stop()

        sparse_dir = REF_DIR / "sparse" / "0"
        if not sparse_dir.is_dir() and (REF_DIR / "sparse").is_dir():
            sparse_dir = REF_DIR / "sparse"
        colmap_info = read_colmap_counts(sparse_dir)

        summary["stages"]["auto"] = {
            "rc": rc,
            "elapsed_sec": round(elapsed, 3),
            "peak_vram_mb": round(peak_vram, 1),
            "colmap": colmap_info,
        }

        print("\n=== Reference Output Tree ===", flush=True)
        run_cmd(f'find "{REF_DIR}" -maxdepth 3 -ls', check=False)

        if rc != 0:
            summary["status"] = "failed"
            summary["error"] = f"Spirula Vulkan baseline failed (rc={rc}); check spirula_vk_auto.log"
            raise RuntimeError(summary["error"])
        summary["status"] = "ok"
    except BaseException as exc:
        import traceback

        summary["status"] = "error"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    finally:
        try:
            SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"\n=== Baseline Summary ===\n{json.dumps(summary, indent=2)}", flush=True)
        except Exception:
            pass
        try:
            sys.stdout.flush()
            sys.stderr.flush()
            log_fp.close()
        except Exception:
            pass
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        # Always upload logs no matter what happened above.
        upload_logs_to_kaggle(summary)


LOGS_DATASET_ID = os.environ.get("SFM_LOGS_DATASET", "harshilpatel2424/fluxgs-sfm-logs")


def upload_logs_to_kaggle(summary: dict):
    if os.environ.get("SFM_SKIP_LOG_UPLOAD", "0") == "1":
        return
    stage_dir = WORK_DIR / "_sfm_logs_upload"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "cell_run.log",
        "ref_vk_summary.json",
        "spirula_vk_auto.log",
        "gpu.log",
        "parity.json",
        "build.log",
        "ldd.log",
        "sift_cuda.log",
        "match_cuda.log",
        "sfm_cuda_auto.log",
        "bisect_vk_match_on_cuda_feat.log",
        "feat_diff.log",
        "vk_225.log",
        "cuda_225.log",
        "cuda_225_opt.log",
        "gpu_vk_225.log",
        "gpu_cuda_225.log",
        "gpu_cuda_225_opt.log",
        "parity_225.json",
        "spirula_help_auto.log",
        "spirula_help_extract.log",
        "spirula_help_match.log",
        "spirula_help_map.log",
    ):
        src = WORK_DIR / name
        if src.is_file():
            shutil.copy2(src, stage_dir / name)

    # Write dataset metadata for CLI fallback.
    meta = {
        "title": LOGS_DATASET_ID.split("/")[-1],
        "id": LOGS_DATASET_ID,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (stage_dir / "dataset-metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    msg = f"sfm {summary.get('mode', 'baseline')} {summary.get('num_images', 0)}v"
    print(f"\n=== Uploading logs to Kaggle dataset {LOGS_DATASET_ID} ===", flush=True)
    try:
        import kagglehub  # type: ignore

        kagglehub.dataset_upload(LOGS_DATASET_ID, str(stage_dir), version_notes=msg)
        print(f"OK: uploaded logs via kagglehub -> {LOGS_DATASET_ID}", flush=True)
        return
    except Exception as e:
        print(f"kagglehub.dataset_upload unavailable/failed ({e}); trying kaggle CLI...", flush=True)
    rc = run_cmd(
        f'kaggle datasets version -p "{stage_dir}" -m "{msg}" --dir-mode zip',
        check=False,
    )
    if rc == 0:
        print(f"OK: uploaded logs via kaggle CLI -> {LOGS_DATASET_ID}", flush=True)
    else:
        print(f"WARNING: log upload failed (rc={rc}). Logs remain in {stage_dir}", flush=True)


if __name__ == "__main__":
    main()
