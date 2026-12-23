#!/usr/bin/env python3
"""Autonomous Kaggle GPU build & smoke-test runner for fluxgs-native."""

import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_URL = os.environ.get(
    "FLUXGS_REPO_URL", "https://github.com/harshil2424/fluxgs-native.git"
)
BRANCH = os.environ.get("FLUXGS_BRANCH", "dev")
WORK_DIR = Path("/kaggle/working")
REPO_DIR = WORK_DIR / "fluxgs-native"
OUT_DIR = WORK_DIR / "out"
BUILD_LOG = WORK_DIR / "build.log"
RUN_LOG = WORK_DIR / "run.log"
LDD_LOG = WORK_DIR / "ldd.log"
GPU_LOG = WORK_DIR / "gpu.log"
INPUT_ROOT = Path("/kaggle/input")
SCENE_SUBPATH = os.environ.get("FLUXGS_SCENE_SUBPATH", "db/playroom")
ITERS = os.environ.get("FLUXGS_ITERS", "8500")
CUDA_ARCH = os.environ.get("FLUXGS_CUDA_ARCH", "75")
RELEASE_BUILD = os.environ.get("FLUXGS_RELEASE_BUILD", "0") == "1"
EXTRA_ARGS = os.environ.get(
    "FLUXGS_EXTRA_ARGS",
    "--dense 0.003 --densify-every 250 --imp-quantile 0.35 --mc-iter 7000 --log-every 500",
)


def run_cmd(cmd, cwd=None, log_path=None, check=True):
    print(f"\n>>> $ {cmd}", flush=True)
    if log_path:
        # Stream to stdout and tee to log file
        proc = subprocess.Popen(
            cmd,
            shell=True,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                lf.write(line)
        rc = proc.wait()
    else:
        rc = subprocess.call(cmd, shell=True, cwd=cwd)

    if check and rc != 0:
        raise RuntimeError(f"Command failed with exit code {rc}: {cmd}")
    return rc


def is_valid_colmap_scene(scene_root: Path) -> bool:
    if not (scene_root / "images").is_dir():
        return False
    for sparse_dir in (scene_root / "sparse" / "0", scene_root / "sparse"):
        if (
            (sparse_dir / "cameras.bin").is_file()
            and (sparse_dir / "images.bin").is_file()
            and (sparse_dir / "points3D.bin").is_file()
        ):
            return True
    return False


def find_colmap_scene(root: Path, preferred_subpath: str = SCENE_SUBPATH) -> Path | None:
    """Locate the preferred scene subfolder (e.g. db/playroom), or fall back to scanning."""
    if not root.exists():
        return None
    if preferred_subpath:
        # Check Kaggle mount layouts: /kaggle/input/datasets/<owner>/<slug>/<subpath>, /kaggle/input/<slug>/<subpath>, etc.
        candidates = [
            root / preferred_subpath,
            *root.glob(f"*/{preferred_subpath}"),
            *root.glob(f"*/*/{preferred_subpath}"),
            *root.glob(f"*/*/*/{preferred_subpath}"),
        ]
        for candidate in candidates:
            if candidate.is_dir() and is_valid_colmap_scene(candidate):
                return candidate
    for sparse_dir in root.rglob("sparse/0"):
        if (
            (sparse_dir / "cameras.bin").is_file()
            and (sparse_dir / "images.bin").is_file()
            and (sparse_dir / "points3D.bin").is_file()
        ):
            scene_root = sparse_dir.parent.parent
            if (scene_root / "images").is_dir():
                return scene_root
    # Fallback: sparse/ directly without 0/
    for sparse_dir in root.rglob("sparse"):
        if (
            (sparse_dir / "cameras.bin").is_file()
            and (sparse_dir / "images.bin").is_file()
            and (sparse_dir / "points3D.bin").is_file()
        ):
            scene_root = sparse_dir.parent
            if (scene_root / "images").is_dir():
                return scene_root
    return None


def main():
    print("=== System Info ===", flush=True)
    run_cmd("nvidia-smi", check=False)
    run_cmd("nvcc --version", check=False)
    run_cmd("cmake --version", check=False)
    run_cmd("g++ --version", check=False)
    run_cmd("nproc", check=False)
    run_cmd("df -h /kaggle/working", check=False)
    run_cmd(f"ls -la {INPUT_ROOT}", check=False)

    # Support optional private-repo token via Kaggle Secrets
    repo_url = REPO_URL
    gh_token = os.environ.get("GITHUB_TOKEN", "")
    if not gh_token:
        try:
            from kaggle_secrets import UserSecretsClient  # type: ignore

            gh_token = UserSecretsClient().get_secret("GITHUB_TOKEN")
        except Exception:
            gh_token = ""
    if gh_token and repo_url.startswith("https://github.com/"):
        repo_url = repo_url.replace(
            "https://github.com/", f"https://{gh_token}@github.com/", 1
        )

    print(f"\n=== Syncing {BRANCH} branch ===", flush=True)
    if (REPO_DIR / ".git").is_dir():
        run_cmd(f"git fetch origin {BRANCH}", cwd=REPO_DIR)
        run_cmd(f"git checkout {BRANCH}", cwd=REPO_DIR)
        run_cmd(f"git reset --hard origin/{BRANCH}", cwd=REPO_DIR)
    else:
        if REPO_DIR.exists():
            shutil.rmtree(REPO_DIR)
        run_cmd(
            f'git clone --depth 1 --branch {BRANCH} "{repo_url}" "{REPO_DIR}"',
            cwd=WORK_DIR,
        )

    run_cmd("git log -1 --oneline", cwd=REPO_DIR, check=False)

    # Clean out old build log before building
    print("\n=== Configuring & Building ===", flush=True)
    arch_flag = "" if RELEASE_BUILD else f"-DCMAKE_CUDA_ARCHITECTURES={CUDA_ARCH}"
    build_cmd = (
        f"cmake -B build -DCMAKE_BUILD_TYPE=Release {arch_flag} && "
        f"cmake --build build -j$(nproc)"
    )
    run_cmd(f"bash -lc '{build_cmd}'", cwd=REPO_DIR, log_path=BUILD_LOG, check=True)

    binary = REPO_DIR / "build" / "fluxgs"
    if not binary.is_file():
        raise RuntimeError(f"Expected binary not found at {binary}")

    print("\n=== Static Linking Verification (ldd) ===", flush=True)
    run_cmd(f"ldd {binary}", log_path=LDD_LOG, check=False)
    run_cmd(f"ls -lh {binary}", check=False)

    ldd_text = LDD_LOG.read_text(encoding="utf-8", errors="replace")
    forbidden = ["libcudart.so", "libstdc++.so", "libgcc_s.so", "libpython", "libturbojpeg.so"]
    violations = [lib for lib in forbidden if lib in ldd_text]
    if violations:
        print(f"WARNING: Forbidden shared library dependencies found: {violations}", flush=True)
    else:
        print("OK: ldd check passed (no libcudart, libstdc++, libgcc_s, or libpython).", flush=True)

    print("\n=== Finding COLMAP Scene Dataset ===", flush=True)
    scene_dir = find_colmap_scene(INPUT_ROOT)
    if scene_dir is None:
        print(
            "WARNING: No COLMAP scene found under /kaggle/input; skipping smoke test.",
            flush=True,
        )
        run_cmd(f"find {INPUT_ROOT} -maxdepth 4", check=False)
        return

    print(f"Found COLMAP scene: {scene_dir}", flush=True)
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n=== Running Phase C Verification Suite ===", flush=True)
    phase_c_dir = WORK_DIR / "phase_c_tests"
    if phase_c_dir.exists():
        shutil.rmtree(phase_c_dir)
    phase_c_dir.mkdir(parents=True, exist_ok=True)

    # Check ffmpeg availability and build a synthetic 2s video with alternating sharp and blurred frames
    run_cmd("ffmpeg -version | head -n 1", check=False)
    frames_in = phase_c_dir / "src_frames"
    frames_in.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable, "-c",
            "from PIL import Image, ImageDraw, ImageFilter; import pathlib, sys; "
            "out = pathlib.Path(sys.argv[1]); "
            "for i in range(60): "
            "  im = Image.new('RGB', (320, 240), (30, 30, 30)); "
            "  d = ImageDraw.Draw(im); "
            "  shift = (i // 20) * 35; "
            "  for y in range(0, 240, 16): "
            "    for x in range(0, 320, 16): "
            "      if ((x + y + shift) // 16) % 2 == 0: "
            "        d.rectangle([x, y, x+15, y+15], fill=(230, 230, 230)); "
            "  if i % 20 != 10: im = im.filter(ImageFilter.GaussianBlur(radius=4)); "
            "  im.save(out / f'f_{i:04d}.png')",
            str(frames_in),
        ],
        check=True,
    )
    synth_mp4 = phase_c_dir / "test_sharp_blur.mp4"
    run_cmd(
        f'ffmpeg -y -v error -framerate 30 -i "{frames_in}/f_%04d.png" -c:v libx264 -pix_fmt yuv420p "{synth_mp4}"',
        check=True,
    )

    extract_out = phase_c_dir / "extracted_frames"
    run_cmd(
        f'{binary} extract "{synth_mp4}" -o "{extract_out}" -s 20 --adaptive --dup-thresh 1.0',
        cwd=WORK_DIR,
        log_path=phase_c_dir / "t1_extract.log",
        check=True,
    )
    extracted = sorted(extract_out.glob("frame_*.png"))
    print(f"PASS [Phase C]: Extracted {len(extracted)} frames -> {[p.name for p in extracted]}", flush=True)
    if len(extracted) == 0:
        raise RuntimeError("fluxgs extract produced 0 frames!")

    print("\n=== Phase C Summary ===", flush=True)
    print((phase_c_dir / "t1_extract.log").read_text(encoding="utf-8", errors="replace"), flush=True)

    print("\n=== Output Files ===", flush=True)
    run_cmd(f"ls -lh {phase_c_dir} {extract_out}", check=False)


if __name__ == "__main__":
    main()
