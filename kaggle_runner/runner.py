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

    print("\n=== Running Phase B Verification Suite ===", flush=True)
    phase_b_dir = WORK_DIR / "phase_b_tests"
    if phase_b_dir.exists():
        shutil.rmtree(phase_b_dir)
    phase_b_dir.mkdir(parents=True, exist_ok=True)

    # Test 1: Static libjpeg-turbo decode + baseline regression
    print("\n--- [Test 1/2] Baseline + libjpeg-turbo decode (--preset compact --iters 600) ---", flush=True)
    t1_out = phase_b_dir / "t1_baseline"
    run_cmd(
        f'{binary} --input "{scene_dir}" --output "{t1_out}" --preset compact --iters 600 --log-every 200 --no-json',
        cwd=WORK_DIR,
        log_path=phase_b_dir / "t1_baseline.log",
        check=True,
    )

    # Test 2: Per-view exposure / white-balance correction
    print("\n--- [Test 2/2] --exposure-wb (--preset compact --iters 600 --exposure-wb) ---", flush=True)
    t2_out = phase_b_dir / "t2_exposure_wb"
    run_cmd(
        f'{binary} --input "{scene_dir}" --output "{t2_out}" --preset compact --iters 600 --exposure-wb --log-every 200 --no-json',
        cwd=WORK_DIR,
        log_path=phase_b_dir / "t2_exposure_wb.log",
        check=True,
    )

    print("\n=== Phase B Summary ===", flush=True)
    for name in ("t1_baseline.log", "t2_exposure_wb.log"):
        lines = (phase_b_dir / name).read_text(encoding="utf-8", errors="replace").strip().splitlines()
        print(f"--- {name} (key lines) ---", flush=True)
        for line in lines:
            if any(k in line for k in ("decoder=", "Exposure/WB", "exposure-wb", "Done in", "600/600")):
                print(line, flush=True)

    print("\n=== Output Files ===", flush=True)
    run_cmd(f"ls -lh {phase_b_dir}", check=False)


if __name__ == "__main__":
    main()
