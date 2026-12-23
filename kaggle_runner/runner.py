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
    forbidden = ["libcudart.so", "libstdc++.so", "libgcc_s.so", "libpython"]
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

    print("\n=== Running Phase A Verification Suite ===", flush=True)
    phase_a_dir = WORK_DIR / "phase_a_tests"
    if phase_a_dir.exists():
        shutil.rmtree(phase_a_dir)
    phase_a_dir.mkdir(parents=True, exist_ok=True)

    # Test 1: --preset compact (with --iters 600 override)
    print("\n--- [Test 1/4] --preset compact --iters 600 ---", flush=True)
    t1_out = phase_a_dir / "t1_preset"
    run_cmd(
        f'{binary} --input "{scene_dir}" --output "{t1_out}" --preset compact --iters 600 --log-every 200 --no-json',
        cwd=WORK_DIR,
        log_path=phase_a_dir / "t1_preset.log",
        check=True,
    )

    # Test 2: --masks (generate real PNG masks for first 10 images)
    print("\n--- [Test 2/4] --masks support ---", flush=True)
    masks_dir = phase_a_dir / "synth_masks"
    masks_dir.mkdir(parents=True, exist_ok=True)
    src_imgs = sorted((scene_dir / "images").glob("*.*"))[:10]
    for p in src_imgs:
        subprocess.run(
            [
                sys.executable, "-c",
                "from PIL import Image, ImageDraw; import sys; "
                "im = Image.open(sys.argv[1]); w, h = im.size; "
                "m = Image.new('L', (w, h), 255); "
                "d = ImageDraw.Draw(m); d.rectangle([w//4, h//4, 3*w//4, 3*h//4], fill=0); "
                "m.save(sys.argv[2])",
                str(p),
                str(masks_dir / (p.stem + ".png")),
            ],
            check=True,
        )
    t2_out = phase_a_dir / "t2_masks"
    run_cmd(
        f'{binary} --input "{scene_dir}" --output "{t2_out}" --masks "{masks_dir}" --preset compact --iters 200 --log-every 100 --no-json',
        cwd=WORK_DIR,
        log_path=phase_a_dir / "t2_masks.log",
        check=True,
    )
    t2_log = (phase_a_dir / "t2_masks.log").read_text(encoding="utf-8", errors="replace")
    if "masks=10/" in t2_log:
        print("PASS [Test 2/4]: Loaded exact 10 synthetic masks.", flush=True)
    else:
        print("WARNING [Test 2/4]: Expected masks=10/ in log!", flush=True)

    # Test 3: --floater-suppression mild --distraction-robustness mild
    print("\n--- [Test 3/4] --floater-suppression mild --distraction-robustness mild ---", flush=True)
    t3_out = phase_a_dir / "t3_robust"
    run_cmd(
        f'{binary} --input "{scene_dir}" --output "{t3_out}" --preset compact --iters 600 --floater-suppression mild --distraction-robustness mild --log-every 200 --no-json',
        cwd=WORK_DIR,
        log_path=phase_a_dir / "t3_robust.log",
        check=True,
    )

    # Test 4: fluxgs slice (512x256 equirect + mask -> 6 x 128x128 cam0..cam5)
    print("\n--- [Test 4/4] fluxgs slice ---", flush=True)
    eq_img_dir = phase_a_dir / "eq_imgs"
    eq_msk_dir = phase_a_dir / "eq_masks"
    slice_out = phase_a_dir / "sliced_rig"
    eq_img_dir.mkdir(parents=True, exist_ok=True)
    eq_msk_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable, "-c",
            "from PIL import Image, ImageDraw; import sys; "
            "im = Image.new('RGB', (512, 256), (40, 120, 200)); "
            "d = ImageDraw.Draw(im); d.rectangle([0, 128, 512, 256], fill=(80, 160, 80)); "
            "im.save(sys.argv[1]); "
            "m = Image.new('L', (512, 256), 255); "
            "dm = ImageDraw.Draw(m); dm.ellipse([200, 100, 312, 212], fill=0); "
            "m.save(sys.argv[2])",
            str(eq_img_dir / "pano_0001.png"),
            str(eq_msk_dir / "pano_0001.png"),
        ],
        check=True,
    )
    run_cmd(
        f'{binary} slice --input "{eq_img_dir}" --output "{slice_out}" --masks "{eq_msk_dir}"',
        cwd=WORK_DIR,
        log_path=phase_a_dir / "t4_slice.log",
        check=True,
    )
    img_faces = sorted(slice_out.glob("images/cam*/pano_0001.png"))
    msk_faces = sorted(slice_out.glob("masks/cam*/pano_0001.png"))
    print(f"PASS [Test 4/4]: Sliced {len(img_faces)}/6 image faces and {len(msk_faces)}/6 mask faces.", flush=True)
    if len(img_faces) != 6 or len(msk_faces) != 6:
        raise RuntimeError(f"Expected 6 image and 6 mask faces, got {len(img_faces)} and {len(msk_faces)}")
    subprocess.run(
        [
            sys.executable, "-c",
            "from PIL import Image; import sys; "
            "im = Image.open(sys.argv[1]); m = Image.open(sys.argv[2]); "
            "print(f'Sample face cam0 size={im.size} mode={im.mode} | mask size={m.size} mode={m.mode}'); "
            "assert im.size == (128, 128) and m.size == (128, 128)",
            str(img_faces[0]),
            str(msk_faces[0]),
        ],
        check=True,
    )

    print("\n=== Phase A Summary ===", flush=True)
    for name in ("t1_preset.log", "t2_masks.log", "t3_robust.log", "t4_slice.log"):
        lines = (phase_a_dir / name).read_text(encoding="utf-8", errors="replace").strip().splitlines()
        print(f"--- {name} (last 3 lines) ---", flush=True)
        for line in lines[-3:]:
            print(line, flush=True)

    print("\n=== Output Files ===", flush=True)
    run_cmd(f"ls -lh {phase_a_dir}", check=False)


if __name__ == "__main__":
    main()
