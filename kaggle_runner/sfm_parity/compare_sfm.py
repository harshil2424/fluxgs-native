#!/usr/bin/env python3
"""Compare reference Vulkan SfM outputs against CUDA SfM port outputs.

Usage:
  python3 compare_sfm.py --ref /kaggle/working/ref_vk --cand /kaggle/working/out_cuda --out parity.json
"""

import argparse
import json
import math
import struct
from pathlib import Path


def read_next_bytes(fid, num_bytes, fmt):
    data = fid.read(num_bytes)
    if len(data) != num_bytes:
        raise EOFError(f"Expected {num_bytes} bytes, got {len(data)}")
    return struct.unpack(fmt, data)


def read_images_bin(path: Path) -> dict:
    images = {}
    with open(path, "rb") as f:
        (num_images,) = read_next_bytes(f, 8, "<Q")
        for _ in range(num_images):
            props = read_next_bytes(f, 64, "<idddddddi")
            image_id = props[0]
            qvec = props[1:5]
            tvec = props[5:8]
            camera_id = props[8]
            name_bytes = bytearray()
            while True:
                c = f.read(1)
                if not c or c == b"\x00":
                    break
                name_bytes.extend(c)
            name = name_bytes.decode("utf-8", errors="replace")
            (num_points2d,) = read_next_bytes(f, 8, "<Q")
            # Skip (x, y, point3D_id) = 24 bytes per point2D
            f.seek(num_points2d * 24, 1)
            images[name] = {
                "image_id": image_id,
                "camera_id": camera_id,
                "qvec": qvec,
                "tvec": tvec,
                "num_points2d": num_points2d,
            }
    return images


def read_points3d_bin_summary(path: Path) -> dict:
    errors = []
    count = 0
    with open(path, "rb") as f:
        (count,) = read_next_bytes(f, 8, "<Q")
        for _ in range(count):
            read_next_bytes(f, 8 + 24 + 3, "<QdddBBB")
            (err,) = read_next_bytes(f, 8, "<d")
            errors.append(err)
            (track_len,) = read_next_bytes(f, 8, "<Q")
            f.seek(track_len * 8, 1)
    mean_err = sum(errors) / len(errors) if errors else 0.0
    return {"count": count, "mean_reproj_error": mean_err}


def quat_to_rot(q):
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n > 0:
        w, x, y, z = w / n, x / n, y / n, z / n
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
        (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
        (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
    )


def cam_center(img):
    R = quat_to_rot(img["qvec"])
    t = img["tvec"]
    # C = -R^T t
    return (
        -(R[0][0] * t[0] + R[1][0] * t[1] + R[2][0] * t[2]),
        -(R[0][1] * t[0] + R[1][1] * t[1] + R[2][1] * t[2]),
        -(R[0][2] * t[0] + R[1][2] * t[1] + R[2][2] * t[2]),
    )


def find_sparse(root: Path) -> Path | None:
    for cand in (root / "sparse" / "0", root / "sparse", root):
        if (cand / "images.bin").is_file() and (cand / "points3D.bin").is_file():
            return cand
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, type=Path)
    ap.add_argument("--cand", required=True, type=Path)
    ap.add_argument("--out", default=None, type=Path)
    args = ap.parse_args()

    report = {"ref": str(args.ref), "cand": str(args.cand), "sparse": {}}
    rs = find_sparse(args.ref)
    cs = find_sparse(args.cand)
    if rs and cs:
        ri = read_images_bin(rs / "images.bin")
        ci = read_images_bin(cs / "images.bin")
        rp = read_points3d_bin_summary(rs / "points3D.bin")
        cp = read_points3d_bin_summary(cs / "points3D.bin")
        common = sorted(set(ri.keys()) & set(ci.keys()))
        # Basic unaligned summary (Sim(3) alignment added in Phase 5).
        rc_pts = [cam_center(ri[k]) for k in common]
        cc_pts = [cam_center(ci[k]) for k in common]
        report["sparse"] = {
            "ref_registered": len(ri),
            "cand_registered": len(ci),
            "common_registered": len(common),
            "ref_points3d": rp,
            "cand_points3d": cp,
            "has_centers": len(rc_pts) == len(cc_pts),
        }
    else:
        report["sparse"] = {"error": f"sparse not found: ref={rs} cand={cs}"}

    txt = json.dumps(report, indent=2)
    print(txt)
    if args.out:
        args.out.write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
