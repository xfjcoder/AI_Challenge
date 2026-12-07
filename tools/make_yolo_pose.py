#!/usr/bin/env python3
"""Convert the collected frames + .all.json labels into an Ultralytics YOLO-pose dataset.

Classes: 0 sfp_port, 1 sc_port, 2 plug_tip. Every instance has 2 keypoints:
  ports: [connector entrance, entrance + 20 mm along the port link x axis]
  tip:   [plug tip, tip + 15 mm along the tip x axis]
The second keypoint is offset along x because the z axes of ports and tip are vertical (the
first version used points along z, which carry no yaw information: see tools/eval_pose.py).
Instances whose first keypoint is outside the image are dropped. Boxes are fixed physical
sizes projected with the depth, since the models have no true 2D extent.
Split by config (not by frame) so val scenes are unseen: configs >= --val-from go to val.
Images are symlinked, so this costs almost no disk.

usage: make_yolo_pose.py --collected datasets/collected --out datasets/yolo_pose [--val-from 24]
"""

import argparse
import glob
import json
import os

import numpy as np

W, H = 1152, 1024
FX = 1236.63
BOX_MM = {0: 18.0, 1: 18.0, 2: 24.0}  # physical box edge per class, mm
PORT_DX, TIP_DX = 0.020, 0.015  # second-keypoint offset along x, m
NAMES = ["sfp_port", "sc_port", "plug_tip"]


def _pt(pose, dx=0.0):
    """Position of the pose, optionally moved dx metres along its own x axis."""
    t = np.array(pose["t"])
    if dx:
        w, x, y, z = pose["q_wxyz"]
        xaxis = np.array([1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)])
        t = t + dx * xaxis
    return t


def _px(p):
    return FX * p[0] / p[2] + 576.0, FX * p[1] / p[2] + 512.0


def instance(cls, kp_a, kp_b):
    """kp_a, kp_b: 3D points in camera frame. Returns a YOLO-pose label line or None."""
    if kp_a[2] <= 0 or kp_b[2] <= 0:
        return None
    ua, va = _px(kp_a)
    ub, vb = _px(kp_b)
    if not (0 <= ua < W and 0 <= va < H):
        return None
    half = 0.5 * BOX_MM[cls] * 1e-3 * FX / kp_a[2]
    x0, x1 = max(0, ua - half), min(W, ua + half)
    y0, y1 = max(0, va - half), min(H, va + half)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    vis_b = 2 if (0 <= ub < W and 0 <= vb < H) else 0
    ub, vb = min(max(ub, 0), W - 1), min(max(vb, 0), H - 1)
    f = lambda v: f"{v:.6f}"
    return " ".join([str(cls), f((x0 + x1) / 2 / W), f((y0 + y1) / 2 / H), f((x1 - x0) / W), f((y1 - y0) / H),
                     f(ua / W), f(va / H), "2", f(ub / W), f(vb / H), str(vis_b)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collected", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-from", type=int, default=24)
    ap.add_argument("--views", default="", help="comma list of image suffixes: '' (center), _left, _right")
    a = ap.parse_args()
    views = a.views.split(",") if a.views != "" else [""]
    out = os.path.abspath(a.out)
    counts = {"train": 0, "val": 0}
    inst = {0: 0, 1: 0, 2: 0}
    for i, run in enumerate(sorted(glob.glob(os.path.join(a.collected, "run_*")))):
        split = "val" if i >= a.val_from else "train"
        for img_dir in ("images", "labels"):
            os.makedirs(os.path.join(out, img_dir, split), exist_ok=True)
        for trial in sorted(glob.glob(os.path.join(run, "trial_*"))):
            tno = os.path.basename(trial).split("_")[1]
            pngs = []
            for suf in views:
                pngs += sorted(p for p in glob.glob(os.path.join(trial, f"frame_*{suf}.png"))
                               if suf or not p.endswith(("_left.png", "_right.png")))
            for png in pngs:
                allj = png.replace(".png", ".all.json")
                if not os.path.exists(allj):
                    continue
                d = json.load(open(allj))
                lines = []
                for name, p in d["ports"].items():
                    if not name.endswith("_entrance"):
                        continue
                    cls = 0 if "sfp_port" in name else 1
                    line = instance(cls, _pt(p["in_cam"]), _pt(p["in_cam"], PORT_DX))
                    if line:
                        lines.append(line)
                        inst[cls] += 1
                tip = d["tip"]["in_cam"]
                line = instance(2, _pt(tip), _pt(tip, TIP_DX))
                if line:
                    lines.append(line)
                    inst[2] += 1
                stem = f"{i:04d}_{tno}_{os.path.basename(png)[6:-4]}"
                link = os.path.join(out, "images", split, stem + ".png")
                if not os.path.lexists(link):
                    os.symlink(os.path.abspath(png), link)
                with open(os.path.join(out, "labels", split, stem + ".txt"), "w") as f:
                    f.write("\n".join(lines) + ("\n" if lines else ""))
                counts[split] += 1
    with open(os.path.join(out, "data.yaml"), "w") as f:
        f.write(f"path: {out}\ntrain: images/train\nval: images/val\nkpt_shape: [2, 3]\nflip_idx: [0, 1]\n"
                f"names:\n" + "".join(f"  {k}: {n}\n" for k, n in enumerate(NAMES)))
    print("frames", counts, "instances", {NAMES[k]: v for k, v in inst.items()})


if __name__ == "__main__":
    main()
