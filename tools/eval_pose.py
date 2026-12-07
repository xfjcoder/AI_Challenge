#!/usr/bin/env python3
"""Offline evaluation of the pose detector against the reconstructed ground truth.

For every val frame (configs >= --val-from) the detector is run and each GT instance is matched to
the nearest same-class detection within --match-px of its first keypoint. Reported:
  recall / false positives per class
  pixel error of keypoint 0 (entrance / tip)
  ports: position error in mm and yaw error in degrees, in the robot base frame. The pixel is
         back-projected with the camera pose and intersected with the horizontal plane at the
         (constant per port type) entrance height (both keypoints lie in it); yaw is the direction of the entrance->x-offset keypoints in that plane.
Binned by camera-to-port distance, and split target / non-target ports.
The plug tip is not on a fixed plane, so only its pixel error is reported.

usage (ws_aic pixi env): eval_pose.py --weights datasets/runs/pose416/weights/best.pt \
    --configs datasets/configs --collected datasets/collected [--step 2]
"""

import argparse
import glob
import json
import math
import os

import numpy as np
from ultralytics import YOLO

from board_geometry import inv, quat_to_T

FX, CX, CY = 1236.631668, 576.0, 512.0
PORT_DX, TIP_DX = 0.020, 0.015  # must match make_yolo_pose.py
CLASSES = ["sfp_port", "sc_port", "plug_tip"]


def pose_T(d):
    return quat_to_T(d["t"], d["q_wxyz"])


def ray_plane(t_base_cam, uv, z):
    """Intersect the pixel ray with the base-frame plane Z=z; returns xyz in base."""
    d_cam = np.array([(uv[0] - CX) / FX, (uv[1] - CY) / FX, 1.0])
    o = t_base_cam[:3, 3]
    d = t_base_cam[:3, :3] @ d_cam
    return o + d * ((z - o[2]) / d[2])


def yaw_of(a, b):
    return math.atan2(b[1] - a[1], b[0] - a[0])


def wrap(x):
    return (x + math.pi) % (2 * math.pi) - math.pi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--configs", required=True)
    ap.add_argument("--collected", required=True)
    ap.add_argument("--val-from", type=int, default=24)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--match-px", type=float, default=25.0)
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()

    model = YOLO(a.weights)
    rows = []   # one per matched or missed GT instance
    fps = {0: 0, 1: 0, 2: 0}
    n_frames = 0
    runs = sorted(glob.glob(os.path.join(a.collected, "run_*")))
    for i, run in enumerate(runs):
        if i < a.val_from:
            continue
        for trial in sorted(glob.glob(os.path.join(run, "trial_*"))):
            frames = sorted(p for p in glob.glob(os.path.join(trial, "frame_*.json")) if not p.endswith(".all.json"))[:: a.step]
            for fj in frames:
                allj = fj.replace(".json", ".all.json")
                if not os.path.exists(allj):
                    continue
                d, al = json.load(open(fj)), json.load(open(allj))
                t_base_cam = pose_T(d["port_in_base"]) @ inv(pose_T(d["port_in_cam"]))
                res = model.predict(fj.replace(".json", ".png"), imgsz=a.imgsz, conf=a.conf, device="cpu", verbose=False)[0]
                cls = res.boxes.cls.cpu().numpy().astype(int)
                kxy = res.keypoints.xy.cpu().numpy()  # (n, 2, 2)
                used = set()
                n_frames += 1

                gts = []  # (cls, name, kp0_cam_T, kp1_cam_T, target)
                for name, p in al["ports"].items():
                    if not name.endswith("_entrance"):
                        continue
                    c = 0 if "sfp_port" in name else 1
                    tp = pose_T(p["in_cam"])
                    gts.append((c, name, tp[:3, 3], tp[:3, 3] + PORT_DX * tp[:3, 0], p["is_target"]))
                tt = pose_T(al["tip"]["in_cam"])
                gts.append((2, "tip", tt[:3, 3], tt[:3, 3] + TIP_DX * tt[:3, 0], True))

                for c, name, k0, k1, target in gts:
                    if k0[2] <= 0:
                        continue
                    u0, v0 = FX * k0[0] / k0[2] + CX, FX * k0[1] / k0[2] + CY
                    if not (0 <= u0 < 1152 and 0 <= v0 < 1024):
                        continue
                    best, bd = None, a.match_px
                    for j in range(len(cls)):
                        if cls[j] == c and j not in used:
                            dd = math.hypot(kxy[j, 0, 0] - u0, kxy[j, 0, 1] - v0)
                            if dd < bd:
                                best, bd = j, dd
                    row = {"cls": c, "target": target, "depth": float(k0[2]), "matched": best is not None}
                    if best is not None:
                        used.add(best)
                        row["px_err"] = bd
                        if c < 2:
                            k0b = (t_base_cam @ np.append(k0, 1))[:3]
                            k1b = (t_base_cam @ np.append(k1, 1))[:3]
                            row["gt"] = (k0b, k1b)
                            row["pred_uv"] = (kxy[best, 0].tolist(), kxy[best, 1].tolist())
                            row["T"] = t_base_cam
                    rows.append(row)
                fps_c = [j for j in range(len(cls)) if j not in used]
                for j in fps_c:
                    fps[cls[j]] += 1

    # per-class constant plane heights from the GT itself
    z = {}
    for c in (0, 1):
        z0 = [r["gt"][0][2] for r in rows if r["cls"] == c and "gt" in r]
        z[c] = (float(np.median(z0)),) * 2   # both keypoints lie in the horizontal entrance plane
        print(f"{CLASSES[c]}: entrance z median {z[c][0]:.4f} (std {np.std(z0)*1e3:.2f} mm)")
    for r in rows:
        if "gt" in r:
            c = r["cls"]
            p0 = ray_plane(r["T"], r["pred_uv"][0], z[c][0])
            p1 = ray_plane(r["T"], r["pred_uv"][1], z[c][1])
            g0, g1 = r["gt"]
            r["pos_mm"] = 1e3 * float(np.linalg.norm(p0[:2] - g0[:2]))
            r["yaw_deg"] = math.degrees(abs(wrap(yaw_of(p0, p1) - yaw_of(g0, g1))))

    def stats(sel, key):
        v = np.array([r[key] for r in sel if key in r])
        if not len(v):
            return "n/a"
        return f"mean {v.mean():6.2f}  median {np.median(v):6.2f}  p90 {np.percentile(v, 90):6.2f}  max {v.max():6.2f}"

    print(f"\n{n_frames} frames evaluated (every {a.step}th of val configs >= {a.val_from})")
    for c in range(3):
        sel = [r for r in rows if r["cls"] == c]
        m = sum(r["matched"] for r in sel)
        print(f"\n== {CLASSES[c]}: {m}/{len(sel)} matched (recall {m/max(len(sel),1):.3f}), {fps[c]} unmatched detections")
        print("   pixel err   ", stats(sel, "px_err"))
        if c < 2:
            for tgt in (True, False):
                s2 = [r for r in sel if r["target"] == tgt]
                if s2:
                    print(f"   [{'target' if tgt else 'distractor'}] n={len(s2)} recall {sum(r['matched'] for r in s2)/len(s2):.3f}")
                    print("      pos err mm ", stats(s2, "pos_mm"))
                    print("      yaw err deg", stats(s2, "yaw_deg"))
            bins = [0, 0.15, 0.25, 0.35, 0.5, 9]
            for lo, hi in zip(bins[:-1], bins[1:]):
                s2 = [r for r in sel if r["target"] and lo <= r["depth"] < hi]
                if s2:
                    print(f"   target depth {lo:.2f}-{hi:.2f} m  n={len(s2):4d} recall {sum(r['matched'] for r in s2)/len(s2):.3f}")
                    print("      pos err mm ", stats(s2, "pos_mm"))
                    print("      yaw err deg", stats(s2, "yaw_deg"))


if __name__ == "__main__":
    main()
