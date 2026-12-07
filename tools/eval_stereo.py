#!/usr/bin/env python3
"""Plug tip by triangulation from the three wrist cameras vs ground truth (StereoCapturePolicy data).

The three images of a frame have identical stamps, so the rays are consistent even while the arm moves.
For each frame: detector on center/left/right, the plug_tip keypoints (tip, tip+15 mm along the tip x
axis) are triangulated (least squares over the rays, base frame) from the camera subsets
  C (center only, ray at the known nominal depth: the current method), LR, CLR.
Reports position and axis-direction error against the ground-truth tip pose, per plug type.

usage (ws_aic pixi env): eval_stereo.py --collected datasets/stereo_cap --weights <pt> --val-from 3
"""

import argparse
import glob
import json
import os

import numpy as np
from ultralytics import YOLO

from board_geometry import quat_to_T

FX, CX, CY = 1236.631668, 576.0, 512.0
TIP_DX = 0.015
NOMINAL_DEPTH = {"sfp": 0.27546, "sc": 0.24076}


def ray(T, uv):
    d = T[:3, :3] @ np.array([(uv[0] - CX) / FX, (uv[1] - CY) / FX, 1.0])
    return T[:3, 3], d / np.linalg.norm(d)


def triangulate(rays):
    A, b = np.zeros((3, 3)), np.zeros(3)
    for o, d in rays:
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ o
    return np.linalg.solve(A, b)


def tip_dets(model, img):
    r = model.predict(img, imgsz=480, conf=0.25, device="cpu", verbose=False)[0]
    best = None
    for c, cf, k in zip(r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.keypoints.xy.cpu().numpy()):
        if int(c) == 2 and (best is None or cf > best[0]):
            best = (cf, k.reshape(-1)[:4])
    return None if best is None else best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collected", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--val-from", type=int, default=3)
    ap.add_argument("--step", type=int, default=4)
    a = ap.parse_args()
    import cv2
    model = YOLO(a.weights)
    runs = sorted(glob.glob(os.path.join(a.collected, "run_*")))
    res = {}
    for i, run in enumerate(runs):
        if i < a.val_from:
            continue
        for trial in sorted(glob.glob(os.path.join(run, "trial_*"))):
            typ = json.load(open(os.path.join(trial, "trial.json")))["plug_type"].lower()
            for f in sorted(glob.glob(os.path.join(trial, "frame_?????.json")))[:: a.step]:
                lab = json.load(open(f))
                if "left_cam_in_base" not in lab:
                    continue
                stem = f[:-5]
                T = {"C": quat_to_T(lab["cam_in_base"]["t"], lab["cam_in_base"]["q_wxyz"]),
                     "L": quat_to_T(lab["left_cam_in_base"]["t"], lab["left_cam_in_base"]["q_wxyz"]),
                     "R": quat_to_T(lab["right_cam_in_base"]["t"], lab["right_cam_in_base"]["q_wxyz"])}
                gt = T["C"] @ quat_to_T(lab["tip_in_cam"]["t"], lab["tip_in_cam"]["q_wxyz"])
                gt_p, gt_x = gt[:3, 3], gt[:3, 0]
                det = {}
                for v, suf in (("C", ""), ("L", "_left"), ("R", "_right")):
                    d = tip_dets(model, cv2.imread(f"{stem}{suf}.png"))
                    if d is not None:
                        det[v] = d
                for name, views in (("C nominal depth", "C"), ("LR", "LR"), ("CLR", "CLR")):
                    if not all(v in det for v in views):
                        res.setdefault((typ, name), {"miss": 0, "pos": [], "ang": []})["miss"] += 1
                        continue
                    if views == "C":
                        o, dd = ray(T["C"], det["C"][:2])
                        p0 = o + dd * (NOMINAL_DEPTH[typ] / (T["C"][:3, :3] @ [0, 0, 1] @ dd))
                        o1, d1 = ray(T["C"], det["C"][2:])
                        p1 = o1 + d1 * (NOMINAL_DEPTH[typ] / (T["C"][:3, :3] @ [0, 0, 1] @ d1))
                    else:
                        p0 = triangulate([ray(T[v], det[v][:2]) for v in views])
                        p1 = triangulate([ray(T[v], det[v][2:]) for v in views])
                    axis = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-9)
                    r = res.setdefault((typ, name), {"miss": 0, "pos": [], "ang": []})
                    r["pos"].append(np.linalg.norm(p0 - gt_p) * 1e3)
                    r["ang"].append(np.degrees(np.arccos(np.clip(axis @ gt_x, -1, 1))))
    for (typ, name), r in sorted(res.items()):
        if r["pos"]:
            p, g = np.array(r["pos"]), np.array(r["ang"])
            print(f"{typ:4s} {name:16s} n={len(p):3d} miss={r['miss']:3d}  tip pos err mm: median {np.median(p):5.2f} p90 {np.percentile(p, 90):5.2f}  "
                  f"axis err deg: median {np.median(g):5.2f} p90 {np.percentile(g, 90):5.2f}")


if __name__ == "__main__":
    main()
