#!/usr/bin/env python3
"""How well can the plug tip position in the camera frame be recovered from detections?

The tip is rigid in the gripper and the camera is on the wrist, so the tip is at a constant camera
frame position within a trial (it changes between trials with the grasp). Per trial the detected
tip pixel is taken as the median over frames; the camera-frame position follows from the pixel ray
at an assumed depth (the median GT depth of the training trials). Errors are the camera-frame
(x, y) error in mm (x, y are about the image axes) plus what the depth assumption costs.

usage (ws_aic pixi env): eval_tip.py --det datasets/runs/det_sync.json --collected datasets/collected_v2 --val-from 24
"""

import argparse
import collections
import glob
import json
import os

import numpy as np

FX, CX, CY = 1236.631668, 576.0, 512.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True)
    ap.add_argument("--collected", required=True)
    ap.add_argument("--val-from", type=int, default=24)
    ap.add_argument("--match-px", type=float, default=30.0)
    a = ap.parse_args()
    det = json.load(open(a.det))["frames"]
    trials = collections.defaultdict(list)
    for f in det:
        trials[f["trial"]].append(f)
    runs = sorted(glob.glob(os.path.join(a.collected, "run_*")))
    ridx = {os.path.basename(r): i for i, r in enumerate(runs)}
    rows = []
    for name, fr in trials.items():
        pix, gt, found, n = [], [], 0, 0
        for f in fr:
            allj = os.path.join(a.collected, f["trial"], f["frame"] + ".all.json")
            if not os.path.exists(allj):
                continue
            g = json.load(open(allj))["tip"]["in_cam"]["t"]
            if g[2] <= 0:
                continue
            gu, gv = FX * g[0] / g[2] + CX, FX * g[1] / g[2] + CY
            gt.append(g)
            n += 1
            c = [d for d in f["det"] if d[0] == 2]
            c = [(np.hypot(d[2] - gu, d[3] - gv), d) for d in c]
            c = [x for x in c if x[0] < a.match_px]
            if c:
                pix.append(min(c, key=lambda x: x[0])[1][2:4])
                found += 1
        if not pix:
            continue
        meta = json.load(open(os.path.join(a.collected, name, "trial.json")))
        rows.append({"trial": name, "run": ridx[name.split("/")[0]], "type": meta["plug_type"],
                     "uv": np.median(pix, axis=0), "gt": np.median(gt, axis=0), "recall": found / n})
    train = [r for r in rows if r["run"] < a.val_from]
    for typ in ("sfp", "sc"):
        z0 = np.median([r["gt"][2] for r in train if r["type"] == typ])
        for split, sel in (("train", train), ("held-out", [r for r in rows if r["run"] >= a.val_from])):
            sel = [r for r in sel if r["type"] == typ]
            if not sel:
                continue
            err = []
            for r in sel:
                est = np.array([(r["uv"][0] - CX) / FX * z0, (r["uv"][1] - CY) / FX * z0])
                err.append(1e3 * (est - r["gt"][:2]))
            e = np.linalg.norm(err, axis=1)
            spread = np.std([r["gt"] for r in sel], axis=0) * 1e3
            print(f"{typ} {split:8s} n={len(sel):2d} depth {z0 * 1e3:.0f} mm (GT depth std {spread[2]:.1f} mm), recall median "
                  f"{np.median([r['recall'] for r in sel]):.2f} | xy error mm median {np.median(e):.2f} p90 "
                  f"{np.percentile(e, 90):.2f} max {e.max():.2f} | GT tip xy std across trials {spread[:2].round(1)} mm")


if __name__ == "__main__":
    main()
