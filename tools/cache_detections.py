#!/usr/bin/env python3
"""Run the pose detector once over every collected frame and cache the raw detections, so that
estimator experiments (tools/compare_fusion.py) take seconds and never re-run inference.

Output: one JSON {meta, frames: [{run_idx, trial, frame, det: [[cls, conf, u0, v0, u1, v1], ...]}]}

usage (ws_aic pixi env): cache_detections.py --weights datasets/runs/pose480x/weights/best.pt \
    --collected datasets/collected --out datasets/runs/det_pose480x.json
"""

import argparse
import glob
import json
import os

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--collected", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=480)
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()
    model = YOLO(a.weights)
    frames = []
    for ri, run in enumerate(sorted(glob.glob(os.path.join(a.collected, "run_*")))):
        for trial in sorted(glob.glob(os.path.join(run, "trial_*"))):
            for png in sorted(glob.glob(os.path.join(trial, "frame_*.png"))):
                r = model.predict(png, imgsz=a.imgsz, conf=a.conf, device="cpu", verbose=False)[0]
                cls, conf = r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()
                k = r.keypoints.xy.cpu().numpy()
                det = [[int(cls[j]), float(conf[j]), *map(float, k[j].reshape(-1))] for j in range(len(cls))]
                frames.append({"run_idx": ri, "trial": os.path.relpath(trial, a.collected),
                               "frame": os.path.basename(png)[:-4], "det": det})
        print(f"run {ri} done, {len(frames)} frames", flush=True)
    with open(a.out, "w") as f:
        json.dump({"meta": vars(a), "frames": frames}, f)


if __name__ == "__main__":
    main()
