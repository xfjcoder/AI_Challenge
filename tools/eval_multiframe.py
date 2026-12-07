#!/usr/bin/env python3
"""Does fusing pose estimates over the frames of one trial reduce the port error?

Every frame of every val trial is run through the detector; each port estimate is back-projected
like in eval_pose.py and grouped by (trial, port). Ports are static within a trial, so the
estimates can be combined: position by per-axis median, yaw by circular mean of the unit vectors.

NOTE: association across frames uses the GT match (as eval_pose.py does), and the camera pose is
GT-derived, so this isolates the detector error.

usage (ws_aic pixi env): eval_multiframe.py --weights datasets/runs/pose480x/weights/best.pt \
    --collected datasets/collected --imgsz 480
"""

import argparse
import collections
import glob
import json
import math
import os

import numpy as np
from ultralytics import YOLO

from board_geometry import inv
from eval_pose import CLASSES, CX, CY, FX, PORT_DX, pose_T, ray_plane, wrap, yaw_of

Z = {0: 0.1793, 1: 0.0301}  # entrance plane height in base frame, from eval_pose.py


def collect(a):
    """{(run, trial, port): [estimate dicts in frame order]}, target flag included."""
    model = YOLO(a.weights)
    tracks = collections.defaultdict(list)
    for run in sorted(glob.glob(os.path.join(a.collected, "run_*")))[a.val_from:]:
        for trial in sorted(glob.glob(os.path.join(run, "trial_*"))):
            for fj in sorted(p for p in glob.glob(os.path.join(trial, "frame_*.json")) if not p.endswith(".all.json")):
                allj = fj.replace(".json", ".all.json")
                if not os.path.exists(allj):
                    continue
                d, al = json.load(open(fj)), json.load(open(allj))
                T = pose_T(d["port_in_base"]) @ inv(pose_T(d["port_in_cam"]))
                res = model.predict(fj.replace(".json", ".png"), imgsz=a.imgsz, conf=0.25, device="cpu", verbose=False)[0]
                cls = res.boxes.cls.cpu().numpy().astype(int)
                kxy = res.keypoints.xy.cpu().numpy()
                used = set()
                for name, p in al["ports"].items():
                    if not name.endswith("_entrance"):
                        continue
                    c = 0 if "sfp_port" in name else 1
                    tp = pose_T(p["in_cam"])
                    k0 = tp[:3, 3]
                    k1 = k0 + PORT_DX * tp[:3, 0]
                    if k0[2] <= 0:
                        continue
                    u, v = FX * k0[0] / k0[2] + CX, FX * k0[1] / k0[2] + CY
                    if not (0 <= u < 1152 and 0 <= v < 1024):
                        continue
                    cand = [(math.hypot(kxy[j, 0, 0] - u, kxy[j, 0, 1] - v), j)
                            for j in range(len(cls)) if cls[j] == c and j not in used]
                    cand = [x for x in cand if x[0] < 25.0]
                    if not cand:
                        continue
                    j = min(cand)[1]
                    used.add(j)
                    p0, p1 = ray_plane(T, kxy[j, 0], Z[c]), ray_plane(T, kxy[j, 1], Z[c])
                    g0, g1 = (T @ np.append(k0, 1))[:3], (T @ np.append(k1, 1))[:3]
                    tracks[(os.path.basename(run), os.path.basename(trial), name)].append({
                        "cls": c, "target": p["is_target"], "depth": float(k0[2]), "frame": os.path.basename(fj),
                        "xy": p0[:2], "yaw": yaw_of(p0, p1), "gxy": g0[:2], "gyaw": yaw_of(g0, g1),
                        "cam": T[:3, 3].copy(), "duv": (kxy[j, 0] - np.array([u, v])).tolist(),
                    })
    return tracks


def fuse(es):
    xy = np.median(np.array([e["xy"] for e in es]), axis=0)
    yaw = math.atan2(sum(math.sin(e["yaw"]) for e in es), sum(math.cos(e["yaw"]) for e in es))
    return xy, yaw


def errors(xy, yaw, ref):
    return 1e3 * float(np.linalg.norm(xy - ref["gxy"])), math.degrees(abs(wrap(yaw - ref["gyaw"])))


def fmt(v):
    v = np.array(v)
    return f"median {np.median(v):5.2f}  p90 {np.percentile(v, 90):5.2f}  max {v.max():5.2f}"


def report(label, pairs):
    if pairs:
        pos, yaw = zip(*pairs)
        print(f"  {label:34s} n={len(pos):4d} | mm {fmt(pos)} | deg {fmt(yaw)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--collected", required=True)
    ap.add_argument("--val-from", type=int, default=24)
    ap.add_argument("--imgsz", type=int, default=480)
    a = ap.parse_args()
    tracks = collect(a)

    gt_spread = max(float(np.ptp(np.array([e["gxy"] for e in es]), axis=0).max()) for es in tracks.values())
    print(f"{len(tracks)} (trial, port) tracks; max GT movement within a track {gt_spread * 1e3:.3f} mm")

    for c in (0, 1):
        sel = [es for es in tracks.values() if es[0]["cls"] == c and es[0]["target"]]
        n = [len(es) for es in sel]
        print(f"\n== {CLASSES[c]} target: {len(sel)} tracks, detections per track "
              f"min {min(n)} median {int(np.median(n))} max {max(n)}")
        cam = [float(np.ptp(np.array([e["cam"] for e in es]), axis=0).max()) for es in sel]
        print(f"  camera travel within a track (max axis): median {np.median(cam) * 1e3:.0f} mm")
        report("single frame (all)", [errors(e["xy"], e["yaw"], e) for es in sel for e in es])
        # first K detections in time order: uses only information from early in the trial
        for k in (3, 5, 10):
            report(f"first {k} detections", [errors(*fuse(es[:k]), es[0]) for es in sel])
        # K detections spread over the whole trial: benefit of viewpoint diversity (needs the approach)
        for k in (3, 5, 10):
            idx = [np.unique(np.linspace(0, len(es) - 1, k).round().astype(int)) for es in sel]
            report(f"{k} spread over trial", [errors(*fuse([es[i] for i in ix]), es[0]) for es, ix in zip(sel, idx)])
        report("all detections", [errors(*fuse(es), es[0]) for es in sel])

        # split the position error into a per-track constant part and frame-to-frame scatter
        bias = [1e3 * np.mean([e["xy"] - e["gxy"] for e in es], axis=0) for es in sel]
        resid = np.concatenate([1e3 * np.array([e["xy"] - e["gxy"] for e in es]) - b for es, b in zip(sel, bias)])
        rb = math.sqrt(np.mean([np.sum(b**2) for b in bias]))
        rs = math.sqrt(np.mean(np.sum(resid**2, axis=1)))
        print(f"  RMS position error: constant within track {rb:.2f} mm, frame-to-frame scatter {rs:.2f} mm")
        mb = np.mean(bias, axis=0)
        print(f"  mean bias over tracks, base xy: ({mb[0]:+.2f}, {mb[1]:+.2f}) mm")
        duv = np.array([e["duv"] for es in sel for e in es])
        print(f"  mean keypoint offset, image uv: ({duv[:, 0].mean():+.2f}, {duv[:, 1].mean():+.2f}) px, "
              f"std ({duv[:, 0].std():.2f}, {duv[:, 1].std():.2f})")


if __name__ == "__main__":
    main()
