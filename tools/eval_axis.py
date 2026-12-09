#!/usr/bin/env python3
"""Per-trial plug axis from stereo keypoints (tip, tip+15 mm along tip x), averaged over frames, vs ground truth.
Expressed in gripper/tcp (rigid), so the arm motion does not matter. usage: eval_axis.py --collected D --weights W --runs 9-11"""
import argparse, glob, json, os
import numpy as np
from ultralytics import YOLO
from board_geometry import quat_to_T
from eval_stereo import ray, triangulate, tip_dets

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collected", required=True); ap.add_argument("--weights", required=True)
    ap.add_argument("--first", type=int, default=9); ap.add_argument("--last", type=int, default=11); ap.add_argument("--step", type=int, default=3)
    a = ap.parse_args()
    import cv2
    model = YOLO(a.weights)
    runs = sorted(glob.glob(os.path.join(a.collected, "run_*")))[a.first:a.last + 1]
    for run in runs:
        for trial in sorted(glob.glob(os.path.join(run, "trial_*"))):
            typ = json.load(open(os.path.join(trial, "trial.json")))["plug_type"].lower()
            ax, gts, pts, gps = [], [], [], []
            for f in sorted(glob.glob(os.path.join(trial, "frame_?????.json")))[:: a.step]:
                lab = json.load(open(f))
                if "left_cam_in_base" not in lab or "tcp_in_base" not in lab: continue
                stem = f[:-5]
                T = {"C": quat_to_T(lab["cam_in_base"]["t"], lab["cam_in_base"]["q_wxyz"]),
                     "L": quat_to_T(lab["left_cam_in_base"]["t"], lab["left_cam_in_base"]["q_wxyz"]),
                     "R": quat_to_T(lab["right_cam_in_base"]["t"], lab["right_cam_in_base"]["q_wxyz"])}
                tcp = quat_to_T(lab["tcp_in_base"]["t"], lab["tcp_in_base"]["q_wxyz"])
                gt = np.linalg.inv(tcp) @ T["C"] @ quat_to_T(lab["tip_in_cam"]["t"], lab["tip_in_cam"]["q_wxyz"])
                det = {}
                for v, suf in (("C", ""), ("L", "_left"), ("R", "_right")):
                    d = tip_dets(model, cv2.imread(f"{stem}{suf}.png"))
                    if d is None: break
                    det[v] = d
                if len(det) < 3: continue
                p0 = triangulate([ray(T[v], det[v][:2]) for v in "CLR"]); p1 = triangulate([ray(T[v], det[v][2:]) for v in "CLR"])
                Ri = np.linalg.inv(tcp)
                p0t, p1t = (Ri @ np.append(p0, 1))[:3], (Ri @ np.append(p1, 1))[:3]
                ax.append((p1t - p0t) / np.linalg.norm(p1t - p0t)); gts.append(gt[:3, 0]); pts.append(p0t); gps.append(gt[:3, 3])
            if len(ax) < 5: continue
            ax, gts = np.array(ax), np.array(gts)
            m = ax.mean(0); m /= np.linalg.norm(m); g = gts.mean(0); g /= np.linalg.norm(g)
            fr = np.degrees(np.arccos(np.clip((ax * gts).sum(1), -1, 1)))
            print(f"{os.path.basename(run)[-8:]} {os.path.basename(trial)} {typ:3s} n={len(ax):3d} per-frame axis err median {np.median(fr):.2f} deg; "
                  f"trial-mean axis err {np.degrees(np.arccos(np.clip(m @ g, -1, 1))):.2f} deg; "
                  f"trial-mean pos err {1e3*np.linalg.norm(np.mean(pts,0)-np.mean(gps,0)):.2f} mm; gt axis in tcp {np.round(g,3)}")
main()
