#!/usr/bin/env python3
"""Constants a ground-truth-free policy needs, measured from labelled frames (one value per plug type).

  port link rotation  R = Rz(heading) @ R0, heading = direction of the link x axis in the base frame
                      (R0 is constant: ports are only rotated about the vertical)
  tip in gripper/tcp  rigid transform (median over trials; its spread is the grasp variation)
  tip depth in camera nominal depth used to turn the tip pixel into a position

usage (ws_aic pixi env): calibrate_vision.py --collected datasets/collected_v2
"""

import argparse
import glob
import json
import os

import numpy as np
from transforms3d.quaternions import mat2quat, quat2mat

from board_geometry import inv
from eval_pose import pose_T


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def mean_rot(mats):
    qs = np.array([mat2quat(m) for m in mats])
    qs *= np.sign(qs @ qs[0])[:, None]
    q = qs.mean(0)
    return quat2mat(q / np.linalg.norm(q)), qs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collected", required=True)
    a = ap.parse_args()
    out = {}
    for typ in ("sfp", "sc"):
        R0s, tips, tcp_cam, depth = [], [], [], []
        for tr in sorted(glob.glob(os.path.join(a.collected, "run_*", "trial_*"))):
            if json.load(open(os.path.join(tr, "trial.json")))["plug_type"] != typ:
                continue
            fs = sorted(p for p in glob.glob(tr + "/frame_*.json") if not p.endswith(".all.json"))[:8]
            for p in fs:
                d = json.load(open(p))
                cam = pose_T(d["cam_in_base"])
                port = pose_T(d["port_in_base"])
                heading = np.arctan2(port[1, 0], port[0, 0])
                R0s.append(rz(-heading) @ port[:3, :3])
                tip = cam @ pose_T(d["tip_in_cam"])
                tcp = pose_T(d["tcp_in_base"])
                tips.append(inv(tcp) @ tip)
                tcp_cam.append(inv(tcp) @ cam)
                depth.append(pose_T(d["tip_in_cam"])[2, 3])
        R0, q0 = mean_rot(R0s)
        Rt, qt = mean_rot([t[:3, :3] for t in tips])
        tt = np.array([t[:3, 3] for t in tips])
        Rc, _ = mean_rot([t[:3, :3] for t in tcp_cam])
        tc = np.array([t[:3, 3] for t in tcp_cam])
        ang = lambda R, Rs: np.degrees([np.arccos(np.clip((np.trace(R.T @ m) - 1) / 2, -1, 1)) for m in Rs])
        print(f"\n== {typ}: {len(tips)} frames")
        print(f"port R0 spread deg: max {ang(R0, R0s).max():.3f}")
        print(f"tip_in_tcp t mean {tt.mean(0).round(5)} std mm {(tt.std(0) * 1e3).round(2)}; rot spread deg median {np.median(ang(Rt, [t[:3, :3] for t in tips])):.2f} max {ang(Rt, [t[:3, :3] for t in tips]).max():.2f}")
        print(f"camera_in_tcp t spread mm {(tc.std(0) * 1e3).round(3)}")
        out[typ] = {"port_R0_wxyz": mat2quat(R0).round(6).tolist(), "tip_in_tcp_t": tt.mean(0).round(5).tolist(),
                    "tip_in_tcp_q_wxyz": mat2quat(Rt).round(6).tolist(), "tip_depth_m": float(np.median(depth)),
                    "cam_in_tcp_t": tc.mean(0).round(5).tolist(), "cam_in_tcp_q_wxyz": mat2quat(Rc).round(6).tolist()}
    print("\n" + json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
