#!/usr/bin/env python3
"""Add labels for EVERY port on the board to the collected frames.

For each frame_NNNNN.json writes frame_NNNNN.all.json next to it (originals untouched):
  ports: {name: {in_cam: {t, q_wxyz}, pixel, in_frame, depth, is_target}}  for each port link
         and its *_link_entrance frame (the connector opening)
  tip:   plug tip pose in camera + pixel (copied from the original label)

Per trial: the board pose in the base frame is recovered from the logged target port
(exact, see board_geometry.py), the camera pose in base from the logged target-in-camera
pose, then every port is placed from the engine config.

usage: reconstruct_labels.py --configs datasets/configs --collected datasets/collected
"""

import argparse
import glob
import json
import os

import numpy as np

from board_geometry import board_ports, inv, load_trials, quat_to_T, target_name

FX, FY, CX, CY = 1236.631668, 1236.631469, 576.0, 512.0
W, H = 1152, 1024


def T_to_dict(m):
    r = m[:3, :3]
    tr = np.trace(r)
    if tr > 0:
        s = 2 * np.sqrt(tr + 1)
        q = [s / 4, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(r)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1 + r[i, i] - r[j, j] - r[k, k])
        q = [0.0] * 4
        q[1 + i] = s / 4
        q[0] = (r[k, j] - r[j, k]) / s
        q[1 + j] = (r[j, i] + r[i, j]) / s
        q[1 + k] = (r[k, i] + r[i, k]) / s
    return {"t": [float(v) for v in m[:3, 3]], "q_wxyz": [float(v) for v in q]}


def project(p):
    if p[2] <= 0:
        return None, False
    u, v = FX * p[0] / p[2] + CX, FY * p[1] / p[2] + CY
    return [float(u), float(v)], bool(0 <= u < W and 0 <= v < H)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", required=True)
    ap.add_argument("--collected", required=True)
    a = ap.parse_args()
    n_frames = n_trials = 0
    for i, j, board, task, t_base_target, _, tdir in load_trials(a.configs, a.collected):
        ports = board_ports(board)
        tname = target_name(task)
        t_base_board = t_base_target @ inv(ports[tname])
        t_base_ports = {k: t_base_board @ v for k, v in ports.items()}
        for f in sorted(glob.glob(os.path.join(tdir, "frame_*.json"))):
            if f.endswith(".all.json"):
                continue
            d = json.load(open(f))
            t_base_cam = quat_to_T(d["port_in_base"]["t"], d["port_in_base"]["q_wxyz"]) @ inv(
                quat_to_T(d["port_in_cam"]["t"], d["port_in_cam"]["q_wxyz"])
            )
            t_cam_base = inv(t_base_cam)
            out = {}
            for name, t_base in t_base_ports.items():
                t_cam = t_cam_base @ t_base
                px, vis = project(t_cam[:3, 3])
                out[name] = {
                    "in_cam": T_to_dict(t_cam),
                    "pixel": px,
                    "in_frame": vis,
                    "depth": float(t_cam[2, 3]),
                    "is_target": name == tname or name == tname + "_entrance",
                }
            tip = quat_to_T(d["tip_in_cam"]["t"], d["tip_in_cam"]["q_wxyz"])
            tip_px, tip_vis = project(tip[:3, 3])
            with open(f.replace(".json", ".all.json"), "w") as fh:
                json.dump({"ports": out, "tip": {"in_cam": d["tip_in_cam"], "pixel": tip_px, "in_frame": tip_vis}, "target": tname}, fh)
            n_frames += 1
        n_trials += 1
    print(f"wrote {n_frames} frame labels for {n_trials} trials")


if __name__ == "__main__":
    main()
