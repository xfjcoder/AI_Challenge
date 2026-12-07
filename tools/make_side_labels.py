#!/usr/bin/env python3
"""Labels for the left/right wrist camera images of StereoCapturePolicy data.

Needs frame_NNNNN.all.json (tools/reconstruct_labels.py, labels in the center camera frame). For each
frame writes frame_NNNNN_left.all.json / _right.all.json with every pose re-expressed in that camera:
  T_side<-center = inv(T_base<-side) @ T_base<-center     (both logged in frame_NNNNN.json)
The camera frames are all 1152x1024 with the same intrinsics, so make_yolo_pose.py works on them.

usage: make_side_labels.py --collected datasets/stereo_cap
"""

import argparse
import glob
import json
import os

import numpy as np

from board_geometry import inv, quat_to_T
from reconstruct_labels import T_to_dict, project


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collected", required=True)
    a = ap.parse_args()
    n = 0
    for allj in sorted(glob.glob(os.path.join(a.collected, "run_*", "trial_*", "frame_?????.all.json"))):
        d = json.load(open(allj))
        lab = json.load(open(allj.replace(".all.json", ".json")))
        if "left_cam_in_base" not in lab:
            continue
        T_base_c = quat_to_T(lab["cam_in_base"]["t"], lab["cam_in_base"]["q_wxyz"])
        for side in ("left", "right"):
            T_base_s = quat_to_T(lab[f"{side}_cam_in_base"]["t"], lab[f"{side}_cam_in_base"]["q_wxyz"])
            T = inv(T_base_s) @ T_base_c
            out = {"ports": {}, "tip": {}, "target": d["target"]}
            for name, p in d["ports"].items():
                t = T @ quat_to_T(p["in_cam"]["t"], p["in_cam"]["q_wxyz"])
                out["ports"][name] = {"in_cam": T_to_dict(t), "is_target": p.get("is_target", False)}
            t = T @ quat_to_T(d["tip"]["in_cam"]["t"], d["tip"]["in_cam"]["q_wxyz"])
            out["tip"] = {"in_cam": T_to_dict(t)}
            json.dump(out, open(allj.replace(".all.json", f"_{side}.all.json"), "w"))
            n += 1
    print("wrote", n, "side label files")


if __name__ == "__main__":
    main()
