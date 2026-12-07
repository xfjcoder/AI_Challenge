#!/usr/bin/env python3
"""Acceptance test for recorded data: the camera is rigid on the wrist, so camera-in-TCP computed
from each frame's labels must be constant. A spread of millimetres means the transforms in a
frame were taken at different times.

usage: check_sync.py <dataset dir containing run_*>
"""

import glob
import json
import os
import sys

import numpy as np

from board_geometry import inv, quat_to_T


def T(d):
    return quat_to_T(d["t"], d["q_wxyz"])


frames = [f for f in glob.glob(os.path.join(sys.argv[1], "run_*", "trial_*", "frame_*.json"))
          if not f.endswith(".all.json")]
if not frames:
    sys.exit("no frames found")
derived, stored = [], []
for f in frames:
    d = json.load(open(f))
    tcp_i = inv(T(d["tcp_in_base"]))
    derived.append((tcp_i @ T(d["port_in_base"]) @ inv(T(d["port_in_cam"])))[:3, 3])
    if "cam_in_base" in d:
        stored.append((tcp_i @ T(d["cam_in_base"]))[:3, 3])
ok = True
for name, v in (("via port labels", derived), ("via cam_in_base", stored)):
    if v:
        v = 1e3 * np.array(v)
        dev = np.linalg.norm(v - np.median(v, axis=0), axis=1)
        print(f"{name}: {len(v)} frames, deviation mm median {np.median(dev):.3f} p99 {np.percentile(dev, 99):.3f} max {dev.max():.3f}")
        ok &= bool(np.percentile(dev, 99) < 0.5)
print("PASS" if ok else "FAIL: transforms within a frame are not synchronous")
sys.exit(0 if ok else 1)
