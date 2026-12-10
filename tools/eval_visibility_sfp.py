#!/usr/bin/env python3
"""When can each wrist camera see the SC port and the plug tip together? (stereo_cap2 data, SFP trials, by tip height above the port.)"""
import glob, json, os, sys
import numpy as np
from ultralytics import YOLO
from board_geometry import quat_to_T
FX, CX, CY = 1236.631668, 576.0, 512.0
model = YOLO(sys.argv[2]); import cv2
bins = [(0, 10), (10, 20), (20, 35), (35, 60), (60, 100), (100, 400)]
acc = {v: {b: [0, 0, 0, 0, 0] for b in bins} for v in "CLR"}  # n, port in frame (GT), port detected, tip detected, both detected
for run in sorted(glob.glob(os.path.join(sys.argv[1], "run_*"))):
    for trial in sorted(glob.glob(os.path.join(run, "trial_*"))):
        if json.load(open(os.path.join(trial, "trial.json")))["plug_type"].lower() != "sfp": continue
        for f in sorted(glob.glob(os.path.join(trial, "frame_?????.json")))[::6]:
            lab = json.load(open(f))
            if "left_cam_in_base" not in lab: continue
            Tc = quat_to_T(lab["cam_in_base"]["t"], lab["cam_in_base"]["q_wxyz"])
            tip_b = (Tc @ quat_to_T(lab["tip_in_cam"]["t"], lab["tip_in_cam"]["q_wxyz"]))[:3, 3]
            port_b = quat_to_T(lab["port_in_base"]["t"], lab["port_in_base"]["q_wxyz"])[:3, 3]
            h = 1e3 * (tip_b[2] - port_b[2]); b = next((b for b in bins if b[0] <= h < b[1]), None)
            if b is None: continue
            for v, suf, key in (("C", "", "cam_in_base"), ("L", "_left", "left_cam_in_base"), ("R", "_right", "right_cam_in_base")):
                T = quat_to_T(lab[key]["t"], lab[key]["q_wxyz"])
                pc = (np.linalg.inv(T) @ np.append(port_b, 1))[:3]
                u, w = CX + FX * pc[0] / pc[2], CY + FX * pc[1] / pc[2]
                inframe = pc[2] > 0 and 0 <= u < 1152 and 0 <= w < 1024
                r = model.predict(cv2.imread(f"{f[:-5]}{suf}.png"), imgsz=480, conf=0.25, device="cpu", verbose=False)[0]
                cls = set(int(c) for c in r.boxes.cls.cpu().numpy())
                a = acc[v][b]; a[0] += 1; a[1] += inframe; a[2] += 0 in cls; a[3] += 2 in cls; a[4] += (0 in cls and 2 in cls)
print("SFP trials: share of frames (%), by tip height above the port link (mm)")
print("height   cam  n   port in image(GT)  port detected  tip detected  both detected")
for b in bins:
    for v in "CLR":
        n, *c = acc[v][b]
        if n: print(f"{b[0]:3d}-{b[1]:3d}  {v}  {n:3d}   " + "   ".join(f"{100*x/n:5.0f}" for x in c))
