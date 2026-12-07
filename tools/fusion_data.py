"""Join cached detections (tools/cache_detections.py) with the labels. Shared by the offline studies."""

import glob
import json
import os

import numpy as np

from board_geometry import inv
from eval_pose import CX, CY, FX, PORT_DX, pose_T


def project(p):
    return np.array([FX * p[0] / p[2] + CX, FX * p[1] / p[2] + CY])


def load(det_path, collected):
    """{trial: [frame dict in time order]}. Each frame has the camera pose T (base<-cam), stamp, tip
    height above the target entrance, camera-frame GT ports (with pixel and pixel velocity) and detections."""
    dets = json.load(open(det_path))["frames"]
    trials = {}
    for fr in dets:
        stem = os.path.join(collected, fr["trial"], fr["frame"])
        if not os.path.exists(stem + ".all.json"):
            continue
        d, al = json.load(open(stem + ".json")), json.load(open(stem + ".all.json"))
        T = pose_T(d["port_in_base"]) @ inv(pose_T(d["port_in_cam"]))
        tip_z = (T @ np.append(al["tip"]["in_cam"]["t"], 1))[2]
        ports, height = {}, None
        for name, p in al["ports"].items():
            if not name.endswith("_entrance"):
                continue
            tp = pose_T(p["in_cam"])
            k0, k1 = tp[:3, 3], tp[:3, 3] + PORT_DX * tp[:3, 0]
            g0, g1 = (T @ np.append(k0, 1))[:3], (T @ np.append(k1, 1))[:3]
            if p["is_target"]:
                height = float(tip_z - g0[2])
            uv = project(k0) if k0[2] > 0 else None
            ports[name] = {"cls": 0 if "sfp_port" in name else 1, "target": p["is_target"], "g0": g0, "g1": g1,
                           "uv": uv, "vel": None,
                           "in_image": bool(uv is not None and 0 <= uv[0] < 1152 and 0 <= uv[1] < 1024)}
        trials.setdefault(fr["trial"], []).append(
            {"run_idx": fr["run_idx"], "stamp": d["stamp"], "T": T, "height": height, "ports": ports, "det": fr["det"]})
    for frames in trials.values():
        frames.sort(key=lambda f: f["stamp"])
        for i, f in enumerate(frames):  # GT pixel velocity by central difference, px/s
            a, b = frames[max(i - 1, 0)], frames[min(i + 1, len(frames) - 1)]
            for n, p in f["ports"].items():
                pa, pb = a["ports"].get(n), b["ports"].get(n)
                if pa and pb and pa["uv"] is not None and pb["uv"] is not None and b["stamp"] > a["stamp"]:
                    p["vel"] = (pb["uv"] - pa["uv"]) / (b["stamp"] - a["stamp"])
    return trials


def match(frame, match_px=25.0):
    """[(port name, port, detection)] by nearest same-class keypoint 0, one-to-one."""
    used, out = set(), []
    for name, p in frame["ports"].items():
        if not p["in_image"]:
            continue
        cand = [(np.hypot(*(np.array(d[2:4]) - p["uv"])), j) for j, d in enumerate(frame["det"])
                if d[0] == p["cls"] and j not in used]
        cand = [c for c in cand if c[0] < match_px]
        if cand:
            j = min(cand)[1]
            used.add(j)
            out.append((name, p, frame["det"][j]))
    return out
