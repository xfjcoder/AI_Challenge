#!/usr/bin/env python3
"""Compare multi-frame fusion estimators x observation windows on cached detections.

Protocol
  * Windows only use frames up to a point of the trial (tip height above the target entrance).
  * Association is GT-free: per trial and port class, back-projected detections are clustered in
    the base frame. Only the final choice of WHICH cluster is the target uses GT (target selection
    is a separate, still open problem). A target with no cluster within --gate counts as a miss.
  * The estimator is chosen on the training layouts and reported on the held-out ones.
  * Camera poses are used as recorded, i.e. including the image/TF timing noise of the data.

usage (ws_aic pixi env): compare_fusion.py --det datasets/runs/det_pose480x.json --collected datasets/collected
"""

import argparse
import math

import numpy as np
from scipy.optimize import least_squares

from board_geometry import inv
from eval_pose import CLASSES, FX, PORT_DX, ray_plane, wrap, yaw_of
from fusion_data import load, project

Z = {0: 0.1793, 1: 0.0301}  # entrance plane height in base frame
APPROACH_FRAMES = 20  # QualPolicy phase 1: 5 s at one frame per 0.25 s
WINDOWS = [("approach only", None), ("until tip 50 mm", 0.050), ("until tip 20 mm", 0.020),
           ("until tip 5 mm", 0.005), ("whole trial (ref)", -9.0)]


def window(frames, h):
    if h is None:
        return frames[:APPROACH_FRAMES]
    for i, f in enumerate(frames):
        if i >= APPROACH_FRAMES and f["height"] is not None and f["height"] < h:
            return frames[:i]
    return frames


def observations(frames, cls):
    out = []
    for fi, f in enumerate(frames):
        for d in f["det"]:
            if d[0] != cls:
                continue
            uv = np.array(d[2:6]).reshape(2, 2)
            p0, p1 = ray_plane(f["T"], uv[0], Z[cls]), ray_plane(f["T"], uv[1], Z[cls])
            out.append({"frame": fi, "conf": d[1], "uv": uv, "xy": p0[:2], "yaw": yaw_of(p0, p1),
                        "Ti": inv(f["T"]), "depth": float(np.linalg.norm(p0 - f["T"][:3, 3])), "z": Z[cls]})
    return out


def cluster(obs, radius):
    """Greedy: join the closest cluster (running median) within radius, one detection per frame each."""
    cl = []
    for o in obs:
        best, bd = None, radius
        for c in cl:
            d = np.linalg.norm(o["xy"] - c["center"])
            if d < bd and c["obs"][-1]["frame"] != o["frame"]:
                best, bd = c, d
        if best is None:
            cl.append({"obs": [o], "center": o["xy"]})
        else:
            best["obs"].append(o)
            best["center"] = np.median([x["xy"] for x in best["obs"]], axis=0)
    return cl


def circ(yaws, w):
    return math.atan2(np.dot(w, np.sin(yaws)), np.dot(w, np.cos(yaws)))


def arrays(obs):
    return np.array([o["xy"] for o in obs]), np.array([o["yaw"] for o in obs])


def est_median(obs):
    xy, yaw = arrays(obs)
    return np.median(xy, 0), circ(yaw, np.ones(len(obs)))


def est_mean(obs):
    xy, yaw = arrays(obs)
    return xy.mean(0), circ(yaw, np.ones(len(obs)))


def est_geomedian(obs):
    xy, yaw = arrays(obs)
    m = np.median(xy, 0)
    for _ in range(50):
        w = 1 / np.maximum(np.linalg.norm(xy - m, axis=1), 1e-5)
        m = w @ xy / w.sum()
    return m, circ(yaw, np.ones(len(obs)))


def est_trimmed(obs):
    xy, yaw = arrays(obs)
    d = np.linalg.norm(xy - np.median(xy, 0), axis=1)
    keep = d <= max(2.0 * np.median(d), 1e-3)
    return xy[keep].mean(0), circ(yaw[keep], np.ones(keep.sum()))


def _weighted(obs, w):
    xy, yaw = arrays(obs)
    return w @ xy / w.sum(), circ(yaw, w)


def est_conf(obs):
    return _weighted(obs, np.array([o["conf"] ** 2 for o in obs]))


def est_depth(obs):
    return _weighted(obs, np.array([o["depth"] ** -2 for o in obs]))


def est_reproj(obs):
    """Fit one planar port pose (x, y, yaw) to all pixel observations, Huber loss."""
    xy0, yaw0 = est_median(obs)

    def res(p):
        a = np.array([p[0], p[1], obs[0]["z"], 1.0])
        b = a + [PORT_DX * math.cos(p[2]), PORT_DX * math.sin(p[2]), 0, 0]
        return np.concatenate([np.concatenate([project((o["Ti"] @ a)[:3]), project((o["Ti"] @ b)[:3])])
                               - o["uv"].reshape(-1) for o in obs])

    s = least_squares(res, [xy0[0], xy0[1], yaw0], loss="huber", f_scale=3.0, x_scale=[0.002, 0.002, 0.02])
    return s.x[:2], wrap(s.x[2])


ESTIMATORS = {"median": est_median, "mean": est_mean, "geometric median": est_geomedian,
              "trimmed mean": est_trimmed, "conf-weighted": est_conf, "depth-weighted": est_depth,
              "reprojection fit": est_reproj}


def tracks(trials, a):
    """One entry per (trial, window): the cluster selected for the target, or None."""
    out = []
    for name, frames in trials.items():
        tgt = next((p for f in frames for p in f["ports"].values() if p["target"]), None)
        if tgt is None:
            continue
        seen = sum(p["in_image"] for f in frames for p in f["ports"].values() if p["target"])
        for wname, h in WINDOWS:
            cl = [c for c in cluster(observations(window(frames, h), tgt["cls"]), a.radius) if len(c["obs"]) >= a.min_obs]
            cand = [c for c in cl if np.linalg.norm(c["center"] - tgt["g0"][:2]) < a.gate]
            sel = max(cand, key=lambda c: len(c["obs"])) if cand else None
            out.append({"trial": name, "val": frames[0]["run_idx"] >= a.val_from, "window": wname, "cls": tgt["cls"],
                        "obs": sel["obs"] if sel else None, "seen": seen, "n_clusters": len(cl),
                        "n_real": sum(1 for p in frames[0]["ports"].values() if p["cls"] == tgt["cls"]),
                        "gxy": tgt["g0"][:2], "gyaw": yaw_of(tgt["g0"], tgt["g1"])})
    return out


def score(ts, fn):
    pos, yaw = [], []
    for t in ts:
        if t["obs"] is None:
            continue
        xy, y = fn(t["obs"])
        pos.append(1e3 * float(np.linalg.norm(xy - t["gxy"])))
        yaw.append(math.degrees(abs(wrap(y - t["gyaw"]))))
    return np.array(pos), np.array(yaw)


def row(label, ts, pos, yaw):
    miss = sum(t["obs"] is None for t in ts)
    q = lambda v: f"{np.median(v):5.2f} {np.percentile(v, 90):5.2f} {v.max():5.2f}"
    within = lambda lim: (pos <= lim).sum() / len(ts)
    print(f"  {label:20s} n={len(ts):3d} miss={miss:2d} | mm {q(pos)} | deg {q(yaw)} | <=1mm {within(1):.2f} <=2mm {within(2):.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True)
    ap.add_argument("--collected", required=True)
    ap.add_argument("--val-from", type=int, default=24)
    ap.add_argument("--radius", type=float, default=0.008, help="clustering radius, m")
    ap.add_argument("--gate", type=float, default=0.008, help="max cluster-to-target distance, m")
    ap.add_argument("--min-obs", type=int, default=3)
    a = ap.parse_args()
    ts = tracks(load(a.det, a.collected), a)

    print("columns: median p90 max; <=Xmm = fraction of ALL tracks (misses count as failures)")
    never = [t["trial"] for t in ts if t["window"] == WINDOWS[0][0] and t["seen"] == 0]
    print(f"targets never inside the image ({len(never)}): {never}")

    print("\n### 1. choose estimator: TRAIN layouts, window 'until tip 20 mm'")
    sel = [t for t in ts if not t["val"] and t["window"] == "until tip 20 mm"]
    results = {}
    for name, fn in ESTIMATORS.items():
        pos, yaw = score(sel, fn)
        results[name] = pos
        row(name, sel, pos, yaw)

    for split in (False, True):
        print(f"\n### 2. windows, {'HELD-OUT' if split else 'TRAIN'} layouts")
        for name in ("mean", "median", "reprojection fit"):
            print(f" -- {name}")
            for wname, _ in WINDOWS:
                s = [t for t in ts if t["val"] == split and t["window"] == wname]
                row(wname, s, *score(s, ESTIMATORS[name]))

    print("\n### 3. per port type, both splits, window 'until tip 20 mm', mean")
    for split in (False, True):
        for c in (0, 1):
            s = [t for t in ts if t["val"] == split and t["window"] == "until tip 20 mm" and t["cls"] == c]
            row(f"{'held-out' if split else 'train'} {CLASSES[c]}", s, *score(s, est_mean))

    s = [t for t in ts if t["window"] == "until tip 20 mm"]
    extra = [t["n_clusters"] - t["n_real"] for t in s]
    print(f"\nassociation: clusters minus real same-class ports per trial: median {np.median(extra):.0f}, "
          f"trials with more clusters than ports {sum(e > 0 for e in extra)}/{len(s)}")
    print("missed targets (until tip 20 mm):", [(t["trial"], f"seen {t['seen']}") for t in s if t["obs"] is None])


if __name__ == "__main__":
    main()
