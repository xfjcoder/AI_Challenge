#!/usr/bin/env python3
"""Accuracy of the ground-truth-free perception (aic_example_policies/ros/vision_geometry.py) on
recorded frames. Only the robot TF (camera and gripper poses) and cached detections go into the
estimators; ground truth is used for scoring only.

Per trial the frames are fed in time order until the estimated tip height above the port link is
below --freeze (the policy freezes its estimate there) or the frames run out.

usage (ws_aic pixi env): eval_vision_pipeline.py --det datasets/runs/det_sync.json --collected datasets/collected_v2 --val-from 24
"""

import argparse
import collections
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "aic_example_policies", "aic_example_policies", "ros"))
import vision_geometry as vg  # noqa: E402


def pose(d):
    return vg.transform(d["t"], d["q_wxyz"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True)
    ap.add_argument("--collected", required=True)
    ap.add_argument("--val-from", type=int, default=24)
    ap.add_argument("--freeze", type=float, default=0.05, help="stop feeding frames below this tip height, m")
    ap.add_argument("--max-frames", type=int, default=10000)
    a = ap.parse_args()
    det = collections.defaultdict(dict)
    runs = sorted(glob.glob(os.path.join(a.collected, "run_*")))
    ridx = {os.path.basename(r): i for i, r in enumerate(runs)}
    for f in json.load(open(a.det))["frames"]:
        det[f["trial"]][f["frame"]] = f["det"]
    rows = []
    for trial, frames in sorted(det.items()):
        meta = json.load(open(os.path.join(a.collected, trial, "trial.json")))
        typ, name = meta["plug_type"], meta["port_name"]
        port, tip = vg.PortTracker(typ), vg.TipTracker()
        gt_tip, gt_port, last = [], None, None
        fed = 0
        for stem in sorted(frames):
            lab = json.load(open(os.path.join(a.collected, trial, stem + ".json")))
            Tc, Ttcp = pose(lab["cam_in_base"]), pose(lab["tcp_in_base"])
            tip_nom = Ttcp @ vg.tip_in_tcp(typ, Tc, Ttcp, None, use_pixel=False)
            height = tip_nom[2, 3] - vg.Z_LINK[typ]
            if fed >= 20 and height < a.freeze or fed >= a.max_frames:
                break
            port.add(stem, Tc, frames[stem])
            tip.add(frames[stem])
            gt_tip.append(np.linalg.inv(Ttcp) @ Tc @ pose(lab["tip_in_cam"]))
            gp = pose(lab["port_in_base"])
            gt_port = (gp[:2, 3], math.atan2(gp[1, 0], gp[0, 0]))
            last = (Tc, Ttcp)
            fed += 1
        al = json.load(open(os.path.join(a.collected, trial, "frame_00000.all.json")))
        n_same = sum(1 for n in al["ports"] if n.endswith("_entrance") and (typ + "_port") in n)
        r = {"trial": trial, "run": ridx[trial.split("/")[0]], "type": typ, "fed": fed, "single": n_same <= (2 if typ == "sfp" else 1)}
        ref = None
        res = port.target(name, ref)
        if res is not None:
            xy, h, note = res
            r.update(found=True, note=note, err=1e3 * (xy - gt_port[0]), pos=1e3 * float(np.linalg.norm(xy - gt_port[0])),
                     yaw=math.degrees(abs(vg.wrap(h - gt_port[1]))), yaw_s=math.degrees(vg.wrap(h - gt_port[1])))
        else:
            r.update(found=False, n_clusters=len(port.clusters))
        pix = tip.pixel()
        g = np.median([t[:3, 3] for t in gt_tip], axis=0)
        r["tip_nominal"] = 1e3 * np.linalg.norm((np.array(vg.CONST[typ]["tip_in_tcp_t"]) - g)[:2])
        if pix is not None:
            for k, depth in (("tip_pix_xy", False), ("tip_pix_xyz", True)):
                t = vg.tip_in_tcp(typ, last[0], last[1], pix, True, depth)[:3, 3]
                r[k] = 1e3 * np.linalg.norm((t - g)[:2])
                r[k + "_z"] = 1e3 * abs(t[2] - g[2])
        rows.append(r)

    def q(v):
        v = np.array(v)
        return f"{np.median(v):5.2f} / {np.percentile(v, 90):5.2f} / {v.max():5.2f}" if len(v) else "   n/a"

    for typ in ("sfp", "sc"):
        for split in ("train", "held-out"):
            s = [r for r in rows if r["type"] == typ and (r["run"] >= a.val_from) == (split == "held-out")]
            if not s:
                continue
            ok = [r for r in s if r["found"]]
            right = [r for r in ok if r["pos"] < 5.0]
            print(f"{typ} {split:8s} n={len(s):2d} target found {len(ok)}/{len(s)} (right port {len(right)}), "
                  f"unpaired {sum(r['note'] == 'unpaired' for r in ok)}, frames fed median {int(np.median([r['fed'] for r in s]))}")
            print(f"    port pos mm (med/p90/max) {q([r['pos'] for r in right])} | yaw deg {q([r['yaw'] for r in right])}")
            t = [r for r in s if "tip_pix_xy" in r]
            print(f"    tip xy error mm: nominal {q([r['tip_nominal'] for r in s])} | from pixel {q([r['tip_pix_xy'] for r in t])}"
                  f" | tip z error mm: nominal-z {q([r['tip_pix_xy_z'] for r in t])} from-depth {q([r['tip_pix_xyz_z'] for r in t])}")
            one = [r for r in s if r["single"]]
            if one:
                okk = [r for r in one if r["found"] and r["pos"] < 5.0]
                e = np.array([r["err"] for r in okk])
                print(f"    no distractor trials: {len(okk)}/{len(one)} right port, pos {q([r['pos'] for r in okk])}"
                      + (f", mean error (x, y) mm {e.mean(0).round(2)}, std {e.std(0).round(2)}" if len(e) else ""))
                if os.environ.get("PER_TRIAL"):
                    for r in okk:
                        print("      ", r["trial"][-24:], f"pos {r['pos']:.2f} yaw {r['yaw_s']:+.2f} fed {r['fed']}")
                ys = np.array([r["yaw_s"] for r in okk])
                if len(ys):
                    print(f"    signed yaw error deg (no distractor): mean {ys.mean():+.2f} std {ys.std():.2f} median {np.median(ys):+.2f}; after removing the mean: p90 {np.percentile(np.abs(ys - ys.mean()), 90):.2f}")
            bad = [(r['trial'][-24:], round(r.get('pos', -1), 1)) for r in s if not r['found'] or r['pos'] >= 5.0]
            if bad:
                print("    wrong or missing:", bad)


if __name__ == "__main__":
    main()
