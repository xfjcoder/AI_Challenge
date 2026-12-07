#!/usr/bin/env python3
"""How perception behaves close to the port (tip height above the port link): per height bin the
detection rate of the target port class and of the plug tip, the per-frame port position error, and
the fused estimate error when frames are fed until the tip is below a given height (FREEZE).
Same inputs as eval_vision_pipeline.py (cached detections + recorded frames); ground truth scores only.

usage (ws_aic pixi env): eval_close_range.py --det datasets/runs/det_v2.json --collected datasets/collected_v2
"""
import argparse, collections, glob, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "aic_example_policies", "aic_example_policies", "ros"))
import vision_geometry as vg  # noqa: E402

BINS = [(0.20, 1.0), (0.10, 0.20), (0.05, 0.10), (0.03, 0.05), (0.015, 0.03), (-1.0, 0.015)]
FREEZES = [0.10, 0.05, 0.03, 0.015, 0.0]


def pose(d):
    return vg.transform(d["t"], d["q_wxyz"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True)
    ap.add_argument("--collected", required=True)
    a = ap.parse_args()
    det = collections.defaultdict(dict)
    for f in json.load(open(a.det))["frames"]:
        det[f["trial"]][f["frame"]] = f["det"]
    per_bin = {t: {b: {"n": 0, "port": 0, "tip": 0, "perr": [], "tipdev": []} for b in BINS} for t in ("sfp", "sc")}
    fused = {t: {h: {"pos": [], "yaw": [], "found": 0, "n": 0} for h in FREEZES} for t in ("sfp", "sc")}
    for trial, frames in sorted(det.items()):
        meta = json.load(open(os.path.join(a.collected, trial, "trial.json")))
        typ, name = meta["plug_type"], meta["port_name"]
        al = json.load(open(os.path.join(a.collected, trial, "frame_00000.all.json")))
        if sum(1 for n in al["ports"] if n.endswith("_entrance") and (typ + "_port") in n) > (2 if typ == "sfp" else 1):
            continue  # distractor trials excluded: the target is unambiguous
        labs, hs = {}, {}
        for stem in sorted(frames):
            lab = json.load(open(os.path.join(a.collected, trial, stem + ".json")))
            Tc, Ttcp = pose(lab["cam_in_base"]), pose(lab["tcp_in_base"])
            hs[stem] = (Ttcp @ vg.tip_in_tcp(typ, Tc, Ttcp, None, use_pixel=False))[2, 3] - vg.Z_LINK[typ]
            labs[stem] = (Tc, pose(lab["port_in_base"]))
        stems = sorted(frames)
        tip_pix = np.median([d[2:4] for s in stems for d in frames[s] if d[0] == vg.TIP_CLASS], axis=0) if any(d[0] == vg.TIP_CLASS for s in stems for d in frames[s]) else None
        for s in stems:
            Tc, gp = labs[s]
            b = next(b for b in BINS if b[0] <= hs[s] < b[1]) if hs[s] >= BINS[-1][0] else BINS[-1]
            r = per_bin[typ][b]
            r["n"] += 1
            ports = [d for d in frames[s] if d[0] == vg.PORT_CLASS[typ]]
            errs = [1e3 * np.linalg.norm(vg.ray_plane(Tc, d[2:4], vg.Z_ENTRANCE[typ])[:2] - gp[:2, 3]) for d in ports]
            near = [e for e in errs if e < 5.0] if typ == "sc" else [e for e in errs if e < 30.0]  # sfp: either port of the card
            if near:
                r["port"] += 1
                r["perr"].append(min(near))
            tips = [d for d in frames[s] if d[0] == vg.TIP_CLASS]
            if tips:
                r["tip"] += 1
                if tip_pix is not None:
                    r["tipdev"].append(min(np.linalg.norm(np.array(d[2:4]) - tip_pix) for d in tips))
        for H in FREEZES:
            port = vg.PortTracker(typ)
            for s in stems:
                if hs[s] < H:
                    break
                port.add(s, labs[s][0], frames[s])
            f = fused[typ][H]
            f["n"] += 1
            gp = labs[stems[0]][1]
            res = port.target(name, None)
            if res is not None:
                xy, h, _ = res
                if np.linalg.norm(xy - gp[:2, 3]) < 5e-3:
                    f["found"] += 1
                    f["pos"].append(1e3 * np.linalg.norm(xy - gp[:2, 3]))
                    f["yaw"].append(math.degrees(abs(vg.wrap(h - math.atan2(gp[1, 0], gp[0, 0])))))
    for typ in ("sfp", "sc"):
        print(f"\n== {typ}: detection by tip height above the port link (no-distractor trials)")
        print("height m        frames  port det  tip det  port err mm med/p90  tip-pixel dev px med/p90")
        for b in BINS:
            r = per_bin[typ][b]
            if not r["n"]:
                continue
            q = lambda v: f"{np.median(v):5.2f}/{np.percentile(v, 90):5.2f}" if len(v) else "   n/a"
            print(f"{b[0]:5.3f}..{min(b[1], 9.99):4.2f}  {r['n']:6d}  {r['port'] / r['n']:7.2f}  {r['tip'] / r['n']:7.2f}   {q(r['perr']):>18}   {q(r['tipdev']):>18}")
        print(f"-- fused estimate when frames stop at the given tip height ({typ})")
        for H in FREEZES:
            f = fused[typ][H]
            q = lambda v: f"{np.median(v):.2f}/{np.percentile(v, 90):.2f}" if len(v) else "n/a"
            print(f"stop at {H * 1e3:5.1f} mm: found {f['found']}/{f['n']}  pos mm med/p90 {q(f['pos'])}  heading deg med/p90 {q(f['yaw'])}")


if __name__ == "__main__":
    main()
