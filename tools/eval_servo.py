#!/usr/bin/env python3
"""Would a relative (tip pixel - port pixel) measurement near the port beat the frozen estimate?

Per trial, per frame below 0.1 m (tip height above the port link, from TF and the nominal tip):
  baseline: port and tip estimates frozen at 50 mm exactly as the policy does (PortTracker over the frames above,
            tip_in_tcp from the median tip pixel); error at this frame = (tip_est - port_est) - (tip_gt - port_gt), xy, base frame.
  servo:    this frame's own detections: tip pixel ray at the nominal tip height, entrance pixel ray at the entrance height;
            error = (tip_px_xy - port_px_xy) - (tip_gt - port_gt); optionally median over the last --win frames.
Detections are matched to ground truth by pixel distance (<30 px), as in eval_close_range.py. Ground truth only scores.

usage (ws_aic pixi env): eval_servo.py --det datasets/runs/det_v3val.json --collected datasets/collected_v3val
"""
import argparse, collections, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "aic_example_policies", "aic_example_policies", "ros"))
import vision_geometry as vg  # noqa: E402

FX, CX, CY = vg.FX, vg.CX, vg.CY
BANDS = [(0.06, 0.10), (0.03, 0.06), (0.015, 0.03), (0.005, 0.015)]


def pose(d):
    return vg.transform(d["t"], d["q_wxyz"])


def near(dets, cls, uv, tol=30.0):
    c = [(math.hypot(d[2] - uv[0], d[3] - uv[1]), d) for d in dets if d[0] == cls]
    c = [x for x in c if x[0] < tol]
    return min(c, key=lambda x: x[0])[1] if c else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True)
    ap.add_argument("--collected", required=True)
    ap.add_argument("--win", type=int, default=5)
    a = ap.parse_args()
    det = collections.defaultdict(dict)
    for f in json.load(open(a.det))["frames"]:
        det[f["trial"]][f["frame"]] = f["det"]
    res = {}  # (typ, band, method) -> list of error vectors (mm)
    for trial, frames in sorted(det.items()):
        meta = json.load(open(os.path.join(a.collected, trial, "trial.json")))
        typ, pname = meta["plug_type"], meta["port_name"]
        ent = f"{meta['target_module_name']}/{pname}_link_entrance"
        port, tip = vg.PortTracker(typ), vg.TipTracker()
        est_port, est_tip_tcp, fed, recent = None, None, 0, []
        for stem in sorted(frames):
            lab = json.load(open(os.path.join(a.collected, trial, stem + ".json")))
            al = json.load(open(os.path.join(a.collected, trial, stem + ".all.json")))
            if ent not in al["ports"]:
                continue
            Tc, Ttcp = pose(lab["cam_in_base"]), pose(lab["tcp_in_base"])
            nom = Ttcp @ vg.tip_in_tcp(typ, Tc, Ttcp, None, use_pixel=False)
            height = nom[2, 3] - vg.Z_LINK[typ]
            g_tip = (Tc @ pose(al["tip"]["in_cam"]))[:2, 3]
            g_port = (Tc @ pose(al["ports"][ent]["in_cam"]))[:2, 3]
            gt_rel = g_tip - g_port
            dets = frames[stem]
            if est_port is None:
                port.add(stem, Tc, dets)
                tip.add(dets)
                fed += 1
                if fed >= 20 and height < 0.05:
                    r = port.target(pname, None)
                    pix = tip.pixel()
                    if r is None or pix is None:
                        break
                    est_port = r[0]
                    est_tip_tcp = vg.tip_in_tcp(typ, Tc, Ttcp, pix)
                continue
            band = next((b for b in BANDS if b[0] <= height < b[1]), None)
            if band is None:
                continue
            # baseline: frozen port estimate, tip fixed in the gripper
            tip_b = (Ttcp @ est_tip_tcp)[:2, 3]
            res.setdefault((typ, band, "frozen"), []).append(1e3 * ((tip_b - est_port) - gt_rel))
            # servo: this frame
            dp = near(dets, vg.PORT_CLASS[typ], al["ports"][ent]["pixel"])
            dt = near(dets, vg.TIP_CLASS, al["tip"]["pixel"])
            if dp is None or dt is None:
                continue
            p_xy = vg.ray_plane(Tc, dp[2:4], vg.Z_ENTRANCE[typ])[:2] - 1e-3 * np.array(vg.PORT_BIAS_MM[typ])
            t_xy = vg.ray_plane(Tc, dt[2:4], nom[2, 3])[:2]
            recent.append((t_xy - p_xy))
            recent = recent[-a.win:]
            res.setdefault((typ, band, "servo1"), []).append(1e3 * ((t_xy - p_xy) - gt_rel))
            res.setdefault((typ, band, f"servo{a.win}"), []).append(1e3 * ((np.median(recent, axis=0)) - gt_rel))
    for typ in ("sfp", "sc"):
        print(f"== {typ}: xy error of (tip - port) in mm, median |e| / p90 |e| / n  (tolerance SC 0.5, SFP ~1)")
        for band in BANDS:
            line = f"  tip {1e3 * band[0]:4.0f}-{1e3 * band[1]:3.0f} mm:"
            for m in ("frozen", "servo1", f"servo{a.win}"):
                v = res.get((typ, band, m))
                if v:
                    n = np.linalg.norm(np.array(v), axis=1)
                    line += f"  {m} {np.median(n):.2f}/{np.percentile(n, 90):.2f}/{len(n)}"
            print(line)


if __name__ == "__main__":
    main()
