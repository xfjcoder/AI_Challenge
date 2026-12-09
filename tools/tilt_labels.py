#!/usr/bin/env python3
"""Per-grasp plug rotation in the gripper (ground truth) minus the nominal rotation, for all SC trials of the
collected datasets. Output: datasets/runs/tilt_labels.json {trial_dir: {"rotvec_deg": [x,y,z], "n": frames}} with the
error rotation expressed in the tcp frame (R_true = R_tcp * E * R_nominal_in_tcp)."""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, "aic_example_policies/aic_example_policies/ros")
import vision_geometry as vg
from transforms3d.quaternions import quat2mat
from scipy.spatial.transform import Rotation as R

def mat(d):
    return vg.transform(d["t"], d["q_wxyz"])

out = {}
Rn = quat2mat(vg.CONST["sc"]["tip_in_tcp_q_wxyz"])
for ds in ("collected_v2", "collect_v3a", "collect_v3b", "collect_v3c", "stereo_cap", "stereo_cap2"):
    for tj in sorted(glob.glob(f"datasets/{ds}/*/trial_*/trial.json")):
        if json.load(open(tj)).get("plug_type") != "sc":
            continue
        d = os.path.dirname(tj)
        vs = []
        for fj in sorted(glob.glob(d + "/frame_?????.json"))[::5]:
            f = json.load(open(fj))
            if not f.get("tip_in_cam") or not f.get("cam_in_base") or not f.get("tcp_in_base"):
                continue
            tip = mat(f["cam_in_base"]) @ mat(f["tip_in_cam"])
            tcp = mat(f["tcp_in_base"])
            rel = tcp[:3, :3].T @ tip[:3, :3]
            vs.append(R.from_matrix(rel @ Rn.T).as_rotvec())
        if len(vs) >= 5:
            v = np.degrees(np.median(vs, axis=0))
            out[d] = {"rotvec_deg": v.tolist(), "n": len(vs), "spread_deg": float(np.degrees(np.std(vs, axis=0)).max())}
json.dump(out, open("datasets/runs/tilt_labels.json", "w"), indent=1)
a = np.array([o["rotvec_deg"] for o in out.values()])
print(len(out), "trials; mean", a.mean(0).round(2), "std", a.std(0).round(2), "max within-trial spread", max(o["spread_deg"] for o in out.values()))
