#!/usr/bin/env python3
"""Reconstruct the pose of EVERY port on the task board from an engine config.

The data collection only logged the target port. Everything else is determined by the
engine config plus the fixed board geometry (aic_description/urdf/task_board.urdf.xacro
and the NIC Card Mount / SC Port SDF models), so distractor ports can be computed.

Frames follow the TF names used by the policies:
  task_board/nic_card_mount_K/sfp_port_{0,1}_link           (+ _link_entrance: connector opening)
  task_board/sc_port_K/sc_port_base_link                     (+ _link_entrance)

usage (validation):
  board_geometry.py --configs datasets/configs --collected datasets/collected
Checks that board poses recovered from the logged targets agree with the configs through
one fixed base<-world transform. Residuals should be far below 1 mm.
"""

import argparse
import glob
import json
import math
import os

import numpy as np
import yaml

NIC_X0, NIC_Y0, NIC_DY, NIC_Z = -0.081418, -0.1745, 0.04, 0.012
SC_X0, SC_Y, SC_Z = -0.075, (0.0295, 0.0705), 0.0165
SFP_ENTRANCE_DZ, SC_ENTRANCE_DZ = -0.0458, -0.01564
# The sim holds SC ports to +-0.055 although sample_config.yaml advertises [-0.06, 0.055]
# (found by validation: requests of -0.0599 and -0.0555 landed at -0.055).
SC_TRANSLATION_LIMIT = (-0.055, 0.055)


def rot(roll, pitch, yaw):
    """SDF/URDF convention: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def T(x=0.0, y=0.0, z=0.0, roll=0.0, pitch=0.0, yaw=0.0):
    m = np.eye(4)
    m[:3, :3] = rot(roll, pitch, yaw)
    m[:3, 3] = (x, y, z)
    return m


def quat_to_T(t, q_wxyz):
    w, x, y, z = q_wxyz
    r = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    m = np.eye(4)
    m[:3, :3] = r
    m[:3, 3] = t
    return m


def inv(m):
    r = m[:3, :3].T
    out = np.eye(4)
    out[:3, :3] = r
    out[:3, 3] = -r @ m[:3, 3]
    return out


def board_ports(board_cfg):
    """All present ports as {frame_name: 4x4 pose in the task board base frame}."""
    ports = {}
    card_in_mount = T(-0.002, -0.01785, 0.0899, -1.57, 0, 0)
    sfp_in_card = {0: T(0.01295, -0.031572, 0.00501, 4.69895, 0, 0), 1: T(-0.01025, -0.031572, 0.00501, 4.69895, 0, 0)}
    for k in range(5):
        r = board_cfg.get(f"nic_rail_{k}", {})
        if not r.get("entity_present"):
            continue
        p = r["entity_pose"]
        mount = T(NIC_X0 + p["translation"], NIC_Y0 + NIC_DY * k, NIC_Z, p.get("roll", 0), p.get("pitch", 0), p.get("yaw", 0))
        for i in (0, 1):
            link = mount @ card_in_mount @ sfp_in_card[i]
            name = f"nic_card_mount_{k}/sfp_port_{i}_link"
            ports[name] = link
            ports[name + "_entrance"] = link @ T(0, 0, SFP_ENTRANCE_DZ)
    base_in_port = T(0, -0.002, 0, 1.5708, 3.14159, 0)
    for k in range(2):
        r = board_cfg.get(f"sc_rail_{k}", {})
        if not r.get("entity_present"):
            continue
        p = r["entity_pose"]
        lo, hi = SC_TRANSLATION_LIMIT
        port = T(SC_X0 + min(max(p["translation"], lo), hi), SC_Y[k], SC_Z, 1.57 + p.get("roll", 0), p.get("pitch", 0), 1.57 + p.get("yaw", 0))
        link = port @ base_in_port
        name = f"sc_port_{k}/sc_port_base_link"
        ports[name] = link
        ports[name + "_entrance"] = link @ T(0, 0, SC_ENTRANCE_DZ)
    return ports


def board_in_world(board_cfg):
    p = board_cfg["pose"]
    return T(p["x"], p["y"], p["z"], p["roll"], p["pitch"], p["yaw"])


def target_name(task):
    return f"{task['target_module_name']}/{task['port_name']}_link"


def load_trials(configs_dir, collected_dir):
    """Yield (cfg_idx, trial_no, board_cfg, task, T_base_target, T_base_cam) per logged trial.

    Run folders sorted by name correspond to cfg_0000, cfg_0001, ... in order.
    """
    runs = sorted(glob.glob(os.path.join(collected_dir, "run_*")))
    for i, run in enumerate(runs):
        cfg_path = os.path.join(configs_dir, f"cfg_{i:04d}.yaml")
        if not os.path.exists(cfg_path):
            continue
        cfg = yaml.safe_load(open(cfg_path))
        for j, key in enumerate(("trial_1", "trial_2", "trial_3"), 1):
            tdir = os.path.join(run, f"trial_{j:02d}")
            if not os.path.exists(os.path.join(tdir, "trial.json")):
                continue
            trial = cfg["trials"][key]
            task = trial["tasks"]["task_1"]
            tj = json.load(open(os.path.join(tdir, "trial.json")))
            assert (tj["target_module_name"], tj["port_name"]) == (task["target_module_name"], task["port_name"]), (run, j)
            frames = sorted(glob.glob(os.path.join(tdir, "frame_*.json")))
            d = json.load(open(frames[len(frames) // 2]))
            t_base_target = quat_to_T(d["port_in_base"]["t"], d["port_in_base"]["q_wxyz"])
            t_cam_target = quat_to_T(d["port_in_cam"]["t"], d["port_in_cam"]["q_wxyz"])
            yield i, j, trial["scene"]["task_board"], task, t_base_target, t_base_target @ inv(t_cam_target), tdir


def validate(configs_dir, collected_dir):
    rows = []
    for i, j, board, task, t_base_target, _, _ in load_trials(configs_dir, collected_dir):
        ports = board_ports(board)
        t_board_target = ports[target_name(task)]
        t_base_board = t_base_target @ inv(t_board_target)           # from observation
        t_base_world = t_base_board @ inv(board_in_world(board))      # should be one constant
        rows.append((i, j, t_base_world))
    ref = rows[0][2]
    trans = np.array([r[2][:3, 3] for r in rows])
    d_t = np.linalg.norm(trans - np.median(trans, axis=0), axis=1)
    d_r = []
    med = np.median(trans, axis=0)
    for r in rows:
        dr = inv(ref)[:3, :3] @ r[2][:3, :3]
        d_r.append(math.degrees(math.acos(max(-1, min(1, (np.trace(dr) - 1) / 2)))))
    print(f"{len(rows)} trials; base<-world translation (median): {np.round(med, 5)}")
    print(f"translation residual mm: mean {1e3*d_t.mean():.3f} max {1e3*d_t.max():.3f}")
    print(f"rotation residual deg:   mean {np.mean(d_r):.4f} max {np.max(d_r):.4f}")
    worst = np.argsort(-d_t)[:3]
    print("worst:", [(rows[k][0], rows[k][1], round(1e3 * d_t[k], 3)) for k in worst])
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", required=True)
    ap.add_argument("--collected", required=True)
    a = ap.parse_args()
    validate(a.configs, a.collected)
