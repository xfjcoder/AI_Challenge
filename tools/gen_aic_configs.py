#!/usr/bin/env python3
"""Generate randomized aic_engine configs (3 trials each: SFP, SFP, SC).

The stock sample_config.yaml is fixed, so repeating it only samples physics noise.
Each generated config randomizes, within the limits in docs/task_board_description.md:
  - task board pose (x, y, yaw)
  - which NIC rail holds the target card, its translation and yaw, target SFP port 0/1
  - which SC rail holds the target port and its translation
  - translations of the distractor mounts
Everything else is copied from the sample trials so the YAML schema stays valid.

usage: gen_aic_configs.py --sample <sample_config.yaml> --out <dir> --n 20 --seed 0
Run the engine with: aic_engine_config_file:=<dir>/cfg_0000.yaml
"""

import argparse
import copy
import math
import os
import random

import yaml

# Board pose ranges: centred on the two sample poses, kept near them so the
# arm's start pose stays within reach. Widen with care and watch the scores.
BOARD_X = (0.13, 0.19)
BOARD_Y = (-0.22, 0.02)
BOARD_YAW = (math.pi - 0.25, math.pi + 0.25)
NIC_YAW_DEG = 10.0
NO_DISTRACTORS = False  # official sample trials have a single card / SC port


def _set_rail(tb, name, present, entity=None, translation=0.0, yaw=0.0):
    if not present:
        tb[name] = {"entity_present": False}
        return
    tb[name] = {
        "entity_present": True,
        "entity_name": entity,
        "entity_pose": {"translation": round(translation, 4), "roll": 0.0, "pitch": 0.0, "yaw": round(yaw, 4)},
    }


def _jitter_mounts(tb, rng, limits):
    for name, v in tb.items():
        if name.startswith(("lc_mount", "sfp_mount", "sc_mount")) and v.get("entity_present"):
            v["entity_pose"]["translation"] = round(rng.uniform(limits["min_translation"], limits["max_translation"]), 4)


def _board_pose(rng, z):
    return {"x": round(rng.uniform(*BOARD_X), 4), "y": round(rng.uniform(*BOARD_Y), 4), "z": z,
            "roll": 0.0, "pitch": 0.0, "yaw": round(rng.uniform(*BOARD_YAW), 4)}


def make_sfp_trial(template, rng, limits):
    t = copy.deepcopy(template)
    tb = t["scene"]["task_board"]
    tb["pose"] = _board_pose(rng, tb["pose"]["z"])
    nic = limits["nic_rail"]
    target = rng.randrange(5)
    others = [r for r in range(5) if r != target]
    distractor = rng.choice(others) if rng.random() < 0.5 else None
    if NO_DISTRACTORS:
        distractor = None
    for r in range(5):
        if r == target or r == distractor:
            _set_rail(tb, f"nic_rail_{r}", True, f"nic_card_{r}",
                      rng.uniform(nic["min_translation"], nic["max_translation"]),
                      math.radians(rng.uniform(-NIC_YAW_DEG, NIC_YAW_DEG)))
        else:
            _set_rail(tb, f"nic_rail_{r}", False)
    _jitter_mounts(tb, rng, limits["mount_rail"])
    task = t["tasks"]["task_1"]
    task["target_module_name"] = f"nic_card_mount_{target}"
    task["port_name"] = f"sfp_port_{rng.randrange(2)}"
    return t


def make_sc_trial(template, rng, limits):
    t = copy.deepcopy(template)
    tb = t["scene"]["task_board"]
    tb["pose"] = _board_pose(rng, tb["pose"]["z"])
    sc = limits["sc_rail"]
    target = rng.randrange(2)
    both = rng.random() < 0.5 and not NO_DISTRACTORS
    for r in range(2):
        if r == target or both:
            _set_rail(tb, f"sc_rail_{r}", True, f"sc_mount_{r}", rng.uniform(sc["min_translation"], sc["max_translation"]))
        else:
            _set_rail(tb, f"sc_rail_{r}", False)
    _jitter_mounts(tb, rng, limits["mount_rail"])
    t["tasks"]["task_1"]["target_module_name"] = f"sc_port_{target}"
    return t


def jitter_grasp(trial, rng, pos=0.002, ang=0.04):
    """Vary the plug grasp within the deviations quoted in docs/qualification_phase.md."""
    for cable in trial["scene"]["cables"].values():
        pose = cable["pose"]
        for k in "xyz":
            pose["gripper_offset"][k] = round(pose["gripper_offset"][k] + rng.uniform(-pos, pos), 5)
        for k in ("roll", "pitch", "yaw"):
            pose[k] = round(pose[k] + rng.uniform(-ang, ang), 4)


def _schema(d):
    """Key structure with values dropped, to check generated trials against the sample."""
    if isinstance(d, dict):
        return {k: _schema(v) for k, v in d.items()}
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-distractors", action="store_true", help="single NIC card / SC port per trial, as in the official sample")
    ap.add_argument("--grasp-jitter", action="store_true", help="randomize the grasp by +-2 mm, +-0.04 rad per axis")
    a = ap.parse_args()
    global NO_DISTRACTORS
    NO_DISTRACTORS = a.no_distractors

    with open(a.sample) as f:
        base = yaml.safe_load(f)
    limits = base["task_board_limits"]
    sfp_t, sc_t = base["trials"]["trial_1"], base["trials"]["trial_3"]
    os.makedirs(a.out, exist_ok=True)

    for i in range(a.n):
        rng = random.Random(f"{a.seed}-{i}")
        cfg = copy.deepcopy(base)
        cfg["trials"] = {
            "trial_1": make_sfp_trial(sfp_t, rng, limits),
            "trial_2": make_sfp_trial(sfp_t, rng, limits),
            "trial_3": make_sc_trial(sc_t, rng, limits),
        }
        if a.grasp_jitter:
            for t in cfg["trials"].values():
                jitter_grasp(t, rng)
        for name, ref in (("trial_1", sfp_t), ("trial_2", sfp_t), ("trial_3", sc_t)):
            assert _schema(cfg["trials"][name]["scene"]["task_board"]).keys() == _schema(ref["scene"]["task_board"]).keys()
            assert _schema(cfg["trials"][name]["tasks"]) == _schema(ref["tasks"])
        path = os.path.join(a.out, f"cfg_{i:04d}.yaml")
        with open(path, "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"wrote {a.n} configs to {a.out}")


if __name__ == "__main__":
    main()
