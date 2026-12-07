"""Insertion tolerance study (needs ground_truth:=true): QualPolicy aimed at a deliberately
wrong port pose, to learn how accurate the vision estimate has to be.

Each trial gets one condition: a lateral offset of fixed size in a random direction, or a yaw
error of fixed size with random sign, in the base frame. Conditions cycle over (config, trial)
so they stay balanced; config tags come from AIC_RUN_TAG (set by tools/model_loop.sh). The
zero-error baseline is not repeated: it comes from the earlier unperturbed runs of the same
configs. The applied error is written to <trial dir>/perturb.json. Frames are recorded too.
"""

import copy
import json
import math
import os
import random
import re

from transforms3d._gohlketransforms import quaternion_multiply

from aic_example_policies.ros.DataCollectPolicy import DataCollectPolicy

# (lateral mm, yaw deg)
CONDITIONS = [(0.5, 0), (1.0, 0), (1.5, 0), (2.0, 0), (3.0, 0), (0.0, 3), (0.0, 6)]


class PerturbPolicy(DataCollectPolicy):
    def __init__(self, parent_node):
        super().__init__(parent_node)
        tag = os.environ.get("AIC_RUN_TAG", "")
        m = re.search(r"(\d+)$", tag)
        self._cfg_idx = int(m.group(1)) if m else 0
        self._offset = (0.0, 0.0, 0.0)  # dx m, dy m, dyaw rad

    def _condition(self, trial_idx):
        # trial 3 is the SC trial (one per config); trials 1 and 2 are SFP.
        k = self._cfg_idx if trial_idx == 3 else 2 * self._cfg_idx + trial_idx - 1
        return CONDITIONS[k % len(CONDITIONS)]

    def calc_gripper_pose(self, port_tf, tip_tf, grip_tf, z_offset, position_fraction=1.0):
        dx, dy, dyaw = self._offset
        p = copy.deepcopy(port_tf)
        p.translation.x += dx
        p.translation.y += dy
        r = p.rotation
        q = quaternion_multiply([math.cos(dyaw / 2), 0.0, 0.0, math.sin(dyaw / 2)], [r.w, r.x, r.y, r.z])
        r.w, r.x, r.y, r.z = (float(v) for v in q)
        return super().calc_gripper_pose(p, tip_tf, grip_tf, z_offset, position_fraction)

    def insert_cable(self, task, get_observation, move_robot, send_feedback):
        idx = self._trial_idx + 1  # the parent increments it
        mm, deg = self._condition(idx)
        rng = random.Random(f"{self._cfg_idx}-{idx}")
        heading = rng.uniform(-math.pi, math.pi)
        sign = rng.choice((-1, 1))
        self._offset = (1e-3 * mm * math.cos(heading), 1e-3 * mm * math.sin(heading), math.radians(sign * deg))
        trial_dir = os.path.join(self._run_dir, f"trial_{idx:02d}")
        os.makedirs(trial_dir, exist_ok=True)
        with open(os.path.join(trial_dir, "perturb.json"), "w") as f:
            json.dump({"config": self._cfg_idx, "trial": idx, "plug_type": task.plug_type, "lateral_mm": mm,
                       "yaw_deg": sign * deg, "dx_m": self._offset[0], "dy_m": self._offset[1]}, f)
        self.get_logger().info(f"PerturbPolicy trial {idx}: lateral {mm} mm, yaw {sign * deg} deg")
        return super().insert_cable(task, get_observation, move_robot, send_feedback)
