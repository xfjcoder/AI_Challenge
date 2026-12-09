"""Phase 1 data harness: runs QualPolicy (needs ground_truth:=true) and, while it
inserts the cable, records camera frames labeled with the ground-truth port pose.

Output (override root with env AIC_DATASET_DIR, default ~/AI_Challenge/datasets):
  <root>/<run_id>/trial_NN/frame_NNNNN.png   center camera image (BGR)
  <root>/<run_id>/trial_NN/frame_NNNNN.json  labels (see _label)
  <root>/<run_id>/trial_NN/trial.json        task description

Labels are what a ground-truth-free perception model must predict: the port pose
in the camera optical frame and its pixel projection. The plug-tip pose and the
TCP pose are logged too, so the grasp offset can be checked offline.
"""

import json
import os
import time

import cv2
import numpy as np
from rclpy.time import Time
from transforms3d.quaternions import quat2mat

from aic_example_policies.ros.QualPolicy import QualPolicy

CAMERA_FRAME = "center_camera/optical"
FX, FY, CX, CY = 1236.631668, 1236.631469, 576.0, 512.0
MIN_PERIOD_SEC = 0.25  # sim-time spacing between saved frames
MAX_TF_WAIT_SEC = 3.0  # give up on a frame whose transforms have not arrived by then


def _tf_to_dict(t):
    return {
        "t": [t.translation.x, t.translation.y, t.translation.z],
        "q_wxyz": [t.rotation.w, t.rotation.x, t.rotation.y, t.rotation.z],
    }


class DataCollectPolicy(QualPolicy):
    def __init__(self, parent_node):
        super().__init__(parent_node)
        root = os.environ.get(
            "AIC_DATASET_DIR", os.path.expanduser("~/AI_Challenge/datasets")
        )
        tag = os.environ.get("AIC_RUN_TAG", "")  # e.g. the config name, set by tools/model_loop.sh
        self._run_dir = os.path.join(
            root, time.strftime("run_%Y%m%d_%H%M%S") + (f"_{tag}" if tag else "")
        )
        self._ctx = None  # set while a trial is running
        self._last_t = -1e9
        self._n = 0
        self._trial_idx = 0  # task.id repeats across trials, so count them ourselves

    def _lookup(self, target, source, when):
        return self._parent_node._tf_buffer.lookup_transform(
            target, source, when
        ).transform

    def _label(self, ctx, obs):
        # Every transform is taken at the IMAGE time. Using "latest" for each lookup
        # skewed labels against the image by up to ~0.3 s while the arm was moving.
        # Raises if TF has not reached that time yet; the frame is then skipped.
        when = Time.from_msg(obs.center_image.header.stamp)
        port_cam = self._lookup(CAMERA_FRAME, ctx["port_f"], when)
        p = np.array(
            [port_cam.translation.x, port_cam.translation.y, port_cam.translation.z]
        )
        label = {
            "stamp": self.time_now().nanoseconds * 1e-9,
            "image_stamp": when.nanoseconds * 1e-9,
            "cam_in_base": _tf_to_dict(self._lookup("base_link", CAMERA_FRAME, when)),
            "port_in_cam": _tf_to_dict(port_cam),
            "tip_in_cam": _tf_to_dict(self._lookup(CAMERA_FRAME, ctx["tip_f"], when)),
            "tcp_in_base": _tf_to_dict(self._lookup("base_link", "gripper/tcp", when)),
            "port_in_base": _tf_to_dict(self._lookup("base_link", ctx["port_f"], when)),
            "port_visible": bool(p[2] > 0),
        }
        if p[2] > 0:
            u, v = FX * p[0] / p[2] + CX, FY * p[1] / p[2] + CY
            h, w = obs.center_image.height, obs.center_image.width
            label["port_pixel"] = [u, v]
            label["port_in_frame"] = bool(0 <= u < w and 0 <= v < h)
        return label

    def _maybe_record(self):
        ctx = self._ctx
        if ctx is None:
            return
        now = self.time_now().nanoseconds * 1e-9
        if now - self._last_t >= MIN_PERIOD_SEC:
            try:
                obs = ctx["get_observation"]()
                stamp = Time.from_msg(obs.center_image.header.stamp).nanoseconds
                if stamp != ctx["last_stamp"]:
                    ctx["pending"].append((now, obs))
                    ctx["last_stamp"] = stamp
                    self._last_t = now
            except Exception as e:  # no observation yet
                self.get_logger().debug(f"no frame: {e}")
        self._write_pending(ctx, now)

    def _write_pending(self, ctx, now):
        """Label queued images, oldest first. Some transforms arrive later than the image, so a
        frame waits here until TF covers its stamp instead of being dropped."""
        while ctx["pending"]:
            taken, obs = ctx["pending"][0]
            try:
                label = self._label(ctx, obs)
            except Exception as e:  # TF not there yet
                if now - taken < MAX_TF_WAIT_SEC:
                    return
                ctx["pending"].pop(0)
                ctx["dropped"] += 1
                self.get_logger().warn(f"dropped a frame, no TF at its stamp: {e}")
                continue
            ctx["pending"].pop(0)
            ctx["max_wait"] = max(ctx["max_wait"], now - taken)
            img = obs.center_image
            rgb = np.frombuffer(img.data, dtype=np.uint8).reshape(
                img.height, img.width, 3
            )
            stem = os.path.join(ctx["dir"], f"frame_{self._n:05d}")
            cv2.imwrite(stem + ".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            with open(stem + ".json", "w") as f:
                json.dump(label, f)
            self._n += 1

    def sleep_for(self, duration_sec):
        # QualPolicy sleeps every control step, so hook recording in here.
        super().sleep_for(duration_sec)
        self._maybe_record()

    def insert_cable(self, task, get_observation, move_robot, send_feedback):
        self._trial_idx += 1
        trial_dir = os.path.join(self._run_dir, f"trial_{self._trial_idx:02d}")
        os.makedirs(trial_dir, exist_ok=True)
        with open(os.path.join(trial_dir, "trial.json"), "w") as f:
            json.dump(
                {
                    "id": task.id,
                    "cable_name": task.cable_name,
                    "plug_name": task.plug_name,
                    "plug_type": task.plug_type,
                    "port_type": task.port_type,
                    "port_name": task.port_name,
                    "target_module_name": task.target_module_name,
                },
                f,
            )
        self._n = 0
        self._last_t = -1e9
        self._ctx = {
            "dir": trial_dir,
            "get_observation": get_observation,
            "port_f": f"task_board/{task.target_module_name}/{task.port_name}_link",
            "tip_f": f"{task.cable_name}/{task.plug_name}_link",
            "pending": [],
            "last_stamp": None,
            "dropped": 0,
            "max_wait": 0.0,
        }
        try:
            return self._run_trial(task, get_observation, move_robot, send_feedback)
        finally:
            ctx, self._ctx = self._ctx, None  # stop queueing, then drain what is left
            end = self.time_now().nanoseconds * 1e-9 + MAX_TF_WAIT_SEC
            while ctx["pending"] and self.time_now().nanoseconds * 1e-9 < end:
                self._write_pending(ctx, self.time_now().nanoseconds * 1e-9)
                super().sleep_for(0.05)
            self.get_logger().info(
                f"Saved {self._n} frames to {trial_dir} (dropped {ctx['dropped']}, "
                f"unlabelled {len(ctx['pending'])}, max TF wait {ctx['max_wait']:.2f} s)"
            )

    def _run_trial(self, task, get_observation, move_robot, send_feedback):
        return super().insert_cable(task, get_observation, move_robot, send_feedback)
