"""DataCollectPolicy that also saves the left and right wrist camera images of every frame (needs
ground_truth:=true, a data-collection tool only).

Extra output per frame_NNNNN: frame_NNNNN_left.png, frame_NNNNN_right.png, and in frame_NNNNN.json
  left_cam_in_base / right_cam_in_base   camera poses at their own image stamps
  left_image_stamp / right_image_stamp
trial.json gets left/right/center camera intrinsics (K, width, height) on the first frame.
"""

import json
import os

import cv2
import numpy as np
from rclpy.time import Time

from aic_example_policies.ros.DataCollectPolicy import DataCollectPolicy, _tf_to_dict


class StereoCapturePolicy(DataCollectPolicy):
    def _label(self, ctx, obs):
        label = super()._label(ctx, obs)
        extra = {}
        for side in ("left", "right"):
            img = getattr(obs, f"{side}_image")
            when = Time.from_msg(img.header.stamp)
            extra[f"{side}_cam_in_base"] = _tf_to_dict(self._lookup("base_link", f"{side}_camera/optical", when))
            extra[f"{side}_image_stamp"] = when.nanoseconds * 1e-9
        # all lookups succeeded: now write the images, named like the frame that is about to be saved
        stem = os.path.join(ctx["dir"], f"frame_{self._n:05d}")
        for side in ("left", "right"):
            img = getattr(obs, f"{side}_image")
            rgb = np.frombuffer(img.data, dtype=np.uint8).reshape(img.height, img.width, 3)
            cv2.imwrite(f"{stem}_{side}.png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not ctx.get("intrinsics_saved"):
            info = {s: {"K": list(getattr(obs, f"{s}_camera_info").k), "width": getattr(obs, f"{s}_camera_info").width,
                        "height": getattr(obs, f"{s}_camera_info").height} for s in ("left", "center", "right")}
            with open(os.path.join(ctx["dir"], "intrinsics.json"), "w") as f:
                json.dump(info, f)
            ctx["intrinsics_saved"] = True
        label.update(extra)
        return label
