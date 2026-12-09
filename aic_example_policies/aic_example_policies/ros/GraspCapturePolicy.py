"""Data tool (needs ground_truth:=true): holds the arm at its home pose and records the plug in the
gripper (center/left/right images, true plug and camera poses) for HOLD_SEC, then ends the trial.
Cheap way to collect many grasps for a plug tilt regressor; the images are taken from the same viewpoint
the real evaluation starts from."""

from aic_example_policies.ros.StereoCapturePolicy import StereoCapturePolicy

HOLD_SEC = 10.0


class GraspCapturePolicy(StereoCapturePolicy):
    def _run_trial(self, task, get_observation, move_robot, send_feedback):
        end = self.time_now().nanoseconds * 1e-9 + HOLD_SEC
        while self.time_now().nanoseconds * 1e-9 < end:
            self.sleep_for(0.25)  # sleep_for records the frames
        return True
