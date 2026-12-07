"""Perception math for a ground-truth-free insertion policy (pure numpy, no ROS).

Inputs are what the real evaluation provides: camera and gripper poses from the robot TF
(base_link <- center_camera/optical, base_link <- gripper/tcp) and detections from the pose
detector. Nothing here reads a ground-truth frame. tools/eval_vision_pipeline.py runs the same code
on recorded frames to measure its accuracy.

Detection format: [cls, conf, u0, v0, u1, v1]; cls 0 sfp_port, 1 sc_port, 2 plug_tip. Keypoint 0 is
the connector entrance (ports) or the tip, keypoint 1 is 20 mm (ports) / 15 mm (tip) along the
link x axis, which gives the heading.
"""

import math

import numpy as np
from transforms3d.quaternions import mat2quat, quat2mat

FX, CX, CY = 1236.631668, 576.0, 512.0
PORT_CLASS = {"sfp": 0, "sc": 1}
TIP_CLASS = 2
Z_ENTRANCE = {"sfp": 0.1793, "sc": 0.0301}  # connector opening height in base_link (constant)
Z_LINK = {"sfp": 0.1335, "sc": 0.0145}  # port link origin height in base_link (constant)
PAIR_DIST = (0.016, 0.032)  # the two SFP ports of one card are 23.2 mm apart along the link x axis
PAIR_SIDE_TOL = 0.006
CLUSTER_RADIUS = 0.008
MIN_OBS = 3

# Constant error of the fused port estimate in base_link (estimate minus truth, mm), measured by
# tools/eval_vision_pipeline.py on trials without distractors; same on train and held-out layouts
# (SFP std 0.1 mm). Subtracted from every estimate.
PORT_BIAS_MM = {"sfp": (0.18, 0.78), "sc": (0.0, 0.35)}
# Constant heading error of the fused estimate (estimate minus truth, deg): SFP +0.69 (std 0.33) on held-out
# trials without distractors. SC has no constant part (median -0.2), only occasional outliers.
HEADING_BIAS_DEG = {"sfp": 0.69, "sc": 0.0}

# Measured with tools/calibrate_vision.py on datasets/collected_v2 (wxyz quaternions).
CONST = {
    "sfp": {"port_R0_wxyz": [0.006321, 0.99998, 0.0, 0.0], "tip_in_tcp_t": [0.00019, -0.02073, 0.05413],
            "tip_in_tcp_q_wxyz": [0.983394, 0.179581, 0.005234, -0.02569], "tip_depth_m": 0.27546},
    "sc": {"port_R0_wxyz": [0.0004, -1.0, 0.0, 0.0], "tip_in_tcp_t": [0.00063, -0.01391, 0.01491],
           "tip_in_tcp_q_wxyz": [0.68088, 0.169343, -0.172667, 0.691312], "tip_depth_m": 0.24076},
}


def transform(t, q_wxyz):
    m = np.eye(4)
    m[:3, :3] = quat2mat(q_wxyz)
    m[:3, 3] = t
    return m


def inv(m):
    out = np.eye(4)
    out[:3, :3] = m[:3, :3].T
    out[:3, 3] = -m[:3, :3].T @ m[:3, 3]
    return out


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def ray_plane(T_base_cam, uv, z):
    """Point on the horizontal plane at height z seen at pixel uv."""
    d = T_base_cam[:3, :3] @ np.array([(uv[0] - CX) / FX, (uv[1] - CY) / FX, 1.0])
    o = T_base_cam[:3, 3]
    return o + (z - o[2]) / d[2] * d


def port_link_rotation(typ, heading):
    """Rotation of the port link frame in base_link for a given heading of its x axis."""
    return rz(heading) @ quat2mat(CONST[typ]["port_R0_wxyz"])


def mean_heading(headings):
    return math.atan2(float(np.sum(np.sin(headings))), float(np.sum(np.cos(headings))))


def median_heading(headings):
    """Circular median: median of the offsets from the circular mean (robust to a few bad detections)."""
    m = mean_heading(headings)
    return m + float(np.median([wrap(h - m) for h in headings]))


class PortTracker:
    """Fuses port detections over frames. Clusters back-projected entrances in the base frame
    (greedy, one detection per frame and cluster), no association with ground truth."""

    def __init__(self, typ, radius=CLUSTER_RADIUS, min_obs=MIN_OBS):
        self.typ, self.radius, self.min_obs = typ, radius, min_obs
        self.clusters = []
        self.frozen = False

    def add(self, frame_id, T_base_cam, dets):
        if self.frozen:
            return
        for d in dets:
            if d[0] != PORT_CLASS[self.typ]:
                continue
            p0 = ray_plane(T_base_cam, d[2:4], Z_ENTRANCE[self.typ])
            p1 = ray_plane(T_base_cam, d[4:6], Z_ENTRANCE[self.typ])
            o = {"frame": frame_id, "xy": p0[:2], "yaw": math.atan2(p1[1] - p0[1], p1[0] - p0[0])}
            best, bd = None, self.radius
            for c in self.clusters:
                dist = float(np.linalg.norm(o["xy"] - c["center"]))
                if dist < bd and c["obs"][-1]["frame"] != frame_id:
                    best, bd = c, dist
            if best is None:
                self.clusters.append({"obs": [o], "center": o["xy"]})
            else:
                best["obs"].append(o)
                best["center"] = np.median([x["xy"] for x in best["obs"]], axis=0)

    def fused(self, c):
        xy = np.mean([o["xy"] for o in c["obs"]], axis=0) - 1e-3 * np.array(PORT_BIAS_MM[self.typ])
        h = median_heading([o["yaw"] for o in c["obs"]]) if self.typ == "sc" else mean_heading([o["yaw"] for o in c["obs"]])
        return xy, wrap(h - math.radians(HEADING_BIAS_DEG[self.typ]))

    def valid(self):
        return [c for c in self.clusters if len(c["obs"]) >= self.min_obs]

    def target(self, port_name, ref_xy=None):
        """(xy, heading, note) of the target port, or None. SFP: the port pair of one card is found
        from the geometry and port_0 is the one on the +x side. Without a pair the single cluster is
        returned with note 'unpaired'. Several candidates: the one nearest ref_xy."""
        cl = self.valid()
        if not cl:
            return None
        ref = np.zeros(2) if ref_xy is None else np.asarray(ref_xy)
        if self.typ == "sc":
            c = min(cl, key=lambda c: np.linalg.norm(c["center"] - ref))
            xy, h = self.fused(c)
            return xy, h, "ok" if len(cl) == 1 else "nearest"
        idx = int(port_name.rsplit("_", 1)[-1])
        pairs = []
        for i, a in enumerate(cl):
            for b in cl[i + 1:]:
                xa, ha = self.fused(a)
                xb, hb = self.fused(b)
                h = mean_heading([ha, hb])
                v = xb - xa
                along, across = v @ np.array([math.cos(h), math.sin(h)]), v @ np.array([-math.sin(h), math.cos(h)])
                if PAIR_DIST[0] <= abs(along) <= PAIR_DIST[1] and abs(across) <= PAIR_SIDE_TOL:
                    p0, p1 = (a, b) if along < 0 else (b, a)  # port_0 has the larger x
                    pairs.append((np.linalg.norm((xa + xb) / 2 - ref), (p0, p1), h))
        if pairs:
            _, (p0, p1), h = min(pairs, key=lambda x: x[0])
            xy, hh = self.fused((p0, p1)[idx])
            return xy, hh, "ok" if len(pairs) == 1 else "nearest"
        c = min(cl, key=lambda c: np.linalg.norm(c["center"] - ref))
        xy, h = self.fused(c)
        return xy, h, "unpaired"


class TipTracker:
    """The plug tip is rigid in the gripper, so its pixel is constant while the arm moves."""

    def __init__(self, gate_px=30.0):
        self.pix = []
        self.gate = gate_px

    def add(self, dets):
        tips = [d for d in dets if d[0] == TIP_CLASS]
        if tips:
            d = max(tips, key=lambda d: d[1])
            self.pix.append(d[2:4])

    def pixel(self):
        if len(self.pix) < 3:
            return None
        a = np.array(self.pix)
        m = np.median(a, axis=0)
        keep = np.linalg.norm(a - m, axis=1) < self.gate
        return a[keep].mean(axis=0) if keep.sum() >= 3 else None


def tip_in_tcp(typ, T_base_cam, T_base_tcp, pixel, use_pixel=True, use_depth=False):
    """Plug tip pose in gripper/tcp: nominal rotation and z; xy (and optionally z) from the pixel at
    the nominal camera-frame depth."""
    c = CONST[typ]
    t = np.array(c["tip_in_tcp_t"], dtype=float)
    if use_pixel and pixel is not None:
        z0 = c["tip_depth_m"]
        p_cam = np.array([(pixel[0] - CX) / FX * z0, (pixel[1] - CY) / FX * z0, z0, 1.0])
        p_tcp = (inv(T_base_tcp) @ T_base_cam @ p_cam)[:3]
        t[:2] = p_tcp[:2]
        if use_depth:
            t[2] = p_tcp[2]
    return transform(t, c["tip_in_tcp_q_wxyz"])
