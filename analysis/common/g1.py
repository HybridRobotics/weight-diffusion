"""Unitree G1 joint layout and actor observation layouts for the three motions.

Joint order is the MuJoCo model order, which is also the order of the
`joint_pos` / `joint_vel` / `last_action` observation slices and of the
29-d action.
"""
from __future__ import annotations

G1_JOINT_NAMES = [
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee",
    "left_ankle_pitch", "left_ankle_roll",
    "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee",
    "right_ankle_pitch", "right_ankle_roll",
    "waist_yaw", "waist_roll", "waist_pitch",
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw",
    "left_elbow", "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw",
    "right_elbow", "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw",
]
assert len(G1_JOINT_NAMES) == 29

# Body regions: legs 12 (6 left + 6 right), waist 3, arms 14 (7 left + 7 right).
JOINT_GROUPS = {
    "legs":  list(range(0, 12)),
    "waist": list(range(12, 15)),
    "arms":  list(range(15, 29)),
}
JOINT_GROUP_ORDER = ["legs", "waist", "arms"]
JOINT_GROUP_COLORS = {"legs": "#4C72B0", "waist": "#DD8452", "arms": "#55A868"}

# Actor observation layouts, (name, dim) in concatenation order.
TRACKING_OBS = [            # dancing, spinkick: 154-d
    ("command",      58),   # reference joint pos (29) + vel (29)
    ("anchor_ori_b",  6),   # anchor body orientation, 2 columns of a rotation matrix
    ("base_ang_vel",  3),
    ("joint_pos",    29),
    ("joint_vel",    29),
    ("last_action",  29),
]
VELOCITY_OBS = [            # walking: 99-d
    ("base_lin_vel",       3),
    ("base_ang_vel",       3),
    ("projected_gravity",  3),
    ("joint_pos",         29),
    ("joint_vel",         29),
    ("last_action",       29),
    ("command",            3),  # twist command (vx, vy, wz)
]
assert sum(d for _, d in TRACKING_OBS) == 154
assert sum(d for _, d in VELOCITY_OBS) == 99

# `display` is used in titles and the CKA bar labels, `legend` in line-plot legends
# (the two spellings follow the paper's figures).
MOTIONS = {
    "walking":  {"display": "Walking",   "legend": "Walking",  "obs": VELOCITY_OBS},
    "dancing":  {"display": "Dancing",   "legend": "Dancing",  "obs": TRACKING_OBS},
    "spinkick": {"display": "Spin kick", "legend": "Spinkick", "obs": TRACKING_OBS},
}
MOTION_COLORS = {"walking": "#55A868", "dancing": "#4C72B0", "spinkick": "#DD8452"}


def obs_slice(motion: str, name: str) -> slice:
    """Columns of the first-layer weight that read observation group `name`."""
    start = 0
    for group, dim in MOTIONS[motion]["obs"]:
        if group == name:
            return slice(start, start + dim)
        start += dim
    raise KeyError(f"{name!r} is not an observation group of {motion!r}")
