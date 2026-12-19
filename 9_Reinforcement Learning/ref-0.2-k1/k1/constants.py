"""Constants for the Booster K1 environment (mirrors mujoco_playground t1_constants)."""

import pathlib

ROOT_PATH = pathlib.Path(__file__).resolve().parent
FEET_ONLY_FLAT_TERRAIN_XML = ROOT_PATH / "xmls" / "scene_mjx_feetonly_flat_terrain.xml"


def task_to_xml(task_name: str) -> pathlib.Path:
    return {"flat_terrain": FEET_ONLY_FLAT_TERRAIN_XML}[task_name]


FEET_SITES = ["left_foot", "right_foot"]
HAND_SITES = ["left_hand", "right_hand"]

LEFT_FEET_GEOMS = [f"left_foot_{i}" for i in range(1, 5)]
RIGHT_FEET_GEOMS = [f"right_foot_{i}" for i in range(1, 5)]
FEET_GEOMS = LEFT_FEET_GEOMS + RIGHT_FEET_GEOMS

ROOT_BODY = "trunk"

# Joints used by the hip/knee deviation costs.
HIP_JOINTS = [f"{side}_hip_{j}_joint" for side in ("left", "right") for j in ("roll", "yaw")]
KNEE_JOINTS = [f"{side}_knee_pitch_joint" for side in ("left", "right")]
ANKLE_JOINTS = [
    f"{side}_ankle_{j}_joint" for side in ("left", "right") for j in ("pitch", "roll")
]

# Per-joint weights for the `pose` cost, in actuator order. Same values as T1 for the
# matching joints (T1's waist joint has no K1 counterpart).
# fmt: off
POSE_WEIGHTS = [
    1.0, 1.0,                        # Head.
    0.1, 1.0, 1.0, 1.0,              # Left arm.
    0.1, 1.0, 1.0, 1.0,              # Right arm.
    0.01, 1.0, 1.0, 0.01, 1.0, 1.0,  # Left leg.
    0.01, 1.0, 1.0, 0.01, 1.0, 1.0,  # Right leg.
]
# fmt: on
