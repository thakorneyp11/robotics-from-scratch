"""Pollen Robotics Microduck: adapter stub (phase 1 = structure only).

Facts below are read from pollen-robotics/microduck_rl @ 0daab16 (pinned in fetch_vendor.py);
the simulation itself (`make_sim`, `load_model`) arrives in phase 2.

  actuators   14 Dynamixel XL330, modelled in sim with the BAM actuator model
  control     50 Hz = 4 x 5 ms physics steps; target = home + 1.0 * action
  actor obs   61 = gyro 3, projected gravity 3, q - home 14, qdot 14, last action 14,
              command 13 (twist vx, vy, wz 3 + head pose 4 + body pose x, y, z, r, p, y 6)
"""

from dataclasses import dataclass, field
from functools import partial

import numpy as np
from fetch_vendor import (
    MICRO_HF_FILES,
    MICRO_HF_REPO,
    MICRO_HF_REV,
    MICRO_POLICIES,
    MICRO_REPOS,
    MICRO_WALK_ONNX,
    fetch,
)

from ducks.base import Duck

SIM_DT = 0.005
DECIMATION = 4
BASE_HZ = 50
ACTION_SCALE = 1.0

JOINTS = [
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
]  # fmt: skip

HOME = np.array([
    0.0, -0.0873, -0.4579, -0.0049, 0.4530,
    0.3491, 0.3491, 0.0, 0.0,
    0.0, 0.0873, 0.4579, 0.0049, -0.4530,
])  # fmt: skip

OBS_SLICES: list[tuple[str, int]] = [
    ("gyro", 3),
    ("projected_gravity", 3),
    ("dof_pos", 14),  # q - HOME
    ("dof_vel", 14),
    ("last_action", 14),
    ("command", 13),  # twist (vx, vy, wz) 3 + head pose 4 + body pose (x, y, z, r, p, y) 6
]
OBS_DIM = sum(n for _, n in OBS_SLICES)

assert len(JOINTS) == len(HOME) == 14
assert OBS_DIM == 61, OBS_DIM
assert abs(BASE_HZ * SIM_DT * DECIMATION - 1) < 1e-12


@dataclass
class Config:
    control_hz: float = BASE_HZ
    seed: int | None = None
    onnx: str | None = None
    command: np.ndarray = field(default_factory=lambda: np.zeros(13))

    @property
    def decimation(self) -> int:
        return DECIMATION


def _phase2(*args, **kwargs):
    raise NotImplementedError("phase 2: Microduck simulation is not implemented yet")


# script stem -> phase of the plan that implements it for the Microduck
TODO = {
    "check_parity": 2,
    "trace": 2,
    "experiments": 2,
    "report": 2,
    "stack_map": 2,
    "training_eval": 3,
    "training_video": 3,
    "train_progress": 3,
    "explainer": 4,
    "how_it_works": 4,
    "demo": 4,
}

DUCK = Duck(
    name="micro",
    title="Pollen Microduck",
    joints=tuple(JOINTS),
    obs_slices=tuple(OBS_SLICES),
    control_hz=BASE_HZ,
    sim_dt=SIM_DT,
    action_scale=ACTION_SCALE,
    sensors=("gyro", "projected gravity (from the IMU)", "14 joint encoders"),
    actuator="Dynamixel XL330 servos (sim: BAM actuator model)",
    policies={"walk": MICRO_WALK_ONNX, **{f: MICRO_POLICIES / f for f in MICRO_HF_FILES}},
    home_pose=HOME.copy,
    fetch=partial(fetch, duck="micro"),
    load_model=_phase2,
    make_sim=_phase2,
    config=Config,
    stack_map=None,
    pins={**MICRO_REPOS, MICRO_HF_REPO: (f"https://huggingface.co/{MICRO_HF_REPO}", MICRO_HF_REV)},
    todo=TODO,
)
