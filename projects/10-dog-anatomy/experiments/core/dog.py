"""The XGO-mini2SW in one place: every joint's sim name, servo ID and limits, and the MuJoCo
model, loaded from Luwu's MJCF with nothing about its physics changed unless asked for.

Units: the sim is in radians, the robot's protocol in degrees. For all 15 position joints the
two agree in zero and direction (checked through Luwu's own inverse kinematics in
experiments/anatomy/kinematics.py), so converting is only a change of unit. That is read from
their source and their model; it is not yet confirmed on the real robot.
"""

import warnings
from dataclasses import dataclass

from common import scene, theme

import mujoco
import numpy as np

from .paths import ASSETS

MODEL = ASSETS / "xgo_mini2sw" / "xmls"
MJCF = MODEL / "mini2sw.xml"

LEGS = ("fl", "fr", "br", "bl")  # Luwu's leg groups 1, 2, 3, 4
PARTS = ("hip", "thigh", "calf")


@dataclass(frozen=True)
class Servo:
    """One bus servo. ``joint`` is the MJCF joint (None: the model has no such joint)."""

    joint: str | None
    id: int
    firmware_deg: tuple[float, float]  # the limits the ESP32 clamps to (api_en.md §5.1)


_LEG_LIMITS = {"hip": (-35.0, 35.0), "thigh": (-70.0, 120.0), "calf": (-70.0, 60.0)}
_LEG_DIGIT = {"hip": 3, "thigh": 2, "calf": 1}

SERVOS: tuple[Servo, ...] = (
    *(
        Servo(f"{leg}_{part}_joint", 10 * (k + 1) + _LEG_DIGIT[part], _LEG_LIMITS[part])
        for k, leg in enumerate(LEGS)
        for part in PARTS
    ),
    Servo("arm_yaw_joint", 54, (-180.0, 180.0)),
    Servo("arm_thigh_joint", 53, (-93.0, 86.0)),
    Servo("arm_calf_joint", 52, (-55.0, 96.0)),
    Servo(None, 51, (-80.0, 80.0)),  # the gripper: a servo on the robot, fixed in the MJCF
)
BY_JOINT = {s.joint: s for s in SERVOS if s.joint}
BY_ID = {s.id: s for s in SERVOS}
POSITION_JOINTS = tuple(s.joint for s in SERVOS if s.joint)  # = the MJCF's actuator order
WHEEL_JOINTS = tuple(f"{leg}_wheel_joint" for leg in LEGS)
WHEEL_IDS = (10, 20, 30, 40)
# the order of the 16 angles in every feedback frame
FEEDBACK_IDS = (11, 12, 13, 21, 22, 23, 31, 32, 33, 41, 42, 43, 51, 52, 53, 54)

# Luwu's training default (luwu_mjlab mini2sw_constants.py): standing, arm folded
STAND = {f"{leg}_thigh_joint": 1.0 for leg in LEGS} | {
    "arm_thigh_joint": -1.57,
    "arm_calf_joint": 1.35,
}
RATED_TORQUE = 0.45  # N·m, the MJCF's servo limit


def load(*, torque: float | None = None, floor: bool = True, themed: bool = False,
         wheels: str = "free", timestep: float | None = None) -> mujoco.MjModel:  # fmt: skip
    """Luwu's MJCF plus a floor.

    ``torque``: every servo's limit in N·m. Both of the MJCF's limits are set (the actuator's
    force range and the joint's), since either one alone would still cap it.
    ``wheels``: "free" (their torque motors at zero) or "held" (each wheel locked to its calf).
    ``themed``: colours only.
    """
    spec = mujoco.MjSpec.from_file(str(MJCF))
    if timestep is not None:
        spec.option.timestep = timestep
    if torque is not None:
        for act in spec.actuators:
            if act.name in BY_JOINT:
                act.forcerange = [-torque, torque]
        for joint in spec.joints:
            if joint.name in BY_JOINT:
                joint.actfrcrange = [-torque, torque]
    if wheels == "held":
        for part in [*spec.actuators, *spec.joints]:
            if part.name in WHEEL_JOINTS:
                spec.delete(part)
    elif wheels != "free":
        raise ValueError(f"wheels must be free or held, not {wheels!r}")
    if themed:
        spec = _themed_world(spec, floor)
    elif floor:
        spec.worldbody.add_geom(
            name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], **FLOOR_CONTACT
        )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Attaching a spec with an empty prefix")
        model = spec.compile()
    if themed:
        scene.apply_to_model(model)
    return model


# the robot's collision geoms are contype 1 / conaffinity 0: they can touch the floor only,
# never each other (which is why experiments/rollover/clearance.py exists)
FLOOR_CONTACT = {"contype": 2, "conaffinity": 1}


def _themed_world(robot: mujoco.MjSpec, floor: bool) -> mujoco.MjSpec:
    """The robot attached to common's themed scene. Colours only, the physics is the MJCF's."""
    metal = theme.OBJECT_MATERIALS
    for geom in robot.geoms:
        arm = "arm" in geom.name or "hand" in geom.name
        shade = "plastic" if "wheel" in geom.name else "steel" if arm else "aluminium"
        geom.rgba = theme.rgba01(metal[shade])
    world = mujoco.MjSpec.from_string(scene.themed("", floor=floor, model_name="dog_anatomy"))
    if floor:
        world.geom("floor").contype = FLOOR_CONTACT["contype"]
        world.geom("floor").conaffinity = FLOOR_CONTACT["conaffinity"]
    world.option = robot.option
    # MuJoCo warns that an empty prefix may prevent saving, on stdout and in a log file it drops
    # in the current folder. We never save it.
    mujoco.set_mju_user_warning(lambda _: None)
    try:
        world.attach(robot, frame=world.worldbody.add_frame(), prefix="")
    finally:
        mujoco.set_mju_user_warning(None)
    return world


def set_pose(model: mujoco.MjModel, data: mujoco.MjData, pose: dict[str, float],
             height: float = 0.15, quat=(1.0, 0.0, 0.0, 0.0)) -> None:  # fmt: skip
    """Reset to ``pose`` (joints not named are 0), servos holding it, body at ``height``."""
    mujoco.mj_resetData(model, data)
    data.qpos[:3], data.qpos[3:7] = (0.0, 0.0, height), quat
    for name in POSITION_JOINTS:
        data.joint(name).qpos[0] = data.actuator(name).ctrl[0] = pose.get(name, 0.0)
    mujoco.mj_forward(model, data)


def up(data: mujoco.MjData) -> float:
    """+1 standing upright, 0 on its side, -1 on its back."""
    return float(data.body("base").xmat[8])


def limits_deg(model: mujoco.MjModel, joint: str) -> tuple[float, float]:
    lo, hi = np.degrees(model.joint(joint).range)
    return float(lo), float(hi)
