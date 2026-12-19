"""The Unitree G1 in one place: every joint's number, motor and limits, what a motor can give at a
speed, and the MuJoCo model.

The robot here is the 29-joint "rev 1.0" (Unitree's machine type 5), from MuJoCo Menagerie. Every
number is copied from a file Unitree or MuJoCo publishes, and tests/test_g1.py compares it with
that file. Nothing has been checked on a real robot.
"""

import warnings
from dataclasses import dataclass, replace

from common import scene, theme

import mujoco
import numpy as np

from . import vendor
from .paths import VENDOR

MJCF = VENDOR / "mujoco_menagerie" / "unitree_g1" / "g1.xml"


@dataclass(frozen=True)
class Motor:
    """One motor with its gearbox, at the joint side. The torque curve is the one in Unitree's
    unitree_rl_lab (unitree_actuators.py), where the comments call the values test results."""

    full_speed: float  # rad/s up to which it gives full torque (X1)
    no_load_speed: float  # rad/s at which nothing is left (X2)
    push: float  # N·m when torque and speed have the same sign (Y1)
    brake: float  # N·m when they oppose (Y2)
    armature: float  # kg·m², the spinning rotor and gears seen from the joint
    stiction: float  # N·m lost to friction at any speed (Fs)
    drag: float  # N·m lost per rad/s (Fd)

    def available(self, torque, speed):
        """The most torque it can give in the direction of `torque` at `speed`."""
        speed = np.abs(speed) * np.where(np.asarray(torque) * speed > 0, 1, -1)
        peak = np.where(speed > 0, self.push, self.brake)
        fade = (self.no_load_speed - np.abs(speed)) / (self.no_load_speed - self.full_speed)
        return peak * np.clip(fade, 0, 1)


MOTORS = {
    "7520-14.3": Motor(22.63, 35.52, 71.0, 83.3, 0.01017752, 1.6, 0.16),
    "7520-22.5": Motor(14.5, 22.7, 111.0, 131.0, 0.025101925, 2.4, 0.24),
    "5020-16": Motor(30.86, 40.13, 24.8, 31.9, 0.003609725, 0.6, 0.06),
    "4010-25": Motor(15.3, 24.76, 4.8, 8.6, 0.00425, 0.6, 0.06),
}


@dataclass(frozen=True)
class Joint:
    index: int  # place in Unitree's motor arrays (motor_cmd, motor_state)
    name: str  # as in the URDF and the MJCF, without "_joint"
    motor: str  # key of MOTORS
    motors: int  # 2: driven together with its partner joint by two motors
    limit: float  # N·m in Menagerie's model (and in Unitree's own MJCF)
    urdf_limit: float  # N·m in Unitree's URDF
    urdf_speed: float  # rad/s in Unitree's URDF
    kp: float  # N·m/rad, the gains Unitree's walking policy is deployed with
    kd: float  # N·m·s/rad

    @property
    def mjcf(self) -> str:
        return f"{self.name}_joint"

    @property
    def part(self) -> str:
        """The joint without its side: "left_knee" and "right_knee" are both "knee"."""
        return self.name.removeprefix("left_").removeprefix("right_")


_LEG = (
    ("hip_pitch", "7520-14.3", 1, 88, 88, 32, 100, 2),
    ("hip_roll", "7520-22.5", 1, 139, 139, 20, 100, 2),
    ("hip_yaw", "7520-14.3", 1, 88, 88, 32, 100, 2),
    ("knee", "7520-22.5", 1, 139, 139, 20, 150, 4),
    ("ankle_pitch", "5020-16", 2, 50, 35, 30, 40, 2),
    ("ankle_roll", "5020-16", 2, 50, 35, 30, 40, 2),
)
_WAIST = (
    ("waist_yaw", "7520-14.3", 1, 88, 88, 32, 200, 5),
    ("waist_roll", "5020-16", 2, 50, 35, 30, 200, 5),
    ("waist_pitch", "5020-16", 2, 50, 35, 30, 200, 5),
)
_ARM = (
    ("shoulder_pitch", "5020-16", 1, 25, 25, 37, 40, 10),
    ("shoulder_roll", "5020-16", 1, 25, 25, 37, 40, 10),
    ("shoulder_yaw", "5020-16", 1, 25, 25, 37, 40, 10),
    ("elbow", "5020-16", 1, 25, 25, 37, 40, 10),
    ("wrist_roll", "5020-16", 1, 25, 25, 37, 40, 10),
    ("wrist_pitch", "4010-25", 1, 5, 5, 22, 40, 10),
    ("wrist_yaw", "4010-25", 1, 5, 5, 22, 40, 10),
)


def _joints() -> tuple[Joint, ...]:
    rows = [
        *((f"left_{n}", *rest) for n, *rest in _LEG),
        *((f"right_{n}", *rest) for n, *rest in _LEG),
        *_WAIST,
        *((f"left_{n}", *rest) for n, *rest in _ARM),
        *((f"right_{n}", *rest) for n, *rest in _ARM),
    ]
    return tuple(Joint(i, *row) for i, row in enumerate(rows))


JOINTS = _joints()
INDEX = {j.name: j.index for j in JOINTS}
# The first G1 (machine type 1, 23 joints), which project 21 dances on, has a weaker hip roll:
# 88 N·m in its URDF. Every other joint rated 88 has the 7520-14.3 motor, so it is taken to as well.
FIRST_G1 = tuple(
    replace(j, motor="7520-14.3", limit=88, urdf_limit=88, urdf_speed=32)
    if j.name.endswith("hip_roll") else j for j in JOINTS
)  # fmt: skip
PARTS = tuple(row[0] for row in (*_LEG, *_WAIST, *_ARM))  # the 16 kinds of joint
# the six joints a 23-joint G1 doesn't have; their numbers stay reserved in the motor arrays
NOT_ON_23 = ("waist_roll", "waist_pitch",
             *(f"{s}_wrist_{a}" for s in ("left", "right") for a in ("pitch", "yaw")))  # fmt: skip
# joints that share two motors through a linkage: (pitch, roll)
PAIRS = tuple((INDEX[f"{w}_pitch"], INDEX[f"{w}_roll"])
              for w in ("left_ankle", "right_ankle", "waist"))  # fmt: skip

KP = np.array([j.kp for j in JOINTS], float)
KD = np.array([j.kd for j in JOINTS], float)
LIMIT = np.array([j.limit for j in JOINTS], float)
URDF_LIMIT = np.array([j.urdf_limit for j in JOINTS], float)

# the pose Unitree's policies start from and return to, in radians; joints not named are at 0
STAND = {
    "hip_pitch": -0.1, "knee": 0.3, "ankle_pitch": -0.2, "shoulder_pitch": 0.3,
    "left_shoulder_roll": 0.25, "right_shoulder_roll": -0.25, "elbow": 0.97,
    "left_wrist_roll": 0.15, "right_wrist_roll": -0.15,
}  # fmt: skip


def angles(pose: dict[str, float]) -> np.ndarray:
    """29 angles from a pose that names joints ("left_knee") or kinds of joint ("knee")."""
    unknown = set(pose) - set(INDEX) - set(PARTS)
    if unknown:
        raise KeyError(f"no such joint: {sorted(unknown)}")
    return np.array([pose.get(j.name, pose.get(j.part, 0.0)) for j in JOINTS])


def motor_share(torque: np.ndarray, speed: np.ndarray, joints=JOINTS) -> np.ndarray:
    """[..., 29]: how much of what its motor can give at that speed each joint asks for. 1 = all.

    Ankles and waist roll/pitch hang on two motors each. Unitree doesn't publish the linkage, so
    both motors are taken to act 1:1, one on each side: pitch is their sum, roll their difference.
    The busier of the two counts, and is reported for both joints.
    """
    torque, speed = np.asarray(torque, float), np.asarray(speed, float)
    share = np.empty(np.broadcast_shapes(torque.shape, speed.shape))
    for j in joints:
        if j.motors == 1:
            t, v = torque[..., j.index], speed[..., j.index]
            share[..., j.index] = _share(MOTORS[j.motor], t, v)
    for pitch, roll in PAIRS:
        motor = MOTORS[joints[pitch].motor]
        both = [
            _share(motor, (torque[..., pitch] + side * torque[..., roll]) / 2,
                   speed[..., pitch] + side * speed[..., roll])
            for side in (1, -1)
        ]  # fmt: skip
        share[..., pitch] = share[..., roll] = np.maximum(*both)
    return share


def _share(motor: Motor, torque, speed):
    room = motor.available(torque, speed)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(torque) < 1e-9, 0.0, np.abs(torque) / room)


def load(
    *, kp=KP, kd=KD, limit=None, timestep: float = 0.001, friction: str = "model",
    themed: bool = False,
) -> mujoco.MjModel:  # fmt: skip
    """The 29-joint G1 on a floor. ``data.ctrl`` is the target angle of each joint, and
    ``data.actuator_force`` the torque its motor gives: kp (target - angle) - kd speed, which is
    what the drivers inside the real motors compute from a command.

    ``limit``: 29 torque limits in N·m (``LIMIT``: the model's); None lets a motor give whatever
    is asked.
    ``friction``: "model" keeps Menagerie's 0.3 N·m in every joint, "motor" uses the friction in
    Unitree's motor table. ``themed``: colours only.
    """
    vendor.fetch("mujoco_menagerie")
    spec = mujoco.MjSpec.from_file(str(MJCF))
    spec.option.timestep = timestep
    for key in list(spec.keys):
        spec.delete(key)
    for act, j, p, d in zip(spec.actuators, JOINTS, kp, kd, strict=True):
        assert act.name == j.mjcf, "the model's motors are not in the robot's order"
        act.set_to_position(kp=p, kv=d)
        act.ctrllimited = act.forcelimited = False
        if limit is not None:
            act.forcelimited, act.forcerange = True, [-limit[j.index], limit[j.index]]
        motor, joint = MOTORS[j.motor], spec.joint(j.mjcf)
        joint.armature = j.motors * motor.armature
        if friction == "motor":
            joint.frictionloss = j.motors * motor.stiction
            joint.damping = [j.motors * motor.drag, 0, 0]
        elif friction != "model":
            raise ValueError(f"friction must be model or motor, not {friction!r}")
    if themed:
        for geom in spec.geoms:
            if geom.classname.name == "visual":
                dark = geom.material == "black"
                geom.material = ""
                geom.rgba = theme.rgba01(theme.OBJECT_MATERIALS["plastic" if dark else "aluminium"])
        world = mujoco.MjSpec.from_string(scene.themed("", model_name="g1"))
    else:
        world = mujoco.MjSpec.from_string(
            '<mujoco><worldbody><geom name="floor" type="plane" size="0 0 .05"/>'
            "</worldbody></mujoco>"
        )
    world.option = spec.option
    mujoco.set_mju_user_warning(lambda _: None)  # "an empty prefix may prevent saving": we don't
    try:
        world.attach(spec, frame=world.worldbody.add_frame(), prefix="")
    finally:
        mujoco.set_mju_user_warning(None)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Attaching a spec with an empty prefix")
        model = world.compile()
    if themed:
        scene.apply_to_model(model)
    return model


SOLE = 4  # contact points under each foot


def feet(model: mujoco.MjModel) -> dict[str, list[int]]:
    """The contact geoms under each foot: four small spheres."""
    return {
        side: [
            g for g in range(model.ngeom)
            if model.geom_bodyid[g] == model.body(f"{side}_ankle_roll_link").id
            and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE
        ]
        for side in ("left", "right")
    }  # fmt: skip


def place(model: mujoco.MjModel, data: mujoco.MjData, q: np.ndarray) -> None:
    """Reset to these 29 angles, pelvis level, the lowest foot point touching the floor."""
    mujoco.mj_resetData(model, data)
    data.qpos[3:7], data.qpos[7:] = (1, 0, 0, 0), q
    mujoco.mj_forward(model, data)
    soles = [g for side in feet(model).values() for g in side]
    data.qpos[2] -= (data.geom_xpos[soles, 2] - model.geom_size[soles, 0]).min()
    mujoco.mj_forward(model, data)


def weight(model: mujoco.MjModel) -> float:
    """N."""
    return float(model.body_mass.sum() * -model.opt.gravity[2])
