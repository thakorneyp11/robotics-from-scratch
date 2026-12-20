"""The dog and the board it stands on, as MuJoCo specs. One file for both simulators.

The test (experiments/bench, plain MuJoCo on the CPU) and the training (trainer/, mjlab on the
GPU, in an environment of its own) both build their world from here, so a policy is scored on the
physics it was trained on. Only mujoco and numpy are imported, so either side can load it.

Changed from Luwu's model:
- the wheels have no motor. The factory firmware ignores wheel commands while a host controls the
  joints. What the wheels then do is not known until we measure it: they are modelled as held by
  friction (``WHEEL_HELD``), and a test variant lets them coast (``WHEEL_COASTING``).
- only a wheel's contact properties count in a contact (priority 1), as in Luwu's walking task.

The board is a real body: a heavy plate on two hinges (first roll, then pitch) driven by stiff
position actuators. So the dog's gyro feels it turn, and its feet are carried along.
"""

from pathlib import Path

import mujoco
import numpy as np

MJCF = Path(__file__).resolve().parents[3] / "10-dog-anatomy/assets/xgo_mini2sw/xmls/mini2sw.xml"

LEGS = ("fl", "fr", "br", "bl")
LEG_JOINTS = tuple(f"{leg}_{part}_joint" for leg in LEGS for part in ("hip", "thigh", "calf"))
ARM_JOINTS = ("arm_yaw_joint", "arm_thigh_joint", "arm_calf_joint")
JOINTS = LEG_JOINTS + ARM_JOINTS
WHEELS = tuple(f"{leg}_wheel_collision" for leg in LEGS)
# the pose Luwu trains from: standing, arm folded (10's dog.STAND)
STAND = np.array([0.0, 1.0, 0.0] * 4 + [0.0, -1.57, 1.35])
# trunk heights to start from, m: wheels just clear of the surface with the servos exactly on target
# (under its own weight the dog then sags by 3 mm in STAND and 13 mm in BRACED)
STAND_HEIGHT = 0.139
# the wide, low stance the search for the hand-written leveller ended on (control/tune.py): wheels
# 19 x 21 cm apart instead of 13 x 15, hips 3 cm lower. The final policy is trained around it.
BRACED = np.array([
    -0.301, 0.758, -0.052, -0.301, 0.758, -0.052, -0.301, 1.227, 0.057, -0.301, 1.227, 0.057,
    *STAND[12:],
])  # fmt: skip
BRACED_HEIGHT = 0.122
TRUNK = "base_model"  # the body with the trunk's mass: "base", its parent, is a frame without any

WHEEL_HELD, WHEEL_COASTING = 0.1, 0.005  # N·m of dry friction in a wheel's axle
FRICTION = 0.8  # wheel on board
FIRM = ((0.02, 1.0), (0.9, 0.95, 0.023, 0.5, 2.0))  # solref, solimp of a wheel's contact
SOFT = ((0.06, 1.0), (0.3, 0.9, 0.015, 0.5, 2.0))  # foam: the wheels sink in, see bench

PAYLOAD_POS = [-0.06, 0.0, 0.055]  # m from the trunk's origin: lying on the back
BOARD_HALF = 0.30  # m: a 60 x 60 cm board
BOARD_THICK = 0.02
BOARD_PIVOT = 0.04  # m from the pivot up to the surface
BOARD_OMEGA = 60.0  # rad/s: how stiffly the board follows its command


def dog_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(MJCF))
    for act in list(spec.actuators):
        if act.name not in JOINTS:
            spec.delete(act)
    for joint in spec.joints:
        if joint.name.endswith("wheel_joint"):
            joint.frictionloss = WHEEL_HELD
    for geom in spec.geoms:
        if geom.name in WHEELS:
            geom.condim, geom.priority = 3, 1
            geom.friction = [FRICTION, 0.005, 0.0001]
            geom.solref, geom.solimp = FIRM
    # extra weight strapped on the back, a separate body so a test can set its mass (almost none)
    load = spec.body("base").add_body(name="payload", pos=PAYLOAD_POS)
    load.mass, load.inertia, load.explicitinertial = 1e-4, [1e-7] * 3, True
    return spec


def board_spec(half: float = BOARD_HALF) -> mujoco.MjSpec:
    """Its origin is the pivot. Joints ``board_roll`` (about x) and ``board_pitch`` (about y)."""
    spec = mujoco.MjSpec()
    plate = spec.worldbody.add_body(name="plate")
    inertia = 1.0  # kg·m², far more than the dog's: the dog does not move the board
    plate.mass, plate.inertia = 10.0, [inertia] * 3
    plate.explicitinertial = True
    for name, axis in (("board_roll", [1, 0, 0]), ("board_pitch", [0, 1, 0])):
        plate.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_HINGE, axis=axis)
        act = spec.add_actuator(
            name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT,
            gaintype=mujoco.mjtGain.mjGAIN_FIXED, biastype=mujoco.mjtBias.mjBIAS_AFFINE,
        )  # fmt: skip
        stiff = inertia * BOARD_OMEGA**2
        act.gainprm[0] = stiff
        act.biasprm[:3] = [0.0, -stiff, -2.0 * inertia * BOARD_OMEGA]
    plate.add_geom(
        name="board", type=mujoco.mjtGeom.mjGEOM_BOX, size=[half, half, BOARD_THICK / 2],
        pos=[0, 0, BOARD_PIVOT - BOARD_THICK / 2], contype=2, conaffinity=1, density=0,
    )  # fmt: skip
    return spec


def board_normal(roll, pitch, lib=np):
    """World direction of the board's normal."""
    s, c = lib.sin, lib.cos
    return s(pitch), -s(roll) * c(pitch), c(roll) * c(pitch)


def board_angles(tx, ty, lib=np):
    """Hinge angles that lean the board's normal by the tilt vector (tx, ty), radians: the normal
    leans towards +x by tx (nose down) and towards +y by ty (left side down)."""
    angle = lib.sqrt(tx * tx + ty * ty) + 1e-9
    nx, ny = lib.sin(angle) * tx / angle, lib.sin(angle) * ty / angle
    pitch = lib.arcsin(nx)
    return lib.arcsin(-ny / lib.cos(pitch)), pitch
