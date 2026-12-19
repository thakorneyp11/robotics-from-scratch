"""Does the simulator's joint convention match the robot's? Checked through Luwu's own firmware.

Their ESP32 firmware turns a foot (or gripper) position into servo angles. We repeat that
geometry here, feed the angles straight into Luwu's MuJoCo model, and see where the foot lands.
If a joint had the wrong sign or zero, the foot would miss by centimetres.

    uv run --no-sync python -m experiments.anatomy.kinematics

Formulas: xgodog_firmware src/motion/kinematics.cpp solveLeg / solveArm, constants from
src/robot/profile.cpp (wheel-legged Mini) and src/robot/state.h, at the commit in core/vendor.py.
"""

import json
from math import acos, atan, atan2, degrees, hypot, pi, sqrt

import common  # noqa: F401  (before mujoco)

import mujoco
import numpy as np

from ..core import dog
from ..core.paths import RESULTS

UPPER_LEG, LATERAL = 60.0, 31.6  # mm: L_b, L_d
LOWER_LEG_FIRMWARE = 68.5  # mm: L_c as the firmware sets it when it detects wheels
ARM_UPPER, ARM_LOWER = 60.0, 100.0  # mm: L1, L2


def leg_angles(x: float, y: float, z: float, lower: float = LOWER_LEG_FIRMWARE) -> tuple:
    """Foot (x forward, y outward, z down; mm from the hip axis) -> (hip, thigh, calf) in degrees,
    the angles of servo IDs x3, x2, x1."""
    leg_z = sqrt(z * z + y * y - LATERAL**2)
    length = hypot(leg_z, x)
    calf = acos((UPPER_LEG**2 + lower**2 - length**2) / (2 * UPPER_LEG * lower)) - pi / 2
    thigh = acos((UPPER_LEG**2 + length**2 - lower**2) / (2 * UPPER_LEG * length)) - atan(x / leg_z)
    hip = atan(LATERAL / leg_z) - atan(y / z)
    return degrees(hip), degrees(thigh), degrees(calf)


def arm_angles(x: float, z: float) -> tuple[float, float]:
    """Gripper (x forward, z up; mm from the shoulder axis) -> (shoulder ID 53, elbow ID 52)."""
    length = hypot(x, z)
    elbow = acos((length**2 - ARM_UPPER**2 - ARM_LOWER**2) / (2 * ARM_UPPER * ARM_LOWER)) - pi / 2
    shoulder = pi / 2 - atan2(z, x)
    shoulder -= acos((ARM_UPPER**2 + length**2 - ARM_LOWER**2) / (2 * ARM_UPPER * length))
    return degrees(shoulder), degrees(elbow)


def _pose(model, data, degrees_by_joint: dict[str, float]) -> None:
    mujoco.mj_resetData(model, data)
    for name, deg in degrees_by_joint.items():
        data.joint(name).qpos[0] = np.radians(deg)
    mujoco.mj_kinematics(model, data)


def leg_errors(model, data, leg: str, lower: float, signs=(1, 1, 1), n: int = 300) -> np.ndarray:
    """Where the sim's wheel centre lands minus where the firmware aimed: (n, 3) mm."""
    rng = np.random.default_rng(0)
    side = 1 if leg[1] == "l" else -1
    out = []
    while len(out) < n:
        target = rng.uniform((-25, 15, 75), (25, 45, 108))
        try:
            angles = np.multiply(leg_angles(*target, lower), signs)
        except ValueError:  # out of reach
            continue
        _pose(model, data, {f"{leg}_{p}_joint": a for p, a in zip(dog.PARTS, angles, strict=True)})
        hip, thigh = data.body(f"{leg}_hip").xpos, data.body(f"{leg}_thigh").xpos
        wheel = data.body(f"{leg}_wheel").xpos
        got = (wheel[0] - thigh[0], side * (wheel[1] - hip[1]), hip[2] - wheel[2])
        out.append(1000 * np.array(got) - target)
    return np.array(out)


def arm_errors(model, data, signs=(1, 1), n: int = 300) -> np.ndarray:
    """Gripper finger base minus the target: (n, 2) mm, forward and up."""
    rng = np.random.default_rng(0)
    out = []
    while len(out) < n:
        target = rng.uniform((-60, 20), (140, 140))
        try:
            shoulder, elbow = np.multiply(arm_angles(*target), signs)
        except ValueError:
            continue
        _pose(model, data, {"arm_thigh_joint": shoulder, "arm_calf_joint": elbow})
        pivot = data.body("arm_thigh").xpos
        hand = (data.body("hand_left").xpos + data.body("hand_right").xpos) / 2
        out.append(1000 * np.array((hand[0] - pivot[0], hand[2] - pivot[2])) - target)
    return np.array(out)


def lower_leg_in_model(model, data) -> float:
    """Knee axis to wheel axle in the MJCF, measured in the leg's plane (mm)."""
    _pose(model, data, {})
    d = data.body("fl_wheel").xpos - data.body("fl_calf").xpos
    return float(1000 * hypot(d[0], d[2]))


def main() -> dict:
    model = dog.load(floor=False)
    data = mujoco.MjData(model)
    lower_sim = lower_leg_in_model(model, data)

    def summary(err):
        return {
            "mean_mm": err.mean(0).round(2).tolist(),
            "max_mm": abs(err).max(0).round(2).tolist(),
        }

    report = {"lower_leg_mm": {"firmware": LOWER_LEG_FIRMWARE, "sim": round(lower_sim, 2)}}
    report["legs"] = {
        leg: {
            "firmware_length": summary(leg_errors(model, data, leg, LOWER_LEG_FIRMWARE)),
            "sim_length": summary(leg_errors(model, data, leg, lower_sim)),
        }
        for leg in dog.LEGS
    }
    # the test has teeth only if a flipped sign is loud: flip each leg joint and each arm joint
    flips = [tuple(-1 if i == k else 1 for i in range(3)) for k in range(3)]
    report["flipped_sign_median_miss_mm"] = {
        part: round(
            min(
                float(np.median(np.linalg.norm(leg_errors(model, data, leg, lower_sim, f), axis=1)))
                for leg in dog.LEGS
            ),
            1,
        )
        for part, f in zip(dog.PARTS, flips, strict=True)
    }
    report["arm"] = summary(arm_errors(model, data))
    report["arm_flipped_median_miss_mm"] = {
        name: round(float(np.median(np.linalg.norm(arm_errors(model, data, f), axis=1))), 1)
        for name, f in (("shoulder 53", (-1, 1)), ("elbow 52", (1, -1)))
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "kinematics.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
