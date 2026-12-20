"""The dog's own balance mode ("IMU stabilization"), copied from its firmware into Python.

Source: xgodog_firmware 546eae5, (c) Luwu Dynamics, Apache-2.0: updateBodyRPY in
src/motion/control.cpp, CalISeparatedPID in src/robot/math.cpp, solveBody in
src/motion/kinematics.cpp, the wheel-legged Mini's constants in src/robot/profile.cpp. Changed:
rewritten in Python with numpy. It has not been compared with the real dog.

What it does: while the trunk leans, it keeps turning the body over planted feet, the other way,
at a speed proportional to the lean. It never moves a foot, and the turn stops at 18 degrees.
"""

import numpy as np

from ..core import plant
from . import legs

TICK = 0.005  # s: the firmware's control step, 200 Hz
KP = np.array([0.012, 0.016])  # degrees per tick per degree: roll, pitch
KD = 0.0001
IGNORED = np.array([1.0, 3.0])  # degrees: smaller errors count as zero
FASTEST = np.array([3.0, 5.0])  # degrees per tick
LIMIT = 18.0  # degrees
HALF_LENGTH, HALF_WIDTH, FOOT_Y, HEIGHT = 0.075, 0.0225, 0.0441, 0.100
LOWER = 0.0685  # m: the lower leg as the firmware has it (Luwu's model: 75.3 mm)
ENDS = np.array([1.0, 1.0, -1.0, -1.0])


def body_angles(roll: float, pitch: float, lower: float = LOWER) -> np.ndarray:
    """Servo angles for a body turned by (roll, pitch) degrees over the neutral foot positions."""
    r, p = np.radians([roll, pitch])
    sr, cr, sp, cp = np.sin(r), np.cos(r), np.sin(p), np.cos(p)
    ax, ay = ENDS * HALF_LENGTH, legs.SIDE * FOOT_Y
    px, pz = cp * ax + sp * HEIGHT, sp * ax - cp * HEIGHT
    ly, lz = cr * ay + sr * pz, -sr * ay + cr * pz
    x, y, z = px - ENDS * HALF_LENGTH, legs.SIDE * (ly - legs.SIDE * HALF_WIDTH), -lz
    leg = np.sqrt(np.maximum(z * z + y * y - legs.LATERAL**2, 1e-6))
    reach = np.clip(np.hypot(leg, x), abs(legs.UPPER - lower) + 1e-3, legs.UPPER + lower - 1e-4)
    u = legs.UPPER
    calf = np.arccos((u * u + lower**2 - reach**2) / (2 * u * lower)) - np.pi / 2
    thigh = np.arccos((u * u + reach**2 - lower**2) / (2 * u * reach)) - np.arctan(x / leg)
    hip = np.arctan(legs.LATERAL / leg) - np.arctan(y / z)
    return np.stack([hip, thigh, calf], 1).ravel()


class FactoryMode:
    period, onboard = TICK, True

    def __init__(self, lower: float = LOWER, on: bool = True):
        self.lower, self.on = lower, on
        self.pose = np.r_[body_angles(0, 0, lower), plant.STAND[12:]]

    def reset(self) -> None:
        self.body, self.before = np.zeros(2), None  # roll, pitch in degrees

    def act(self, reading) -> np.ndarray:
        g = reading.gravity
        roll = np.degrees(np.arctan2(-g[1], -g[2]))
        pitch = np.degrees(np.arcsin(np.clip(g[0], -1, 1)))  # positive: nose down
        error = -np.array([roll, pitch])
        error[np.abs(error) <= IGNORED] = 0
        if self.before is None:
            self.before = error
        turn = np.clip(KP * error + KD * (error - self.before), -FASTEST, FASTEST)
        self.before = error
        if self.on:
            self.body = np.clip(self.body + turn, -LIMIT, LIMIT)
        return np.r_[body_angles(*self.body, self.lower), plant.STAND[12:]]
