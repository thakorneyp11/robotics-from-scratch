"""Leg geometry: where a foot is for given joint angles, and the angles that put it somewhere.

Positions are in the trunk's frame, metres: x forward, y left, z up. "Foot" is the wheel's centre.
The inverse is 10's port of the firmware's formula; the forward direction undoes it. Checked
against the MuJoCo model in tests/test_control.py.
"""

import numpy as np

from ..core import plant

UPPER, LOWER, LATERAL = 0.0600, 0.07529, 0.0316  # thigh, calf to axle, hip to foot sideways
SIDE = np.array([1.0, -1.0, -1.0, 1.0])  # fl, fr, br, bl: left is +y


def _hips() -> np.ndarray:
    """(x of the thigh axis, y of the hip axis, z of the hip axis) per leg, and how far outside
    the formula's foot the model's wheel sits."""
    import mujoco

    m = plant.dog_spec().compile()
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    base = d.body("base").xpos
    out = []
    for k, leg in enumerate(plant.LEGS):
        hip, thigh = d.body(f"{leg}_hip").xpos - base, d.body(f"{leg}_thigh").xpos - base
        wheel = d.body(f"{leg}_wheel").xpos - base
        out.append((thigh[0], hip[1], hip[2], SIDE[k] * (wheel[1] - hip[1]) - LATERAL))
    return np.array(out)


_H = _hips()
HIP, OUTSIDE = _H[:, :3], _H[:, 3]


def inverse(feet: np.ndarray, lower: float = LOWER) -> np.ndarray:
    """(4, 3) feet -> 12 angles. A foot out of reach is brought to the nearest reach."""
    rel = feet - HIP
    x, y, z = rel[:, 0], SIDE * rel[:, 1] - OUTSIDE, np.maximum(-rel[:, 2], 0.02)
    leg = np.sqrt(np.maximum(z * z + y * y - LATERAL**2, 1e-6))
    reach = np.hypot(leg, x)
    ok = np.clip(reach, abs(UPPER - lower) + 0.004, UPPER + lower - 0.002)
    x, leg = x * ok / reach, leg * ok / reach
    calf = np.arccos((UPPER**2 + lower**2 - ok**2) / (2 * UPPER * lower)) - np.pi / 2
    thigh = np.arccos((UPPER**2 + ok**2 - lower**2) / (2 * UPPER * ok)) - np.arctan2(x, leg)
    hip = np.arctan2(LATERAL, leg) - np.arctan2(y, z)
    return np.stack([hip, thigh, calf], 1).ravel()


def forward(angles: np.ndarray, lower: float = LOWER) -> np.ndarray:
    """12 angles -> (4, 3) feet."""
    hip, thigh, calf = np.reshape(angles, (4, 3)).T
    reach = np.sqrt(UPPER**2 + lower**2 - 2 * UPPER * lower * np.cos(calf + np.pi / 2))
    lean = np.arccos((UPPER**2 + reach**2 - lower**2) / (2 * UPPER * reach)) - thigh
    x, leg = reach * np.sin(lean), reach * np.cos(lean)
    a, r = np.arctan2(LATERAL, leg) - hip, np.hypot(leg, LATERAL)
    return HIP + np.stack([x, SIDE * (r * np.sin(a) + OUTSIDE), -r * np.cos(a)], 1)


def rotation(gravity: np.ndarray) -> np.ndarray:
    """The smallest rotation that turns a level trunk into one that sees gravity along
    ``gravity``: columns are the trunk's axes in a level frame with the same heading."""
    up = -np.asarray(gravity) / np.linalg.norm(gravity)
    v = np.array([up[1], -up[0], 0.0])  # cross(up, z)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + up[2])
