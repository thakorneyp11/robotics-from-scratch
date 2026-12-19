"""Feet and headings from recorded states, by kinematics on the kit's robot model."""

from functools import lru_cache

import mujoco
import numpy as np

from .runs import CROSSED

FEET = ("left_ankle_roll_link", "right_ankle_roll_link")


@lru_cache(maxsize=1)
def _robot():
    from g1dance import kit

    model = mujoco.MjModel.from_xml_path(str(kit.asset()))
    sphere = model.geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE)
    soles = [np.flatnonzero((model.geom_bodyid == model.body(b).id) & sphere) for b in FEET]
    return model, mujoco.MjData(model), soles


def yaw(quat: np.ndarray) -> np.ndarray:
    """Heading in degrees, unwrapped, of [n, 4] wxyz quaternions."""
    w, x, y, z = np.asarray(quat).T
    return np.degrees(np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))))


def up_vector(quat: np.ndarray) -> np.ndarray:
    """[n, 3]: the pelvis's up axis in world directions."""
    w, x, y, z = np.asarray(quat).T
    return np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], 1)


def sole_centres(qpos: np.ndarray) -> np.ndarray:
    """[n, 2, 2]: where the middle of each sole (left, right) is on the floor, m."""
    model, data, soles = _robot()
    out = np.zeros((len(qpos), 2, 2))
    for i, q in enumerate(qpos):
        data.qpos[:] = q[: model.nq]
        mujoco.mj_kinematics(model, data)
        out[i] = [data.geom_xpos[s].mean(0)[:2] for s in soles]
    return out


def right_from_left(qpos: np.ndarray) -> np.ndarray:
    """[n, 2]: the right sole's centre from the left one's, m: ahead and left in pelvis heading."""
    soles = sole_centres(qpos)
    gap = soles[:, 1] - soles[:, 0]
    h = np.radians(yaw(qpos[:, 3:7]))
    c, s = np.cos(h), np.sin(h)
    return np.stack([gap[:, 0] * c + gap[:, 1] * s, gap[:, 1] * c - gap[:, 0] * s], 1)


@lru_cache(maxsize=1)
def dance():
    """The dance with the pelvis path rebuilt (trainer/g1dance/reference.py)."""
    from g1dance.reference import build_motion

    return build_motion()


@lru_cache(maxsize=1)
def _dance_feet() -> np.ndarray:
    return right_from_left(dance().qpos)


def crossed_share(run: dict) -> float:
    """Share of the crossed-feet ticks with the right foot in the dance's place (5 cm sideways,
    8 cm ahead)."""
    first, last = max(CROSSED[0], run["start"]), CROSSED[1]
    ticks = np.arange(first, min(last, run["start"] + len(run["states"])))
    if not len(ticks):
        return 0.0
    miss = np.abs(right_from_left(run["states"][ticks - run["start"]]) - _dance_feet()[ticks])
    return float(((miss[:, 0] <= 0.08) & (miss[:, 1] <= 0.05)).sum() / (last - first))
