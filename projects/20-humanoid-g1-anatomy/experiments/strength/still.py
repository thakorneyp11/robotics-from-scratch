"""What holding a pose costs each motor: inverse dynamics, no controller and no simulation.

The pose is solved so that the weight sits over the middle of the sole (or of both soles). The
floor's push is then known, and so is the torque every joint needs to keep the robot there. For a
moving squat the same sum includes the mass being accelerated.
"""

import mujoco
import numpy as np

from ..core import g1

SIDES = ("left", "right")
DEPTHS = np.arange(0.3, 2.41, 0.1)  # rad of knee bend, the squat's sweep


def sole(model, data, side: str, toes: bool = False) -> np.ndarray:
    """The point of the floor under the middle of one foot's four contact points, or under the
    front two."""
    at = data.geom_xpos[g1.feet(model)[side], :2]
    low, high = at.min(0), at.max(0)
    return np.r_[high[0] if toes else (low[0] + high[0]) / 2, (low[1] + high[1]) / 2, 0.0]


def solve(model, data, pose, unknowns: int, over) -> np.ndarray:
    """Newton on ``pose(x)`` until the centre of mass is above ``over()``, in as many of the
    directions (forward, sideways) as there are unknowns."""
    x = np.zeros(unknowns)

    def miss(x):
        q, root = pose(x)
        mujoco.mj_resetData(model, data)
        data.qpos[3:7], data.qpos[7:] = root, q
        mujoco.mj_forward(model, data)
        soles = [g for side in g1.feet(model).values() for g in side]
        data.qpos[2] -= (data.geom_xpos[soles, 2] - model.geom_size[soles, 0]).min()
        mujoco.mj_forward(model, data)
        return (data.subtree_com[0] - over())[:unknowns]

    for _ in range(30):
        err = miss(x)
        if np.abs(err).max() < 1e-6:
            qpos = data.qpos.copy()
            qpos[:2] -= sole(model, data, "left")[:2]  # the left foot is the fixed point
            return qpos
        slope = np.array([(miss(x + e) - err) / 1e-5 for e in 1e-5 * np.eye(unknowns)]).T
        x = x - np.clip(np.linalg.solve(slope, err), -0.3, 0.3)
    raise RuntimeError("no such balanced pose")


def lean(pitch: float, roll: float = 0.0) -> np.ndarray:
    """Quaternion of a pelvis pitched forward, after a roll."""
    a, b = roll / 2, pitch / 2
    out = np.empty(4)
    mujoco.mju_mulQuat(out, [np.cos(a), np.sin(a), 0, 0], [np.cos(b), 0, np.sin(b), 0])
    return out


def within(model, qpos) -> bool:
    low, high = model.jnt_range[1:].T
    return bool(((qpos[7:] >= low - 1e-9) & (qpos[7:] <= high + 1e-9)).all())


def squat(model, data, knee: float) -> np.ndarray:
    """Both feet flat. The trunk stays upright while the ankles can bend enough, then leans."""
    deepest = model.joint("left_ankle_pitch_joint").range[0]

    def upright(x):
        return g1.angles({**g1.STAND, "knee": knee, "hip_pitch": -knee / 2 + x[0],
                          "ankle_pitch": -knee / 2 - x[0]}), lean(0)  # fmt: skip

    def leaning(x):
        return g1.angles({**g1.STAND, "knee": knee, "ankle_pitch": deepest,
                          "hip_pitch": -knee - deepest - x[0]}), lean(x[0])  # fmt: skip

    def over():
        return (sole(model, data, "left") + sole(model, data, "right")) / 2

    qpos = solve(model, data, upright, 1, over)
    return qpos if within(model, qpos) else solve(model, data, leaning, 1, over)


def one_leg(model, data, toes: bool = False, knee: float = 0.3) -> np.ndarray:
    """On the left foot, the right one lifted in front with its knee bent. ``toes``: leaning
    until the weight sits over the front of the sole, the point of tipping over."""

    def pose(x):
        forward, side = x
        return g1.angles({
            **g1.STAND, "right_hip_pitch": -0.9, "right_knee": 1.2, "right_ankle_pitch": -0.3,
            "left_knee": knee, "left_hip_pitch": -knee / 2 + forward,
            "left_ankle_pitch": -knee / 2 - forward, "left_hip_roll": side,
            "left_ankle_roll": -side,
        }), lean(0)  # fmt: skip

    return solve(model, data, pose, 2, lambda: sole(model, data, "left", toes))


def needed(model, data, qpos, on=SIDES, qvel=None, qacc=None) -> np.ndarray:
    """N·m in each of the 29 joints, with the feet in ``on`` carrying the robot between them.

    Two feet could also push against each other; the answer is the one where they don't (the
    smallest forces that balance the pelvis).
    """
    data.qpos[:] = qpos
    data.qvel[:] = 0 if qvel is None else qvel
    mujoco.mj_forward(model, data)
    push = np.empty(model.nv)
    mujoco.mj_mulM(model, data, push, np.zeros(model.nv) if qacc is None else qacc)
    push += data.qfrc_bias
    jacobians = []
    for side in on:
        linear, angular = np.empty((3, model.nv)), np.empty((3, model.nv))
        body = model.body(f"{side}_ankle_roll_link").id
        mujoco.mj_jac(model, data, linear, angular, sole(model, data, side), body)
        jacobians += [linear, angular]
    jacobian = np.vstack(jacobians)
    wrench = np.linalg.lstsq(jacobian[:, :6].T, push[:6], rcond=None)[0]
    return (push - jacobian.T @ wrench)[6:]


def moving_squat(model, data, down: float, up: float, seconds: float, steps: int = 200):
    """Torque and speed over one down-and-up of a squat between two knee angles, trunk upright."""
    phase = np.arange(steps) / steps
    knees = down + (up - down) * (1 - np.cos(2 * np.pi * phase)) / 2
    grid = np.linspace(down, up, 60)  # the pose is solved on a grid and blended between
    poses = np.array([squat(model, data, k) for k in grid])
    if not np.allclose(poses[:, 3], 1):
        raise ValueError("so deep that the trunk starts to lean, which would jerk the hips")
    path = np.array([[np.interp(k, grid, column) for column in poses.T] for k in knees])
    path[:, 3:7] /= np.linalg.norm(path[:, 3:7], axis=1, keepdims=True)
    dt = seconds / steps
    speed = np.empty((steps, model.nv))
    for k in range(steps):
        mujoco.mj_differentiatePos(model, speed[k], 2 * dt, path[k - 1], path[(k + 1) % steps])
    push = (np.roll(speed, -1, 0) - np.roll(speed, 1, 0)) / (2 * dt)
    torque = [needed(model, data, *row) for row in zip(path, [SIDES] * steps, speed, push)]  # noqa: B905
    return np.array(torque), speed[:, 6:], path
