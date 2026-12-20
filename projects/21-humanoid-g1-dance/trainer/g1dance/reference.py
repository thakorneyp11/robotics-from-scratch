"""Rebuild the root path the organizer reference leaves out.

The kit gives joints, stance flags and the base "up" vector per frame, but the full root pose
only at three pose starts. Each frame therefore has four unknowns: heading and xyz. We solve all
frames together so that planted feet stay still on the floor and the known poses are matched.

Temple (Round 2) needs no guess for the heading: see flat_sole_heading. The joint solve above swung it by up to 100 degrees
between the three known poses (found on 17 Dec); Street keeps the old solve.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix, diags, lil_matrix, vstack
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from . import kit

FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
FOOT_RADIUS = 0.005


@dataclass(frozen=True)
class Motion:
    """Full reference trajectory. qpos is [xyz, wxyz, 23 joints]; qvel matches MuJoCo."""

    fps: int
    qpos: np.ndarray
    qvel: np.ndarray
    stance: np.ndarray
    base_up: np.ndarray
    pose_ticks: tuple[int, ...]


def tilt_rotation(up: np.ndarray) -> Rotation:
    """Smallest rotation taking world z to each up vector."""
    axis = np.cross(np.tile([0.0, 0.0, 1.0], (len(up), 1)), up)
    norm = np.linalg.norm(axis, axis=1, keepdims=True)
    angle = np.arctan2(norm[:, 0], up[:, 2])
    unit = np.divide(axis, norm, out=np.zeros_like(axis), where=norm > 1e-9)
    return Rotation.from_rotvec(unit * angle[:, None])


def foot_points_in_base(joints: np.ndarray) -> np.ndarray:
    """[frames, 2 feet, 4 spheres, 3] sphere centres in the pelvis frame."""
    model = mujoco.MjModel.from_xml_path(str(kit.asset()))
    data = mujoco.MjData(model)
    geoms = [
        [
            g
            for g in range(model.ngeom)
            if model.geom_bodyid[g] == model.body(name).id
            and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE
        ]
        for name in FOOT_BODIES
    ]
    out = np.zeros((len(joints), 2, 4, 3))
    for k, q in enumerate(joints):
        data.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
        data.qpos[7:] = q
        mujoco.mj_kinematics(model, data)
        out[k] = data.geom_xpos[geoms]
    return out


def _known_heading(tilt: Rotation, pose: dict) -> float:
    w, x, y, z = pose["qpos"][3:7]
    local = tilt[pose["tick"]].inv() * Rotation.from_quat([x, y, z, w])
    return float(local.as_rotvec()[2])


def flat_sole_heading(
    ref: dict,
    tilt: Rotation,
    lean: np.ndarray,
    last_left: int = 430,
    first_right: int = 480,
    least: float = 1.5,
) -> np.ndarray:
    """[ticks] turn about the body's own z axis (radians, as _known_heading), straight from the kit's data. The planted sole is flat: the left one up to
    tick 430, the right one from 480. That fixes the floor's direction in the pelvis frame; base_up is the same lean in world axes; the angle between the two
    is the heading. Where the lean is under `least` degrees, or the weight is crossing, it is interpolated; before and after the dance its end values hold."""
    joints, up = np.asarray(ref["joints"]), tilt.as_matrix()[:, :, 2]
    model = mujoco.MjModel.from_xml_path(str(kit.asset()))
    data = mujoco.MjData(model)
    feet = [model.body(name).id for name in FOOT_BODIES]
    moving = np.flatnonzero(np.abs(np.diff(joints, axis=0)).max(1) > 1e-9)
    turn = np.full(len(joints), np.nan)
    for k in range(moving[0], moving[-1] + 2):
        if lean[k] < least or last_left < k < first_right:
            continue
        data.qpos[:7] = [0, 0, 1, 1, 0, 0, 0]
        data.qpos[7:] = joints[k]
        mujoco.mj_kinematics(model, data)
        floor = data.xmat[feet[0 if k <= last_left else 1]].reshape(3, 3)[
            :, 2
        ]  # the floor's normal, seen from the pelvis
        level = tilt_rotation(floor[None])[0].inv()  # the pelvis once that floor is level
        z = level.as_matrix()[:, 2]
        spin = Rotation.from_rotvec([0, 0, np.arctan2(up[k, 1], up[k, 0]) - np.arctan2(z[1], z[0])])
        turn[k] = (tilt[k].inv() * spin * level).as_rotvec()[2]
    known = np.flatnonzero(~np.isnan(turn))
    return np.interp(np.arange(len(joints)), known, np.unwrap(turn[known]))


def place_root(
    points: np.ndarray, rotation: Rotation, stance: np.ndarray, heights: list[tuple[int, float]]
) -> np.ndarray:
    """[ticks, 3] pelvis positions for known orientations: planted feet still and on the floor, the kit's heights met, smooth.
    The same terms and weights as solve_root, robust by reweighting; each axis is its own small linear problem."""
    n, feet, both = (
        len(points),
        np.einsum("nij,nfpj->nfpi", rotation.as_matrix(), points),
        stance[1:] * stance[:-1],
    )
    low = (
        feet[..., 2] < feet[..., 2].min(2, keepdims=True) + 0.005
    )  # what a planted foot stands on: after the landing the left one is up on its ball
    step = diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n)).tocsr()
    bend = diags(
        [np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n)
    ).tocsr()
    out = np.zeros((n, 3))
    for axis in range(3):
        rows, goal = [bend * 40.0], [np.zeros(n - 2)]
        for f in range(2):
            for p in range(4):
                weight = both[:, f] * 40.0
                rows.append(diags(weight) @ step)
                goal.append(-weight * np.diff(feet[:, f, p, axis]))
                if axis == 2:
                    rows.append(diags(stance[:, f] * low[:, f, p] * 10.0))
                    goal.append(
                        stance[:, f] * low[:, f, p] * 10.0 * (FOOT_RADIUS - feet[:, f, p, 2])
                    )
        pins = [(0, 0.0, 1.0)] if axis < 2 else [(k, z, 100.0) for k, z in heights]
        rows.append(
            csr_matrix(
                ([w for _, _, w in pins], (range(len(pins)), [k for k, _, _ in pins])),
                shape=(len(pins), n),
            )
        )
        goal.append(np.array([v * w for _, v, w in pins]))
        a, b, weight = vstack(rows).tocsr(), np.concatenate(goal), 1.0
        for _ in range(30):
            scaled = a.multiply(np.reshape(weight, (-1, 1)) if np.ndim(weight) else weight).tocsc()
            x = spsolve((a.T @ scaled).tocsc(), scaled.T @ b)
            weight = 1 / np.sqrt(1 + (a @ x - b) ** 2)  # soft L1
        out[:, axis] = x
    return out


def solve_root(ref: dict, first_path: bool = False) -> tuple[np.ndarray, Rotation]:
    joints, stance = np.asarray(ref["joints"]), np.asarray(ref["stance"], dtype=float)
    up = np.asarray(ref["base_up"])
    up = up / np.linalg.norm(up, axis=1, keepdims=True)
    n, tilt, points = len(joints), tilt_rotation(up), foot_points_in_base(joints)
    anchors = [(p["tick"], _known_heading(tilt, p), p["qpos"][2]) for p in ref["pose_starts"]]
    if ref.get("round") == "R2" and not first_path:
        turn = flat_sole_heading(ref, tilt, np.degrees(np.arccos(np.clip(up[:, 2], -1, 1))))
        rotation = tilt * Rotation.from_rotvec(np.outer(turn, [0, 0, 1]))
        return place_root(points, rotation, stance, [(t, z) for t, _, z in anchors]), rotation
    both = stance[1:] * stance[:-1]

    def world(x: np.ndarray) -> np.ndarray:
        turn = tilt * Rotation.from_rotvec(np.outer(x[:, 0], [0, 0, 1]))
        return np.einsum("nij,nfpj->nfpi", turn.as_matrix(), points) + x[:, None, None, 1:]

    def residual(flat: np.ndarray) -> np.ndarray:
        x = flat.reshape(n, 4)
        feet = world(x)
        slide = (feet[1:] - feet[:-1]) * both[:, :, None, None] * 40.0
        height = (feet[..., 2] - FOOT_RADIUS) * stance[:, :, None] * 10.0
        accel = (x[2:] - 2 * x[1:-1] + x[:-2]) * 40.0
        fixed = [[(x[t, 0] - h) * 100, (x[t, 3] - z) * 100] for t, h, z in anchors]
        return np.concatenate(
            [slide.ravel(), height.ravel(), accel.ravel(), np.ravel(fixed), x[0, 1:3]]
        )

    n_slide, n_height, n_accel = (n - 1) * 24, n * 8, (n - 2) * 4
    pattern = lil_matrix((n_slide + n_height + n_accel + 2 * len(anchors) + 2, n * 4), dtype=int)
    for k in range(n - 1):
        pattern[k * 24 : (k + 1) * 24, k * 4 : (k + 2) * 4] = 1
    for k in range(n):
        pattern[n_slide + k * 8 : n_slide + (k + 1) * 8, k * 4 : (k + 1) * 4] = 1
    for k in range(n - 2):
        pattern[
            n_slide + n_height + k * 4 : n_slide + n_height + (k + 1) * 4, k * 4 : (k + 3) * 4
        ] = 1
    base = n_slide + n_height + n_accel
    for i, (t, _, _) in enumerate(anchors):
        pattern[base + 2 * i : base + 2 * i + 2, t * 4 : t * 4 + 4] = 1
    pattern[-2:, 0:4] = 1

    ticks = [a[0] for a in anchors]
    start = np.zeros((n, 4))
    start[:, 0] = np.interp(np.arange(n), ticks, np.unwrap([a[1] for a in anchors]))
    start[:, 3] = np.interp(np.arange(n), ticks, [a[2] for a in anchors])
    fit = least_squares(
        residual, start.ravel(), jac_sparsity=pattern, method="trf", loss="soft_l1", max_nfev=60
    )
    x = fit.x.reshape(n, 4)
    return x[:, 1:], tilt * Rotation.from_rotvec(np.outer(x[:, 0], [0, 0, 1]))


def build_motion(ref: dict | None = None, first_path: bool = False) -> Motion:
    """The dance as full robot states. first_path: Temple as we first rebuilt it, with the heading wrong between the
    known poses; only for scoring the policies that were trained on it."""
    ref = kit.reference() if ref is None else ref
    fps = int(ref["fps"])
    position, rotation = solve_root(ref, first_path)
    quat = rotation.as_quat()[:, [3, 0, 1, 2]]
    sign = np.cumprod(
        np.concatenate([[1.0], np.where((quat[1:] * quat[:-1]).sum(1) < 0, -1.0, 1.0)])
    )
    joints = np.asarray(ref["joints"])
    qpos = np.concatenate([position, quat * sign[:, None], joints], axis=1)
    spin = (rotation[:-1].inv() * rotation[1:]).as_rotvec() * fps
    qvel = np.concatenate(
        [
            np.gradient(position, 1 / fps, axis=0),
            np.vstack([spin, spin[-1:]]),
            np.gradient(joints, 1 / fps, axis=0),
        ],
        axis=1,
    )
    return Motion(
        fps,
        qpos,
        qvel,
        np.asarray(ref["stance"], dtype=bool),
        np.asarray(ref["base_up"]),
        tuple(p["tick"] for p in ref["pose_starts"]),
    )
