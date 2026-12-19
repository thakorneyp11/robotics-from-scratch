"""Starts recorded from another policy's kit runs : the states a policy that takes over mid-dance really receives."""

from __future__ import annotations

import mujoco
import numpy as np

from . import kit
from .reference import Motion


def left_foot(qpos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[n] heading (radians) and [n, 2] floor position of the left ankle."""
    model = mujoco.MjModel.from_xml_path(str(kit.asset()))
    data, foot = mujoco.MjData(model), model.body("left_ankle_roll_link").id
    yaw, place = np.zeros(len(qpos)), np.zeros((len(qpos), 2))
    for i, q in enumerate(qpos):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        yaw[i], place[i] = np.arctan2(data.xmat[foot][3], data.xmat[foot][0]), data.xpos[foot][:2]
    return yaw, place


def load_bank(path: str, motion: Motion) -> dict[str, np.ndarray]:
    """tick, qpos, qvel, prev. The kit's standing start faces 0 degrees at the origin; each state is turned and moved so that its left foot, the standing
    one, has the heading and place it has in the dance at that tick. World-frame velocities turn with it; qvel[3:6] is in the pelvis frame."""
    b = np.load(path)
    tick, qpos, qvel = b["tick"].astype(np.int64), b["qpos"].copy(), b["qvel"].copy()
    (own, here), (want, there) = left_foot(qpos), left_foot(motion.qpos)
    yaw = want[tick] - own
    c, s = np.cos(yaw), np.sin(yaw)
    turn = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], 1)
    qpos[:, :2] = np.einsum("nij,nj->ni", turn, qpos[:, :2] - here) + there[tick]
    qvel[:, :2] = np.einsum("nij,nj->ni", turn, qvel[:, :2])
    c, s, (w, x, y, z) = np.cos(yaw / 2), np.sin(yaw / 2), qpos[:, 3:7].T.copy()
    qpos[:, 3:7] = np.stack([c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w], 1)
    out = dict(tick=tick, qpos=qpos, qvel=qvel, prev=b["prev"])
    if "start" in b.files:  # the tick each recorded run began at: its pushes keep their times
        out["start"] = b["start"].astype(np.int64)
    return out
