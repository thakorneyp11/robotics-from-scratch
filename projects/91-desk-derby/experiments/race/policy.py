"""A trained race policy (ONNX) driving one racer in a CPU MuJoCo world (experiments.core.world),
at the training rates: physics 0.002 s, a new action every DECIMATION steps (50 Hz).

The observation mirrors rfs_office_tasks/tasks/mdp_race.racer_obs exactly (tests/test_parity.py
holds the two together); the action mapping mirrors race_env_cfg: position joints get
mid + half_range * a, velocity joints max_speed * a (MuJoCo clamps to ctrlrange).
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from ..core import world

DECIMATION = 10
VEL_SCALE = 0.1


def layout(meta: dict) -> dict:
    """Same grouping as race_env_cfg.layout: position joints, then velocity joints."""
    pos = [j for j in meta["joints"] if j["control"] == "position"]
    vel = [j for j in meta["joints"] if j["control"] == "velocity"]
    return {"pos": pos, "vel": vel,
            "mids": np.array([0.5 * (j["lo"] + j["hi"]) for j in pos]),
            "halves": np.array([0.5 * (j["hi"] - j["lo"]) for j in pos]),
            "speeds": np.array([j["hi"] for j in vel])}  # fmt: skip


class Driver:
    """Racer k of a world built by world.build: obs -> ONNX -> ctrl. `onnx=None` holds the
    rest pose (zero action)."""

    def __init__(self, model: mujoco.MjModel, k: int, name: str, onnx: str | Path | None,
                 lane_xy: tuple[float, float]):  # fmt: skip
        self.m, self.k, self.name = model, k, name
        self.lay = layout(world.meta(name))
        self.body = model.body(f"r{k}_base").id
        jnt = model.body_jntadr[self.body]
        self.qadr, self.vadr = model.jnt_qposadr[jnt], model.jnt_dofadr[jnt]
        joints = self.lay["pos"] + self.lay["vel"]
        self.jq = np.array([model.jnt_qposadr[model.joint(f"r{k}_{j['name']}").id] for j in joints])
        self.jv = np.array([model.jnt_dofadr[model.joint(f"r{k}_{j['name']}").id] for j in joints])
        self.act = np.array([model.actuator(f"r{k}_{j['name']}").id for j in joints])
        self.n_pos = len(self.lay["pos"])
        self.lane = np.asarray(lane_xy, dtype=float)
        self.last = np.zeros(len(joints), dtype=np.float32)
        self.sess = None
        if onnx is not None:
            import onnxruntime as ort

            self.sess = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
            self.inp = self.sess.get_inputs()[0].name

    def obs(self, d: mujoco.MjData) -> np.ndarray:
        q = d.qpos[self.qadr + 3 : self.qadr + 7]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, q)
        R = R.reshape(3, 3)
        lin_b = R.T @ d.qvel[self.vadr : self.vadr + 3]
        ang_b = d.qvel[self.vadr + 3 : self.vadr + 6]
        lateral = d.qpos[self.qadr + 1] - self.lane[1]
        jq, jv = d.qpos[self.jq], d.qvel[self.jv]
        n = self.n_pos
        parts = [R.T @ np.array([0.0, 0.0, -1.0]), lin_b, ang_b, R[0], [lateral],
                 (jq[:n] - self.lay["mids"]) / self.lay["halves"], VEL_SCALE * jv[:n]]  # fmt: skip
        if len(jq) > n:
            parts += [np.sin(jq[n:]), np.cos(jq[n:]), VEL_SCALE * jv[n:]]
        parts.append(self.last)
        return np.nan_to_num(np.concatenate(parts)).astype(np.float32)

    def act_now(self, d: mujoco.MjData) -> np.ndarray:
        """New action from the current state (call every DECIMATION physics steps)."""
        if self.sess is None:
            a = np.zeros_like(self.last)
            if self.n_pos:
                rest = np.array([j["rest"] for j in self.lay["pos"]])
                a[: self.n_pos] = (rest - self.lay["mids"]) / self.lay["halves"]
        else:
            a = self.sess.run(None, {self.inp: self.obs(d)[None]})[0][0]
        self.last = a.astype(np.float32)
        n = self.n_pos
        d.ctrl[self.act[:n]] = self.lay["mids"] + self.lay["halves"] * a[:n]
        d.ctrl[self.act[n:]] = self.lay["speeds"] * a[n:]
        return a

    def progress(self, d: mujoco.MjData) -> float:
        return float(d.qpos[self.qadr] - self.lane[0])

    def lateral(self, d: mujoco.MjData) -> float:
        return float(d.qpos[self.qadr + 1] - self.lane[1])

    def vx(self, d: mujoco.MjData) -> float:
        return float(d.qvel[self.vadr])

    def up(self, d: mujoco.MjData) -> float:
        return world.up(d, self.body)
