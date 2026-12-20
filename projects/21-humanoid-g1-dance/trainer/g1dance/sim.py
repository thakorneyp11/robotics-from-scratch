"""Batched physics: MuJoCo C threads on CPU, MuJoCo Warp on NVIDIA GPUs. Same models, same layout."""

from __future__ import annotations

import mujoco
import mujoco.rollout
import numpy as np
import torch

from .model import FIELDS

DECIMATION = 10


class CpuSim:
    def __init__(self, pool: list[mujoco.MjModel], world_model: np.ndarray, threads: int):
        self.device = torch.device("cpu")
        self.models = [pool[i] for i in world_model]
        self.n, m = len(world_model), pool[0]
        self._data = [mujoco.MjData(m) for _ in range(threads)]
        self._pool = mujoco.rollout.Rollout(nthread=threads)
        self._state = np.zeros((self.n, 1 + m.nq + m.nv))
        self.qpos = torch.from_numpy(self._state[:, 1 : 1 + m.nq])
        self.qvel = torch.from_numpy(self._state[:, 1 + m.nq :])
        self.sensors = torch.zeros(self.n, m.nsensordata, dtype=torch.float64)

    def set_state(self, ids: torch.Tensor, qpos: torch.Tensor, qvel: torch.Tensor) -> None:
        self.qpos[ids] = qpos.to(self.qpos.dtype)
        self.qvel[ids] = qvel.to(self.qvel.dtype)

    def set_bank(self, bank: list[mujoco.MjModel]) -> None:
        self._bank = bank

    def set_model(self, ids: torch.Tensor, entry: torch.Tensor) -> None:
        """Give these worlds the bank's models `entry`."""
        for i, e in zip(ids.tolist(), entry.tolist()):
            self.models[i] = self._bank[e]

    def step(self, target: torch.Tensor) -> None:
        ctrl = np.repeat(target.double().numpy()[:, None], DECIMATION, axis=1)
        self._state[:, 0] = 0.0
        state, sensors = self._pool.rollout(self.models, self._data, self._state.copy(), ctrl)
        self._state[:] = state[:, -1]
        self.sensors = torch.from_numpy(sensors[:, -1].copy())

    def close(self) -> None:
        self._pool.close()


class WarpSim:
    """GPU backend. Every model field that differs across the pool becomes a per-world array."""

    def __init__(
        self,
        pool: list[mujoco.MjModel],
        world_model: np.ndarray,
        device: str,
        nconmax: int = 64,
        njmax: int = 256,
    ):
        import mujoco_warp as mjw
        import warp as wp

        self._mjw, self._wp = mjw, wp
        self.n, self.device = len(world_model), torch.device(device)
        wp.init()
        with wp.ScopedDevice(device):
            self.model = mjw.put_model(pool[0])
            for name in FIELDS:
                stacked = np.stack([getattr(m, name) for m in pool])
                current = getattr(self.model, name)
                setattr(
                    self.model,
                    name,
                    wp.array(stacked[world_model].astype(np.float32), dtype=current.dtype),
                )
            self.data = mjw.make_data(pool[0], nworld=self.n, nconmax=nconmax, njmax=njmax)
            self.qpos, self.qvel = wp.to_torch(self.data.qpos), wp.to_torch(self.data.qvel)
            self._ctrl = wp.to_torch(self.data.ctrl)
            self._warm = wp.to_torch(self.data.qacc_warmstart)
            self.xfrc = wp.to_torch(
                self.data.xfrc_applied
            )  # [worlds, bodies, 6]: external force and torque per body
            self.sensors = wp.to_torch(self.data.sensordata)
            # Launching kernels one by one from Python costs about 100 ms per physics step, against 4 ms of
            # GPU work. Recording one control step and replaying it is about 25 times faster on an L4.
            self._graph = None
            if self.device.type == "cuda":
                with wp.ScopedCapture(device=device) as capture:
                    self._physics()
                self._graph = capture.graph

    def set_bank(self, bank: list) -> None:
        """Keep every bank model's FIELDS on the GPU. set_model writes into the per-world arrays in place: the recorded
        graph holds their addresses, so they must never be replaced."""
        self._fields = {}
        for name in FIELDS:
            live = self._wp.to_torch(getattr(self.model, name))
            rows = np.stack([getattr(m, name) for m in bank]).astype(np.float32)
            self._fields[name] = (
                live,
                torch.as_tensor(rows, device=self.device).reshape(len(bank), *live.shape[1:]),
            )

    def set_model(self, ids: torch.Tensor, entry: torch.Tensor) -> None:
        for live, rows in self._fields.values():
            live[ids] = rows[entry]

    def _physics(self) -> None:
        for _ in range(DECIMATION):
            self._mjw.step(self.model, self.data)

    def set_state(self, ids: torch.Tensor, qpos: torch.Tensor, qvel: torch.Tensor) -> None:
        self.qpos[ids] = qpos.to(self.qpos.dtype)
        self.qvel[ids] = qvel.to(self.qvel.dtype)
        self._warm[ids] = 0.0

    def step(self, target: torch.Tensor) -> None:
        self._ctrl[:] = target
        if self._graph is None:
            with self._wp.ScopedDevice(str(self.device)):
                self._physics()
            return
        torch.cuda.synchronize(self.device)  # Torch and Warp queue work on separate GPU streams.
        self._wp.capture_launch(self._graph)
        self._wp.synchronize_device(str(self.device))

    def close(self) -> None:
        return None


def make_sim(
    pool: list[mujoco.MjModel], world_model: np.ndarray, device: str, threads: int
) -> CpuSim | WarpSim:
    return (
        CpuSim(pool, world_model, threads)
        if device == "cpu"
        else WarpSim(pool, world_model, device)
    )
