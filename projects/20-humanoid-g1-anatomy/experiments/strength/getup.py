"""Rising from the floor: a search for a blind get-up, at the model's torque limits.

    WORKERS=5 MINUTES=20 uv run --no-sync python -m experiments.strength.getup back   then: front

NOT RUN YET: written and timed on single tries only. No result in this project comes from it.

Nobody publishes a get-up controller for the G1, and this project trains nothing. So a get-up is
a few poses, the same on the left and the right, with a time for each; a random search (the
cross-entropy method) looks for one that ends on its feet. Unitree's walking policy, told to
stand still, then takes over and has to keep the robot up.
"""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import common  # noqa: F401  (before mujoco)

import mujoco
import numpy as np

from ..core import g1
from ..core.paths import DATA
from . import stock

FREE = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "waist_pitch",
        "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")  # fmt: skip
MIRRORED = ("hip_roll", "hip_yaw", "shoulder_roll", "shoulder_yaw")  # opposite sign on the right
TAKEOVER_S = 4.0  # how long the walking policy has to keep it standing
STEP = 0.002

# first guesses, in the order of FREE
CROUCH = (-2.0, 0.1, 0.0, 2.4, -0.85, 0.3, -1.2, 0.2, 0.0, 0.5)
UP = (-0.1, 0.0, 0.0, 0.3, -0.2, 0.0, 0.0, 0.25, 0.0, 0.97)
GUESS = {
    "back": (
        (0.4, (-1.0, 0.2, 0.0, 2.2, -0.5, 0.0, 1.5, 0.4, 0.0, 0.0)),  # heels in, arms behind
        (0.4, (-2.2, 0.2, 0.0, 2.6, -0.8, 0.5, 2.0, 0.4, 0.0, 0.5)),  # curl up on the hands
        (0.4, (-2.4, 0.2, 0.0, 2.7, -0.85, 0.5, -0.5, 0.3, 0.0, 0.5)),  # roll onto the feet
        (0.5, CROUCH),
        (0.8, (-1.2, 0.05, 0.0, 1.6, -0.8, 0.1, -0.6, 0.2, 0.0, 0.8)),
        (0.8, UP),
    ),
    "front": (
        (0.5, (0.0, 0.2, 0.0, 0.3, 0.3, 0.0, -0.5, 0.6, 0.0, 1.8)),  # hands beside the chest
        (0.6, (-0.6, 0.2, 0.0, 0.8, 0.3, 0.0, -1.2, 0.3, 0.0, 0.3)),  # push up
        (0.6, (-2.2, 0.4, 0.0, 2.2, -0.5, 0.2, -1.5, 0.3, 0.0, 0.2)),  # feet under the body
        (0.6, CROUCH),
        (0.8, (-1.2, 0.05, 0.0, 1.6, -0.8, 0.1, -0.6, 0.2, 0.0, 0.8)),
        (0.8, UP),
    ),
}


class Arena:
    """One model, many tries: built once per process."""

    def __init__(self):
        self.walker = stock.Walker([0, 0, 0])
        self.model = g1.load(**self.walker.policy.gains(), limit=g1.LIMIT, timestep=STEP)
        self.data = mujoco.MjData(self.model)
        self.low, self.high = self.model.jnt_range[1:].T
        self.lying: dict[str, np.ndarray] = {}
        self.feet = {self.model.body(f"{s}_ankle_roll_link").id for s in ("left", "right")}

    def lie(self, start: str) -> None:
        model, data = self.model, self.data
        if start not in self.lying:
            mujoco.mj_resetData(model, data)
            tip = -np.pi / 2 if start == "back" else np.pi / 2
            data.qpos[:7] = 0, 0, 0.3, np.cos(tip / 2), 0, np.sin(tip / 2), 0
            data.ctrl[:] = 0
            for _ in range(round(3 / STEP)):
                mujoco.mj_step(model, data)
            self.lying[start] = data.qpos.copy()
        mujoco.mj_resetData(model, data)
        data.qpos[:] = self.lying[start]
        data.ctrl[:] = data.qpos[7:]
        mujoco.mj_forward(model, data)

    def spread(self, free: np.ndarray) -> np.ndarray:
        pose = dict(zip(FREE, free, strict=True))
        sign = {"left_": 1, "right_": -1}
        return np.clip([
            pose.get(j.part, 0.0) * (sign[j.name[: len(j.name) - len(j.part)]]
                                     if j.part in MIRRORED else 1)
            for j in g1.JOINTS
        ], self.low, self.high)  # fmt: skip

    def only_feet(self) -> bool:
        touching = {int(self.model.geom_bodyid[g]) for c in self.data.contact[: self.data.ncon]
                    for g in (c.geom1, c.geom2)}  # fmt: skip
        return touching <= self.feet | {0}

    def run(self, start: str, x: np.ndarray, keep: bool = False) -> dict:
        model, data = self.model, self.data
        self.lie(start)
        self.walker.past, self.walker.last = [], np.zeros(29)
        ticks, score, log = (
            round(stock.STEP_S / STEP),
            0.0,
            {"states": [], "torque": [], "speed": []},
        )

        def step(target) -> None:
            data.ctrl[:] = target
            if keep:
                log["states"].append(np.r_[data.qpos, data.qvel])
            for _ in range(ticks):
                speed = data.qvel[6:].copy()
                mujoco.mj_step(model, data)
                if keep:
                    log["torque"].append(data.actuator_force.copy())
                    log["speed"].append(speed)

        before = data.qpos[7:].copy()
        for row in x.reshape(-1, 1 + len(FREE)):
            after, n = (
                self.spread(row[1:]),
                max(round(np.clip(row[0], 0.15, 2.0) / stock.STEP_S), 1),
            )
            for k in range(n):  # noqa: B007  (how long it lasted is scored below)
                part = (1 - np.cos(np.pi * (k + 1) / n)) / 2
                step(before + part * (after - before))
            before = after
        mat = data.body("pelvis").xmat.reshape(3, 3)
        soles = data.geom_xpos[[g for s in g1.feet(model).values() for g in s]]
        off = np.linalg.norm(data.subtree_com[0][:2] - soles[:, :2].mean(0))
        score = min(data.qpos[2], 0.75) / 0.75 + max(mat[2, 2], 0) + np.exp(-((off / 0.15) ** 2))
        done = bool(data.qpos[2] > 0.55 and mat[2, 2] > 0.8)
        if done:
            n = round(TAKEOVER_S / stock.STEP_S)
            for k in range(n):  # noqa: B007  (how long it lasted is scored below)
                step(self.walker.target(data, 0.0))
                if stock.fell(data):
                    break
            stood = not stock.fell(data) and data.qpos[2] > 0.7 and self.only_feet()
            score += 1 + 2 * (k + 1) / n + 3 * stood
            done = bool(stood)
        return {"score": float(score), "stood": done,
                **{k: np.array(v, np.float32) for k, v in log.items() if keep}}  # fmt: skip


_ARENA: Arena | None = None


def _try(job) -> tuple[float, bool]:
    global _ARENA
    _ARENA = _ARENA or Arena()
    result = _ARENA.run(*job)
    return result["score"], result["stood"]


def search(start: str, minutes: float, people: int = 240, seed: int = 0) -> dict:
    mean = np.concatenate([[t, *pose] for t, pose in GUESS[start]]).astype(float)
    width = np.tile([0.15, *[0.35] * len(FREE)], len(GUESS[start]))
    rng, best = np.random.default_rng(seed), (-np.inf, mean, False)
    end = time.time() + 60 * minutes
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 4))) as pool:
        for generation in range(10_000):
            tries = mean + width * rng.standard_normal((people, len(mean)))
            tries[0] = best[1]
            done = list(pool.map(_try, [(start, x) for x in tries], chunksize=6))
            scores = np.array([s for s, _ in done])
            top = np.argsort(-scores)[: people // 10]
            if scores[top[0]] > best[0]:
                best = (float(scores[top[0]]), tries[top[0]].copy(), done[top[0]][1])
            mean = 0.3 * mean + 0.7 * tries[top].mean(0)
            width = 0.3 * width + 0.7 * tries[top].std(0) + 0.01
            stood = sum(ok for _, ok in done)
            print(f"{start} {generation:3d}  best {best[0]:.2f}  top tenth "
                  f"{scores[top].mean():.2f}  stood {stood}/{people}", flush=True)  # fmt: skip
            if time.time() > end or stood > people / 2:
                break
    return {"start": start, "score": best[0], "stood": best[2], "x": best[1].tolist(), "seed": seed}


if __name__ == "__main__":
    start = sys.argv[1]
    result = search(start, float(os.environ.get("MINUTES", 20)))
    DATA.mkdir(exist_ok=True)
    (DATA / f"getup-{start}.json").write_text(json.dumps(result))
    print({k: v for k, v in result.items() if k != "x"})
