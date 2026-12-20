"""Dogs lying on the floor, for the trainer to start from: 6,000 falls of the ``tune`` split that
neither the search nor the catch saw, each at rest in the solid simulator.

    uv run --no-sync python -m experiments.motion.bank        writes data/bank.npz (20 s)
"""

import multiprocessing as mp

import numpy as np

from ..bench import world
from ..core.paths import DATA
from .search import WORKERS, arena

FIRST, MANY = 100_000, 6000


def rest(number: int) -> np.ndarray:
    a, w = arena(), world.draw(world.FLOOR, number, "tune")
    a.become(w)
    a.lie(w)
    d = a.data
    return np.r_[d.qpos[a.rq : a.rq + 7], d.qpos[a.qadr]]


def main() -> None:
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        states = np.array(pool.map(rest, range(FIRST, FIRST + MANY), chunksize=16), np.float32)
    states = states[np.isfinite(states).all(1)]
    states[:, :2] = 0.0
    DATA.mkdir(exist_ok=True)
    np.savez(DATA / "bank.npz", states=states)  # position, quaternion, 15 joint angles
    print(len(states), "dogs, trunk height", states[:, 2].min(), "to", states[:, 2].max())


if __name__ == "__main__":
    main()
