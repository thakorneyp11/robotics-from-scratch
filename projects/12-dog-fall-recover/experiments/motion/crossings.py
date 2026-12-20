"""Do the dog's real surfaces cross while it gets up? The simulator's stand-in shapes are only
nearly right, so this replays get-ups through 10's exact test, 25 poses a second.

    uv run --no-sync python -m experiments.motion.crossings slow community --worlds 40

Writes results/crossings.json.
"""

import argparse
import json
import multiprocessing as mp
from collections import Counter

import common  # noqa: F401  (before mujoco)

import mujoco
import numpy as np
from rfs10.rollover.clearance import Clearance

from ..bench import world
from ..bench.arena import Arena
from ..bench.score import contestant
from ..core import plant
from ..core.paths import RESULTS
from .search import WORKERS

EVERY = 2  # of the 50 poses a second


def check(job) -> tuple[bool, float, list]:
    name, n, split = job
    run = Arena().run(contestant(name), world.draw(world.FLOOR, n, split))
    poses = run.poses[: round(50 * (run.seconds or 16.0)) : EVERY]
    m = plant.dog_spec().compile()
    d, test, pairs, crossed = mujoco.MjData(m), Clearance(m), Counter(), 0
    for q in poses:
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        found = test.crossings(d)
        crossed += bool(found)
        pairs.update("/".join(p) for p in found)
    return crossed == 0, crossed / max(len(poses), 1), pairs.most_common(4)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("names", nargs="+")
    p.add_argument("--worlds", type=int, default=40)
    p.add_argument("--split", default="test")
    a = p.parse_args()
    path = RESULTS / "crossings.json"
    report = json.loads(path.read_text()) if path.exists() else {}
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        for name in a.names:
            got = pool.map(check, [(name, n, a.split) for n in range(a.worlds)], chunksize=1)
            pairs = Counter()
            for _, _, some in got:
                pairs.update(dict(some))
            report[name] = {
                "get_ups": a.worlds, "without_a_crossing": sum(ok for ok, _, _ in got),
                "share_of_poses_crossed": round(float(np.mean([s for _, s, _ in got])), 4),
                "which": dict(pairs.most_common(5)),
            }  # fmt: skip
            print(name, report[name], flush=True)
    if a.split == "test":
        path.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
