"""Do the dog's parts pass through each other? The simulator lets them (see 10's clearance.py), so
this replays attempts and tests the real surfaces, ten poses a second.

    uv run --no-sync python -m experiments.review.crossings policy leveller factory hold
"""

import argparse
import json
import multiprocessing as mp

import common  # noqa: F401  (before mujoco)

import mujoco
from rfs10.rollover.clearance import Clearance

from ..bench import score, world
from ..core import plant
from ..core.paths import RESULTS

CELLS = (("tilt", 3), ("shove", 2), ("both", 2), ("both", 3))
_made: dict = {}


def crossings(job) -> tuple[int, int, set]:
    """(poses with a crossing, poses looked at, the pairs that crossed) while it was standing."""
    name, w = job
    if not _made:
        model = plant.dog_spec().compile()
        _made.update(clear=Clearance(model), data=mujoco.MjData(model))
    clear, data = _made["clear"], _made["data"]
    run = score.arena(w.on_board).run(score.contestant(name), w, record=0.1)
    bad, pairs = 0, set()
    for _, qpos, _ in run.poses:
        data.qpos[:] = qpos[-clear.model.nq :]
        mujoco.mj_kinematics(clear.model, data)
        hit = clear.crossings(data)
        bad += bool(hit)
        pairs |= set(hit)
    return bad, len(run.poses), pairs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("names", nargs="+")
    p.add_argument("--split", default="test", choices=world.SPLITS)
    p.add_argument("--worlds", type=int, default=20)
    a = p.parse_args()
    report = {}
    with mp.get_context("spawn").Pool(score.WORKERS) as pool:
        for name in a.names:
            jobs = [(name, world.draw(t, k, n, a.split)) for t, k in CELLS for n in range(a.worlds)]
            runs = pool.map(crossings, jobs, chunksize=2)
            count: dict[str, int] = {}
            for _, _, pairs in runs:
                for pair in pairs:
                    count[" + ".join(pair)] = count.get(" + ".join(pair), 0) + 1
            report[name] = {
                "attempts": len(runs),
                "attempts_with_a_crossing": sum(r[0] > 0 for r in runs),
                "poses": sum(r[1] for r in runs),
                "poses_with_a_crossing": sum(r[0] for r in runs),
                "pairs": dict(sorted(count.items(), key=lambda kv: -kv[1])),
            }
            print(name, json.dumps(report[name]), flush=True)
    if a.split == "test":
        (RESULTS / "crossings.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
