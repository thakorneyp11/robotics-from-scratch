"""How far each stage's commands move from one 20 ms step to the next: what a safety gate between
the controller and the real servos has to let through.

    uv run --no-sync python -m experiments.bench.steps           practice falls; writes steps.json
"""

import json
import multiprocessing as mp

import numpy as np

from ..core.paths import RESULTS
from ..motion.search import WORKERS
from . import world
from .arena import STEP, Arena
from .score import contestant

WORLDS = 60  # a shove strength


def largest(job) -> dict:
    """The largest change of any command, degrees in 20 ms, by stage."""
    test, n = job
    run = Arena().run(contestant("policy"), world.draw(test, n, "tune"))
    change = np.degrees(np.abs(np.diff(run.sent, axis=0)).max(1))
    out, ends = {}, [round(t / STEP) for t, _ in run.phases[1:]] + [len(run.sent)]
    for (at, stage), end in zip(run.phases, ends, strict=True):
        if len(part := change[max(round(at / STEP) - 1, 0) : end - 1]):
            out[stage] = max(out.get(stage, 0.0), float(part.max()))
    return out


def main() -> None:
    jobs = [(str(j), n) for j in world.SHOVES for n in range(WORLDS)]
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        runs = pool.map(largest, jobs, chunksize=4)
    report = {"falls": len(jobs), "split": "tune", "what": "degrees in 20 ms: [median, largest]"}
    for stage in ("balance", "catch", "settle", "get up"):
        some = [r[stage] for r in runs if stage in r]
        report[stage] = [round(float(f(some)), 1) for f in (np.median, np.max)]
    (RESULTS / "steps.json").write_text(json.dumps(report, indent=1) + "\n")
    print(report)


if __name__ == "__main__":
    main()
