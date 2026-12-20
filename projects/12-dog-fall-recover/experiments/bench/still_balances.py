"""Does the catch cost any balance? 11's own tests, with and without it.

    uv run --no-sync python -m experiments.bench.still_balances              test split, 200 worlds

The same worlds and the same strict rule as there: an attempt is lost when anything but a wheel
touches the ground. A catch that gives up on a tilt or a shove the dog could have taken shows up as
a lost attempt. Writes results/balance.json.
"""

import argparse
import json
import multiprocessing as mp

from rfs11.bench import world
from rfs11.bench.arena import Arena

from ..core.paths import RESULTS
from ..motion.search import WORKERS
from .score import contestant

NAMES = {"balance": "11's controller", "catch": "with the catch"}
_here: dict = {}


def attempt(job) -> tuple[bool, bool]:
    """(survived, whether the catch fired)"""
    name, test, level, n, split = job
    w = world.draw(test, level, n, split)
    arena = _here.setdefault(w.on_board, None) or Arena(w.on_board)
    dog = _here.setdefault(name, None) or contestant(name)
    _here[w.on_board], _here[name] = arena, dog
    if name == "catch":
        dog.catch.target = None  # set when it fires
    return arena.run(dog, w).survived, name == "catch" and dog.catch.target is not None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--split", choices=world.SPLITS, default="test")
    p.add_argument("--worlds", type=int, default=200)
    a = p.parse_args()
    rungs = [(t, k) for t, ladder in world.LADDERS.items() for k in range(len(ladder))]
    report = {"worlds": a.worlds}
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        for name in NAMES:
            jobs = [(name, t, k, n, a.split) for t, k in rungs for n in range(a.worlds)]
            got = pool.map(attempt, jobs, chunksize=8)
            row = {}
            for i, (t, _) in enumerate(rungs):
                some = got[i * a.worlds : (i + 1) * a.worlds]
                row.setdefault(t, []).append(sum(ok for ok, _ in some))
                if name == "catch":
                    row.setdefault(f"{t}, catch fired", []).append(sum(f for _, f in some))
            report[name] = row
            print(name, row, "all", sum(ok for ok, _ in got), "of", len(got), flush=True)
    if a.split == "test" and a.worlds == 200:
        (RESULTS / "balance.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
