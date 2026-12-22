"""What is still different on the real dog: five errors the other tests leave out, one at a time and
all at once, on the same dogs and falls as two rows of the scoreboard (dropped on the floor, and one
2.5 N·s shove), so each row here has its plain twin in results/score.json.

    uv run --no-sync python -m experiments.bench.robust                         writes robust.json
    ... --worlds 20 slow                                                        a quick look

- **turn rate:** the gyro is off by up to 2°/s on each axis after the firmware's calibration, and
  the firmware reports any turn slower than 2°/s as none (``src/sensor/attitude.cpp``).
- **lost messages:** 5 to 20% of the messages each way, in runs of 60 ms on average. A lost reading
  leaves the controller with the last one, a lost command leaves the servo on the last target.
- **play in the gears:** 2 to 5° from one side of the gap to the other, in every joint.
- **tilt from the dog's own filter:** which way is down comes from the firmware's roll and pitch
  (``arena.Estimate``), which lag and go wrong while the dog tumbles, instead of the truth.
- **uneven floor:** smooth bumps about 5 cm across, 1 to 2.5 cm high.

Two more rows send every command through the dog link's gate (rfs10 ``client``, ``arena.Gate``):
its servo ranges and 5° steps (``RECOVERY``), and the same with the catch's large steps allowed
(``WITH_CATCH``). These are the rules, not guesses.

The ranges are guesses until the real dog is measured. Nothing was tuned on these tests.
"""

import argparse
import json
import multiprocessing as mp
import time
from dataclasses import replace

import numpy as np
from rfs11.bench.world import SPLITS

from ..core.paths import RESULTS
from ..motion.search import WORKERS
from . import world
from .score import NAMES, score

DEG = np.radians(1.0)
ERRORS = {
    "turn rate": lambda r: {"gyro_bias": tuple(r.uniform(-2, 2, 3) * DEG), "gyro_dead": 2 * DEG},
    "lost messages": lambda r: {"lost": r.uniform(0.05, 0.2)},
    "play in the gears": lambda r: {"play": r.uniform(2, 5) * DEG},
    "tilt from its own filter": lambda r: {"estimate": True},
    "uneven floor": lambda r: {"bumps": r.uniform(0.01, 0.025)},
}
ALL = "all five at once"
GATES = {"the link's recovery limits": "RECOVERY", "the link's limits with the catch": "WITH_CATCH"}
FALLS = {"dropped": world.FLOOR, "shoved 2.5 N·s": "2.5"}


def errors(name: str, number: int, split: str) -> dict:
    out = {}
    for k, (error, draw) in enumerate(ERRORS.items()):
        if name in (error, ALL):
            out |= draw(np.random.default_rng([SPLITS[split], 12, 4242, k, number]))
    return out


def tests() -> dict:
    """Name -> how to draw world n of a split, as bench.score.tests does."""
    out = {}
    for fall, test in FALLS.items():
        for name in (*ERRORS, ALL):
            out[f"{name}, {fall}"] = lambda n, s, t=test, e=name: replace(
                world.draw(t, n, s), **errors(e, n, s)
            )
        for name, rules in GATES.items():
            out[f"{name}, {fall}"] = lambda n, s, t=test, r=rules: replace(
                world.draw(t, n, s), link=r
            )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("names", nargs="*", default=list(NAMES))
    p.add_argument("--worlds", type=int, default=200)
    p.add_argument("--only", default="", help="only the tests whose name has this in it")
    a = p.parse_args()
    board, t0 = {}, time.time()
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        for name in a.names:
            chosen = {k: v for k, v in tests().items() if name != "balance" or "shoved" in k}
            chosen = {k: v for k, v in chosen.items() if a.only in k}
            board |= score(pool, [name], "test", a.worlds, chosen=chosen)
    print(f"{time.time() - t0:.0f} s")
    if a.worlds == 200:
        path = RESULTS / "robust.json"
        scores = json.loads(path.read_text())["scores"] if path.exists() else {}
        for name, rows in board.items():  # new rows join the old ones
            scores[name] = scores.get(name, {}) | rows
        path.write_text(json.dumps({"worlds": a.worlds, "scores": scores}, indent=1) + "\n")


if __name__ == "__main__":
    main()
