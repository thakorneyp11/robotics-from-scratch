"""Find the catch's numbers.

    uv run --no-sync python -m experiments.control.tune

Cross-entropy search on the ``tune`` split: each generation, every candidate meets the same fresh
shoves of every strength, and 11's own balance tests, where giving up too early costs. The get-up
is left out: a catch is good if the dog does not topple, hits the floor slowly, and did not give up
on a shove it could have taken. Writes results/catch.json.
"""

import json
import multiprocessing as mp

import numpy as np
from rfs11.bench import world as balance_world
from rfs11.bench.arena import Arena as BalanceArena

from ..bench import world
from ..bench.arena import Arena
from ..core.paths import RESULTS
from ..motion.search import WORKERS
from .catch import NUMBERS, Catch
from .stages import Recover

POP, ELITE, GENS, SEEDS = 96, 12, 20, 1
PER_SHOVE, PER_RUNG, FINAL = 8, 1, 60
SECONDS = 4.0  # enough for one shove and what follows
NAMES = list(NUMBERS)
START, SPREAD, LOW, HIGH = np.array(list(NUMBERS.values())).T
RUNGS = [(t, k) for t, ladder in balance_world.LADDERS.items() for k in range(1, len(ladder) - 1)]
_here: dict = {}


def fall_cost(run, caught: bool) -> float:
    """0 is a shove taken standing; 1 and a bit is a topple at speed."""
    return 1.0 * run.toppled + 0.25 * run.down + 0.15 * caught + 0.2 * min(run.hit, 2.0)


def _cost(job) -> tuple[float, float, float]:
    x, kind, *which = job
    dog = Recover(catch=Catch(dict(zip(NAMES, x, strict=True))) if x else None)
    if kind == "fall":
        arena = _here.setdefault("fall", None) or Arena()
        _here["fall"] = arena
        run = arena.run(dog, world.draw(*which, "tune"), SECONDS)
        return fall_cost(run, any(p == "catch" for _, p in run.phases)), run.toppled, run.hit
    test, level, n = which
    w = balance_world.draw(test, level, n, "tune")
    key = f"board {w.on_board}"
    if key not in _here:
        _here[key] = BalanceArena(w.on_board)
    return 0.0 + (not _here[key].run(dog, w).survived), 0.0, 0.0


def jobs(x, numbers, rungs: int = PER_RUNG) -> list:
    out = [(x, "fall", f"{j}", int(n)) for j in world.SHOVES for n in numbers]
    return out + [(x, "balance", t, k, int(n)) for t, k in RUNGS for n in numbers[:rungs]]


def rate(pool, xs, numbers, rungs: int = PER_RUNG) -> np.ndarray:
    todo = [jobs(x, numbers, rungs) for x in xs]
    got = np.array(pool.map(_cost, sum(todo, []), chunksize=8))[:, 0].reshape(len(xs), -1)
    falls = len(world.SHOVES) * len(numbers)
    return got[:, :falls].mean(1) + got[:, falls:].mean(1)


def main() -> None:
    finalists = []
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        for seed in range(SEEDS):
            rng = np.random.default_rng(seed)
            mean, std = START.copy(), SPREAD.copy()
            for gen in range(GENS):
                xs = np.clip(mean + std * rng.normal(size=(POP, len(mean))), LOW, HIGH)
                xs[0] = np.clip(mean, LOW, HIGH)
                numbers = 1000 * (1 + seed) + gen * PER_SHOVE + np.arange(PER_SHOVE)
                got = rate(pool, [x.tolist() for x in xs], numbers)
                elite = xs[np.argsort(got)[:ELITE]]
                mean = 0.3 * mean + 0.7 * elite.mean(0)
                std = np.maximum(0.3 * std + 0.7 * elite.std(0), SPREAD * 0.08)
                if gen % 5 == 4 or gen == 0:
                    print(f"seed {seed} gen {gen + 1}: best {got.min():.3f}, middle {got[0]:.3f}",
                          flush=True)  # fmt: skip
            finalists += [mean.tolist(), elite[0].tolist()]
        got = rate(pool, [None, *finalists], np.arange(FINAL), rungs=10)
    best = finalists[int(np.argmin(got[1:]))]
    report = {
        "numbers": {k: round(float(v), 4) for k, v in zip(NAMES, best, strict=True)},
        "cost": round(float(got[1:].min()), 4),
        "cost_without_a_catch": round(float(got[0]), 4),
        "search": {"pop": POP, "gens": GENS, "seeds": SEEDS},
    }
    (RESULTS / "catch.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1), "all", got.round(3))


if __name__ == "__main__":
    main()
