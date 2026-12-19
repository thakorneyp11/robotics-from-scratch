"""Tune the hand-written leveller's nine numbers, so it is a fair opponent.

    uv run --no-sync python -m experiments.control.tune

Cross-entropy search on the "tune" worlds only: each generation, every candidate meets the same
fresh handful from every rung of every ladder. Writes results/leveller.json.
"""

import json
import multiprocessing as mp

import numpy as np

from ..bench import score, world
from ..core.paths import RESULTS
from .leveller import NUMBERS, Leveller

POP, ELITE, GENS, PER_RUNG, SEEDS = 64, 8, 25, 2, 2
FINAL = 10  # worlds a rung for the finalists
NAMES = list(NUMBERS)
START, SPREAD, LOW, HIGH = np.array(list(NUMBERS.values())).T


def _attempt(job) -> float:
    x, w = job
    r = score.arena(w.on_board).run(Leveller(dict(zip(NAMES, x, strict=True))), w)
    return r.survived + 0.3 * r.seconds / world.SECONDS - 0.01 * r.tilt_rms_deg


def rungs(numbers) -> list[world.World]:
    return [world.draw(test, level, int(n), "tune") for test, ladder in world.LADDERS.items()
            for level in range(len(ladder)) for n in numbers]  # fmt: skip


def rate(pool, xs, worlds) -> np.ndarray:
    jobs = [(x.tolist(), w) for x in xs for w in worlds]
    return np.reshape(pool.map(_attempt, jobs, chunksize=8), (len(xs), -1)).mean(1)


def main() -> None:
    finalists = []
    with mp.get_context("spawn").Pool(score.WORKERS) as pool:
        for seed in range(SEEDS):
            rng = np.random.default_rng(seed)
            mean, std = START.copy(), SPREAD.copy()
            for gen in range(GENS):
                xs = np.clip(mean + std * rng.normal(size=(POP, len(mean))), LOW, HIGH)
                xs[0] = mean
                numbers = 1000 * (1 + seed) + gen * PER_RUNG + np.arange(PER_RUNG)
                got = rate(pool, xs, rungs(numbers))
                elite = xs[np.argsort(-got)[:ELITE]]
                mean = 0.3 * mean + 0.7 * elite.mean(0)
                std = np.maximum(0.3 * std + 0.7 * elite.std(0), SPREAD * 0.05)
                if gen % 5 == 4:
                    print(f"seed {seed} gen {gen + 1}: best {got.max():.3f}, middle {got[0]:.3f}",
                          flush=True)  # fmt: skip
            finalists += [mean, elite[0]]
        got = rate(pool, finalists, rungs(range(FINAL)))
    best = finalists[int(np.argmax(got))]
    numbers = {k: round(float(v), 4) for k, v in zip(NAMES, best, strict=True)}
    search = {"pop": POP, "gens": GENS, "seeds": SEEDS, "worlds": PER_RUNG * 18}
    report = {"numbers": numbers, "score": round(float(got.max()), 4), "search": search}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "leveller.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1), "finalists", got.round(3))


if __name__ == "__main__":
    main()
