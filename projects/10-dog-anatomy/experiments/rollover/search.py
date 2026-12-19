"""Search for a get-up motion at a given servo torque, then keep lowering the torque.

    uv run --no-sync python -m experiments.rollover.search            every level (long)
    uv run --no-sync python -m experiments.rollover.search --pilot    rated torque only

Cross-entropy search over keyframes (motion.py). Every candidate is scored in the published model
and in ``WORLDS - 1`` perturbed ones; the best are also checked for parts passing through each
other, which costs them more than falling over does. Every level gets the same budget and several
independent seeds; the search stops after two levels in a row with nothing.

A motion found is a proof that the simulated servos can do it. Nothing found proves nothing: it
only says this search, with this budget, came up empty.
"""

import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np

from ..core.paths import RESULTS
from . import motion
from .motion import World

POP, ELITE, GENS, WORLDS = 256, 24, 30, 3
CHECKED, FINALISTS = 48, 12  # candidates per generation that get the (slow) clearance check
TORQUES = (0.45, 0.35, 0.25, 0.20, 0.15, 0.10)
SEEDS = 2
TESTS = 200  # fresh perturbed worlds for the final score of a motion
WORKERS = int(os.environ.get("RFS_WORKERS", min(24, os.cpu_count() or 1)))

_arena: dict[str, motion.Arena] = {}


def _get(wheels: str) -> motion.Arena:
    if wheels not in _arena:
        _arena[wheels] = motion.Arena(wheels)
    return _arena[wheels]


def _score(job) -> tuple[float, float, np.ndarray]:
    """(mean score, share of worlds it stood up in, poses in the published world)."""
    wheels, start, x, worlds = job
    runs = [_get(wheels).run(start, x, w) for w in worlds]
    return (
        float(np.mean([r.score for r in runs])),
        np.mean([r.success for r in runs]),
        runs[0].poses,
    )


def _crossing(job) -> float:
    wheels, poses, every = job
    return _get(wheels).crossing_share(poses, every, first_only=True)[0]


def _success(job) -> bool:
    wheels, start, x, world = job
    return _get(wheels).run(start, x, world).success


def search(pool, start: str, torque: float, seed: int, wheels: str = "free", gens: int = GENS,
           warm: np.ndarray | None = None, log=print) -> dict:  # fmt: skip
    rng = np.random.default_rng([seed, round(torque * 1000), start == "back"])
    mean = np.zeros(motion.N) if warm is None else np.asarray(warm, float)
    std = np.full(motion.N, 0.6 if warm is None else 0.25)
    nominal = World(torque=torque)
    best = {"score": -np.inf}
    for gen in range(gens):
        xs = np.clip(mean + std * rng.normal(size=(POP, motion.N)), -1, 1)
        if best["score"] > -np.inf:
            xs[0] = best["x"]
        worlds = [nominal, *(motion.perturbed(rng, nominal) for _ in range(WORLDS - 1))]
        res = pool.map(_score, [(wheels, start, x, worlds) for x in xs], chunksize=4)
        score = np.array([r[0] for r in res])
        # the clearance check, on the most promising ones: 0 to -3 for crossing parts
        top = np.argsort(-score)[:CHECKED]
        share = np.array(pool.map(_crossing, [(wheels, res[i][2], 4) for i in top], chunksize=2))
        score[top] -= np.where(share > 0, 1.0 + 2.0 * share, 0.0)
        score[np.setdiff1d(np.arange(POP), top)] -= 3.0  # unchecked: never elite
        order = np.argsort(-score)[:ELITE]
        mean = 0.2 * mean + 0.8 * xs[order].mean(0)
        std = np.maximum(0.2 * std + 0.8 * xs[order].std(0), 0.03)
        k = order[0]
        # the perturbed worlds change every generation, so the incumbent is re-scored, not kept
        best = {"x": xs[k], "score": float(score[k])}
        elite_stood = float(np.mean([res[i][1] for i in order]))
        ready = elite_stood > 0.97
        if ready or gen == gens - 1:
            # finalists: every stored pose (20 ms apart) checked, the cleanest and best kept
            finalists = order[:FINALISTS]
            full = pool.map(_crossing, [(wheels, res[i][2], 1) for i in finalists], chunksize=1)
            f = min(range(len(finalists)), key=lambda f: (full[f], -score[finalists[f]]))
            pick = {"x": xs[finalists[f]], "generations": gen + 1}
            if ready and full[f] == 0.0 and res[finalists[f]][1] == 1.0:
                break
        if gen % 10 == 9:
            log(f"  {start} {wheels} {torque:.2f} N·m seed {seed} gen {gen + 1}: "
                f"elite stands in {elite_stood:.0%}", flush=True)  # fmt: skip
    return pick | verify(pool, start, pick["x"], torque, wheels)


def verify(pool, start: str, x, torque: float, wheels: str, tests: int = TESTS) -> dict:
    """Score one motion on worlds the search never saw; check every filmed pose for crossings."""
    nominal = World(torque=torque)
    rng = np.random.default_rng(12345)
    worlds = [motion.perturbed(rng, nominal) for _ in range(tests)]
    stood = pool.map(_success, [(wheels, start, x, w) for w in worlds], chunksize=2)
    arena = _get(wheels)
    run = arena.run(start, x, nominal)
    share, names = arena.crossing_share(run.poses)
    return {
        "nominal_success": bool(run.success),
        "stood": int(sum(stood)),
        "tests": tests,
        "crossing_share": share,
        "crossing_parts": sorted("/".join(n) for n in names),
        "peak_torque": round(run.peak_torque, 3),
        "saturated_share": round(run.saturated, 3),
        "peak_speed_rad_s": round(run.peak_speed, 1),
        "seconds": round((len(run.poses) - 1) * motion.POSE_S, 2),
    }


def found(r: dict) -> bool:
    return r["nominal_success"] and r["crossing_share"] == 0.0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pilot", action="store_true", help="rated torque, one seed, nothing saved")
    p.add_argument("--wheels", choices=("free", "held"), default="free")
    args = p.parse_args()
    torques, seeds = ((0.45,), 1) if args.pilot else (TORQUES, SEEDS)
    out = RESULTS / f"rollover_{args.wheels}.json"
    rows: list[dict] = []
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        for start in motion.STARTS:
            warm, empty = None, 0
            for torque in torques:
                t0, tries = time.time(), []
                for seed in range(seeds):
                    # seed 0 starts from the motion found one level up, the others from scratch
                    r = search(
                        pool, start, torque, seed, args.wheels, warm=warm if seed == 0 else None
                    )
                    tries.append(r | {"start": start, "torque": torque, "seed": seed,
                                      "warm": seed == 0 and warm is not None})  # fmt: skip
                good = [r for r in tries if found(r)]
                if good:
                    warm = max(good, key=lambda r: r["stood"])["x"]
                for r in tries:
                    r["x"] = np.round(r["x"], 4).tolist()
                    print(f"{start:5s} {torque:.2f} seed {r['seed']} found={found(r)} "
                          f"stood {r['stood']}/{r['tests']} crossing {r['crossing_share']:.0%} "
                          f"{r['crossing_parts'][:3]}", flush=True)  # fmt: skip
                rows += tries
                print(f"{start} {torque:.2f} N·m: {len(good)}/{seeds} seeds, "
                      f"{time.time() - t0:.0f} s", flush=True)  # fmt: skip
                if not args.pilot:
                    RESULTS.mkdir(exist_ok=True)
                    out.write_text(json.dumps({"budget": {"pop": POP, "gens": GENS, "seeds": SEEDS},
                                               "rows": rows}) + "\n")  # fmt: skip
                empty = 0 if good else empty + 1
                if empty == 2:
                    break


if __name__ == "__main__":
    main()
