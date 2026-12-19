"""Search for a get-up motion at a given servo torque, then keep lowering the torque.

    uv run --no-sync python -m experiments.rollover.search            every level (long)
    ... --rescore                       score the stored motions again, no search
    ... --variant "servo drag x2" --torques 0.45      search in a changed simulator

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
CHECKED = 48  # candidates per generation that get the (slow) clearance check
FINALISTS, TRIALS = 12, 16  # once the elite stands: the best ones, in this many worlds each
TORQUES = (0.45, 0.35, 0.25, 0.20, 0.15, 0.10)
SEEDS = 2
TESTS = 200  # fresh perturbed worlds for the final score of a motion
WORKERS = int(os.environ.get("RFS_WORKERS", min(24, os.cpu_count() or 1)))

_arena: dict[str, motion.Arena] = {}


def _get(variant: str) -> motion.Arena:
    if variant not in _arena:
        _arena[variant] = motion.Arena(**motion.VARIANTS[variant])
    return _arena[variant]


def _score(job) -> tuple[float, float, list[np.ndarray]]:
    """(mean score, share of worlds it stood up in, the poses in each world)."""
    variant, start, x, worlds = job
    runs = [_get(variant).run(start, x, w) for w in worlds]
    return (
        float(np.mean([r.score for r in runs])),
        np.mean([r.success for r in runs]),
        [r.poses for r in runs],
    )


def _crossing(job) -> float:
    """Share of the poses with a crossing, in the worst of the worlds."""
    variant, paths, every = job
    return max(_get(variant).crossing_share(p, every, first_only=True)[0] for p in paths)


def _attempt(job) -> tuple[bool, bool]:
    """(stood up, and did so without any part passing through another)."""
    variant, start, x, world = job
    arena = _get(variant)
    run = arena.run(start, x, world)
    return run.success, run.success and arena.crossing_share(run.poses, first_only=True)[0] == 0.0


def search(pool, start: str, torque: float, seed: int, variant: str = motion.PUBLISHED,
           gens: int = GENS, warm: np.ndarray | None = None, log=print) -> dict:  # fmt: skip
    rng = np.random.default_rng([seed, round(torque * 1000), start == "back"])
    mean = np.zeros(motion.N) if warm is None else np.asarray(warm, float)
    std = np.full(motion.N, 0.6 if warm is None else 0.25)
    nominal = World(torque=torque)
    best, pick = {"score": -np.inf}, None
    for gen in range(gens):
        xs = np.clip(mean + std * rng.normal(size=(POP, motion.N)), -1, 1)
        if best["score"] > -np.inf:
            xs[0] = best["x"]
        worlds = [nominal, *(motion.perturbed(rng, nominal) for _ in range(WORLDS - 1))]
        res = pool.map(_score, [(variant, start, x, worlds) for x in xs], chunksize=4)
        score = np.array([r[0] for r in res])
        # the clearance check, on the most promising ones: 0 to -3 for crossing parts
        top = np.argsort(-score)[:CHECKED]
        share = np.array(pool.map(_crossing, [(variant, res[i][2], 4) for i in top], chunksize=2))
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
            # finalists: more worlds, every stored pose (20 ms apart) checked, the surest kept
            worlds = [nominal, *(motion.perturbed(rng, nominal) for _ in range(TRIALS - 1))]
            jobs = [(variant, start, xs[i], w) for i in order[:FINALISTS] for w in worlds]
            clean = [c for _, c in pool.map(_attempt, jobs, chunksize=2)]
            clean = np.reshape(clean, (FINALISTS, TRIALS)).sum(1)
            f = int(np.argmax(clean))  # ties go to the better score
            if pick is None or clean[f] > pick[0]:
                pick = (clean[f], {"x": xs[order[f]], "generations": gen + 1})
            if clean[f] >= TRIALS - 1:
                break
        if gen % 10 == 9:
            log(f"  {start} {variant} {torque:.2f} N·m seed {seed} gen {gen + 1}: "
                f"elite stands in {elite_stood:.0%}", flush=True)  # fmt: skip
    return pick[1] | verify(pool, start, pick[1]["x"], torque, variant)


def verify(pool, start: str, x, torque: float, variant: str, tests: int = TESTS) -> dict:
    """Score one motion, exactly as stored, on worlds the search never saw."""
    x = np.round(x, 4)
    nominal = World(torque=torque)
    rng = np.random.default_rng(12345)
    worlds = [motion.perturbed(rng, nominal) for _ in range(tests)]
    tried = pool.map(_attempt, [(variant, start, x, w) for w in worlds], chunksize=1)
    arena = _get(variant)
    run = arena.run(start, x, nominal)
    share, names = arena.crossing_share(run.poses)
    return {
        "x": x.tolist(),
        "stood": int(sum(s for s, _ in tried)),
        "clean": int(sum(c for _, c in tried)),
        "tests": tests,
        "nominal_success": bool(run.success),
        "nominal_crossing_share": round(share, 3),
        "nominal_crossing_parts": sorted("/".join(n) for n in names),
        "peak_torque": round(run.peak_torque, 3),
        "saturated_share": round(run.saturated, 3),
        "peak_speed_rad_s": round(run.peak_speed, 1),
        "seconds": round((len(run.poses) - 1) * motion.POSE_S, 2),
    }


def found(r: dict) -> bool:
    """It gets up more often than not, with no part passing through another."""
    return r["clean"] >= r["tests"] / 2


def path(variant: str):
    slug = "" if variant == motion.PUBLISHED else "_" + variant.replace(" ", "_").replace(".", "")
    return RESULTS / f"rollover{slug}.json"


def rescore(pool, variant: str) -> None:
    """Score the stored motions again, without searching."""
    report = json.loads(path(variant).read_text())
    for r in report["rows"]:
        keep = {k: r[k] for k in ("start", "torque", "seed", "warm", "generations")}
        new = verify(pool, r["start"], r["x"], r["torque"], variant)
        r.clear()
        r.update(keep | new)
        show(r)
    path(variant).write_text(json.dumps(report) + "\n")


def show(r: dict) -> None:
    print(f"{r['start']:5s} {r['torque']:.2f} seed {r['seed']} found={found(r)} "
          f"stood {r['stood']}, clean {r['clean']} of {r['tests']}", flush=True)  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--torques", type=float, nargs="+", default=TORQUES)
    p.add_argument("--variant", choices=motion.VARIANTS, default=motion.PUBLISHED)
    p.add_argument("--rescore", action="store_true", help="only score the stored motions again")
    args = p.parse_args()
    rows: list[dict] = []
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        if args.rescore:
            return rescore(pool, args.variant)
        for start in motion.STARTS:
            warm, empty = None, 0
            for torque in args.torques:
                t0, tries = time.time(), []
                for seed in range(SEEDS):
                    # seed 0 starts from the motion found one level up, the others from scratch
                    w = warm if seed == 0 else None
                    r = search(pool, start, torque, seed, args.variant, warm=w)
                    tries.append({"start": start, "torque": torque, "seed": seed,
                                  "warm": w is not None} | r)  # fmt: skip
                    show(tries[-1])
                good = [r for r in tries if found(r)]
                if good:
                    warm = max(good, key=lambda r: r["clean"])["x"]
                rows += tries
                print(f"{start} {torque:.2f} N·m: {len(good)}/{SEEDS} seeds, "
                      f"{time.time() - t0:.0f} s", flush=True)  # fmt: skip
                RESULTS.mkdir(exist_ok=True)
                budget = {"pop": POP, "gens": GENS, "seeds": SEEDS}
                path(args.variant).write_text(json.dumps({"budget": budget, "rows": rows}) + "\n")
                empty = 0 if good else empty + 1
                if empty == 2:
                    break


if __name__ == "__main__":
    main()
