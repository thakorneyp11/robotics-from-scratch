"""Find slow get-ups: a few poses, played blind, that bring the dog from the floor to its stance.

    uv run --no-sync python -m experiments.motion.search

However the dog landed, it first folds its legs (``FOLD``), which leaves it lying one of three ways:
on a side, on its back or on its belly. Each has a motion of ``KEYS`` poses found here by
cross-entropy search (one side only, the other is its mirror image), ending in the stance of 11's
balance controller. ``ease.Ease`` sends the poses, so no candidate can be fast or flicker.

Every candidate is tried from falls of the ``tune`` split, in worlds with different floors, weights
and servos, half of them made harder (``harder``). The search scores standing, then how upright, how
soon and how gently. The best of each search also go through 10's test on the real surfaces, and one
in which two parts of the dog cross loses to one in which none do.
Writes results/getups.json.
"""

import argparse
import json
import multiprocessing as mp
import os
from dataclasses import replace

import common  # noqa: F401  (before mujoco)

import mujoco
import numpy as np

from ..bench import world
from ..bench.arena import UPRIGHT, Arena
from ..core import plant as solid
from ..core.paths import RESULTS
from .ease import Ease, mirror
from .plan import BACK, FOLD, FOLD_S, RISE_S, SETTLED_S, SIDE, lying

KEYS = 4
SHORTEST, LONGEST = 0.3, 1.6  # s for one pose, before the speed limit
HOLD_S = 1.5  # in the stance, then judged standing still
POP, ELITE, GENS, TRIES, SEEDS = 256, 24, 16, 8, 2
FINALISTS, FINAL_TRIES, CHECKED = 12, 200, 8
WORKERS = int(os.environ.get("RFS_WORKERS", min(24, os.cpu_count() or 1)))
_here: dict = {}


def stance() -> np.ndarray:
    from rfs11.control.leveller import Leveller

    return Leveller().pose


def arena() -> Arena:
    if "arena" not in _here:
        _here["arena"], _here["stance"] = Arena(), stance()
    return _here["arena"]


def unpack(x: np.ndarray, a: Arena) -> list[tuple[np.ndarray, float]]:
    x = np.clip(x, -1, 1)
    poses = a.lo + (x[:-KEYS].reshape(KEYS, 15) + 1) / 2 * (a.hi - a.lo)
    return list(zip(poses, SHORTEST + (x[-KEYS:] + 1) / 2 * (LONGEST - SHORTEST), strict=True))


def harder(number: int) -> world.Fall:
    """World ``number``; every second one has something on its back and servos that do less."""
    w = world.draw(world.FLOOR, number, "tune")
    if number % 2:
        return w
    rng = np.random.default_rng([7, number])
    return replace(w, payload=rng.uniform(0, 0.3), torque=rng.uniform(0.6, 1.0),
                   kp=rng.uniform(0.5, 1.0), drag=rng.uniform(1.0, 1.5),
                   body_friction=rng.uniform(0.15, 0.8))  # fmt: skip


def folded(number: int) -> tuple[str, bool, np.ndarray]:
    """World ``number`` after the dog has landed and folded its legs: how it lies, and its state."""
    a = arena()
    m, d, w = a.model, a.data, harder(number)
    a.become(w)
    ease = Ease(a.lie(w), FOLD, FOLD_S)
    for i in range(round((ease.seconds + SETTLED_S) / a.dt)):
        if i % 10 == 0:
            d.ctrl[a.act] = np.clip(ease.at(i * a.dt), a.lo, a.hi) - w.zero
        mujoco.mj_step(m, d)
    return *lying(-d.xmat[a.base].reshape(3, 3)[2]), np.r_[d.qpos, d.qvel]


def play(poses, flipped: bool, number: int, state: np.ndarray, keep=None) -> tuple[float, bool]:
    """(score, stood up) of one motion in one world. ``keep``: a list for 25 poses a second."""
    a = arena()
    m, d, w = a.model, a.data, harder(number)
    a.become(w)
    mujoco.mj_resetData(m, d)
    d.qpos[:], d.qvel[:] = state[: m.nq], state[m.nq :]
    last, total, ups, turn = FOLD, 0.0, [], 0.0
    wheels, stood, level = set(a.wheels), True, []
    for pose, seconds in [*poses, (_here["stance"], RISE_S), (_here["stance"], HOLD_S)]:
        ease = Ease(last, mirror(pose) if flipped else pose, seconds)
        last, judged = ease.start + ease.way, seconds == HOLD_S
        for i in range(round(ease.seconds / a.dt)):
            if i % 10 == 0:
                d.ctrl[a.act] = np.clip(ease.at(i * a.dt), a.lo, a.hi) - w.zero
            mujoco.mj_step(m, d)
            if keep is not None and i % 20 == 0:
                keep.append(d.qpos.copy())
            if i % 10 == 0:
                ups.append(d.xmat[a.base][8])
                turn = max(turn, float(np.linalg.norm(d.qvel[a.rv + 3 : a.rv + 6])))
                if judged and i * a.dt > HOLD_S - 1.0:
                    level.append(ups[-1])
                    stood = stood and ups[-1] > UPRIGHT and a.on_floor() <= wheels
        total += ease.seconds
    score = min(level) + 0.5 * float(np.mean(ups[len(ups) // 2 :])) + 2.0 * stood
    return score - 0.04 * total - 0.04 * turn, stood


def _folded(number):
    return folded(number)


def _rate(job) -> tuple[float, float]:
    x, cases = job
    poses = unpack(np.asarray(x), arena())
    got = [play(poses, *c) for c in cases]
    return float(np.mean([s for s, _ in got])), float(np.mean([ok for _, ok in got]))


def _crossed(job) -> float:
    """Share of the poses of a get-up in which two parts of the dog cross."""
    from rfs10.rollover.clearance import Clearance

    x, case = job
    a, poses = arena(), []
    play(unpack(np.asarray(x), a), *case, keep=poses)
    if "clear" not in _here:
        _here["clear"] = Clearance(_here.setdefault("bare", solid.dog_spec().compile()))
    m, count = _here["bare"], 0
    d = mujoco.MjData(m)
    for q in poses:
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        count += bool(_here["clear"].crossings(d, first_only=True))
    return count / len(poses)


def search(pool, cases: list, seed: int, log=print) -> tuple[np.ndarray, float, float]:
    rng = np.random.default_rng(seed)
    mean, std = np.zeros(KEYS * 16), np.full(KEYS * 16, 0.6)
    best = None
    for gen in range(GENS):
        xs = np.clip(mean + std * rng.normal(size=(POP, len(mean))), -1, 1)
        xs[0] = mean
        some = [cases[i] for i in rng.choice(len(cases), TRIES, replace=False)]
        got = np.array(pool.map(_rate, [(x, some) for x in xs], chunksize=2))
        order = np.argsort(-got[:, 0])[:ELITE]
        mean = 0.2 * mean + 0.8 * xs[order].mean(0)
        std = np.maximum(0.2 * std + 0.8 * xs[order].std(0), 0.03)
        best = xs[order]
        if gen % 5 == 4:
            log(f"    gen {gen + 1}: the best {ELITE} stand in {got[order, 1].mean():.0%}",
                flush=True)  # fmt: skip
    last = [mean, *best[: FINALISTS - 1]]
    some = [cases[i] for i in rng.choice(len(cases), 60, replace=False)]
    got = np.array(pool.map(_rate, [(x, some) for x in last], chunksize=1))
    crossed = pool.map(_crossed, [(x, c) for x in last for c in some[:CHECKED]], chunksize=1)
    crossed = np.reshape(crossed, (len(last), -1)).mean(1)
    k = int(np.argmax(got[:, 0] - 5.0 * crossed))
    return last[k], float(got[k, 0]), float(crossed[k])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--lying", nargs="+", default=[SIDE, BACK])
    a = p.parse_args()
    path = RESULTS / "getups.json"
    report = json.loads(path.read_text()) if path.exists() else {}
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        falls = pool.map(_folded, range(2400), chunksize=8)
        for how in a.lying:
            cases = [(flip, n, s) for n, (h, flip, s) in enumerate(falls) if h == how]
            train, held = cases[:-FINAL_TRIES], cases[-FINAL_TRIES:]
            print(f"{how}: {len(cases)} of {len(falls)} falls end there", flush=True)
            tries = []
            for seed in range(SEEDS):
                x, score, crossed = search(pool, train, seed)
                stood = np.mean(pool.map(_rate, [(x, [c]) for c in held], chunksize=2), 0)[1]
                poses = unpack(x, arena())
                tries.append({
                    "seed": seed, "score": round(score, 3), "stood": round(stood * FINAL_TRIES),
                    "of": FINAL_TRIES, "poses_crossed": round(crossed, 4),
                    "poses": [np.round(p, 3).tolist() for p, _ in poses],
                    "seconds": [round(float(s), 2) for _, s in poses],
                })  # fmt: skip
                print(f"  seed {seed}: stood {tries[-1]['stood']} of {FINAL_TRIES}, "
                      f"score {score:.2f}, crossed in {crossed:.1%}", flush=True)  # fmt: skip
            report[how] = {"falls": len(cases), "tries": tries}
            path.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
