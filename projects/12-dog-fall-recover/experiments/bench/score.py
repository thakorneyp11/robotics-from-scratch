"""The scoreboard: every contestant through the same falls.

    uv run --no-sync python -m experiments.bench.score balance community slow recover     test split
    ... --split tune --worlds 60 slow      while working on one

Contestants (all balance with 11's hand-written controller while they stand):
    balance     nothing else: what 11 does when it loses
    community   falls as it falls, then the community's get-up policy
    slow        falls as it falls, then our slow get-up
    recover     our catch, then our slow get-up
    trained     falls as it falls, then the trained get-up (trained:<file> for one checkpoint)
    policy      our catch, then the trained get-up

Writes results/score.json (test split) or results/pick.json (pick split).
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
from .arena import Arena, Attempt

WORLDS, PICK_WORLDS = 200, 60
NAMES = ("balance", "community", "slow", "trained", "recover", "policy")
# one thing changed at a time, on dogs already lying on the floor
CHANGES = {
    "weak, sticky, late servos": {
        "kp": 0.5, "stiction": 0.05, "drag": 1.5, "sensor_lag": 2, "command_lag": 0.03,
    },
    "two thirds of the torque": {"torque": 0.67},
    "slippery floor": {"friction": 0.35, "body_friction": 0.15},
    "300 g on its back": {"payload": 0.3},
    "wheels that roll": {"wheel_hold": 0.005},
}  # fmt: skip
WORST = "all of it at once"
_here: dict = {}


def contestant(name: str):
    from ..control.catch import Catch
    from ..control.community import Community
    from ..control.getup import Slowly
    from ..control.stages import Landing, Recover

    dog = Recover(catch=Catch() if name.startswith(("recover", "policy", "catch")) else None)
    if name == "community":
        dog.getup = Landing(Community(), dog.pose)
    elif name in ("slow", "recover"):
        dog.getup = Slowly(dog.pose)
    elif name.startswith(("policy", "trained")):
        from ..control.policy import Policy

        dog.getup = Policy(dog.pose, name.partition(":")[2] or None)
    elif name not in ("balance", "catch"):
        raise ValueError(name)
    return dog


def attempt(job) -> Attempt:
    name, w = job
    if "arena" not in _here:
        _here["arena"] = Arena()
    if name not in _here:
        _here[name] = contestant(name)
    run = _here["arena"].run(_here[name], w)
    run.poses = run.sent = None  # too much to send back from 200 worlds a test
    return run


def worse(number: int, split: str) -> dict:
    """A dog that is worse in every way at once, by a random amount each."""
    rng = np.random.default_rng([SPLITS[split], 12, 77, number])
    return {
        "kp": rng.uniform(0.4, 1.0), "torque": rng.uniform(0.5, 1.0),
        "stiction": rng.uniform(0.0, 0.06), "drag": rng.uniform(1.0, 2.0),
        "sensor_lag": int(rng.integers(0, 3)), "command_lag": rng.uniform(0.004, 0.032),
        "friction": rng.uniform(0.3, 1.0), "body_friction": rng.uniform(0.15, 0.8),
        "payload": rng.uniform(0.0, 0.3),
    }  # fmt: skip


def tests() -> dict:
    """Name on the scoreboard -> how to draw world n of a split."""
    out = {world.FLOOR: lambda n, s: world.draw(world.FLOOR, n, s)}
    for j in world.SHOVES:
        out[f"{j} N·s"] = lambda n, s, j=j: world.draw(str(j), n, s)
    for name, change in CHANGES.items():
        out[name] = lambda n, s, c=change: replace(world.draw(world.FLOOR, n, s), **c)
    out[WORST] = lambda n, s: replace(world.draw(world.FLOOR, n, s), **worse(n, s))
    return out


def summary(runs: list[Attempt]) -> dict:
    fell = [r for r in runs if r.down]
    back = [r for r in fell if r.seconds is not None]

    def spread(what: str, some: list) -> list | None:
        """[median, 90th percentile]"""
        values = [getattr(r, what) for r in some]
        return [round(float(v), 2) for v in np.percentile(values, [50, 90])] if some else None

    return {
        "stood": sum(r.stood for r in runs),
        "toppled": sum(r.toppled for r in runs),
        "down": len(fell),
        "down_and_stood": sum(r.stood for r in fell),
        "seconds": spread("seconds", back),
        # how calm the get-ups were, over the dogs that went down and got up
        "reversals": spread("reversals", back),
        "jump_deg": spread("jump", back),
        "joint_speed": spread("speed", back),
        "hit_m_s": spread("hit", fell),
        "tries": round(float(np.mean([sum(p == "get up" for _, p in r.phases) for r in fell])), 2)
        if fell else None,
    }  # fmt: skip


def score(pool, names, split: str, worlds: int, only=None, chosen=None) -> dict:
    """``chosen``: tests of another module (bench/robust.py), instead of these."""
    board = {}
    chosen = chosen or {k: v for k, v in tests().items() if not only or k in only}
    for name in names:
        t0 = time.time()
        jobs = [(name, draw(n, split)) for draw in chosen.values() for n in range(worlds)]
        runs = pool.map(attempt, jobs, chunksize=4)
        board[name] = {test: summary(runs[i * worlds : (i + 1) * worlds])
                       for i, test in enumerate(chosen)}  # fmt: skip
        print(f"{name} ({split}, {worlds} worlds a test, {time.time() - t0:.0f} s)")
        for test, r in board[name].items():
            print(f"  {test:26s} " + "  ".join(f"{k} {v}" for k, v in r.items()), flush=True)
    return board


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("names", nargs="+")
    p.add_argument("--split", choices=world.SPLITS, default="test")
    p.add_argument("--worlds", type=int)
    p.add_argument("--only", nargs="+", help="names of tests")
    a = p.parse_args()
    worlds = a.worlds or (PICK_WORLDS if a.split == "pick" else WORLDS)
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        board = score(pool, a.names, a.split, worlds, a.only)
    whole = a.only is None and worlds == (PICK_WORLDS if a.split == "pick" else WORLDS)
    if a.split != "tune" and whole:
        path = RESULTS / ("score.json" if a.split == "test" else "pick.json")
        old = json.loads(path.read_text())["scores"] if path.exists() else {}
        path.write_text(json.dumps({"worlds": worlds, "scores": old | board}, indent=1) + "\n")


if __name__ == "__main__":
    main()
