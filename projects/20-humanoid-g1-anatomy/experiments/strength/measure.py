"""Which joint runs out of strength first? Writes results/strength.json and results/weaken.json.

    uv run --no-sync python -m experiments.strength.measure demand     a minute
    uv run --no-sync python -m experiments.strength.measure weaken     WORKERS=8: some minutes

demand: what each motion asks of each joint, with motors that give whatever is asked.
weaken: the same motions with one kind of joint made weaker and weaker, until the robot falls.
"""

import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import common  # noqa: F401  (before mujoco)

import mujoco
import numpy as np

from ..core import g1, use
from ..core.paths import HERE, RESULTS
from . import factory, ours, still

WALKS = {"Walk 0.5 m/s": 0.5, "Walk 1 m/s": 1.0}
WALK_S = 12.0
SQUAT_KNEE = 1.6  # rad, 92 degrees: about as deep as it goes with the trunk upright
TRIES = 10
LEVELS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1)


def controller(name: str):
    """(controller, seconds) of one of Unitree's own motions."""
    if name in WALKS:
        return factory.Walker([WALKS[name], 0, 0]), WALK_S
    dancer = factory.Dancer(name)
    return dancer, dancer.seconds


FACTORY = (*WALKS, *factory.DANCES)


def poses() -> dict[str, dict]:
    """Held poses and the moving squat, by inverse dynamics."""
    model = g1.load()
    data = mujoco.MjData(model)
    rest = np.zeros((1, 29))
    deep = [still.squat(model, data, k) for k in still.DEPTHS]
    torque, speed, _ = still.moving_squat(model, data, 0.3, SQUAT_KNEE, 2.0)
    rows = {
        "Stand": (still.needed(model, data, still.squat(model, data, 0.3)), rest),
        "Squat, held": (
            np.array([still.needed(model, data, q) for q in deep]),
            np.zeros((len(deep), 29)),
        ),
        "Squat, down and up in 2 s": (torque, speed),
        "One leg": (still.needed(model, data, still.one_leg(model, data), ("left",)), rest),
        "One leg, on the toes": (
            still.needed(model, data, still.one_leg(model, data, toes=True), ("left",)),
            rest,
        ),
    }
    return {
        name: {"robot": "29 joints", "source": "inverse dynamics", **use.table(*row)}
        for name, row in rows.items()
    }


def unitree() -> dict[str, dict]:
    out = {}
    for name in FACTORY:
        who, seconds = controller(name)
        run = factory.run(who, seconds)
        again = factory.run(controller(name)[0], seconds, friction="motor")
        out[name] = {
            "robot": "29 joints",
            "source": "Unitree's policy, 1000 Hz physics",
            "fell": run["fell"],
            "seconds": round(run["seconds"], 2),
            **use.table(run["torque"], run["speed"], run["dt"]),
            "with_motor_friction": {
                "fell": again["fell"],
                "motor_p99": use.table(again["torque"], again["speed"], again["dt"])["motor"][
                    "p99"
                ],
            },
        }
    return out


def dance(name: str) -> dict[str, dict]:
    """One of project 21's dances, in every practice setting of its evaluator, against the limits
    of the robot it dances on and against the 29-joint one's, whose hip roll is stronger."""
    out = {}
    for setting, run in ours.runs(name):
        motion = run["torque"], run["speed"], run["dt"]
        rev_1_0 = use.table(*motion)
        out[f"{name}, {setting}"] = {
            "robot": "23 joints, first version",
            "source": "project 21's policy in its evaluator, 400 Hz physics",
            "fell": run["fell"],
            "seconds": round(run["seconds"], 2),
            **use.table(*motion, joints=g1.FIRST_G1),
            "on_rev_1_0": {limits: rev_1_0[limits]["p99"] for limits in use.SETS},
        }
    return out


def _survives(job) -> bool:
    name, part, level, seed = job
    who, seconds = controller(name)
    limit = np.array([j.limit * (level if part in ("every joint", j.part) else 1)
                      for j in g1.JOINTS])  # fmt: skip
    return not factory.run(who, seconds, seed=seed, limit=limit)["fell"]


def weaken() -> dict:
    """{motion: {part: [finished runs out of TRIES, for each level]}}"""
    jobs = [(name, part, level, seed)
            for name in FACTORY for part in ("every joint", *g1.PARTS)
            for level in LEVELS for seed in range(TRIES)]  # fmt: skip
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 4))) as pool:
        done = list(pool.map(_survives, jobs, chunksize=10))
    out = {"levels": LEVELS, "tries": TRIES, "finished": {}}
    for (name, part, level, _), ok in zip(jobs, done, strict=True):
        row = out["finished"].setdefault(name, {}).setdefault(part, [0] * len(LEVELS))
        row[LEVELS.index(level)] += ok
    return out


def save(name: str, result: dict) -> None:
    (RESULTS / f"{name}.json").write_text(json.dumps(result, indent=1) + "\n")


def main(what: str) -> None:
    if what == "weaken":
        save("weaken", weaken())
        return
    if what in ours.FINAL:  # one dance per process; the parent reads this
        print(json.dumps(dance(what)))
        return
    rows = {**poses(), **unitree()}
    path = RESULTS / "strength.json"
    old = json.loads(path.read_text()) if path.is_file() else {}
    for name in ours.FINAL:
        if ours.here(name):
            command = [sys.executable, "-m", "experiments.strength.measure", name]
            done = subprocess.run(command, cwd=HERE, check=True, stdout=subprocess.PIPE, text=True)
            rows |= json.loads(done.stdout.splitlines()[-1])
        else:
            print(f"{name}: project 21's evaluator or policy isn't here, keeping the saved numbers")
            rows |= {k: v for k, v in old.items() if k.startswith(name)}
    save("strength", rows)
    for name, row in rows.items():
        line = "  ".join(
            f"{s}: " + ", ".join(f"{p} {row[s]['p99'][p]:.0%}" for p in use.busiest(row[s]["p99"]))
            for s in use.SETS
        )
        print(f"{name:28s} {'FELL' if row.get('fell') else ''} {line}")


if __name__ == "__main__":
    main(sys.argv[1])
