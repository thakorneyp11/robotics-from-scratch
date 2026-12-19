"""One run in the kit's own evaluator, with the robot's state recorded on the side.

The kit's runner.py is never edited: its functions are wrapped in memory, only to copy what they
already compute, plus the two things our harder settings add (late sensors, a constant gyro bias).
"""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np

from .paths import RESULTS

# what the evaluator's own "sensor delay" makes late: gyro, gravity, joint angles and speeds
SENSORS = np.r_[0:6, 11:57]
STANCE = (202, 434)  # Temple: ticks the dance spends on the left leg
CROSSED = (470, 1208)  # Temple: ticks the dance spends with its feet crossed, heel to toe


@lru_cache(maxsize=2)
def policy(path: str):
    from g1dance import kit

    return kit.runner().preflight(Path(path), kit.interface())


def scenarios() -> list[dict]:
    from g1dance import kit

    return kit.runner().read(kit.kit_dir() / "practice.json")["scenarios"]


def hard() -> dict:
    """Our own harder setting: Baseline's world with every knob past Practice B, and a gyro that
    is off by 0.015 rad/s on each axis (sign drawn per run)."""
    return {
        **scenarios()[0],
        "label": "Hard",
        "friction": 0.45,
        "gain": 0.83,
        "mass": 1.10667,
        "noise_rad": 0.02367,
        "push": 0.26,
        "roughness": 0.02067,
        "gyro_bias": 0.015,
    }


@contextmanager
def watch(runner, states: list):
    plain = runner.observation

    def observation(data, *args, **kwargs):
        states.append(np.r_[data.qpos, data.qvel])
        return plain(data, *args, **kwargs)

    runner.observation = observation
    try:
        yield
    finally:
        runner.observation = plain


def start_ref(start: int, ticks: int | None = None) -> dict:
    """The kit's reference from one of its official starts, cut to `ticks` if given."""
    from g1dance import kit

    ref = next(r for r in kit.runner().start_refs(kit.reference()) if r.get("offset", 0) == start)
    return {**ref, **{k: ref[k][:ticks] for k in ("joints", "stance", "base_up")}}


def rollout(path: Path, scenario: dict, start: int = 0, ticks: int | None = None) -> dict:
    """The evaluator's result for one run, with its per-tick log and the recorded states."""
    from g1dance import kit

    runner, contract, infer = kit.runner(), kit.interface(), policy(str(path))
    scenario = dict(scenario)
    bias = np.zeros((1, 80), np.float32)
    rng = np.random.default_rng(1000 * scenario["domain_seed"] + start)
    bias[0, :3] = scenario.pop("gyro_bias", 0.0) * rng.choice([-1, 1], 3)
    states: list[np.ndarray] = []

    def act(obs):
        return infer(obs + bias)

    with watch(runner, states):
        item, _, _, log = runner.rollout(
            kit.asset(), contract, start_ref(start, ticks), scenario, act
        )
    return {
        "setting": scenario["label"],
        "seed": scenario["domain_seed"],
        "start": start,
        "fell": item["stop_reason"] != "clip_complete",
        "end": start + item["completed_frames"],
        "technical": item["technical"],
        "metrics": item["metrics"],
        "log": log,
        "states": np.array(states),
    }


def kicks(scenario: dict, start: int, ticks: int) -> list[tuple[int, float, float]]:
    """(tick, dvx, dvy) of every sideways kick the evaluator gives in one run: the shoves, which it
    draws from this seed every 2.5 s, and Temple's fixed nudge as the weight shifts."""
    rng = np.random.default_rng(scenario["domain_seed"] + start + 7165)
    out = []
    if scenario["push"] > 0:
        for k in range(10, ticks, 100):
            angle = rng.uniform(0, 2 * np.pi)
            out.append((k, *(scenario["push"] * np.array([np.cos(angle), np.sin(angle)]))))
    if scenario.get("transition_dv", 0) and ticks > (nudge := 12 if start else 152):
        out.append((nudge, 0.0, scenario["transition_dv"]))
    return out


def foot_up_ticks(run: dict) -> int:
    """Ticks of the one-leg stand with the right foot off the floor (at most 233)."""
    first, last = STANCE
    return sum(
        not r["actual_stance"][1] for r in run["log"] if first <= run["start"] + r["frame"] <= last
    )


def parallel(function, jobs: list, workers: int | None = None) -> list:
    workers = workers or int(os.environ.get("WORKERS", 10))
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(function, jobs, chunksize=2))


def save(name: str, result: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(result, indent=1) + "\n")
