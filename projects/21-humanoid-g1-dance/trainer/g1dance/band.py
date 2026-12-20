"""Robustness test band: sensor bias, control delay and disturbed starts around the organizers' unmodified rollout.

runner.py is never edited. The bias and delay wrap the policy call, the disturbed starts replace the start state that is
handed to runner.rollout, and the physics, scoring and fall test stay the organizers'.

    python -m g1dance.band POLICY.onnx --seeds screen --out band.json           # the eight cells of the pass rule
    python -m g1dance.band POLICY.onnx --mode old --seeds verdict --out old.json  # the nine push, noise, roughness cells
    python -m g1dance.band POLICY.onnx --mode report --seeds verdict --out rep.json
    python -m g1dance.band runs/oracle/checkpoint-01800.pt --seeds screen --out o.json  # an oracle checkpoint

Bias b:  one constant offset per run, drawn with default_rng(1000 * domain_seed + start_tick): N(0, b) on gravity
         (inputs 3-5) and joint positions (11-33), N(0, 2b) on gyro (0-2) and joint velocities (34-56).
Delay d: the action applied is the one computed d control ticks earlier; the first action is held until then (or zeros,
         in the zero-first report cells). Stale: inputs 57-79 carry the applied action, as the evaluator feeds it back.
         Fresh: they carry the policy's own latest output.
Start:   the three mid-dance start states are disturbed with default_rng(7919 * domain_seed + start_tick), then the base
         is raised until the deepest contact just touches the floor. The standing start is not run in these cells.
Oracle:  a .pt checkpoint of an --oracle run is run as its PyTorch actor inside the same wrapper. runner.observation is
         wrapped in memory, only to read the true state each tick; the 114 extra inputs come from env.oracle_inputs,
         the function training uses, with the world's settings from the scenario and the bias, delay and queued outputs
         from this wrapper. runner.py on disk is not edited.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import kit

B = dict(friction=0.65, gain=0.87, mass=1.08, noise_rad=0.018, push=0.22, roughness=0.016)
BASELINE = dict(friction=0.9, gain=1.0, mass=1.0, noise_rad=0.0, push=0.0, roughness=0.0)
SEEDS = {
    "check": [(22, 12), (131, 77), (907, 414)],
    "screen": [(61000 + i, 62000 + i) for i in range(10)],
    "verdict": [(71000 + i, 72000 + i) for i in range(20)],
}


@dataclass(frozen=True)
class Cell:
    group: str
    bias: float = 0.0
    delay: int = 0
    form: str = "stale"
    start: str | None = None  # joints, velocity, tilt, shift or yaw: disturb the mid-dance starts
    level: float = 0.0
    zero_first: bool = False
    scenario: dict = field(default_factory=dict)  # overrides of the Practice B settings


NEW = {
    "hard-like: bias 0.02": Cell("finish", 0.02),
    "severe-like: bias 0.01 + delay 1 stale": Cell("finish", 0.01, 1, "stale"),
    "extreme-like: bias 0.02 + delay 2 stale": Cell("extreme", 0.02, 2, "stale"),
    "extreme-like: bias 0.02 + delay 1 fresh": Cell("extreme", 0.02, 1, "fresh"),
    "extreme-like: bias 0.02 + delay 2 fresh": Cell("extreme", 0.02, 2, "fresh"),
    "recovery: start joints 0.10": Cell("recovery", start="joints", level=0.10),
    "recovery: start velocity 0.4": Cell("recovery", start="velocity", level=0.4),
    "recovery: start tilt 6": Cell("recovery", start="tilt", level=6.0),
}


def _line(s: float) -> dict:
    return {k: round(BASELINE[k] + s * (B[k] - BASELINE[k]), 5) for k in BASELINE}


OLD = {
    "push 0.35": Cell("old", scenario=dict(push=0.35)),
    "push 0.50": Cell("old", scenario=dict(push=0.50)),
    "noise 0.030": Cell("old", scenario=dict(noise_rad=0.030)),
    "noise 0.045": Cell("old", scenario=dict(noise_rad=0.045)),
    "roughness 0.035": Cell("old", scenario=dict(roughness=0.035)),
    "roughness 0.050": Cell("old", scenario=dict(roughness=0.050)),
    "line 1.25": Cell("old", scenario=_line(1.25)),
    "line 1.5": Cell("old", scenario=_line(1.5)),
    "line 1.75": Cell("old", scenario=_line(1.75)),
}

REPORT = {
    "zero-first: bias 0.02 + delay 2 stale": Cell("zero-first", 0.02, 2, "stale", zero_first=True),
    "zero-first: bias 0.02 + delay 1 fresh": Cell("zero-first", 0.02, 1, "fresh", zero_first=True),
    "zero-first: bias 0.02 + delay 2 fresh": Cell("zero-first", 0.02, 2, "fresh", zero_first=True),
    "zero-first: bias 0.01 + delay 1 stale": Cell("zero-first", 0.01, 1, "stale", zero_first=True),
    "beyond: bias 0.03": Cell("beyond", 0.03),
    "beyond: bias 0.05": Cell("beyond", 0.05),
    "beyond: bias 0.02 + delay 3 stale": Cell("beyond", 0.02, 3, "stale"),
    "beyond: start joints 0.20": Cell("beyond", start="joints", level=0.20),
    "beyond: start velocity 0.6": Cell("beyond", start="velocity", level=0.6),
    "beyond: start tilt 10": Cell("beyond", start="tilt", level=10.0),
    "regression: start shift 0.10": Cell("regression", start="shift", level=0.10),
    "regression: start yaw 30": Cell("regression", start="yaw", level=30.0),
    **{
        f"regression: {k} {v}": Cell("regression", scenario={k: v})
        for k, vs in (("friction", (0.30, 1.20)), ("gain", (0.60, 1.30)), ("mass", (0.85, 1.35)))
        for v in vs
    },
}
MODES = {"new": NEW, "old": OLD, "report": REPORT}
_KIT: dict = {}


def qmul(a: list[float], b: list[float]) -> list[float]:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]


def perturb(pose: dict, kind: str, level: float, rng: np.random.Generator) -> dict:
    qpos, qvel = list(pose["qpos"]), list(pose["qvel"])
    if kind == "joints":
        qpos[7:] = (np.asarray(qpos[7:]) + rng.normal(0, level, 23)).tolist()
    elif kind == "velocity":
        a = rng.uniform(0, 2 * math.pi)
        qvel[0] += level * math.cos(a)
        qvel[1] += level * math.sin(a)
    elif kind == "tilt":
        a, h = rng.uniform(0, 2 * math.pi), math.radians(level) / 2
        qpos[3:7] = qmul(
            [math.cos(h), math.sin(h) * math.cos(a), math.sin(h) * math.sin(a), 0.0], qpos[3:7]
        )
    elif kind == "shift":
        a = rng.uniform(0, 2 * math.pi)
        qpos[0] += level * math.cos(a)
        qpos[1] += level * math.sin(a)
    elif kind == "yaw":
        h = math.radians(level) * rng.choice([-1, 1]) / 2
        qpos[3:7] = qmul([math.cos(h), 0.0, 0.0, math.sin(h)], qpos[3:7])
    return dict(pose, qpos=qpos, qvel=qvel)


def lifted(scenario: dict, pose: dict) -> list[float]:
    """Raise the base until the deepest contact just touches, so a disturbed start does not begin inside the floor."""
    import mujoco

    model = kit.runner().scene(kit.asset(), scenario)
    data = mujoco.MjData(model)
    qpos = list(pose["qpos"])
    data.qpos[:] = qpos
    data.qpos[2] += scenario["roughness"]
    mujoco.mj_forward(model, data)
    qpos[2] += max(0.0, -min([c.dist for c in data.contact[: data.ncon]] or [0.0]))
    return qpos


_SEEN = threading.local()


def watch(runner) -> None:
    """Wrap runner.observation in memory so an oracle can read the true state of the tick being observed."""
    if getattr(runner, "_band_watched", False):
        return
    original = runner.observation

    def observation(data, qi, vi, rng, noise, previous, tick, round_id="R1"):
        _SEEN.state = (data, qi, vi, tick)
        return original(data, qi, vi, rng, noise, previous, tick, round_id)

    runner.observation = observation
    runner._band_watched = True


def load_oracle(path: Path):
    """The running-average actor of an --oracle checkpoint, on the CPU."""
    import torch

    from .policy import Actor

    torch.set_num_threads(1)
    saved = torch.load(path, map_location="cpu", weights_only=True)["average"]
    actor = Actor(saved["table"], saved["scale"], oracle=len(saved["onorm.mean"]))
    actor.load_state_dict(saved)
    return actor.eval()


def oracle_features(cell: Cell, scenario: dict, start: int):
    """features(recent) for one rollout: the 114 oracle inputs of the tick runner.observation just saw, built by the
    function training uses. recent holds this wrapper's last outputs, newest last."""
    import torch

    from .env import DOMAIN_CENTRE, DOMAIN_SPREAD, gravity_in_base, oracle_inputs

    default = torch.tensor(kit.interface()["default_joint_pos"], dtype=torch.float32)
    t = lambda x: torch.as_tensor(np.asarray(x, np.float32))[None]
    world = (
        np.array([scenario[k] for k in ("friction", "gain", "mass", "roughness")]) - DOMAIN_CENTRE
    ) / DOMAIN_SPREAD
    b, delayed = cell.bias, cell.delay > 0
    fixed = dict(
        domain_scaled=t(world),
        noise=t([scenario["noise_rad"]]),
        push=t([scenario["push"]]),
        bias_scale=t([2 * b, b, b, 2 * b]),
        delay=t([cell.delay]),
        fresh=t([float(delayed and cell.form == "fresh")]),
    )

    def features(recent: list[np.ndarray]) -> torch.Tensor:
        data, qi, vi, tick = _SEEN.state
        two = (
            [recent[-1], recent[-2] if len(recent) > 1 else recent[-1]]
            if recent
            else [np.zeros(23, np.float32)] * 2
        )
        return oracle_inputs(
            t(data.qvel[3:6]),
            gravity_in_base(t(data.qpos[3:7])),
            t(data.qpos[qi]) - default,
            t(data.qvel[vi]),
            t(data.qvel[:3]),
            phase=t([((tick - start) % 100) / 100]),
            last_two=torch.as_tensor(np.stack(two))[None],
            **fixed,
        )

    return features


def oracle_infer(actor, cell: Cell, scenario: dict, start: int):
    """infer(obs, recent) for one rollout: the actor's output from the observation plus the 114 oracle inputs."""
    import torch

    features, limit = (
        oracle_features(cell, scenario, start),
        kit.interface()["output"]["max_abs_raw"],
    )

    @torch.no_grad()
    def infer(obs: np.ndarray, recent: list[np.ndarray]) -> np.ndarray:
        y = actor(torch.as_tensor(obs, dtype=torch.float32), features(recent)).numpy()
        if y.shape != (1, 23) or not np.isfinite(y).all() or (np.abs(y[0]) > limit).any():
            raise RuntimeError("oracle output out of contract")
        return y[0]

    return infer


def wrapped(infer, cell: Cell, offset: np.ndarray, oracle: bool = False):
    """The policy call with a constant input bias and a queue of d ticks between the policy and the motors."""
    queue: list[np.ndarray] = []
    last: list[np.ndarray | None] = [None]

    def call(obs: np.ndarray) -> np.ndarray:
        obs = obs.copy()
        if cell.form == "fresh" and last[0] is not None:
            obs[0, 57:80] = last[0]
        action = infer(obs + offset, queue[-2:]) if oracle else infer(obs + offset)
        last[0] = action
        queue.append(action)
        if cell.zero_first and len(queue) - 1 - cell.delay < 0:
            return np.zeros_like(action)
        return queue[max(0, len(queue) - 1 - cell.delay)]

    return call


def job(args: tuple[str, str, str, tuple[int, int]]) -> dict:
    onnx, mode, name, (ds, ts) = args
    cell = MODES[mode][name]
    runner, contract = kit.runner(), kit.interface()
    oracle = onnx.endswith(".pt")
    if onnx not in _KIT:
        if oracle:
            watch(runner)
        _KIT[onnx] = load_oracle(Path(onnx)) if oracle else runner.preflight(Path(onnx), contract)
    scenario = dict(B, **cell.scenario, domain_seed=ds, terrain_seed=ts, label=name)
    rows = []
    for ref in runner.start_refs(kit.reference()):
        start = ref.get("offset", 0)
        if cell.start:
            if not start:
                continue
            pose = perturb(
                ref["initial"], cell.start, cell.level, np.random.default_rng(7919 * ds + start)
            )
            ref = dict(ref, initial=dict(pose, qpos=lifted(scenario, pose)))
        rng = np.random.default_rng(1000 * ds + start)
        offset = np.zeros((1, 80), np.float32)
        offset[0, 0:3] = rng.normal(0, 2 * cell.bias, 3)
        offset[0, 3:6] = rng.normal(0, cell.bias, 3)
        offset[0, 11:34] = rng.normal(0, cell.bias, 23)
        offset[0, 34:57] = rng.normal(0, 2 * cell.bias, 23)
        infer = oracle_infer(_KIT[onnx], cell, scenario, start) if oracle else _KIT[onnx]
        item, *_ = runner.rollout(
            kit.asset(), contract, ref, scenario, wrapped(infer, cell, offset, oracle)
        )
        rows.append(
            dict(
                start=start,
                technical=item["technical"],
                done=item["completed_frames"],
                total=item["total_frames"],
                metrics=item["metrics"],
            )
        )
    return dict(cell=name, seed=ds, rows=rows)


def oracle_score(actor, scenarios: list[dict], workers: int = 3) -> dict:
    """evaluate.score for an oracle actor: every start of every scenario through the wrapper with no bias and no delay,
    rolled up by the organizers' own rollup, so check() can log it the same way."""
    runner, contract = kit.runner(), kit.interface()
    watch(runner)
    plain = Cell("plain")
    offset = np.zeros((1, 80), np.float32)

    def one(sc: dict) -> dict:
        rows = []
        for ref in runner.start_refs(kit.reference()):
            start = ref.get("offset", 0)
            infer = oracle_infer(actor, plain, sc, start)
            item, *_ = runner.rollout(
                kit.asset(), contract, ref, sc, wrapped(infer, plain, offset, True)
            )
            rows.append(dict(item, start_tick=start))
        return {"label": sc["label"], **runner.rollup(rows)}

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(one, scenarios))
    starts = [x for r in rows for x in r["starts"]]
    return {
        "technical": sum(r["technical"] for r in rows) / len(rows),
        "falls": sum(x["stop_reason"] != "clip_complete" for x in starts),
        "runs": len(starts),
        "rows": rows,
    }


def run(onnx: Path, mode: str, seeds: str, workers: int) -> list[dict]:
    jobs = [(str(onnx), mode, name, s) for name in MODES[mode] for s in SEEDS[seeds]]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(job, jobs))


def summarize(results: list[dict], mode: str) -> dict:
    fell = lambda rows: sum(r["done"] < r["total"] for r in rows)
    cells, groups = {}, {}
    for name, cell in MODES[mode].items():
        rows = [r for x in results if x["cell"] == name for r in x["rows"]]
        if not rows:
            continue
        mid, standing = [r for r in rows if r["start"] > 0], [r for r in rows if r["start"] == 0]
        cells[name] = {
            "mid": [fell(mid), len(mid)],
            "standing": [fell(standing), len(standing)],
            "by_start": {
                s: [
                    fell([r for r in rows if r["start"] == s]),
                    len([r for r in rows if r["start"] == s]),
                ]
                for s in sorted({r["start"] for r in rows})
            },
            "standing_fall_s": [
                round(r["done"] / 40, 3) for r in standing if r["done"] < r["total"]
            ],
            "mean": round(sum(r["technical"] for r in rows) / len(rows), 2),
        }
        g = groups.setdefault(cell.group, {"mid": [0, 0], "all": [0, 0]})
        g["mid"] = [g["mid"][0] + fell(mid), g["mid"][1] + len(mid)]
        g["all"] = [g["all"][0] + fell(rows), g["all"][1] + len(rows)]
    return {"cells": cells, "groups": groups}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "onnx", type=Path, help="an exported .onnx, or the .pt checkpoint of an --oracle run"
    )
    parser.add_argument("--mode", choices=list(MODES), default="new")
    parser.add_argument("--seeds", choices=list(SEEDS), default="check")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = run(args.onnx, args.mode, args.seeds, args.workers)
    summary = summarize(results, args.mode)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "onnx": str(args.onnx),
                "mode": args.mode,
                "seeds": args.seeds,
                "summary": summary,
                "results": results,
            },
            indent=1,
        )
    )
    for name, c in summary["cells"].items():
        print(
            f"{name:44s} mid-dance {c['mid'][0]}/{c['mid'][1]}  standing {c['standing'][0]}/{c['standing'][1]}"
            f" {c['standing_fall_s']}  by start {c['by_start']}  mean {c['mean']}"
        )
    print(
        "groups: "
        + "  ".join(
            f"{g} mid {v['mid'][0]}/{v['mid'][1]} all {v['all'][0]}/{v['all'][1]}"
            for g, v in summary["groups"].items()
        )
    )


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
