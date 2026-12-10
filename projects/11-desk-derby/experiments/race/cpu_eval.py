"""CPU evaluation of a run's checkpoints (the replay the films use, so the best checkpoint is
picked on exactly what will be filmed). No GPU: it runs while the next racer trains.

  cd projects/11-desk-derby
  uv run --no-sync python -m experiments.race.cpu_eval --run data/training/race_laptop_full_s42

Per checkpoint: YAWS spawn yaws (deg), SECONDS of sim each; the distance along the lane at 10 s
and at the end, the share that ended upright (up > 0.5) -> data/eval/<run>/cpu.jsonl. The
best checkpoint is the one with the largest mean end distance -> data/eval/<run>/best.json.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import common  # noqa: F401  (headless GL; import before mujoco)

import mujoco
import numpy as np

from ..core import world
from ..core.paths import DATA, HERE
from .policy import DECIMATION, Driver

YAWS = (-15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0)
SECONDS = 20.0


def run_one(name: str, onnx: str, yaw: float, seconds: float = SECONDS) -> dict:
    m = world.build([name], yaws=[yaw])
    d = mujoco.MjData(m)
    world.reset(m, d, [name])
    b = m.body("r0_base").id
    drv = Driver(m, 0, name, onnx, (d.xpos[b, 0], 0.0))
    n = round(seconds / m.opt.timestep)
    at10 = None
    for i in range(n):
        if i % DECIMATION == 0:
            drv.act_now(d)
        mujoco.mj_step(m, d)
        if i + 1 == round(10.0 / m.opt.timestep):
            at10 = drv.progress(d)
    return {"yaw": yaw, "dist10": at10, "dist": drv.progress(d), "up": drv.up(d),
            "lateral": drv.lateral(d)}  # fmt: skip


def evaluate(run: Path, procs: int = 8) -> list[dict]:
    racer = json.loads((run / "run.json").read_text())["racer"]
    rows = [json.loads(x) for x in (run / "exports.jsonl").read_text().splitlines()]
    out = DATA / "eval" / run.name
    out.mkdir(parents=True, exist_ok=True)
    res = []
    with ProcessPoolExecutor(procs) as ex:
        for r in rows:
            onnx = str(run / r["onnx"])
            trials = list(ex.map(run_one, [racer] * len(YAWS), [onnx] * len(YAWS), YAWS))
            row = {"racer": racer, "iteration": r["iteration"], "env_steps": r["env_steps"],
                   "onnx": r["onnx"], "seconds": SECONDS,
                   "dist10_mean": float(np.mean([t["dist10"] for t in trials])),
                   "dist_mean": float(np.mean([t["dist"] for t in trials])),
                   "dist_min": float(np.min([t["dist"] for t in trials])),
                   "dist_max": float(np.max([t["dist"] for t in trials])),
                   "upright_share": float(np.mean([t["up"] > 0.5 for t in trials])),
                   "lateral_abs_mean": float(np.mean([abs(t["lateral"]) for t in trials])),
                   "trials": trials}  # fmt: skip
            res.append(row)
            print(f"{racer} iter {r['iteration']:5d}: 10 s {row['dist10_mean']:+.3f} m, "
                  f"{SECONDS:.0f} s {row['dist_mean']:+.3f} m "
                  f"[{row['dist_min']:+.2f}, {row['dist_max']:+.2f}]", flush=True)  # fmt: skip
    with open(out / "cpu.jsonl", "w") as f:
        for row in res:
            f.write(json.dumps(row) + "\n")
    best = max(res, key=lambda r: r["dist_mean"])
    (out / "best.json").write_text(json.dumps({k: v for k, v in best.items() if k != "trials"},
                                              indent=1) + "\n")  # fmt: skip
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--procs", type=int, default=8)
    a = p.parse_args()
    evaluate((HERE / a.run).resolve(), a.procs)


if __name__ == "__main__":
    main()
