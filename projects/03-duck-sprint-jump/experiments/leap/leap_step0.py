"""Step 0 of the leap (before any leap training), CPU, the training-like sim ("as_trained").

1. The walk back: 01's VelStand (the walk every sprint warm-starts from) at chain.WALK_VX from
   the edge to a run-up R, with and without the heading hold, 3 seeds: time, yaw and lateral
   offset at the stop, stopping error (actual R - asked R), worst tilt.
2. Baselines on 03's leap geometry, standing at R = 1.2 m, widths 5-50 cm, 3 seeds:
   (a) the sprint alone, running off the edge;
   (b) the sprint, then 02's gap v2 leap (trained from standing) at its own trigger.
   For each sprint we may chain: upright it 800 and any-pose it 700 (1.0 A), any-pose it 1499
   (1.75 A).

Writes data/leap/step0_walk.parquet and data/leap/step0_baselines.parquet, prints a report.

  uv run --no-sync python -m experiments.leap.leap_step0 [--report]
"""

from __future__ import annotations

import argparse
import multiprocessing as mp

import pandas as pd

from ..core import chain
from ..core.paths import HERE
from . import leap_geometry as lg

OUT = HERE / "data/leap"
SPRINTS = {
    "upright_1a0": ("data/training/sprint_upright_1a0/iter_0800.onnx", 1.0),
    "any_1a0": ("data/training/sprint_any_1a0/iter_0700.onnx", 1.0),
    "any_1a75": ("data/training/sprint_any_1a75/iter_1499.onnx", 1.75),
}
WIDTHS = (0.05, *lg.W_GRID)
SEEDS = (0, 1, 2)


def _one(job):
    kind, t = job
    out = chain.run(t)
    return {"kind": kind, **chain.row(out)}


def jobs():
    js = []
    onnx, amps = SPRINTS["upright_1a0"]
    for hh in (True, False):
        for R in (0.6, 1.2):
            for s in SEEDS:
                t = chain.Trial(0.15, R, onnx, None, "walk", amps, s, heading_hold=hh,
                                label=f"walk_hh{int(hh)}")  # fmt: skip
                js.append(("walk", t))
    for name, (onnx, amps) in SPRINTS.items():
        for leap in (None, "02"):
            for w in WIDTHS:
                for s in SEEDS:
                    t = chain.Trial(w, 1.2, onnx, leap, "stand", amps, s,
                                    label=f"{name}/{leap or 'sprint'}")  # fmt: skip
                    js.append(("base", t))
    return js


def report() -> None:
    w = pd.read_parquet(OUT / "step0_walk.parquet")
    w["stop_err"] = w["runup_actual"] - w["runup"]
    print("== walk back (VelStand, vx", chain.WALK_VX, ", 1.0 A, as_trained)")
    g = w.groupby(["label", "runup"])[["walk_s", "stop_err", "walk_yaw_end", "walk_lateral_end",
                                       "walk_max_tilt"]]  # fmt: skip
    print(g.agg(["median", "min", "max"]).round(3).to_string())
    b = pd.read_parquet(OUT / "step0_baselines.parquet")
    print("\n== baselines, standing at R = 1.2 m, crossed / at rest of", len(SEEDS))
    b["w_cm"] = (b["width"] * 100).round().astype(int)
    t = b.groupby(["label", "w_cm"]).agg(crossed=("crossed", "sum"), stayed=("stayed", "sum"),
                                         at_rest=("at_rest", "sum"))  # fmt: skip
    print(t.unstack("w_cm").to_string())
    print("\n== at the take-off edge (median over all widths and seeds; contact-free)")
    print(b.groupby("label")[["vx_edge", "vz_edge", "com_z_edge", "rise_edge", "reach",
                             "airtime_edge"]].median().round(3).to_string())  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--report", action="store_true", help="only print the saved results")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    if not a.report:
        OUT.mkdir(parents=True, exist_ok=True)
        with mp.get_context("fork").Pool(a.procs) as pool:
            rows = pool.map(_one, jobs(), chunksize=1)
        df = pd.DataFrame(rows)
        df[df.kind == "walk"].to_parquet(OUT / "step0_walk.parquet")
        df[df.kind == "base"].to_parquet(OUT / "step0_baselines.parquet")
    report()


if __name__ == "__main__":
    main()
