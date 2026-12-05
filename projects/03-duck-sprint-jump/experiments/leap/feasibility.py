"""Does the duck know its own limit? A measured feasibility table and a planner that reads it.

All CPU (chain.py), the training-like sim, on seeds never used to pick the checkpoint.

1. table: the chain (sprint -> leap) from standing at run-up R, for every width in W_GRID and
   R in R_GRID, COARSE_SEEDS seeds; every cell that crossed at least once gets FRONTIER_EXTRA
   more seeds (15 in all), so the planner's 0.8 rule needs >= 12/15 there. Rates per cell for
   both outcomes, crossed and at rest. -> data/leap/table_<run>.parquet, feasibility_<run>.json
2. planner: for a gap w, the SHORTEST run-up R whose rate at w + MARGIN (linear in w between
   table widths, clamped) is >= MIN_RATE, on the "at rest" outcome by default; no such R:
   refuse. (02's rule: gap_perception.decide, table rate at w_hat + 2 cm >= 0.8.)
3. trials: the full stunt from the edge (toe 5 cm from it): decide, walk back to R, settle,
   sprint, leap; TRIAL_SEEDS per width plus FRONTIER_TRIALS more at the two widths either side
   of the frontier (the widest width the planner jumps). Reports jumped / refused, R, outcome,
   the jump-and-miss count and the refused-but-feasible count (table crossed rate >= MIN_RATE at
   R_MAX on the crossed outcome... reported, not used).

  uv run --no-sync python -m experiments.leap.feasibility table  --run leap_upright_1a0 --iter 1200
  uv run --no-sync python -m experiments.leap.feasibility trials --run leap_upright_1a0 --iter 1200
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp

import numpy as np
import pandas as pd

from ..core import chain
from ..core.paths import HERE
from . import leap_geometry as lg

OUT = HERE / "data/leap"
RUNS = {  # leap run -> (sprint ONNX it is chained to, amps)
    "leap_upright_1a0": ("data/training/sprint_upright_1a0/iter_0800.onnx", 1.0),
    "leap_upright_1a0_pilot": ("data/training/sprint_upright_1a0/iter_0800.onnx", 1.0),
    "leap_any_1a0": ("data/training/sprint_any_1a0/iter_0700.onnx", 1.0),
    "leap_any_1a75": ("data/training/sprint_any_1a75/iter_1499.onnx", 1.75),
}
COARSE_SEEDS = (100, 101, 102)
FRONTIER_EXTRA = tuple(range(103, 115))  # 12 more: 15 per frontier cell
TRIAL_SEEDS = tuple(range(200, 205))
FRONTIER_TRIALS = tuple(range(205, 215))
MARGIN = 0.02
MIN_RATE = 0.8
# the table is measured as the stunt starts: walk back from the edge to R (v1 stood at R; the
# upright planner trials then crossed 11/15 at 10 cm where the standing table said 15/15)
TABLE_START = "walk"
# + 12.5 cm: with 5 cm steps the planner's w + 2 cm margin at 10 cm interpolated halfway to 15 cm
TABLE_W = tuple(sorted((*lg.W_GRID, 0.125)))


def leap_onnx(run: str, it: int) -> str:
    return str(HERE / f"data/training/{run}/iter_{it:04d}.onnx")


def _one(t: chain.Trial) -> dict:
    return chain.row(chain.run(t))


def _pool(trials, procs):
    with mp.get_context("fork").Pool(procs) as pool:
        return pool.map(_one, trials, chunksize=1)


def table(run: str, it: int, procs: int) -> pd.DataFrame:
    sprint, amps = RUNS[run]
    leap = leap_onnx(run, it)

    def trials(cells, seeds):
        return [chain.Trial(w, R, sprint, leap, TABLE_START, amps, s, label=f"{run}@{it}")
                for (w, R) in cells for s in seeds]  # fmt: skip

    path = OUT / f"table_{run}.parquet"
    df = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    if len(df) and not (df["label"] == f"{run}@{it}").all():
        df = pd.DataFrame()  # another checkpoint's table: start over
    have = set(zip(df["width"].round(4), df["runup"].round(4), strict=True)) if len(df) else set()
    cells = [(w, R) for w in TABLE_W for R in lg.R_GRID if (round(w, 4), round(R, 4)) not in have]
    if cells:
        df = pd.concat([df, pd.DataFrame(_pool(trials(cells, COARSE_SEEDS), procs))])
    n = df.groupby(["width", "runup"])["crossed"].agg(["sum", "size"])
    front = [c for c, r in n.iterrows() if r["sum"] >= 1 and r["size"] < len(COARSE_SEEDS) + 1]
    if front:
        df = pd.concat([df, pd.DataFrame(_pool(trials(front, FRONTIER_EXTRA), procs))])
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    g = df.groupby(["width", "runup"]).agg(
        n=("crossed", "size"), crossed=("crossed", "mean"), stayed=("stayed", "mean"),
        at_rest=("at_rest", "mean"),
    )  # fmt: skip
    js = dict(run=run, iter=it, widths=list(TABLE_W), runups=list(lg.R_GRID),
              cells=[dict(width=w, runup=R, **{k: float(v) for k, v in r.items()})
                     for (w, R), r in g.iterrows()])  # fmt: skip
    (OUT / f"feasibility_{run}.json").write_text(json.dumps(js, indent=1))
    return df


class Table:
    def __init__(self, js: dict):
        self.widths = np.asarray(js["widths"], float)
        self.runups = list(js["runups"])
        self.rate = {k: {} for k in ("crossed", "stayed", "at_rest")}
        self.n = {}
        for c in js["cells"]:
            for k in self.rate:
                self.rate[k][(c["width"], c["runup"])] = c[k]
            self.n[(c["width"], c["runup"])] = int(c["n"])

    @classmethod
    def load(cls, run: str) -> Table:
        return cls(json.loads((OUT / f"feasibility_{run}.json").read_text()))

    def at(self, w: float, R: float, outcome: str = "stayed") -> float:
        ys = [self.rate[outcome][(float(x), R)] for x in self.widths]
        return float(np.interp(w, self.widths, ys))

    def decide(self, w: float, outcome: str = "stayed") -> float | None:
        """Shortest run-up with rate(w + MARGIN) >= MIN_RATE, or None (refuse)."""
        for R in sorted(self.runups):
            if self.at(w + MARGIN, R, outcome) >= MIN_RATE:
                return R
        return None


def trials(run: str, it: int, procs: int, outcome: str) -> pd.DataFrame:
    sprint, amps = RUNS[run]
    leap = leap_onnx(run, it)
    tab = Table.load(run)
    widths = TABLE_W
    plan = {w: tab.decide(w, outcome) for w in widths}
    jumped = [w for w, R in plan.items() if R is not None]
    # the frontier: the widest width jumped and the next one (the first refused); with nothing
    # jumped, the narrowest width
    i = widths.index(max(jumped)) if jumped else -1
    near = [widths[j] for j in (i, i + 1) if 0 <= j < len(widths)]
    jobs, refused = [], []
    for w in widths:
        seeds = TRIAL_SEEDS + (FRONTIER_TRIALS if w in near else ())
        for s in seeds:
            if plan[w] is None:
                refused.append(dict(width=w, seed=s, jumped=False, runup=np.nan))
            else:
                jobs.append(chain.Trial(w, plan[w], sprint, leap, "walk", amps, s,
                                        label=f"{run}@{it}/planner"))  # fmt: skip
    rows = [dict(r, jumped=True) for r in _pool(jobs, procs)]
    df = pd.DataFrame(rows + refused)
    df["table_crossed_rmax"] = [max(tab.at(w, R, "crossed") for R in tab.runups)
                                for w in df["width"]]  # the best run-up's rate  # fmt: skip
    df.to_parquet(OUT / f"planner_{run}.parquet")
    return df


def report(run: str) -> None:
    tab = Table.load(run)
    print(f"== {run}: feasibility table (crossed / stayed / at rest, n), training-like sim, "
          f"start: {TABLE_START}")  # fmt: skip
    head = "R \\ w  " + " ".join(f"{w * 100:>16g}" for w in tab.widths)
    print(head)
    for R in tab.runups:
        cells = []
        for w in tab.widths:
            k = (float(w), R)
            cells.append(f"{tab.rate['crossed'][k]:.2f}/{tab.rate["stayed"][k]:.2f}/{tab.rate["at_rest"][k]:.2f}"
                         f"({tab.n[k]:>2d})")  # fmt: skip
        print(f"{R:5.1f}  " + " ".join(f"{c:>16s}" for c in cells))
    p = OUT / f"planner_{run}.parquet"
    if not p.exists():
        return
    df = pd.read_parquet(p)
    print(f"\n== {run}: planner trials (walk back to R, sprint, leap)")
    for w, g in df.groupby("width"):
        if not g["jumped"].any():
            print(f"  {w * 100:4g} cm: refused {len(g)}/{len(g)} (table crossed rate at the "
                  f"best run-up {g['table_crossed_rmax'].iloc[0]:.2f})")  # fmt: skip
            continue
        print(f"  {w * 100:4g} cm: jumped {len(g)}, R {g['runup'].iloc[0]:.1f} m, crossed "
              f"{int(g['crossed'].sum())}, stayed {int(g['stayed'].sum())}, at rest "
              f"{int(g['at_rest'].sum())}, in the pit "
              f"{int(g['fell_in_pit'].sum())}")  # fmt: skip
    j = df[df["jumped"]]
    if not len(j):
        print("  jumped nothing")
        return
    print(f"  jump and miss (not crossed): {int((~j['crossed'].astype(bool)).sum())}/{len(j)}; "
          f"refused although the table's crossed rate at R_MAX >= {MIN_RATE}: "
          f"{int(((~df['jumped']) & (df['table_crossed_rmax'] >= MIN_RATE)).sum())}"
          f"/{int((~df['jumped']).sum())}")  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("mode", choices=("table", "trials", "report"))
    ap.add_argument("--run", required=True, choices=sorted(RUNS))
    ap.add_argument("--iter", type=int)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--outcome", default="stayed", choices=("stayed", "at_rest", "crossed"))
    a = ap.parse_args()
    if a.mode == "table":
        table(a.run, a.iter, a.procs)
    elif a.mode == "trials":
        trials(a.run, a.iter, a.procs, a.outcome)
    report(a.run)


if __name__ == "__main__":
    main()
