"""Leap results: every number for the README, the chart and the films.

Sources:
  GPU  data/eval/<run>/summary.jsonl (eval_leap.py grid): crossed / landed per width, per
       checkpoint, hand-off at the switch distance from top speed ("top") and from the
       accelerating part of the sprint ("mid"); "<it>z" rows = the distance slot zeroed
  CPU  the chain (chain.py, the training-like sim) from standing at R = SELECT_R, every width,
       SELECT_SEEDS: cached in data/leap/select_<run>.parquet (computed here, --cpu)
Best checkpoint per run = the widest gap crossed in >= 2 of 3 CPU runs at R = SELECT_R; ties go
to the summed crossed count. The reference sim is replayed for the best checkpoint only.

  uv run --no-sync python -m experiments.leap.leap_results [--cpu] [--runs leap_upright_1a0 ...]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp

import pandas as pd

from ..core import chain
from ..core.paths import HERE
from . import leap_geometry as lg
from .feasibility import RUNS

OUT = HERE / "data/leap"
SELECT_R = 1.2
SELECT_SEEDS = (0, 1, 2)


def checkpoints(run: str) -> list[int]:
    d = HERE / "data/training" / run
    return sorted(int(p.stem.split("_")[1]) for p in d.glob("iter_*.onnx"))


def _one(t):
    return chain.row(chain.run(t))


def cpu_select(run: str, procs: int, iters=None, as_trained=True) -> pd.DataFrame:
    sprint, amps = RUNS[run]
    path = OUT / f"select_{run}{'' if as_trained else '_reference'}.parquet"
    old = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    done = set(old["iter"]) if len(old) else set()
    iters = [i for i in (iters or checkpoints(run)) if i not in done]
    jobs = []
    for it in iters:
        onnx = str(HERE / f"data/training/{run}/iter_{it:04d}.onnx")
        for w in lg.W_GRID:
            for s in SELECT_SEEDS:
                jobs.append(chain.Trial(w, SELECT_R, sprint, onnx, "stand", amps, s,
                                        as_trained=as_trained, label=str(it)))  # fmt: skip
    if jobs:
        with mp.get_context("fork").Pool(procs) as pool:
            rows = pool.map(_one, jobs, chunksize=1)
        new = pd.DataFrame(rows)
        new["iter"] = new["label"].astype(int)
        old = pd.concat([old, new]) if len(old) else new
        OUT.mkdir(parents=True, exist_ok=True)
        old.to_parquet(path)
    return old


def widest(df: pd.DataFrame, need: int = 2) -> float:
    c = df.groupby("width")["crossed"].sum()
    ok = [w for w, n in c.items() if n >= need]
    return max(ok) if ok else 0.0


def best_iter(sel: pd.DataFrame) -> int:
    score = {it: (widest(g), int(g["crossed"].sum())) for it, g in sel.groupby("iter")}
    return max(score, key=lambda it: (score[it], it))


def gpu(run: str) -> pd.DataFrame:
    p = HERE / "data/eval" / run / "summary.jsonl"
    if not p.exists():
        return pd.DataFrame()
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    return pd.DataFrame(rows).drop_duplicates(["label", "part", "width"], keep="last")


def baselines() -> pd.DataFrame:
    p = OUT / "step0_baselines.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def report(runs) -> dict:
    out = {}
    for run in runs:
        sel_p = OUT / f"select_{run}.parquet"
        if not sel_p.exists():
            continue
        sel = pd.read_parquet(sel_p)
        b = best_iter(sel)
        out[run] = dict(best=b, widest_cpu=widest(sel[sel["iter"] == b]))
        print(f"== {run}: best iteration {b} (widest gap crossed >= 2/3 on the CPU chain, "
              f"R = {SELECT_R} m): {widest(sel[sel['iter'] == b]) * 100:.0f} cm")  # fmt: skip
        t = sel.groupby(["iter", "width"])["crossed"].sum().unstack("width")
        t.columns = [f"{int(round(w * 100))}" for w in t.columns]
        print("CPU crossed of 3 by width (cm), per checkpoint:")
        print(t.to_string())
        r = sel[sel["iter"] == b]
        print("best, at rest of 3:", r.groupby("width")["at_rest"].sum().astype(int).tolist())
        tk = r[r["crossed"]]
        if len(tk):
            print(f"best, crossed trials: COM speed at the edge {tk['vx_edge'].median():.3f} m/s,"
                  f" vertical {tk['vz_edge'].median():.3f} m/s, rise after the edge "
                  f"{tk['rise_edge'].median() * 100:.1f} cm, reach {tk['reach'].median() * 100:.1f}"
                  " cm")  # fmt: skip
        ref_p = OUT / f"select_{run}_reference.parquet"
        if ref_p.exists():
            ref = pd.read_parquet(ref_p)
            ref = ref[ref["iter"] == b]
            print("best, reference sim crossed of 3:",
                  ref.groupby("width")["crossed"].sum().astype(int).tolist())  # fmt: skip
        g = gpu(run)
        if len(g):
            for part in ("top", "mid"):
                gp = g[g["part"] == part]
                if not len(gp):
                    continue
                piv = gp.pivot_table(index="label", columns="width", values="crossed",
                                     aggfunc="sum")  # fmt: skip
                piv.columns = [f"{int(round(w * 100))}" for w in piv.columns]
                print(f"GPU crossed of 16, hand-off at {lg.D_SWITCH} m from the '{part}' sprint:")
                print(piv.to_string())
        print()
    bl = baselines()
    if len(bl):
        bl["w_cm"] = (bl["width"] * 100).round().astype(int)
        print("== step-0 baselines (CPU, R = 1.2 m), crossed of 3:")
        print(bl.groupby(["label", "w_cm"])["crossed"].sum().unstack("w_cm").to_string())
    (OUT / "results.json").write_text(json.dumps(out, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--cpu", action="store_true", help="run the missing CPU selection trials")
    ap.add_argument("--runs", nargs="*", default=list(RUNS))
    ap.add_argument("--iters", nargs="*", type=int)
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    if a.cpu:
        for run in a.runs:
            if checkpoints(run):
                sel = cpu_select(run, a.procs, a.iters)
                cpu_select(run, a.procs, [best_iter(sel)], as_trained=False)
    report(a.runs)


if __name__ == "__main__":
    main()
