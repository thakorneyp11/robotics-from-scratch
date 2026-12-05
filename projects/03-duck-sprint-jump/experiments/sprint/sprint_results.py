"""Every sprint number, in one place: GPU evals, CPU replays, the best checkpoint per run, the
servo-limit analysis and the comparison with the existing policies.

  # run the missing GPU evals first (eval_sprint)
  uv run --no-sync python -m experiments.sprint.sprint_results --gpu
  # CPU replays (cached), aggregate, report
  uv run --no-sync python -m experiments.sprint.sprint_results
  uv run --no-sync python -m experiments.sprint.sprint_results --report

Sources, per checkpoint of each run:
  gpu         eval_sprint.py: 64 envs, one 5 s episode each, the task's play env (mjlab)
  reference   sprint_replay.py, 01's CPU BAM sim, Euler, no delays (3 seeds)
  as_trained  the same with implicitfast, solver 30/50, command delay, joint-velocity lag
Baseline: the walk every sprint warm-starts from, 01's VelStand retrain at iteration 2999,
walking at the sprint's command (0.4 m/s, its top trained speed) from the same standing start,
at each run's current limit, measured the same way: its checkpoint on the GPU (VELSTAND_PT), its
ONNX export on the CPU (sprint_replay.BASELINE_ONNX).

Best checkpoint per run: the fastest in the training-like CPU sim (BEST_SIM, median of 3
replays), which tracks the GPU eval; the reference sim (no command delay) runs every sprint as a
burst and then a fall, so its numbers are reported but do not pick. The fastest checkpoint per
sim and the training-like range from iteration PLATEAU_FROM on are reported too.
Writes data/results.parquet (one row per run x checkpoint x source, medians) and
data/results.json (best checkpoints, baselines, limits, existing-policy numbers).
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import common  # noqa: F401

import numpy as np
import pandas as pd

from ..core.paths import HERE
from . import sprint_replay as sr

DATA = HERE / "data"
EXP = HERE / "experiments"  # the moved sources, read by path
TRAIN = DATA / "training"
EVAL = DATA / "eval"
REPLAY = DATA / "replay"
OUT_PARQUET, OUT_JSON = DATA / "results.parquet", DATA / "results.json"
MICRO_RL = HERE.parent / "01-duck-brain/vendor/microduck_rl"
VPY = MICRO_RL / ".venv/bin/python"
VELSTAND_PT = MICRO_RL / "logs/rsl_rl/velstand/2026-11-20_14-09-35_velstand_rb_ws_s42/model_2999.pt"
SEEDS = (0, 1, 2)
SIMS = ("reference", "as_trained")
SOURCES = ("gpu", *SIMS)
BEST_SIM = "as_trained"
PLATEAU_FROM = 500  # iteration from which a run's speed is quoted as a range
RUNS = {  # key -> run facts; `dir` is data/training/<dir>
    "sprint_any_1a0": dict(task_id="Rfs-Sprint-Any-MicroDuck", amps=1.0, upright=False,
                           experiment="rfs_sprint_any", run_name="sprint_any_1a0_s42",
                           label="any pose · 1.0 A"),
    "sprint_upright_1a0": dict(task_id="Rfs-Sprint-Upright-MicroDuck", amps=1.0, upright=True,
                               experiment="rfs_sprint_upright", run_name="sprint_upright_1a0_s42",
                               label="upright · 1.0 A"),
    "sprint_any_1a75": dict(task_id="Rfs-Sprint-Any-1A75-MicroDuck", amps=1.75, upright=False,
                            experiment="rfs_sprint_any_1a75", run_name="sprint_any_1a75_s42",
                            label="any pose · 1.75 A"),
    "sprint_any_1a0_pilot": dict(task_id="Rfs-Sprint-Any-MicroDuck", amps=1.0, upright=False,
                                 experiment="rfs_sprint_any", run_name="sprint_any_1a0_pilot",
                                 label="pilot · any pose · 1.0 A", history=True),
}  # fmt: skip
METRICS = ("top_speed", "t_top90", "d_top90", "mean_speed", "dist", "upright_frac",
           "airborne_frac", "feet_off_frac", "tilt_med", "trunk_z_med", "lateral_end",
           "yaw_end")  # fmt: skip


def run_dir(key: str) -> Path:
    return TRAIN / key


def iters(key: str) -> list[int]:
    d = run_dir(key)
    if not (d / "exports.jsonl").exists():
        return []
    lines = (d / "exports.jsonl").read_text().split("\n")
    return sorted(json.loads(ln)["iteration"] for ln in lines if ln)


def onnx(key: str, it: int) -> str:
    return str(run_dir(key) / f"iter_{it:04d}.onnx")


def log_dir(key: str) -> Path | None:
    r = RUNS[key]
    runs = sorted((MICRO_RL / "logs/rsl_rl" / r["experiment"]).glob(f"*_{r['run_name']}"))
    return runs[-1] if runs else None


# --- GPU -------------------------------------------------------------------------------------
def gpu_done(key: str) -> set[str]:
    f = EVAL / key / "summary.jsonl"
    if not f.exists():
        return set()
    return {json.loads(ln)["label"] for ln in f.read_text().split("\n") if ln}


def gpu_command(key: str) -> list[str] | None:
    have = gpu_done(key)
    todo = [it for it in iters(key) if str(it) not in have]
    base = [] if "velstand" in have or RUNS[key].get("history") else [f"velstand={VELSTAND_PT}"]
    if not todo and not base:
        return None
    cmd = ["systemd-run", "--user", f"--unit=duck-eval-{key}", "--collect",
           "--property=MemoryMax=8G", "--wait", "--pipe", f"--working-directory={MICRO_RL}",
           str(VPY), str(EXP / "sprint/eval_sprint.py"), "--task", RUNS[key]["task_id"],
           "--run", str(log_dir(key)), "--envs", "64", "--out", str(EVAL / key)]  # fmt: skip
    if todo:
        cmd += ["--iters", *map(str, todo)]
    if base:
        cmd += ["--ckpt", *base]
    return cmd


def gpu_rows(key: str) -> pd.DataFrame:
    f = EVAL / key / "summary.jsonl"
    if not f.exists():
        return pd.DataFrame()
    df = pd.read_json(f, lines=True)
    df = df.drop_duplicates(["label", "env"], keep="last")
    df["source"] = "gpu"
    return df


# --- CPU -------------------------------------------------------------------------------------
def _replay(job) -> dict:
    key, it, amps, seed, sim = job
    path = onnx(key, it) if key != "velstand" else None
    r = sr.row(sr.run(sr.Spec(path, amps, seed, sim == "as_trained")))
    return dict(run=key, iter=it, source=sim, **{k: v for k, v in r.items() if k != "onnx"})


def cpu_rows(key: str, amps: float, workers: int = 6) -> pd.DataFrame:
    """Every checkpoint (or the velstand baseline at `amps`), cached in data/replay/."""
    REPLAY.mkdir(parents=True, exist_ok=True)
    cache = REPLAY / (f"velstand_{amps:g}A.parquet" if key == "velstand" else f"{key}.parquet")
    old = pd.read_parquet(cache) if cache.exists() else pd.DataFrame()
    its = [-1] if key == "velstand" else iters(key)
    have = set(zip(old["iter"], old["source"], old["seed"], strict=True)) if len(old) else set()
    jobs = [(key, it, amps, s, sim) for it in its for sim in SIMS for s in SEEDS
            if (it, sim, s) not in have]  # fmt: skip
    if jobs:
        with ProcessPoolExecutor(workers) as ex:
            new = pd.DataFrame(list(ex.map(_replay, jobs)))
        old = pd.concat([old, new], ignore_index=True) if len(old) else new
        old.to_parquet(cache)
    return old


# --- aggregate -------------------------------------------------------------------------------
def summarise(df: pd.DataFrame) -> dict:
    out = {f"{m}": float(df[m].median()) for m in METRICS if m in df}
    out |= {"top_speed_q25": float(df.top_speed.quantile(0.25)),
            "top_speed_q75": float(df.top_speed.quantile(0.75)),
            "top_speed_max": float(df.top_speed.max()), "n": int(len(df)),
            "survived": int(df.survived.sum())}  # fmt: skip
    for k in ("current_peak_A", "at_limit_frac", "qd_peak", "tau_peak"):
        if k in df:
            out[k] = float(df[k].median())
    return out


def build(workers: int = 6) -> tuple[pd.DataFrame, dict]:
    rows, summary = [], {"runs": {}, "baseline": {}}
    for key, r in RUNS.items():
        if not iters(key):
            continue
        g, c = gpu_rows(key), cpu_rows(key, r["amps"], workers)
        for it in iters(key):
            for src in SOURCES:
                if src == "gpu":
                    sel = g[g.label.astype(str) == str(it)] if len(g) else g
                else:
                    sel = c[(c["iter"] == it) & (c.source == src)]
                if len(sel):
                    rows.append(dict(run=key, iter=it, source=src, **summarise(sel)))
        # best = the fastest checkpoint in the training-like CPU sim (BEST_SIM), the one that
        # tracks the GPU; the reference sim runs every sprint as a burst followed by a fall
        per_sim = c[c["iter"] >= 0].groupby(["iter", "source"]).top_speed.median().unstack()
        best = int(per_sim[BEST_SIM].idxmax())
        fastest = {sim: int(per_sim[sim].idxmax()) for sim in SIMS}
        late = per_sim[BEST_SIM][per_sim.index >= PLATEAU_FROM]
        summary["runs"][key] = dict(
            r, best_iter=best, last_iter=iters(key)[-1],
            fastest_iter=fastest,
            fastest_top={sim: float(per_sim[sim].max()) for sim in SIMS},
            plateau=[float(late.min()), float(late.max())] if len(late) else None,
            robust_iter=int(per_sim.min(axis=1).idxmax()),
        )  # fmt: skip
        if len(g) and (g.label == "velstand").any():
            summary["baseline"].setdefault(f"{r['amps']:g}A", {})["gpu"] = summarise(
                g[g.label == "velstand"]
            )
    for amps in sorted({r["amps"] for r in RUNS.values()}):
        c = cpu_rows("velstand", amps, workers)
        b = summary["baseline"].setdefault(f"{amps:g}A", {})
        for src in SIMS:
            b[src] = summarise(c[c.source == src])
    df = pd.DataFrame(rows)
    summary["limits"] = limits_summary(summary)
    summary["existing"] = existing_summary()
    return df, summary


def limits_summary(summary: dict) -> dict:
    """limits.analyse for each run's best checkpoint and for the baseline, seed 0, both sims."""
    from ..core import limits

    out = {"motor": limits.motor()}
    for key, r in summary["runs"].items():
        if RUNS[key].get("history"):
            continue
        for sim in SIMS:
            o = sr.run(sr.Spec(onnx(key, r["best_iter"]), r["amps"], 0, sim == "as_trained"))
            out[f"{key}/{sim}"] = dict(top_speed=o["summary"]["top_speed"],
                                       joints=limits.analyse(o, r["amps"]))  # fmt: skip
    for amps in sorted({r["amps"] for r in RUNS.values()}):
        for sim in SIMS:
            o = sr.run(sr.Spec(None, amps, 0, sim == "as_trained"))
            out[f"velstand_{amps:g}A/{sim}"] = dict(top_speed=o["summary"]["top_speed"],
                                                    joints=limits.analyse(o, amps))  # fmt: skip
    return out


def existing_summary() -> dict:
    """sprint.py's sweep of the existing walk policies (data/sprint.parquet): at each current,
    the fastest command that did not fall in any seed, per sim setting."""
    f = DATA / "sprint.parquet"
    if not f.exists():
        return {}
    df = pd.read_parquet(f)
    tab = df.groupby(["mode", "max_current", "policy", "vx_cmd"]).agg(
        top=("top_fwd", "median"), fell=("fell", "sum"), t90=("t90", "median"),
        d90=("d90", "median"), heading=("heading_deg", lambda h: float(np.median(np.abs(h))))
    ).reset_index()  # fmt: skip
    out = {}
    for (mode, amps), g in tab[tab.fell == 0].groupby(["mode", "max_current"]):
        b = g.loc[g.top.idxmax()]
        out[f"{mode}/{amps:g}A"] = {k: (v.item() if hasattr(v, "item") else v)
                                    for k, v in b.to_dict().items()}  # fmt: skip
    return out


# --- report ----------------------------------------------------------------------------------
def report(df: pd.DataFrame, s: dict) -> None:
    pd.set_option("display.width", 220, "display.max_rows", 300)
    # no "survived" column: a CPU replay never terminates, so only upright_frac / tilt_max show
    # a fall there (the GPU's own termination is in eval_sprint's summary.jsonl)
    cols = ["top_speed", "top_speed_q25", "top_speed_q75", "t_top90", "d_top90", "mean_speed",
            "upright_frac", "airborne_frac", "tilt_med", "trunk_z_med", "lateral_end",
            "yaw_end", "n"]  # fmt: skip
    for key, r in s["runs"].items():
        pl = r.get("plateau")
        print(f"\n== {key} ({r['label']}): best iter {r['best_iter']} (fastest in {BEST_SIM})"
              + (f"; {BEST_SIM} from iteration {PLATEAU_FROM}: {pl[0]:.3f}-{pl[1]:.3f} m/s"
                 if pl else ""))  # fmt: skip
        for sim in SIMS:
            print(f"   fastest in {sim}: iter {r['fastest_iter'][sim]}, "
                  f"{r['fastest_top'][sim]:.3f} m/s")  # fmt: skip
        t = df[df.run == key].pivot_table(index="iter", columns="source", values="top_speed")
        print(t.round(3).to_string())
        b = df[(df.run == key) & (df["iter"] == r["best_iter"])].set_index("source")[cols]
        print(b.round(3).to_string())
    print("\n== baseline: the warm start (01 VelStand retrain, it 2999) walking at 0.4 m/s")
    for amps, b in s["baseline"].items():
        for src, v in b.items():
            print(f"  {amps} {src:10s} top {v['top_speed']:.3f} (IQR {v['top_speed_q25']:.3f}-"
                  f"{v['top_speed_q75']:.3f})  t90 {v['t_top90']:.2f} s  d90 {v['d_top90']:.2f} m"
                  f"  upright {v['upright_frac']:.2f}  air {v['airborne_frac']:.3f}")  # fmt: skip
    print("\n== existing policies, fastest no-fall command (sprint.py)")
    for k, v in s["existing"].items():
        print(f"  {k:18s} {v['policy']} @ {v['vx_cmd']}: top {v['top']:.3f}  heading "
              f"{v['heading']:.0f} deg")  # fmt: skip
    m = s["limits"]["motor"]
    print(f"\n== servo limits (XL330 bam M6: kt {m['kt']:.3f} N m/A, R {m['R']:.2f} ohm, "
          f"no-load {m['no_load']:.1f} rad/s at {m['V']} V)")  # fmt: skip
    for k, v in s["limits"].items():
        if k == "motor":
            continue
        top = sorted(v["joints"], key=lambda j: -j["at_envelope"])[:4]
        print(f"  {k:32s} top {v['top_speed']:.3f}: " + ", ".join(
            f"{j['joint']} {j['at_envelope']:.0%} at envelope, peak {j['peak_speed']:.1f} rad/s"
            for j in top))  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--gpu", action="store_true", help="run the missing GPU evals first")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.gpu:
        for key in RUNS:
            cmd = gpu_command(key) if iters(key) else None
            if cmd:
                print(shlex.join(cmd[:4]), "...", key, flush=True)
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    if not a.report:
        df, s = build(a.workers)
        df.to_parquet(OUT_PARQUET)
        OUT_JSON.write_text(json.dumps(s, indent=1, default=float))
    report(pd.read_parquet(OUT_PARQUET), json.loads(OUT_JSON.read_text()))


if __name__ == "__main__":
    main()
