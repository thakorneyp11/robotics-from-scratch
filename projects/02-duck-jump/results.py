"""Collect every measurement of 02 into data/results.parquet / data/results.json.

  uv run --no-sync python results.py               # what is there now (stand-ins if needed)
  uv run --no-sync python results.py --gpu         # first run the missing GPU evals
  uv run --no-sync python results.py --gpu-cmds    # print them instead

Per task x current limit (the six SLOTS) the FINAL run is used once its last checkpoint is
exported (data/training/<task>/exports.jsonl); until then the first available stand-in, and
every row says which (`role`: final / stand_in / history). JumpHigh v1 (the reward that learned
to dive) is always included as `history`.

For every exported checkpoint of each run:
  gpu   eval_jumps.py / eval_gap.py logs (data/eval/<run>/), summarised again here with
        replay.summarise_episode (adds the take-off-referenced COM rise and the one-foot hold;
        rows deduplicated on (iter, env): both eval scripts append)
  cpu   replay.py in 01's CPU BAM sim at the same current limit, seeds 0-2, two sim settings:
        "reference" (infer_policy.py's loop + the backlash robot) and "as_trained"
        (implicitfast, BAM command delay 3-6 steps, joint_vel one step late); cached in
        data/replay/<run>.parquet
Plus the step-0 open-loop ceilings (data/ceiling.parquet, report.py's loader), the gap
feasibility table and gap_trial.py's v0 (true gap) vs v1 (estimated) closed-loop trials when a
gap ONNX exists.

Gap feasibility table: from the final gap run only, `data/gap_feasibility.json` (1.0 A, what
gap_trial.default_table() picks up) and `data/gap_feasibility_1a75.json`, in
gap_perception.FeasibilityTable's format. A stand-in gap policy writes
`data/gap_feasibility_standin.json` with "placeholder": true instead, so no smoke checkpoint
ever becomes the planner's default table.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing
import shlex
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
TRAINING = DATA / "training"
EVAL = DATA / "eval"
REPLAY = DATA / "replay"
OUT_PARQUET = DATA / "results.parquet"
OUT_EPISODES = DATA / "results_episodes.parquet"
OUT_JSON = DATA / "results.json"
GAP_TABLE = {1.0: DATA / "gap_feasibility.json", 1.75: DATA / "gap_feasibility_1a75.json"}
GAP_TABLE_STANDIN = DATA / "gap_feasibility_standin.json"
MICRO_RL = HERE.parent / "01-duck-brain/vendor/microduck_rl"
VENDOR_PY = MICRO_RL / ".venv/bin/python"
DT = 0.02  # control step (50 Hz), GPU and CPU
EVAL_ENVS = 64
GAP_REPS = 3  # eval_gap: 7 widths x 3 distances x 3 = 63 envs (the 64-env cap)
SEEDS = (0, 1, 2)
SIM_MODES = ("reference", "as_trained")
CPU_WORKERS = 3
JUMPED_MS = 40.0
MIN_SURVIVAL = 0.5  # a checkpoint qualifies as "best" only if >= half its episodes survive
GAP_MIN_SUCCESS = 0.8  # PlannerConfig.min_success
CPU_GAP_WIDTHS = (0.05, 0.10, 0.15, 0.20)
CPU_GAP_D = 0.025  # toe -> edge at spawn, inside gap_geometry.D_RANGE (0.5-4 cm)
TRIAL_WIDTHS = (0.05, 0.10, 0.15, 0.20, 0.30)
TRIAL_SEEDS = (0, 1)
TRIAL_D = 0.025  # planner stop target = PlannerConfig.d_target, inside D_RANGE

TASK_IDS = {
    ("jump_high", 1.0): "Rfs-JumpHigh-Flat-Backlash-MicroDuck",
    ("jump_high", 1.75): "Rfs-JumpHigh-Flat-Backlash-1A75-MicroDuck",
    ("onefoot", 1.0): "Rfs-JumpOneFoot-Backlash-MicroDuck",
    ("onefoot", 1.75): "Rfs-JumpOneFoot-Backlash-1A75-MicroDuck",
    ("onefoot_stand", 1.0): "Rfs-OneFoot-Stand-Backlash-MicroDuck",
    ("onefoot_stand", 1.75): "Rfs-OneFoot-Stand-Backlash-1A75-MicroDuck",
    ("gap", 1.0): "Rfs-JumpGap-Backlash-MicroDuck",
    ("gap", 1.75): "Rfs-JumpGap-Backlash-1A75-MicroDuck",
}
TITLES = {"jump_high": "high jump", "onefoot": "jump onto one foot",
          "onefoot_stand": "stand on one foot (stage A)", "gap": "gap jump"}  # fmt: skip


@dataclass
class Slot:
    task: str
    amps: float
    final: str  # data/training/<final>/ (train_jumps.TASKS key)
    last_iter: int  # the final run's last checkpoint (train_jumps.TASKS iterations - 1)
    standins: tuple[str, ...] = ()


SLOTS = (
    Slot("jump_high", 1.0, "jump_high_1a0", 1999, ("jump_high_v2_1a0_pilot",)),
    Slot("jump_high", 1.75, "jump_high_1a75", 1999),
    # 1.0 A: stage B v2 (height pay capped at 3 cm), stopped at iteration 649 by a machine
    # reboot (checkpoints 0-600); v1 is history. 1.75 A: v1 only (v2 1.0 A held no better, so
    # it was not repeated at 1.75 A).
    Slot("onefoot", 1.0, "jump_onefoot_v2_1a0", 600),
    Slot("onefoot", 1.75, "jump_onefoot_1a75", 1499),
    Slot("onefoot_stand", 1.0, "onefoot_stand_1a0", 999),
    Slot("onefoot_stand", 1.75, "onefoot_stand_1a75", 999),
    # gap v2 (constant action_rate weight, entropy 0.002; jump_gap_env_cfg.py). v1 runs
    # (data/training/jump_gap_1a0, jump_gap_1a75) collapsed and stay on disk as the record.
    Slot("gap", 1.0, "jump_gap_v2_1a0_s42", 1499),
    Slot("gap", 1.75, "jump_gap_v2_1a75_s42", 1499),
)
# always reported: the v1 reward's run (it learned to dive), data/training/jump_high/
HISTORY = (
    ("jump_high", 1.0, "jump_high", "v1 reward"),
    ("onefoot", 1.0, "jump_onefoot_1a0", "stage B v1 (uncapped height pay)"),
)
EVAL_TAG = {"jump_high": "jump_high_v1"}  # export dir -> data/eval/<tag> (older names)


@dataclass
class Run:
    name: str  # export dir under data/training/
    task: str
    amps: float
    role: str  # final / stand_in / history
    note: str = ""
    iters: list[int] = field(default_factory=list)
    onnx: dict[int, Path] = field(default_factory=dict)
    run_dir: Path | None = None

    @property
    def task_id(self) -> str:
        return TASK_IDS[(self.task, self.amps)]

    @property
    def eval_dir(self) -> Path:
        return EVAL / EVAL_TAG.get(self.name, self.name)

    @property
    def key(self) -> str:
        return f"{self.task}@{self.amps:.2f}A"


def load_run(name: str, task: str, amps: float, role: str, note: str = "") -> Run | None:
    d = TRAINING / name
    ex = d / "exports.jsonl"
    if not ex.exists():
        return None
    r = Run(name, task, amps, role, note)
    for line in ex.read_text().splitlines():
        row = json.loads(line)
        onnx = d / row["onnx"]
        if onnx.exists():
            r.onnx[int(row["iteration"])] = onnx
            r.run_dir = Path(row["checkpoint"]).parent
    r.iters = sorted(r.onnx)
    return r if r.iters else None


def discover() -> list[Run]:
    runs = []
    for s in SLOTS:
        r = load_run(s.final, s.task, s.amps, "final")
        if r is not None and s.last_iter in r.iters:
            runs.append(r)
            continue
        for name in s.standins:
            r = load_run(name, s.task, s.amps, "stand_in", f"stand-in for {s.final}")
            if r is not None:
                runs.append(r)
                break
    for name_task, amps, name, note in ((h[0], h[1], h[2], h[3]) for h in HISTORY):
        r = load_run(name, name_task, amps, "history", note)
        if r is not None:
            runs.append(r)
    return runs


# --- GPU evals ------------------------------------------------------------------------------
def _dedupe(rows: list[dict]) -> list[dict]:
    keep = {}
    for r in rows:
        keep[(r["iter"], r["env"], r.get("blind", False))] = r  # the latest append wins
    return list(keep.values())


def gpu_rows(run: Run) -> list[dict]:
    p = run.eval_dir / "summary.jsonl"
    if not p.exists():
        return []
    return _dedupe([json.loads(x) for x in p.read_text().splitlines() if x.strip()])


def missing_gpu(run: Run) -> list[int]:
    have = {r["iter"] for r in gpu_rows(run) if not r.get("blind", False)}
    return [i for i in run.iters if i not in have]


def gpu_command(run: Run, iters: list[int]) -> list[str]:
    unit = f"rfs-eval-{run.name.replace('_', '-')}"
    pre = ["systemd-run", "--user", "--unit", unit, "--collect", "-p", "MemoryMax=8G", "--same-dir",
           "--wait", "--pipe", str(VENDOR_PY)]  # fmt: skip
    if run.task == "gap":
        return [*pre, str(HERE / "eval_gap.py"), "--task", run.task_id, "--run",
                str(run.run_dir), "--iters", *map(str, iters), "--reps", str(GAP_REPS),
                "--out", str(run.eval_dir)]  # fmt: skip
    return [
        *pre,
        str(HERE / "eval_jumps.py"),
        "--task",
        run.task_id,
        "--run",
        str(run.run_dir),
        "--iters",
        *map(str, iters),
        "--envs",
        str(EVAL_ENVS),
        "--out",
        str(run.eval_dir),
    ]


def gpu_episodes(run: Run) -> pd.DataFrame:
    """One row per GPU episode. Jump tasks: re-summarised from the per-step npz logs."""
    import replay as rp

    rows = gpu_rows(run)
    if not rows:
        return pd.DataFrame()
    if run.task == "gap":
        df = pd.DataFrame([r for r in rows if not r.get("blind", False)])
        df["success"] = df.outcome == "success"
        return df.assign(source="gpu", run=run.name)
    out = []
    for it in sorted({r["iter"] for r in rows}):
        npz = run.eval_dir / f"{it:04d}.npz"
        if not npz.exists():
            continue
        z = np.load(npz)
        T, n = z["alive"].shape
        for e in range(n):
            last = int(z["alive"][:, e].sum())
            s = rp.summarise_episode(z["com_z"][:, e], z["trunk_z"][:, e], z["foot_z"][:, e],
                                     z["airborne"][:, e], z["tilt"][:, e], z["qd"][:, e], last,
                                     T, DT, feet=z["feet"][:, e],
                                     support_left=bool(z["support_left"][0, e])
                                     if "support_left" in z else None)  # fmt: skip
            out.append(dict(iter=it, env=e, **s))
    return pd.DataFrame(out).assign(source="gpu", run=run.name)


# --- CPU replays ----------------------------------------------------------------------------
def _replay_job(args: tuple) -> dict:
    import replay as rp

    spec_kw, extra = args
    out = rp.run(rp.ReplaySpec(**spec_kw))
    row = {**rp.row(out), **extra}
    del out
    gc.collect()
    return row


def cpu_specs(run: Run, iters: list[int]) -> list[tuple]:
    jobs = []
    for it in iters:
        for mode in SIM_MODES:
            for seed in SEEDS:
                base = dict(onnx=str(run.onnx[it]), task=run.task, max_current=run.amps,
                            seed=seed, backlash=True, as_trained=mode == "as_trained")  # fmt: skip
                extra = dict(iter=it, sim=mode, run=run.name)
                if run.task in ("onefoot", "onefoot_stand"):
                    foot = 1.0 if seed % 2 == 0 else -1.0
                    jobs.append((dict(base, foot=foot), extra))
                elif run.task == "gap":
                    for w in CPU_GAP_WIDTHS:
                        jobs.append((dict(base, width=w, d=CPU_GAP_D), extra))
                else:
                    jobs.append((base, extra))
    return jobs


def cpu_episodes(run: Run, iters: list[int], workers: int) -> pd.DataFrame:
    REPLAY.mkdir(parents=True, exist_ok=True)
    cache = REPLAY / f"{run.name}.parquet"
    old = pd.read_parquet(cache) if cache.exists() else pd.DataFrame()
    jobs = cpu_specs(run, iters)

    def key(spec, extra):
        return (Path(spec["onnx"]).name, extra["sim"], spec["seed"], spec.get("width", 0.10),
                spec.get("foot", 1.0))  # fmt: skip

    have = set()
    if len(old):
        # no spawn distance in the key: after changing CPU_GAP_D, delete the gap runs' caches
        have = {(Path(o).name, s, sd, w, f) for o, s, sd, w, f in
                zip(old.onnx, old.sim, old.seed, old.width, old.foot, strict=True)}  # fmt: skip
    todo = [j for j in jobs if key(*j) not in have]
    rows = []
    if todo:
        print(f"  cpu replays for {run.name}: {len(todo)} to run", flush=True)
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            rows = list(ex.map(_replay_job, todo))
    df = pd.concat([old, pd.DataFrame(rows)], ignore_index=True) if rows else old
    if rows:
        df.to_parquet(cache)
    if not len(df):
        return df
    df = df[df.onnx.map(lambda p: Path(p).name).isin({run.onnx[i].name for i in iters})]
    return df.assign(source="cpu", run=run.name)


# --- aggregation ----------------------------------------------------------------------------
def _med(x) -> float:
    x = np.asarray(x, float)
    return float(np.median(x)) if x.size else math.nan


def _max(x) -> float:
    x = np.asarray(x, float)
    return float(np.max(x)) if x.size else math.nan


def aggregate(ep: pd.DataFrame, run: Run, source: str, sim: str = "") -> list[dict]:
    rows = []
    for it, g in ep.groupby("iter"):
        base = dict(run=run.name, task=run.task, amps=run.amps, role=run.role, note=run.note,
                    iter=int(it), source=source, sim=sim, n=len(g))  # fmt: skip
        if run.task == "gap" and source == "gpu":
            by_w = g.groupby("width_cm").success.mean()
            base.update(success=float(g.success.mean()),
                        success_w_gt0=float(g[g.width_cm > 0].success.mean()),
                        pit=float((g.outcome == "pit").mean()),
                        refusal=float((g.outcome == "refusal").mean()),
                        widest_ok_cm=float(by_w[by_w >= GAP_MIN_SUCCESS].index.max())
                        if (by_w >= GAP_MIN_SUCCESS).any() else math.nan,
                        com_travel_med_cm=_med(g.com_travel_cm),
                        success_by_width=json.dumps({f"{k:g}": float(v) for k, v in
                                                     by_w.items()}))  # fmt: skip
            rows.append(base)
            continue
        surv = g[g.survived]
        jumpers = g[g.flight_ms >= JUMPED_MS]
        sj = surv[surv.flight_ms >= JUMPED_MS]
        base.update(
            survived=float(g.survived.mean()),
            jumped=float((g.flight_ms >= JUMPED_MS).mean()),
            com_rise_med_cm=_med(g.com_rise_cm), com_rise_max_cm=_max(g.com_rise_cm),
            com_rise_surv_max_cm=_max(surv.com_rise_cm),
            rise_to_med_cm=_med(jumpers.com_rise_to_cm), rise_to_max_cm=_max(g.com_rise_to_cm),
            rise_to_surv_med_cm=_med(sj.com_rise_to_cm),
            rise_to_surv_max_cm=_max(sj.com_rise_to_cm),
            flight_med_ms=_med(g.flight_ms), flight_max_ms=_max(g.flight_ms),
            flight_surv_max_ms=_max(surv.flight_ms),
            foot_clear_max_cm=_max(g.foot_clear_cm), end_tilt_med_deg=_med(g.end_tilt_deg),
            jumpers_end_tilt_med_deg=_med(jumpers.end_tilt_deg), max_qd=_max(g.max_qd),
            onefoot_med_s=_med(g.onefoot_s), onefoot_max_s=_max(g.onefoot_s),
            onefoot_surv_med_s=_med(surv.onefoot_s),
        )  # fmt: skip
        if "com_rise_200hz_cm" in g:  # CPU replays: physics-rate take-off rise (ceiling's)
            sj2 = surv[surv.flight_200hz_ms >= JUMPED_MS]
            base.update(rise200_med_cm=_med(g[g.flight_200hz_ms >= JUMPED_MS].com_rise_200hz_cm),
                        rise200_surv_med_cm=_med(sj2.com_rise_200hz_cm),
                        rise200_surv_max_cm=_max(sj2.com_rise_200hz_cm))  # fmt: skip
        if "current_peak_A" in g:
            base["current_peak_A"] = _max(g.current_peak_A)
        if run.task == "gap" and "outcome" in g:  # cpu gap replays
            base.update(success=float((g.outcome == "success").mean()),
                        pit=float((g.outcome == "pit").mean()),
                        refusal=float((g.outcome == "refusal").mean()),
                        outcomes=json.dumps(g.outcome.value_counts().to_dict()))  # fmt: skip
        rows.append(base)
    return rows


def pick_best(rows: list[dict], run: Run) -> dict | None:
    """The run's best checkpoint by its GPU eval: jump_high = highest median take-off COM rise
    of the surviving jumpers among checkpoints with >= MIN_SURVIVAL survival; onefoot = longest
    median one-foot hold of the survivors (same gate); gap = highest success over gaps > 0."""
    g = [r for r in rows if r["run"] == run.name and r["source"] == "gpu"]
    if not g:
        return None
    if run.task == "gap":
        return max(g, key=lambda r: (np.nan_to_num(r["success_w_gt0"]), r["iter"]))
    ok = [r for r in g if r["survived"] >= MIN_SURVIVAL]
    if not ok:
        return None
    k = "rise_to_surv_med_cm" if run.task == "jump_high" else "onefoot_surv_med_s"
    return max(ok, key=lambda r: (np.nan_to_num(r[k], nan=-1.0), r["iter"]))


# --- ceilings, gap table, gap trials --------------------------------------------------------
def ceilings() -> dict:
    import report

    if not report.OUT.exists():
        return {}
    df = pd.read_parquet(report.OUT)
    best = df[df.kind == "best"]
    out = {}
    for _, r in best.iterrows():
        out[f"{r.objective}@{r.limit_key}"] = dict(
            objective=r.objective, limit=r.limit_key, com_rise_cm=100 * float(r.com_rise),
            flight_ms=1000 * float(r.flight_time), dist_trunk_cm=100 * float(r.dist_trunk),
            apex_gain_cm=100 * float(r.apex_gain), upright=bool(r.upright),
            peak_current_A=float(r.peak_current),
        )  # fmt: skip
    return out


def gap_table(run: Run, best: dict) -> dict | None:
    by_w = json.loads(best["success_by_width"])
    widths = sorted(float(k) for k in by_w)
    table = {
        "placeholder": run.role != "final",
        "widths_m": [w / 100 for w in widths],
        "success_rate": [by_w[f"{w:g}"] for w in widths],
        "source": (f"eval_gap.py, {run.task_id}, {run.name} iteration {best['iter']} "
                   f"({best['n']} GPU episodes, {GAP_REPS} per width x distance), results.py"),
        "max_current": run.amps,
    }  # fmt: skip
    if run.role != "final":
        table["note"] = (
            "STAND-IN, NOT THE FINAL GAP POLICY: measured on a stand-in checkpoint "
            "so the pipeline runs end to end. Never quote these rates."
        )
        path = GAP_TABLE_STANDIN
    else:
        path = GAP_TABLE[run.amps]
    path.write_text(json.dumps(table, indent=2) + "\n")
    return {**table, "path": str(path.relative_to(HERE))}


def gap_trials(run: Run, best: dict, table: Path, workers: int) -> dict:
    """gap_trial.py v0 (true w, d) vs v1 (estimated), with the gap ONNX, backlash robot."""
    import gap_trial as gt

    onnx = str(run.onnx[best["iter"]])
    out = {}
    for mode in ("v0", "v1"):
        tag = f"results_{mode}_{run.name}"
        cache = gt.OUT / tag / "summary.parquet"
        meta = gt.OUT / tag / "results_meta.json"
        want = dict(onnx=onnx, table=str(table), amps=run.amps, d_target=TRIAL_D)
        if cache.exists() and meta.exists() and json.loads(meta.read_text()) == want:
            df = pd.read_parquet(cache)
        else:
            specs = [gt.TrialSpec(w, TRIAL_D, s, mode=mode, max_current=run.amps, gap_onnx=onnx,
                                  table=str(table), backlash=True, tag=tag)
                     for w in TRIAL_WIDTHS for s in TRIAL_SEEDS]  # fmt: skip
            df = gt.run_batch(specs, min(workers, 2), tag)
            meta.write_text(json.dumps(want))
        out[mode] = dict(
            tag=tag, n=len(df), outcomes=df.outcome.value_counts().to_dict(),
            crossed=int((df.outcome == "crossed").sum()),
            jumped=int((df.decision == "jump").sum()),
            refused=int((df.decision == "refuse").sum()),
            by_width={f"{w:.2f}": g.outcome.value_counts().to_dict()
                      for w, g in df.groupby("width")},
            abs_err_d_med_cm=100 * float(np.nanmedian(np.abs(df.err_d))),
            abs_err_w_med_cm=100 * float(np.nanmedian(np.abs(df.err_w))),
        )  # fmt: skip
    return out


# --- main -----------------------------------------------------------------------------------
def collect(workers: int = CPU_WORKERS, trials: bool = True) -> dict:
    runs = discover()
    rows, episodes = [], []
    summary = {"runs": [], "best": {}, "missing_gpu": {}, "gap_tables": {}, "gap_trials": {}}
    for run in runs:
        print(f"{run.key:16s} {run.role:8s} {run.name} ({len(run.iters)} checkpoints)", flush=True)
        miss = missing_gpu(run)
        if miss:
            summary["missing_gpu"][run.name] = miss
        gep = gpu_episodes(run)
        if len(gep):
            episodes.append(gep)
            rows += aggregate(gep, run, "gpu")
        # CPU replays: every checkpoint for the jump tasks; best + last for the gap (4 widths)
        best_gpu = pick_best(rows, run)
        iters = run.iters
        if run.task == "gap":
            iters = sorted({run.iters[-1]} | ({best_gpu["iter"]} if best_gpu else set()))
        cep = cpu_episodes(run, iters, workers)
        if len(cep):
            episodes.append(cep)
            for sim in SIM_MODES:
                rows += aggregate(cep[cep.sim == sim], run, "cpu", sim)
        best = pick_best(rows, run)
        info = dict(name=run.name, task=run.task, amps=run.amps, role=run.role, note=run.note,
                    task_id=run.task_id, iters=run.iters,
                    run_dir=str(run.run_dir) if run.run_dir else None,
                    best_iter=best["iter"] if best else None)  # fmt: skip
        summary["runs"].append(info)
        if best is not None and run.role != "history":
            summary["best"][run.key] = dict(run=run.name, role=run.role, iter=best["iter"])
            if run.task == "gap":
                tab = gap_table(run, best)
                summary["gap_tables"][run.key] = tab  # keyed per current limit
                if trials:
                    summary["gap_trials"][run.key] = gap_trials(run, best, HERE / tab["path"],
                                                                workers)  # fmt: skip
    summary["ceiling"] = ceilings()
    summary["stand_in"] = any(r.role == "stand_in" for r in runs) or len(
        [r for r in runs if r.role == "final"]) < len(SLOTS)  # fmt: skip
    summary["pending_slots"] = [f"{s.task}@{s.amps:.2f}A" for s in SLOTS
                                if not any(r.role == "final" and r.task == s.task
                                           and r.amps == s.amps for r in runs)]  # fmt: skip
    df = pd.DataFrame(rows)
    df.to_parquet(OUT_PARQUET)
    if episodes:
        pd.concat(episodes, ignore_index=True).to_parquet(OUT_EPISODES)
    summary["rows"] = json.loads(df.to_json(orient="records"))
    OUT_JSON.write_text(json.dumps(summary, indent=1, default=float) + "\n")
    print(f"wrote {OUT_PARQUET.relative_to(HERE)} ({len(df)} rows), "
          f"{OUT_JSON.relative_to(HERE)}", flush=True)  # fmt: skip
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--gpu", action="store_true", help="run the missing GPU evals first")
    ap.add_argument("--gpu-cmds", action="store_true", help="print the missing GPU evals")
    ap.add_argument("--workers", type=int, default=CPU_WORKERS)
    ap.add_argument("--no-trials", action="store_true", help="skip gap_trial v0/v1")
    a = ap.parse_args()
    runs = discover()
    if a.gpu or a.gpu_cmds:
        for run in runs:
            miss = missing_gpu(run)
            if not miss or run.run_dir is None:
                continue
            cmd = gpu_command(run, miss)
            print(shlex.join(cmd), flush=True)
            if a.gpu:
                subprocess.run(cmd, check=True, cwd=MICRO_RL)
        if a.gpu_cmds:
            return
    collect(a.workers, trials=not a.no_trials)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
