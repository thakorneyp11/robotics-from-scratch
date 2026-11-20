"""Print every number the README quotes. Nothing is recomputed.

Part 1, step 0: every number ceiling.py measured (data/ceiling.parquet).
Part 2, RL: every number results.py collected (data/results.json): per run and checkpoint the
GPU eval (eval_jumps.py / eval_gap.py) and the CPU replay (replay.py), the best checkpoints,
the gap feasibility table and gap_trial v0 vs v1. Slots whose final run has not landed print
"TBD (pending final run)"; stand-in numbers are printed only in the per-run tables, marked.

Run:  uv run --no-sync python report.py [--step0 | --rl]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "data" / "ceiling.parquet"
RESULTS = Path(__file__).resolve().parent / "data" / "results.json"
TBD = "TBD (pending final run)"
KEYS = ["1.00A", "1.75A", "none"]
OBJ = ("height", "height_upright", "rise", "rise_upright", "distance", "distance_upright")
METRIC = {"height": "apex_gain", "rise": "com_rise", "distance": "dist_trunk"}
DQ_FLAG = 24.0


def _f(v, scale=1.0, fmt="{:.1f}") -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "-"
    return "-" if not np.isfinite(v) else fmt.format(v * scale)


def _row(r) -> str:
    flag = "!" if r.max_dq > DQ_FLAG else " "
    return (f"{r.objective:17s} {r.limit_key:6s} {_f(r.apex_gain, 100):>6s} "
            f"{_f(r.com_rise, 100):>6s} {_f(r.foot_clearance, 100):>6s} "
            f"{_f(r.flight_time, 1000, '{:.0f}'):>5s} {_f(r.dist_trunk, 100):>6s} "
            f"{_f(r.dist_feet, 100):>6s} {_f(r.peak_current, 1, '{:.2f}'):>5s} "
            f"{_f(r.peak_torque, 1, '{:.3f}'):>6s} {_f(r.max_dq):>5s}{flag} "
            f"{_f(r.landing_tilt):>5s} {_f(r.max_tilt_after):>5s} "
            f"{'yes' if r.upright else 'no':>4s}")  # fmt: skip


HEAD = (f"{'objective':17s} {'limit':6s} {'apex':>6s} {'rise':>6s} {'sole':>6s} {'fly':>5s} "
        f"{'dx':>6s} {'dfeet':>6s} {'I pk':>5s} {'tau pk':>6s} {'dq pk':>5s}  "
        f"{'tiltL':>5s} {'tilt1':>5s} {'upr':>4s}\n"
        f"{'':17s} {'':6s} {'cm':>6s} {'cm':>6s} {'cm':>6s} {'ms':>5s} {'cm':>6s} {'cm':>6s} "
        f"{'A':>5s} {'Nm':>6s} {'rad/s':>5s}  {'deg':>5s} {'deg':>5s}")  # fmt: skip


def step0() -> None:
    df = pd.read_parquet(OUT)
    cand = df[df.kind == "candidate"]
    best = df[df.kind == "best"]

    print("== Stance (open-loop STANCE held 10 s) ==")
    for kind in ("stance", "stance_backlash", "stance_home"):
        for _, r in df[df.kind == kind].iterrows():
            lim = "none" if pd.isna(r.limit) else f"{r.limit:.2f}A"
            t20 = "" if pd.isna(r.get("t_tilt20")) else f", tilt > 20 deg after {r.t_tilt20:.2f} s"
            print(
                f"  {kind:16s} {lim:6s} max tilt {r.max_tilt:5.2f} deg, end {r.end_tilt:5.2f}"
                f" deg, trunk z {100 * r.z_end:.2f} cm{t20}"
            )
    print("  (stance_home: the home pose held 4 s; stance / stance_backlash: STANCE held 10 s)")

    print("\n== Best open-loop jumps (lower bounds on the hardware) ==")
    print("apex = trunk z gain over standing; rise = COM rise above its takeoff height (the")
    print("ballistic jump); sole = lowest sole point's clearance over the floor in flight;")
    print("dx = trunk x takeoff->touchdown, dfeet = mean foot x; tiltL = tilt at touchdown,")
    print("tilt1 = max tilt in the 1 s after; ! = joint speed over 24 rad/s (limit can't hold)")
    print(HEAD)
    for o in OBJ:
        for k in KEYS:
            r = best[(best.objective == o) & (best.limit_key == k)]
            if len(r):
                print(_row(r.iloc[0]))
            else:
                print(f"{o:17s} {k:6s} none found")
    print("\nPeak current per leg joint of each best (A; L hip yaw/roll/pitch/knee/ankle | R):")
    for _, r in best[best.objective.isin(OBJ)].iterrows():
        pj = np.asarray(r.peak_current_joint, float)
        print(f"  {r.objective:17s} {r.limit_key:6s} "
              + " ".join(f"{v:4.2f}" for v in pj[:5]) + " | "
              + " ".join(f"{v:4.2f}" for v in pj[9:14]))  # fmt: skip
    print("\nMax |dq| per leg joint of each best (rad/s):")
    for _, r in best[best.objective.isin(OBJ)].iterrows():
        dj = np.asarray(r.max_dq_joint, float)
        print(f"  {r.objective:17s} {r.limit_key:6s} "
              + " ".join(f"{v:5.1f}" for v in dj[:5]) + " | "
              + " ".join(f"{v:5.1f}" for v in dj[9:14]))  # fmt: skip

    print("\n== Every jump candidate (the 6 jump objectives, all limits) ==")
    jc = cand[cand.objective.isin(OBJ)]
    fl = jc.flight.fillna(False).astype(bool)
    up = jc.upright.fillna(False).astype(bool)
    long = fl & (jc.flight_time >= 0.05)
    print(
        f"  {len(jc)} candidates, {fl.sum()} with flight, {up.sum()} land upright; longest "
        f"upright flight {1000 * jc[up].flight_time.max():.0f} ms"
    )
    print(f"  {long.sum()} with >= 50 ms of flight, {(long & up).sum()} of them upright")
    print(
        f"  max |dq| over every candidate {jc.max_dq.max():.1f} rad/s "
        f"({(jc.max_dq > DQ_FLAG).sum()} over {DQ_FLAG:.0f})"
    )
    for k in KEYS:
        s = jc[long & (jc.limit_key == k)]
        if len(s):
            r = s.loc[s.apex_gain.idxmax()]
            print(
                f"  {k:6s} best trunk apex with >= 50 ms flight: {100 * r.apex_gain:.1f} cm "
                f"(COM rise {100 * r.com_rise:.1f} cm, sole {100 * r.foot_clearance:.1f} cm, "
                f"{1000 * r.flight_time:.0f} ms, from {r.objective})"
            )

    print("\n== Seed spread: best metric per seed (cm; flights only, upright only for _upright) ==")
    for o in OBJ:
        m = METRIC[o.removesuffix("_upright")]
        for k in KEYS:
            sub = cand[(cand.limit_key == k) & cand.flight.fillna(False).astype(bool)]
            if o.endswith("_upright"):
                sub = sub[
                    sub.upright.fillna(False).astype(bool)
                    & sub.objective.isin([o, o.removesuffix("_upright")])
                ]
            else:
                sub = sub[sub.objective == o]
            per = sub.groupby("seed")[m].max() * 100
            cells = " ".join(f"{v:5.1f}" for v in per.values) if len(per) else "none"
            print(f"  {o:17s} {k:6s} {cells}")

    print("\n== Cross-check: each best replayed under every limit (metric, cm; * = upright) ==")
    cross = df[df.kind == "cross"]
    print(f"{'objective':17s} {'found at':8s} " + " ".join(f"{k:>9s}" for k in KEYS))
    for o in OBJ:
        m = METRIC[o.removesuffix("_upright")]
        for k in KEYS:
            sub = cross[(cross.objective == o) & (cross.limit_key == k)]
            if not len(sub):
                continue
            cells = []
            for rk in KEYS:
                r = sub[sub.replay_limit == rk]
                v = r.iloc[0] if len(r) else None
                cells.append("-" if v is None or not v.flight else
                             f"{_f(v[m], 100)}{'*' if v.upright else ' '}")  # fmt: skip
            print(f"{o:17s} {k:8s} " + " ".join(f"{c:>9s}" for c in cells))

    print("\n== Backlash (+/-1 deg per servo): each best replayed on scene_backlash.xml ==")
    bl = df[df.kind == "backlash"]
    for o in OBJ:
        m = METRIC[o.removesuffix("_upright")]
        for k in KEYS:
            a = best[(best.objective == o) & (best.limit_key == k)]
            b = bl[(bl.objective == o) & (bl.limit_key == k)]
            if len(a) and len(b):
                a, b = a.iloc[0], b.iloc[0]
                bv = f"{_f(b[m], 100)} cm" if b.flight else "no flight"
                print(
                    f"  {o:17s} {k:6s} {_f(a[m], 100):>5s} cm -> {bv:>9s}, upright "
                    f"{'yes' if a.upright else 'no'} -> {'yes' if b.upright else 'no'}"
                )

    print("\n== One-foot probe (1.0 A, open loop; need >= 0.5 s on the left foot alone) ==")
    for o, what in (("static", "no jump: shift weight, lift the right leg"),
                    ("one_foot",
                     "land the best 1.0 A trunk-apex jump (any landing) on one foot")):  # fmt: skip
        r = best[best.objective == o]
        n = (cand.objective == o).sum()
        if not len(r):
            print(f"  {what}: not run")
            continue
        r = r.iloc[0]
        extra = ""
        if o == "one_foot":
            extra = (
                f", flight {_f(r.flight_time, 1000, '{:.0f}')} ms, first touchdown on one "
                f"foot: {'yes' if r.one_foot_touchdown is True else 'no'}"
            )
        verdict = "HOLDS" if r.one_foot_s >= 0.5 else "does not hold"
        print(
            f"  {what}: longest one-foot stance {r.one_foot_s:.3f} s ({verdict}; "
            f"best of {n} candidates){extra}"
        )

    print("\n== Compute ==")
    runs = cand.groupby("run").agg(n=("fitness", "size"), wall=("wall_s", "first"))
    per = (runs.wall / runs.n).mean()
    print(
        f"  {len(cand)} rollouts in {len(runs)} CMA-ES runs; {1000 * per:.1f} ms per rollout "
        f"(mean, one core); {runs.wall.sum() / 60:.1f} core-min in total"
    )
    span = (cand.groupby("run").t_end.first() - runs.wall).min(), cand.t_end.max()
    print(
        f"  first shard started to last shard written: {(span[1] - span[0]) / 60:.1f} min "
        "wall clock (includes any pause between resumed invocations)"
    )
    by = cand.groupby(["objective", "limit_key"]).size().unstack()
    print("  rollouts per condition:\n" + by.to_string())


# --- part 2: RL (results.py) ----------------------------------------------------------------
def _v(x, fmt="{:.2f}") -> str:
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else fmt.format(x)


def _rows(res, **kw):
    return [r for r in res["rows"] if all(r.get(k) == v for k, v in kw.items())]


def _jump_line(r: dict) -> str:
    cur = r.get("current_peak_A")
    surv = f"{round(r['survived'] * r['n'])}/{r['n']}" if np.isfinite(r["survived"]) else "-"
    return (f"survived {surv}  jumped {_v(r['jumped'], '{:4.0%}')}"
            f"  COM rise (eval, above standing) med {_v(r['com_rise_med_cm'])} max "
            f"{_v(r['com_rise_max_cm'])}  take-off rise: jumpers med {_v(r['rise_to_med_cm'])}, "
            f"surviving jumpers med {_v(r['rise_to_surv_med_cm'])} max "
            f"{_v(r['rise_to_surv_max_cm'])} cm  flight med {_v(r['flight_med_ms'], '{:.0f}')} max "
            f"{_v(r['flight_max_ms'], '{:.0f}')} ms  foot clear max {_v(r['foot_clear_max_cm'])} cm"
            f"  jumpers end tilt med {_v(r['jumpers_end_tilt_med_deg'], '{:.0f}')} deg"
            f"  one foot: survivors med {_v(r['onefoot_surv_med_s'])} s, max "
            f"{_v(r['onefoot_max_s'])} s  peak current {_v(cur)} A"
            + (f"  take-off rise at 200 Hz: jumpers med {_v(r.get('rise200_med_cm'))}, surviving "
               f"jumpers med {_v(r.get('rise200_surv_med_cm'))} max "
               f"{_v(r.get('rise200_surv_max_cm'))} cm"
               if "rise200_med_cm" in r else ""))  # fmt: skip


def rl() -> None:
    if not RESULTS.exists():
        print("\n(no data/results.json: run results.py)")
        return
    res = json.loads(RESULTS.read_text())
    print("\n== RL runs (results.py; role: final / stand_in / history) ==")
    for run in res["runs"]:
        print(f"\n[{run['task']} @ {run['amps']:.2f} A] {run['name']}  role {run['role']}"
              f"{'  (' + run['note'] + ')' if run['note'] else ''}  task {run['task_id']}  "
              f"checkpoints {run['iters']}  best {run['best_iter']}")  # fmt: skip
        for src, sim, name in (("gpu", "", "GPU eval  "), ("cpu", "reference", "CPU ref   "),
                               ("cpu", "as_trained", "CPU as-trn")):  # fmt: skip
            for r in sorted(_rows(res, run=run["name"], source=src, sim=sim),
                            key=lambda r: r["iter"]):  # fmt: skip
                if run["task"] == "gap" and src == "gpu":
                    print(f"  {name} iter {r['iter']:5d}  n {r['n']}  success {r['success']:.2f} "
                          f"(gaps > 0: {r['success_w_gt0']:.2f})  pit {r['pit']:.2f}  refusal "
                          f"{r['refusal']:.2f}  widest >= 80 %: {_v(r['widest_ok_cm'], '{:.0f}')} "
                          f"cm  by width (cm: rate) {r['success_by_width']}")  # fmt: skip
                elif run["task"] == "gap":
                    print(f"  {name} iter {r['iter']:5d}  n {r['n']}  success {r['success']:.2f}"
                          f"  outcomes {r['outcomes']}  peak current "
                          f"{_v(r.get('current_peak_A'))} A")  # fmt: skip
                else:
                    print(f"  {name} iter {r['iter']:5d}  " + _jump_line(r))
    for key, t in res.get("gap_tables", {}).items():
        print(
            f"\n== Gap feasibility table {key} -> {t['path']} (placeholder {t['placeholder']}) =="
        )
        print(f"  widths (m) {t['widths_m']}\n  success    {t['success_rate']}\n  {t['source']}")
    for key, trials in res.get("gap_trials", {}).items():
        print(f"\n== gap_trial.py, {key} gap policy: v0 (true w, d) vs v1 (estimated) ==")
        for mode, g in trials.items():
            print(
                f"  {mode}: {g['n']} trials, jumped {g['jumped']}, refused {g['refused']}, "
                f"crossed {g['crossed']}; outcomes {g['outcomes']}; median |d err| "
                f"{g['abs_err_d_med_cm']:.2f} cm, |w err| {g['abs_err_w_med_cm']:.2f} cm"
            )
            print(f"      by width {g['by_width']}")

    print("\n== README numbers (final runs only; others TBD) ==")
    best = {r["task"] + f"@{r['amps']:.2f}A": r for r in res["runs"] if r["role"] != "history"}
    for task in ("jump_high", "onefoot", "onefoot_stand", "gap"):
        for amps in (1.0, 1.75):
            key = f"{task}@{amps:.2f}A"
            run = best.get(key)
            if run is None or run["role"] != "final" or run["best_iter"] is None:
                print(f"  {key:16s} {TBD}")
                continue
            g = _rows(res, run=run["name"], iter=run["best_iter"], source="gpu")[0]
            if task == "gap":
                print(
                    f"  {key:16s} best iter {run['best_iter']}: widest gap >= 80 % "
                    f"{_v(g['widest_ok_cm'], '{:.0f}')} cm, success (gaps > 0) "
                    f"{g['success_w_gt0']:.2f}, pit {g['pit']:.2f}, refusal {g['refusal']:.2f}"
                )
                continue
            print(f"  {key:16s} best iter {run['best_iter']} GPU: " + _jump_line(g))
            for sim in ("reference", "as_trained"):
                c = _rows(res, run=run["name"], iter=run["best_iter"], source="cpu", sim=sim)
                if c:
                    print(f"  {'':16s} CPU {sim}: " + _jump_line(c[0]))
    hist = [r for r in res["runs"] if r["role"] == "history"]
    for h in hist:
        first, last = h["iters"][1] if len(h["iters"]) > 1 else h["iters"][0], h["iters"][-1]
        for it in (first, last):
            g = _rows(res, run=h["name"], iter=it, source="gpu")
            c = _rows(res, run=h["name"], iter=it, source="cpu", sim="reference")
            if g:
                print(f"  {h['note']} iter {it}: GPU {_jump_line(g[0])}")
            if c:
                print(f"  {'':10s} CPU reference: " + _jump_line(c[0]))
    print(f"\n  pending slots: {', '.join(res['pending_slots']) or 'none'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--step0", action="store_true", help="only the step-0 ceiling")
    g.add_argument("--rl", action="store_true", help="only the RL results")
    a = ap.parse_args()
    if not a.rl:
        step0()
    if not a.step0:
        rl()


if __name__ == "__main__":
    main()
