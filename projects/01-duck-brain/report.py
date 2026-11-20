"""Print every number the README quotes, straight from data/<duck>/*.parquet.

uv run python report.py [--duck open|micro]   (after trace.py and experiments.py, or make demo)
  --duck micro also prints the retrains (--run walk|velstand|all) and training_eval.py's tables
"""

import argparse
import trace

import experiments
import numpy as np
import pandas as pd
from duck import ACTION_SCALE, JOINTS, MAX_MOTOR_VELOCITY, SIM_DT, cols
from ducks import add_duck_arg, get_duck


def knee_lag(df: pd.DataFrame) -> tuple[int, float]:
    """(lag in control steps, amplitude ratio) of the left knee behind its ctrl, 4-12 s."""
    k = JOINTS.index("left_knee")
    w = df[(df.t >= 4) & (df.t < 12)]
    c, q = w[f"ctrl.{JOINTS[k]}"].to_numpy(), w[f"joint_pos.{JOINTS[k]}"].to_numpy()
    c, q = c - c.mean(), q - q.mean()
    lags = range(0, 15)
    corr = [np.dot(c[: len(c) - L], q[L:]) for L in lags]
    return lags[int(np.argmax(corr))], float(q.std() / c.std())


def main_micro() -> None:
    """Every Microduck number the README quotes."""
    from ducks import microduck as md

    df = pd.read_parquet(trace.trace_path("micro"))
    exp = pd.read_parquet(experiments.out_path("micro"))
    push = pd.read_parquet(experiments.shove_path("micro"))

    print("== trace (16 s: stand 2 s, 0.15 m/s for 10 s, turn 0.6 rad/s 4 s; mode reference)")
    walk = df[(df.t >= 4) & (df.t < 12)]
    v = (walk.qpos_00.iloc[-1] - walk.qpos_00.iloc[0]) / (walk.t.iloc[-1] - walk.t.iloc[0])
    print(f"control steps {len(df)}, fell {bool(df.fallen.any())}, "
          f"x {df.qpos_00.iloc[-1]:.3f} m, y {df.qpos_01.iloc[-1]:.3f} m")  # fmt: skip
    print(f"forward speed 4-12 s {v:.4f} m/s = {v / 0.15:.0%} of command")
    turn = df[df.t >= 13]
    w, x, y, z = (turn[f"qpos_{i:02d}"].to_numpy() for i in (3, 4, 5, 6))
    yaw = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    rate = (yaw[-1] - yaw[0]) / (turn.t.iloc[-1] - turn.t.iloc[0])
    print(f"yaw rate 13-16 s {rate:.3f} rad/s (commanded 0.6)")
    print(f"tilt max {df.tilt.max():.1f} deg; trunk z {df.qpos_02.min():.4f}-"
          f"{df.qpos_02.max():.4f} m")  # fmt: skip
    act, tau = cols(df, "action."), cols(df, "torque.")
    from bam.model import load_model as bam_load

    bm = bam_load(motor_name=md.BAM_MOTOR, model=md.BAM_MODEL)
    limit = 7.4 * bm.kt.value / bm.R.value  # the forcerange bam_convert sets at 7.4 V
    print(f"|action| max {np.abs(act).max():.3f}, p99 {np.quantile(np.abs(act), 0.99):.3f} "
          f"-> |offset| <= {np.abs(act).max() * md.ACTION_SCALE:.3f} rad")  # fmt: skip
    print(f"|torque| max {np.abs(tau).max():.3f} N m of the {limit:.3f} N m BAM limit; "
          f"p99 {np.quantile(np.abs(tau), 0.99):.3f} N m")  # fmt: skip
    for s in md.STAGES:
        us = df[f"us_{s}"].dropna()
        print(f"  {s:8s} median {us.median():6.1f} us")
    total = sum(df[f"us_{s}"].median() for s in ("sense", "obs", "policy", "act"))
    print(f"  sense+obs+policy+act median sum {total:.1f} us of a 20000 us budget")

    print("\n== experiments (stand 1 s, walk 15 s; 5 seeds; fall = trunk past horizontal)")
    print(experiments.summarize_micro(exp).to_string())
    g = exp.groupby(["vx", "config"])
    print(f"all runs falls: {int(exp.fell.sum())}/{len(exp)}")
    for vx in experiments.MICRO_SPEEDS:
        base = g.speed.mean()[(vx, "reference (infer_policy.py)")]
        print(f"-- vx {vx}: reference speed {base:.4f} m/s = {base / vx:.0%} of command")
        if abs(base) < 1e-3:
            print("   reference does not step; the configs that move:")
            for c in exp[exp.vx == vx].config.unique():
                s = g.speed.mean()[(vx, c)]
                if abs(s) >= 1e-3:
                    print(
                        f"   {c:34s} speed {s:+.4f} m/s, falls "
                        f"{int(g.fell.sum()[(vx, c)])}/{int(g.fell.size()[(vx, c)])}"
                    )
            continue
        for _, name, _ in experiments.micro_configs():
            s, stride = g.speed.mean()[(vx, name)], g.stride_hz.mean()[(vx, name)]
            step = f"{s / stride * 100:.1f} cm" if s > 0 and stride > 0 else "-"
            fwd, yaw = g.speed_fwd.mean()[(vx, name)], g.yaw_deg.mean()[(vx, name)]
            print(f"   {name:28s} speed {s:+.4f} ({s / base - 1:+.0%} vs reference), "
                  f"along heading {fwd:+.4f}, heading turned {yaw:+.0f} deg, "
                  f"stride {stride:.3f} Hz, step {step}")  # fmt: skip
    print(f"seed spread: max speed sd across configs {g.speed.std().max():.4f} m/s")

    print("\n== shove test (training_eval.py protocol: shoves at 4 s and 8 s, 8 directions)")
    print(experiments.shove_table(push).to_string())
    fell = push[push.fell]
    print(f"falls {len(fell)}/{len(push)}; recovered by 12 s after a fall (tilt < 25 deg, "
          f"z > 0.09 m): {int(fell.upright_end.sum())}/{len(fell)}; end tilt of the rest: "
          f"{sorted(fell[~fell.upright_end].tilt_end.round(0).tolist())}")  # fmt: skip


def micro_log(run: str) -> dict:
    """The rsl_rl training log of a Microduck run: its last "Total steps" and "Time elapsed"
    (hh:mm:ss), and the count of contact-sensor overflow warnings."""
    import re

    import training_eval as te
    from train_progress import MICRO_TASKS

    task = MICRO_TASKS[run]
    text = (te.train_dir("micro") / f"{task['run_name']}.log").read_text()
    elapsed = re.findall(r"Time elapsed: (\S+)", text)[-1]
    h, m, s = (int(x) for x in elapsed.split(":"))
    return {
        "task": task["task_id"], "num_envs": task["num_envs"], "iterations": task["iterations"],
        "total_steps": int(re.findall(r"Total steps: (\d+)", text)[-1]),
        "elapsed": elapsed, "elapsed_s": 3600 * h + 60 * m + s,
        "overflow": text.count("contact match overflow"),
    }  # fmt: skip


def main_micro_training(run: str = "walk") -> None:
    """The Microduck retrain (train_progress.py --duck micro, training_eval.py --duck micro)."""
    import json

    import training_eval as te
    from train_progress import MICRO_TASKS, SAVE_INTERVAL

    task = MICRO_TASKS[run]
    print(f"\n== training run {run!r}: {task['task_id']}, {task['num_envs']} envs, "
          f"{task['iterations']} iterations, checkpoint every {SAVE_INTERVAL}")  # fmt: skip
    lg = micro_log(run)
    elapsed, total = lg["elapsed"], lg["total_steps"]
    per = total / task["iterations"]
    print(f"rsl_rl log: total steps {total:,} (= {per:,.0f} per iteration = "
          f"{task['num_envs']} envs x {per / task['num_envs']:.0f} steps), "
          f"time elapsed {elapsed}")  # fmt: skip
    overflow = lg["overflow"]
    print(f"log lines 'contact match overflow' (Option.contact_sensor_maxmatch): {overflow}")
    ex = [json.loads(line) for line in (te.run_dir("micro", run) / "exports.jsonl").open()]
    print(f"exports: {len(ex)} ONNX checkpoints, torch-vs-ONNX probe max |diff| "
          f"{max(e['probe_max_abs_diff'] for e in ex):.1e}")  # fmt: skip
    tm = te.training_metrics("micro", run)
    cols = {"Train/mean_reward": "reward", "Train/mean_episode_length": "episode_len",
            "Metrics/twist/error_vel_xy": "err_vel_xy", "Metrics/twist/error_vel_yaw": "err_yaw",
            "Episode_Termination/fell_over": "fell_over",
            "Curriculum/standing_envs": "standing_envs",
            "Curriculum/action_rate_weight": "action_rate_w",
            "Curriculum/terrain_levels/mean": "terrain_lvl"}  # fmt: skip
    if run == "velstand":
        cols |= {"Episode_Termination/fallen_too_long": "fallen_8s",
                 "Curriculum/prone_init_prob": "prone_p", "Loss/expert_bc": "bc_loss"}  # fmt: skip
    pts = [e["iteration"] for e in ex]
    print("training metrics at the checkpoints (rsl_rl's per-iteration values):")
    print(tm.loc[pts, list(cols)].rename(columns=cols).round(3).to_string())
    r = tm["Train/mean_reward"]
    print(f"reward max {r.max():.1f} at iteration {r.idxmax()}; 50-iteration mean at the end "
          f"{r.iloc[-50:].mean():.1f}; episode length max "
          f"{tm['Train/mean_episode_length'].max():.0f} of 1000")  # fmt: skip
    terms = [k for k in tm.columns if k.startswith("Episode_Reward/")]
    tot = tm[terms].sum(axis=1) * 20.0
    print(f"Episode_Reward/* x 20 s (episode length) summed, vs Train/mean_reward at "
          f"{tm.index[-1]}: {tot.iloc[-1]:.1f} vs {r.iloc[-1]:.1f}")  # fmt: skip
    print("largest per-episode reward terms (Episode_Reward/* x 20 s):")
    for it in te.MICRO_RUNS[run]["show"]:
        if it in tm.index:
            row = (tm.loc[it, terms] * 20.0).sort_values(key=abs, ascending=False)
            top = ", ".join(f"{k.split('/')[-1]} {v:+.1f}" for k, v in row.iloc[:4].items())
            print(f"  {it:5d}: {top}")
    path = te.out_path("micro", run)
    if not path.exists():
        print(f"(no {path.name}: run training_eval.py --duck micro --run {run})")
        return
    print(f"\n== {path.name} / {te.push_path('micro', run).name}")
    te.print_micro(pd.read_parquet(path), pd.read_parquet(te.push_path("micro", run)))
    if te.MICRO_RUNS[run].get("getup"):
        push = pd.read_parquet(te.push_path("micro", run))
        push = push.assign(rec=push.fell & push.upright_end)
        print("\nshove totals walking 0.3 m/s, all 48 shoves (fell = tilt > 70 deg; up = upright "
              "again at 12 s): fell / up")  # fmt: skip
        t = push[push.vx == 0.3].groupby(["iteration", "mode"])[["fell", "rec"]].sum()
        for it in sorted(t.index.get_level_values(0).unique(), key=te.micro_order):
            cells = "  ".join(f"{m} {t.loc[(it, m), 'fell']}/{t.loc[(it, m), 'rec']}"
                              for m in te.MICRO_MODES)  # fmt: skip
            print(f"  {te.micro_label(it):28s} {cells}")
        late = push[push.iteration >= 250].groupby("mode")[["fell", "rec"]].sum()
        print("checkpoints 250-2999, both speeds: up again after a fall " + ", ".join(
            f"{m} {late.loc[m, 'rec']}/{late.loc[m, 'fell']}" for m in te.MICRO_MODES))  # fmt: skip
        print(f"\n== {te.getup_path(run).name}")
        te.print_getup(pd.read_parquet(te.getup_path(run)))
        if te.bench_path().exists():
            print(f"\n== {te.bench_path().name}")
            te.print_bench(pd.read_parquet(te.bench_path()))
            log = te.bench_path().with_suffix(".log")
            if log.exists():
                n = log.read_text().count("contact match overflow")
                print(f"{log.name}: 'contact match overflow' lines {n}")


def main(duck: str = "open", run: str = "all") -> None:
    get_duck(duck).require("report")
    if duck == "micro":
        main_micro()
        for r in ("walk", "velstand") if run == "all" else (run,):
            main_micro_training(r)
        return None
    df = pd.read_parquet(trace.trace_path(duck))
    exp = pd.read_parquet(experiments.out_path(duck))

    print("== trace (16 s: stand 2 s, 0.15 m/s for 10 s, turn 4 s)")
    walk = df[(df.t >= 4) & (df.t < 12)]
    v = (walk.qpos_00.iloc[-1] - walk.qpos_00.iloc[0]) / (walk.t.iloc[-1] - walk.t.iloc[0])
    print(f"control steps {len(df)}, fell {bool(df.fallen.any())}, x {df.qpos_00.iloc[-1]:.3f} m")
    print(f"forward speed 4-12 s {v:.4f} m/s = {v / 0.15:.0%} of command")
    tgt, ctrl, act = cols(df, "target."), cols(df, "ctrl."), cols(df, "action.")
    clipped = np.abs(tgt - ctrl) > 1e-12
    print(f"speed clip active: {clipped.mean():.1%} of joint-steps, "
          f"{clipped.any(axis=1).mean():.1%} of control steps "
          f"(limit {MAX_MOTOR_VELOCITY * SIM_DT * 10:.4f} rad per step)")  # fmt: skip
    print(f"|action| max {np.abs(act).max():.3f}, p99 {np.quantile(np.abs(act), 0.99):.3f} "
          f"-> |offset| <= {np.abs(act).max() * ACTION_SCALE:.3f} rad")  # fmt: skip
    best, amp = knee_lag(df)
    print(f"left knee follows its ctrl with a lag of {best} control steps = {best * 20} ms; "
          f"amplitude ratio (std q / std ctrl) {amp:.2f}")  # fmt: skip
    for s in ("sense", "obs", "policy", "act", "physics"):
        us = df[f"us_{s}"].dropna()
        print(f"  {s:8s} median {us.median():6.1f} us")
    total = sum(df[f"us_{s}"].median() for s in ("sense", "obs", "policy", "act"))
    print(f"  sense+obs+policy+act median sum {total:.1f} us of a 20000 us budget")

    print("\n== experiments")
    print(experiments.summarize(exp).to_string())
    e1 = exp[exp.exp == "E1"]
    n_e1, n_all = int(e1.fell.sum()), int(exp.fell.sum())
    print(f"E1 falls: {n_e1}/{len(e1)}; all runs falls: {n_all}/{len(exp)}")
    g = exp.groupby("config")
    base = g.speed.mean()["baseline (vendor sim)"]
    for name in ["41.7 Hz naive", "41.7 Hz phase-fixed", "38.5 Hz naive", "31.2 Hz naive",
                 "accel offset 0", "robot loop (E2+E4+E5)", "no action history",
                 "no speed clip", "robot phase order"]:  # fmt: skip
        s = g.speed.mean()[name]
        print(f"{name:24s} speed {s:.4f} ({s / base - 1:+.0%} vs baseline)")
    for name in ["50.0 Hz naive", "41.7 Hz naive", "38.5 Hz naive"]:
        r = g.get_group(name)
        stride = r.stride_hz.mean()
        print(f"{name:24s} stride {stride:.3f} Hz, clock {r.control_hz.iloc[0] / 27:.3f} Hz, "
              f"step length {r.speed.mean() / stride * 100:.1f} cm")  # fmt: skip
    print(f"seed spread: max speed sd across configs {g.speed.std().max():.4f} m/s")


if __name__ == "__main__":
    ap = add_duck_arg(argparse.ArgumentParser())
    ap.add_argument("--run", default="all", help="Microduck training run: walk, velstand, all")
    a = ap.parse_args()
    main(a.duck, a.run)
