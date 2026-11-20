"""Print every number the README quotes, straight from data/<duck>/*.parquet.

uv run python report.py [--duck open]     (after trace.py and experiments.py, or make demo)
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


def main(duck: str = "open") -> None:
    get_duck(duck).require("report")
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
    main(add_duck_arg(argparse.ArgumentParser()).parse_args().duck)
