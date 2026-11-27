"""How fast can the Microduck run with the policies that exist today, and how long and how far
does it take to get there?

Every walk policy we have (Pollen's shipped velstand.onnx and alpha_walking.onnx, 01's VelStand
and walk retrains) is held at a forward command vx for 10 s after 1 s of standing, in 01's CPU
BAM sim, at the real robot's 1.0 A servo current limit and with no limit, in both sim settings
(reference; as_trained = each policy on its own training robot, implicitfast, command delay,
joint-velocity lag).

Speeds are 1 s moving averages of the trunk's planar displacement (about 2.5 strides), so the
stride's own surge does not count as running speed:
  v_fwd    along the commanded direction (world +x), the number that matters for a run-up
  top      the highest v_fwd over the run, while upright (tilt < 45 deg for the whole window)
  t90/d90  time and forward distance from the command until v_fwd first reaches 90 % of top
           (on the 1 s average, so it trails the instantaneous speed by up to ~0.5 s)
  air      fraction of control steps in the last 3 s with both soles off the floor (a running
           gait has an aerial phase; walking has none)
A run "fell" if the trunk tilted past 70 deg (mjlab's fell_over).

    uv run --no-sync python sprint.py            # sweep -> data/sprint.parquet, prints a table
    uv run --no-sync python sprint.py --report   # table only
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import common  # noqa: F401  (MUJOCO_GL before mujoco)

import numpy as np
import pandas as pd
from ducks import microduck as md
from fetch_vendor import MICRO_POLICIES

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = DATA / "sprint.parquet"
TRAIN01 = HERE.parent / "01-duck-brain" / "data" / "micro" / "training"
POLICIES = {
    "velstand (Pollen)": MICRO_POLICIES / "velstand.onnx",
    "alpha_walking (Pollen)": MICRO_POLICIES / "alpha_walking.onnx",
    "VelStand (01 retrain)": TRAIN01 / "velstand" / "iter_2999.onnx",
    "walk (01 retrain)": TRAIN01 / "walk" / "iter_3999.onnx",
}
VX = (0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)
CURRENTS = (1.0, None)
MODES = ("reference", "as_trained")
SEEDS = (0, 1, 2)
T_STAND, T_RUN = 1.0, 10.0
WIN = 1.0  # s, speed window
FELL_TILT, UPRIGHT_TILT = 70.0, 45.0


def yaw(q: np.ndarray) -> float:
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def window_speeds(t, x, y, tilt, t0, win=WIN):
    """1 s moving-average forward and planar speed, and whether the window stayed upright."""
    dt = t[1] - t[0]
    n = round(win / dt)
    vf = np.full(len(t), np.nan)
    vp = np.full(len(t), np.nan)
    ok = np.zeros(len(t), bool)
    for k in range(n, len(t)):
        vf[k] = (x[k] - x[k - n]) / win
        vp[k] = np.hypot(x[k] - x[k - n], y[k] - y[k - n]) / win
        ok[k] = tilt[k - n : k + 1].max() < UPRIGHT_TILT and t[k - n] >= t0
    return vf, vp, ok


def one(job: tuple) -> dict:
    name, vx, amps, mode, seed = job
    onnx = str(POLICIES[name])
    cmd = np.zeros(md.COMMAND_DIM)
    cmd[0] = vx
    zero = np.zeros(md.COMMAND_DIM)
    cfg = md.Config(mode=mode, onnx=onnx, seed=seed, max_current=amps, ort_threads=1,
                    command=lambda t: cmd if t >= T_STAND else zero)  # fmt: skip
    sim = md.MicroduckSim(cfg)
    recs = sim.run(T_STAND + T_RUN, stop_on_fall=False)
    bq = sim.base_q
    t = np.array([r["t"] for r in recs])
    q = np.array([r["qpos"][bq : bq + 7] for r in recs])
    tilt = np.array([r["tilt"] for r in recs])
    cur = np.nanmax([np.max(r["current_peak"]) for r in recs])
    feet = np.array([r["contacts"] for r in recs])
    x, y = q[:, 0], q[:, 1]
    vf, vp, ok = window_speeds(t, x, y, tilt, T_STAND)
    fell = bool((tilt > FELL_TILT).any())
    good = ok & np.isfinite(vf)
    top = float(vf[good].max()) if good.any() else 0.0
    k_top = int(np.argmax(np.where(good, vf, -np.inf))) if good.any() else -1
    t90 = d90 = np.nan
    if top > 0.02:
        k90 = int(np.argmax(good & (vf >= 0.9 * top)))
        k_run = int(np.argmax(t >= T_STAND))
        t90, d90 = float(t[k90] - T_STAND), float(x[k90] - x[k_run])
    last = slice(len(t) - round(3.0 / (t[1] - t[0])), len(t))  # mean over the last 3 s
    upright_last = bool(tilt[last].max() < UPRIGHT_TILT)
    return dict(
        policy=name, vx_cmd=vx, max_current=amps if amps else 0.0, mode=mode, seed=seed,
        top_fwd=top, t_top=float(t[k_top] - T_STAND) if k_top >= 0 else np.nan,
        top_planar=float(vp[good].max()) if good.any() else 0.0, t90=t90, d90=d90,
        steady_fwd=float((x[last][-1] - x[last][0]) / 3.0) if upright_last else np.nan,
        dist_fwd=float(x[-1] - x[int(np.argmax(t >= T_STAND))]),
        lateral=float(y[-1]), heading_deg=float(np.degrees(yaw(q[-1, 3:]))),
        fell=fell, peak_current=float(cur),
        # running = an aerial phase: both soles off the floor (50 Hz samples, last 3 s, upright)
        airborne_frac=float((feet[last].sum(1) == 0).mean()) if upright_last else np.nan,
    )  # fmt: skip


def report(df: pd.DataFrame) -> None:
    pd.set_option("display.width", 200, "display.max_rows", 400)
    g = df.groupby(["mode", "max_current", "policy", "vx_cmd"])
    tab = g.agg(top=("top_fwd", "median"), top_max=("top_fwd", "max"), t90=("t90", "median"),
                d90=("d90", "median"), steady=("steady_fwd", "median"),
                fell=("fell", "sum"), n=("seed", "size"), air=("airborne_frac", "median"),
                heading=("heading_deg", lambda h: np.median(np.abs(h))))  # fmt: skip
    print(tab.round(3).to_string())
    print("\nfastest command per policy (median top over seeds, no fall in any seed):")
    clean = tab[tab.fell == 0].reset_index()
    best = clean.loc[clean.groupby(["mode", "max_current", "policy"]).top.idxmax()]
    print(best.round(3).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if not a.report:
        jobs = [(p, vx, c, m, s) for p in POLICIES for vx in VX for c in CURRENTS for m in MODES
                for s in SEEDS]  # fmt: skip
        DATA.mkdir(exist_ok=True)
        with ProcessPoolExecutor(a.workers) as ex:
            rows = list(ex.map(one, jobs, chunksize=4))
        pd.DataFrame(rows).to_parquet(OUT)
        print(f"{len(rows)} runs -> {OUT}", file=sys.stderr)
    report(pd.read_parquet(OUT))


if __name__ == "__main__":
    main()
