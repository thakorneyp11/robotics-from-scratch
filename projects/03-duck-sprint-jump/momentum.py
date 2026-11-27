"""Does a forward roll (or a leap) at the end of a run-up add forward speed?

Each run is a run-up (a walk policy at a forward command, from standing) and, at T_TRIG, one
trick; its control run is the same seed with no trick, so the two are identical up to the
trigger. Tricks:
  roulade  Pollen's roulade.onnx, one 2.0 s window (infer_policy.py's default; the manifest's
           1.0 s window does not complete a roll, 01's skills test). Afterwards the gait gets
           the run-up command again.
  leap     02's 1.0 A gap policy (jump_gap_v2_1a0 iteration 1499) on flat ground, commanded
           as for a 10 cm gap 2.5 cm ahead, 3.0 s window, then the run-up command again.
Run-ups: standing (no run-up), and the fastest command per walk policy that did not fall in
sprint.py's sweep at 1.0 A. All runs use the roulade's training robot (groundcontact
collisions: trunk, head, legs and soles collide), 1.0 A, both sim settings.

Measured on the whole-robot COM at 200 Hz, forward = world +x:
  v_in       mean forward COM speed over the 1 s before the trigger
  v_peak     peak forward COM speed in the trick window (50 ms moving average)
  v_win      mean forward speed over the trick window (displacement / window)
  gain_win   forward distance gained by the end of the window vs the control run
  gain_4s    ... 4 s after the trigger
  rolled     the trunk turned >= 300 deg about its pitch axis (a full roll)
  upright_4s tilt < 25 deg and trunk > 9 cm, 4 s after the trigger

    uv run --no-sync python momentum.py
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import common  # noqa: F401  (MUJOCO_GL before mujoco)

import numpy as np
import onnxruntime as ort
import pandas as pd
import sprint
from ducks import microduck as md
from fetch_vendor import MICRO_POLICIES

HERE = Path(__file__).resolve().parent
OUT = HERE / "data" / "momentum.parquet"
P02 = HERE.parent / "02-duck-jump"
LEAP_ONNX = P02 / "data" / "training" / "jump_gap_v2_1a0_s42" / "iter_1499.onnx"
ROULADE_ONNX = MICRO_POLICIES / "roulade.onnx"
TRICK_S = {"roulade": 2.0, "leap": 3.0}
T_STAND = 1.0
T_TRIG = T_STAND + 3.0  # after the run-up's t90 (1.0-1.6 s at these commands)
T_AFTER = 5.0
AMPS = 1.0
SEEDS = (0, 1, 2, 3, 4)
# (label, policy, vx): standing, the in-range command, and the fastest no-fall commands at 1 A
RUNUPS = (
    ("standing", "velstand (Pollen)", 0.0),
    ("velstand 0.4", "velstand (Pollen)", 0.4),
    ("alpha_walking 0.6", "alpha_walking (Pollen)", 0.6),
    ("walk (01) 0.8", "walk (01 retrain)", 0.8),
)
# 02's gap command for a 10 cm gap with the toe 2.5 cm from the edge (gap_perception)
LEAP_W, LEAP_D = 0.10, 0.025


def leap_command() -> np.ndarray:
    sys.path.insert(0, str(P02))
    import gap_perception as gp  # noqa: E402

    return np.asarray(gp.gap_command(LEAP_W, LEAP_D), dtype=np.float32)


def one(job: tuple, series: bool = False) -> dict:
    label, policy, vx, trick, mode, seed = job
    onnx = str(sprint.POLICIES[policy])
    run_cmd = np.zeros(md.COMMAND_DIM)
    run_cmd[0] = vx
    again = run_cmd.copy()
    again[0] = vx + 1e-6  # a changed joystick value re-applies the command after the trick
    zero = np.zeros(md.COMMAND_DIM)
    t_back = T_TRIG + TRICK_S.get(trick, 0.0) + 0.1

    def joystick(t):
        if t < T_STAND:
            return zero
        return again if (trick != "none" and t >= t_back) else run_cmd

    behavior_s = {**md.Config().behavior_s, "roulade": TRICK_S["roulade"], "leap": TRICK_S["leap"]}
    cfg = md.Config(mode=mode, onnx=onnx, seed=seed, max_current=AMPS, ort_threads=1,
                    collisions="groundcontact", command=joystick, behavior_s=behavior_s,
                    skill_onnx={"roulade": str(ROULADE_ONNX)})  # fmt: skip
    sim = md.MicroduckSim(cfg)
    lcmd = None
    if trick == "leap":
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(LEAP_ONNX), sess_options=opts)
        sim.sessions["leap"] = sess
        sim.skills.behavior_sessions["leap"] = sess
        lcmd = leap_command()

    d, tid = sim.data, sim.trunk_id
    com, wy = [], []

    def on_phys(s):
        com.append(d.subtree_com[tid].copy())
        wy.append(float(d.qvel[s.base_v + 4]))  # free joint: angular velocity in the body frame

    dt = sim.control_dt
    n = round((T_TRIG + T_AFTER) / dt)
    k_trig = round(T_TRIG / dt)
    tilt, trunk_z, pol = [], [], []
    for k in range(n):
        if k == k_trig and trick != "none":
            sim.skills.trigger_behavior(trick)
        if trick == "leap" and sim.skills.behavior_mode == "leap":
            sim.skills.command = lcmd.copy()
        r = sim.run(dt, on_physics=on_phys, stop_on_fall=False)[0]
        tilt.append(r["tilt"])
        trunk_z.append(float(r["qpos"][sim.base_q + 2]))
        pol.append(r["policy"])
    com = np.asarray(com)
    h = md.SIM_DT
    i_trig = k_trig * sim.decimation
    i_win = i_trig + round(TRICK_S.get(trick, 2.0) / h)
    i_4 = i_trig + round(4.0 / h)
    x = com[:, 0]
    vx_c = np.gradient(x, h)
    m = round(0.05 / h)
    vx_s = np.convolve(vx_c, np.ones(m) / m, mode="same")
    # forward pitch turned in the window: body-y angular velocity (+ = nose down), integrated
    rot = float(np.degrees(np.cumsum(np.asarray(wy[i_trig:i_win]) * h).max()))
    kc = lambda t: round(t / dt)  # noqa: E731
    k4 = min(kc(T_TRIG + 4.0), n - 1)
    # both trick windows for every run, so a control run can be read at either
    win = {}
    for name, w in TRICK_S.items():
        j = i_trig + round(w / h)
        win |= {f"x_{name}": float(x[j]), f"vpk_{name}": float(vx_s[i_trig:j].max())}
    out = dict(
        runup=label, policy=policy, vx_cmd=vx, trick=trick, mode=mode, seed=seed,
        v_in=float((x[i_trig] - x[i_trig - round(1.0 / h)]) / 1.0),
        x_trig=float(x[i_trig]), x_4s=float(x[min(i_4, len(x) - 1)]), **win,
        com_z_min=float(com[i_trig:i_win, 2].min()), pitch_rot_deg=rot,
        rolled=rot >= 300.0,
        upright_4s=bool(tilt[k4] < 25 and trunk_z[k4] > 0.09),
        max_tilt=float(np.max(tilt[k_trig:])),
    )  # fmt: skip
    if series:  # from the trigger on, every physics step
        out["series"] = dict(t=np.arange(len(x) - i_trig) * h, x=x[i_trig:] - x[i_trig],
                             vx=vx_s[i_trig:], z=com[i_trig:, 2],
                             pitch=np.degrees(np.cumsum(np.asarray(wy[i_trig:]) * h)))  # fmt: skip
    return out


def trace(label: str, trick: str, mode: str, seed: int, every: float = 0.1) -> None:
    """The trick's COM forward speed, COM height and forward pitch, every `every` s."""
    _, policy, vx = next(r for r in RUNUPS if r[0] == label)
    s = one((label, policy, vx, trick, mode, seed), series=True)["series"]
    step = round(every / md.SIM_DT)
    print(f"{label} -> {trick}, {mode}, seed {seed}")
    for i in range(0, round(4.0 / md.SIM_DT), step):
        print(f"  +{s['t'][i]:.2f} s  x {100 * s['x'][i]:6.1f} cm  vx {s['vx'][i]:5.2f} m/s  "
              f"COM z {100 * s['z'][i]:5.1f} cm  pitch {s['pitch'][i]:6.0f} deg")  # fmt: skip


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    key = ["runup", "mode", "seed"]
    ctrl = df[df.trick == "none"].set_index(key)
    rows = []
    for _, r in df[df.trick != "none"].iterrows():
        c = ctrl.loc[tuple(r[k] for k in key)]
        t, w = r.trick, TRICK_S[r.trick]
        rows.append({**r.to_dict(), "v_peak": r[f"vpk_{t}"], "ctrl_v_peak": c[f"vpk_{t}"],
                     "v_win": (r[f"x_{t}"] - r.x_trig) / w,
                     "ctrl_v_win": (c[f"x_{t}"] - c.x_trig) / w,
                     "gain_win": r[f"x_{t}"] - c[f"x_{t}"],
                     "gain_4s": r.x_4s - c.x_4s})  # fmt: skip
    return pd.DataFrame(rows)


def report(df: pd.DataFrame) -> None:
    pd.set_option("display.width", 220)
    s = summarise(df)
    tab = s.groupby(["trick", "mode", "runup"], sort=False).agg(
        n=("seed", "size"), v_in=("v_in", "median"), v_peak=("v_peak", "median"),
        ctrl_v_peak=("ctrl_v_peak", "median"), v_win=("v_win", "median"),
        ctrl_v_win=("ctrl_v_win", "median"), gain_win_cm=("gain_win", lambda g: 100 * g.median()),
        gain_4s_cm=("gain_4s", lambda g: 100 * g.median()), rolled=("rolled", "sum"),
        upright_4s=("upright_4s", "sum"), rot=("pitch_rot_deg", "median"))  # fmt: skip
    print(tab.round(3).to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--trace", nargs=4, metavar=("RUNUP", "TRICK", "MODE", "SEED"),
                    help="e.g. --trace standing roulade reference 0")  # fmt: skip
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.trace:
        trace(a.trace[0], a.trace[1], a.trace[2], int(a.trace[3]))
        return
    if not a.report:
        jobs = [(lab, p, vx, tr, m, s) for lab, p, vx in RUNUPS
                for tr in ("none", "roulade", "leap") for m in sprint.MODES
                for s in SEEDS]  # fmt: skip
        with ProcessPoolExecutor(a.workers) as ex:
            rows = list(ex.map(one, jobs, chunksize=2))
        pd.DataFrame(rows).to_parquet(OUT)
        print(f"{len(rows)} runs -> {OUT}", file=sys.stderr)
    report(pd.read_parquet(OUT))


if __name__ == "__main__":
    main()
