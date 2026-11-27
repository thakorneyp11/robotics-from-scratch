"""Does a forward roll (or a leap) at the end of a run-up add forward speed?

Each run is a run-up (a walk policy at a forward command, from standing) and, at T_TRIG, one
trick; its control run is the same seed with no trick, so the two are identical up to the
trigger. Tricks:
  roulade  Pollen's roulade.onnx, one 2.0 s window (infer_policy.py's default; the manifest's
           1.0 s window does not complete a roll, 01's skills test). Afterwards the gait gets
           the run-up command again.
  leap     02's 1.0 A gap policy (jump_gap_v2_1a0 iteration 1499) on flat ground, commanded
           as for a 10 cm gap 2.5 cm ahead, 3.0 s window, then the run-up command again.
Run-ups: standing (no run-up), velstand at 0.4 m/s (its trained maximum), and the fastest
command per walk policy that did not fall in sprint.py's sweep at 1.0 A in that sim setting
(walk (01) at 0.8 fell 3/3 in the reference setting, so it runs only as_trained). All runs use
the roulade's training robot (groundcontact collisions: trunk, head, legs and soles collide)
with the +/-1 deg backlash joints (as 02 replays the leap), 1.0 A, both sim settings.

Measured on the whole-robot COM at 200 Hz, forward = world +x:
  v_in       mean forward COM speed over the 1 s before the trigger
  v_peak     peak forward COM speed in the trick window (50 ms moving average), and the COM
             height and forward pitch at that moment
  v_win      mean forward speed over the trick window (displacement / window)
  reach      COM forward displacement over the trick window
  v_out      roulade: mean forward COM speed over the 0.2 s after the roll's pitch first
             reaches 340 deg (what a next skill would inherit); leap: over its window's last
             0.2 s
  gain_win   forward distance gained by the end of the window vs the control run
  rolled     the trunk turned >= 300 deg about its pitch axis (a full roll)
  upright    tilt < 25 deg and trunk > 9 cm, 3 s after the trick window ends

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
T_AFTER = 7.0  # the longest window (3 s) + 3 s to get up + margin
UPRIGHT_AFTER = 3.0
AMPS = 1.0
SEEDS = (0, 1, 2, 3, 4)
# (label, policy, vx): standing, the in-range command, and the fastest no-fall commands at 1 A
RUNUPS = (
    ("standing", "velstand (Pollen)", 0.0),
    ("velstand 0.4", "velstand (Pollen)", 0.4),
    ("alpha_walking 0.6", "alpha_walking (Pollen)", 0.6),
    ("walk (01) 0.8", "walk (01 retrain)", 0.8),
)
SKIP = {("walk (01) 0.8", "reference")}  # fell 3/3 in sprint.py at 1.0 A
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
                    collisions="groundcontact", backlash=True, command=joystick,
                    behavior_s=behavior_s,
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
    pitch = np.degrees(np.cumsum(np.asarray(wy[i_trig:]) * h))
    rot = float(pitch[: i_win - i_trig].max())
    i_pk = i_trig + int(np.argmax(vx_s[i_trig:i_win]))
    n02 = round(0.2 / h)
    if trick == "roulade":
        done = np.flatnonzero(pitch[: i_win - i_trig] >= 340.0)
        i_out = i_trig + int(done[0]) if done.size else -1
    else:
        i_out = i_win - n02
    v_out = float((x[i_out + n02] - x[i_out]) / 0.2) if i_out >= 0 else np.nan
    k_up = min(round((T_TRIG + TRICK_S.get(trick, 2.0) + UPRIGHT_AFTER) / dt), n - 1)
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
        rolled=rot >= 300.0, reach=float(x[i_win] - x[i_trig]), v_out=v_out,
        t_out=float((i_out - i_trig) * h) if i_out >= 0 else np.nan,
        peak_t=float((i_pk - i_trig) * h), peak_com_z=float(com[i_pk, 2]),
        peak_pitch=float(pitch[i_pk - i_trig]),
        upright=bool(tilt[k_up] < 25 and trunk_z[k_up] > 0.09),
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
                     "gain_win": r[f"x_{t}"] - c[f"x_{t}"]})  # fmt: skip
    return pd.DataFrame(rows)


def report(df: pd.DataFrame) -> None:
    pd.set_option("display.width", 250, "display.max_columns", 30)
    s = summarise(df)
    cm = lambda g: 100 * g.median()  # noqa: E731
    tab = s.groupby(["trick", "mode", "runup"], sort=False).agg(
        n=("seed", "size"), v_in=("v_in", "median"), v_peak=("v_peak", "median"),
        v_peak_lo=("v_peak", "min"), v_peak_hi=("v_peak", "max"),
        peak_t=("peak_t", "median"), peak_z_cm=("peak_com_z", cm),
        peak_pitch=("peak_pitch", "median"),
        ctrl_v_peak=("ctrl_v_peak", "median"), v_win=("v_win", "median"),
        ctrl_v_win=("ctrl_v_win", "median"), reach_cm=("reach", cm), gain_win_cm=("gain_win", cm),
        v_out=("v_out", "median"), v_out_hi=("v_out", "max"), t_out=("t_out", "median"),
        rolled=("rolled", "sum"), upright=("upright", "sum"))  # fmt: skip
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
                for s in SEEDS if (lab, m) not in SKIP]  # fmt: skip
        with ProcessPoolExecutor(a.workers) as ex:
            rows = list(ex.map(one, jobs, chunksize=2))
        pd.DataFrame(rows).to_parquet(OUT)
        print(f"{len(rows)} runs -> {OUT}", file=sys.stderr)
    report(pd.read_parquet(OUT))


if __name__ == "__main__":
    main()
