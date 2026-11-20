"""What the stack is sensitive to: control rate, and each sim-vs-robot difference.

uv run python experiments.py [--duck open]   -> data/<duck>/experiments.parquet, summary printed
uv run python experiments.py --duck micro    -> also data/micro/shove.parquet (configs below,
                                                in the "Microduck" section)
uv run python experiments.py --duck micro --only as_trained
    reruns just those configs (both speeds) and splices them into experiments.parquet; the
    reference rows are rerun too and must equal the stored ones, or nothing is written

Open Duck. Every run: 1 s standing, then 15 s walking forward at 0.15 m/s. Five seeds per config;
a seed adds +/-0.05 uniform base velocity at reset (as the training reset does). A fall is
the vendor's termination test: IMU up-vector z < 0.

  E1 control rate    decimation 8..16 at sim_dt 0.002 (62.5 .. 31.25 Hz). "naive": the
                     phase clock still advances 1 tick per control step, as both loops
                     do; "phase-fixed": it advances decimation/10 ticks, staying real-time.
  E2 accel offset    0.0 (training never applies it, robot doesn't) vs 1.3 (mujoco_infer)
  E3 action history  last three actions in the observation zeroed
  E4 phase order     build obs, then advance the phase (robot order)
  E5 speed clip      off (robot: the clip is commented out)
  E6 robot loop      E2 + E4 + E5 together: the sim run the way the robot code runs
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from duck import SIM_DT, Config, DuckSim
from ducks import add_duck_arg, data_dir, get_duck

SECONDS = 16.0
STAND = 1.0
VX = 0.15
SEEDS = range(5)


def out_path(duck: str = "open") -> Path:
    """data/<duck>/experiments.parquet"""
    return data_dir(duck) / "experiments.parquet"


def command(t: float) -> np.ndarray:
    return np.array([VX if t >= STAND else 0.0, 0, 0, 0, 0, 0, 0])


MIN_AIR_S = 0.08  # a touchdown only counts after the foot was airborne this long


def count_touchdowns(contact: np.ndarray, t: np.ndarray) -> int:
    """Left-foot landings, debounced: contact chatter during stance isn't a step."""
    n, air_since = 0, None
    for c, ti in zip(contact, t, strict=True):
        if not c and air_since is None:
            air_since = ti
        elif c and air_since is not None:
            n += ti - air_since >= MIN_AIR_S
            air_since = None
    return int(n)


def measure(cfg: Config) -> dict:
    sim = DuckSim(cfg)
    recs = sim.run(SECONDS)
    q = np.array([r["qpos"] for r in recs])
    t = np.array([r["t"] for r in recs]) + SIM_DT * sim.decimation  # state time
    fell = recs[-1]["fallen"]
    walk = t >= STAND + 2.0  # skip the start-up transient
    if walk.sum() >= 2:
        speed = (q[walk][-1, 0] - q[walk][0, 0]) / (t[walk][-1] - t[walk][0])
    else:
        speed = np.nan
    span = t[walk][-1] - t[walk][0] if walk.sum() >= 2 else np.nan
    touchdowns = count_touchdowns(np.array([r["contacts"][0] for r in recs])[walk], t[walk])
    return {
        "stride_hz": touchdowns / span,
        "survived_s": t[-1] if fell else SECONDS,
        "fell": fell,
        "speed": speed,
        "lateral": abs(q[-1, 1]),
        "base_z_min": q[:, 2].min(),
    }


def configs():
    for dec in range(8, 17):
        hz = 1 / (SIM_DT * dec)
        yield "E1", f"{hz:.1f} Hz naive", {"control_hz": hz}
        if dec != 10:
            yield "E1", f"{hz:.1f} Hz phase-fixed", {"control_hz": hz, "phase_scale": dec / 10}
    yield "base", "baseline (vendor sim)", {}
    yield "E2", "accel offset 0", {"accel_offset": 0.0}
    yield "E3", "no action history", {"zero_history": True}
    yield "E4", "robot phase order", {"phase_order": "real"}
    yield "E5", "no speed clip", {"speed_clip": False}
    yield "E6", "robot loop (E2+E4+E5)", {
        "accel_offset": 0.0, "phase_order": "real", "speed_clip": False,
    }  # fmt: skip


# --- Microduck (--duck micro) ------------------------------------------------------------------
# Same protocol: stand 1 s, then walk forward 15 s; five seeds (+/-0.05 m/s base jitter at reset);
# a fall is projected-gravity z > 0 (the trunk past horizontal, Open Duck's test). Every config
# runs at 0.15 m/s (the cross-duck speed) and at 0.3 m/s: from standing, velstand does not step
# at 0.15 m/s, so most sensitivities only show at 0.3. The Microduck has no gait phase clock, so
# a rate change has no clock to fall out of step with: the policy's stepping is all feedback.
#
#   base  reference: infer_policy.py's loop (MicroduckSim mode "reference")
#   E1    control rate: decimation 3, 5, 6 at sim_dt 5 ms (66.7, 40, 33.3 Hz; base is 4 = 50 Hz)
#   E2    last action zeroed in the observation
#   E3    raw accelerometer (normalised, infer_policy --raw-accelerometer) for projected gravity
#   E4    MuJoCo's XML position actuators instead of BAM (infer_policy --no-bam)
#   E5    backlash: +/-1 deg hinge per servo, encoder through it; then the whole as_trained mode
#         (velstand's own training robot: 70 colliding geoms, ducks/microduck.trained_robot)
#   E6    robotd's action path: scale 0.9; low-pass 0.5/0.7; both + voltage factor = as_deployed
#   E7    a 6.5 V pack (BAM vin): plain, and as_deployed (voltage factor 7.4/6.5)
#   E8    rolling start (0.15 m/s only): 0.3 m/s for the first 3 s of walking, then 0.15; speed
#         measured from 6 s on
#   shove the Open Duck shove test (training_eval.py): 0.3-1.2 m/s added to the base's xy
#         velocity at t = 4 s and 8 s, 8 directions, seed 0, 12 s; run on, to see recoveries
# speed is net world-x displacement / time (as for Open Duck); speed_fwd the mean velocity along
# the trunk's heading, yaw_deg how far that heading turned while walking.
MICRO_SPEEDS = (0.15, 0.3)
MICRO_PUSH_MAGNITUDES = (0.3, 0.45, 0.6, 0.75, 1.0, 1.2)  # training_eval's + 1.2
MICRO_PUSH_T = (4.0, 8.0)
ROLLING_VX = 0.3
# "Recovery complete" as velstand's training defines it (microduck_velstand_env_cfg.py:291-292)
RECOVERED_TILT, RECOVERED_Z = 25.0, 0.09
ROLLING = "rolling start (0.3 m/s for 3 s)"


def shove_path(duck: str = "micro") -> Path:
    """data/<duck>/shove.parquet"""
    return data_dir(duck) / "shove.parquet"


def _yaw(quat: np.ndarray) -> float:
    w, x, y, z = quat
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def micro_command(vx: float, start_vx: float | None = None, start_s: float = 3.0):
    """Stand STAND s, then vx. With start_vx: start_vx for the first start_s s of walking."""

    def f(t: float) -> np.ndarray:
        c = np.zeros(13)
        if t >= STAND:
            c[0] = start_vx if start_vx is not None and t < STAND + start_s else vx
        return c

    return f


def micro_configs():
    yield "base", "reference (infer_policy.py)", {}
    for dec in (3, 5, 6):
        yield "E1", f"{1 / (0.005 * dec):.1f} Hz", {"control_hz": 1 / (0.005 * dec)}
    yield "E2", "no last action", {"zero_last_action": True}
    yield "E3", "raw accelerometer", {"raw_accelerometer": True}
    yield "E4", "no BAM (XML position PD)", {"bam": False}
    yield "E5", "backlash +/-1 deg", {"backlash": True}
    yield "E5", "as_trained", {"mode": "as_trained"}
    yield "E6", "action scale 0.9", {"action_scale": 0.9}
    yield "E6", "low-pass 0.5 / 0.7", {"lowpass": (0.5, 0.7)}
    yield "E6", "as_deployed", {"mode": "as_deployed"}
    yield "E7", "6.5 V pack", {"vin": 6.5}
    yield "E7", "6.5 V pack, as_deployed", {"mode": "as_deployed", "vin": 6.5}


class _Templates:
    """One compiled model per scene variant; MicroduckSim copies it per run."""

    def __init__(self):
        self.cache = {}

    def __call__(self, cfg):
        from ducks import microduck as md

        key = (cfg.get("collisions"), cfg.get("backlash"), cfg.bam, cfg.vin)
        if key not in self.cache:
            c, b, bam, vin = key
            self.cache[key] = md.load_model(collisions=c, backlash=b, bam=bam, vin=vin)
        return self.cache[key]


def measure_micro(
    cfg, templates, seconds: float = SECONDS, t_from: float = STAND + 2.0, **run_kw
) -> tuple[dict, list]:
    from ducks import microduck as md

    sim = md.MicroduckSim(cfg, model=templates(cfg))
    recs = sim.run(seconds, **run_kw)
    q = np.array([r["qpos"] for r in recs])
    t = np.array([r["t"] for r in recs])
    fell = any(r["fallen"] for r in recs)
    walk = t >= t_from
    if walk.sum() >= 2:
        span = t[walk][-1] - t[walk][0]
        speed = (q[walk][-1, 0] - q[walk][0, 0]) / span
        touchdowns = count_touchdowns(np.array([r["contacts"][0] for r in recs])[walk], t[walk])
    else:
        span = speed = np.nan
        touchdowns = 0
    out = {
        "stride_hz": touchdowns / span if span == span else np.nan,
        "survived_s": next((r["t"] for r in recs if r["fallen"]), seconds),
        "fell": fell,
        "speed": speed,
        "lateral": abs(q[-1, 1]),
        "base_z_min": q[:, 2].min(),
        "max_tilt": max(r["tilt"] for r in recs),
    }
    if walk.sum() >= 2:  # along the trunk's own heading, and how far the heading turned
        qv = np.array([r["qvel"] for r in recs])[walk]
        pairs = zip(q[walk], qv, strict=True)
        fwd = [md._quat_rotate_inverse(qq[3:7], v[:3])[0] for qq, v in pairs]
        out["speed_fwd"] = float(np.mean(fwd))
        out["yaw_deg"] = float(np.degrees(_yaw(q[walk][-1, 3:7]) - _yaw(q[walk][0, 3:7])))
        out["yaw_deg"] = (out["yaw_deg"] + 180) % 360 - 180
    if cfg.bam:
        tau = np.abs(np.array([r["torque"] for r in recs]))
        out["torque_sat"] = float((tau >= 0.999 * sim.model.actuator_forcerange[0, 1]).mean())
    return out, recs


def micro_shove(magnitude: float, direction: int):
    from ducks.microduck import SIM_DT
    from training_eval import push_kick

    kick = push_kick(magnitude, direction)
    steps = {round(t / SIM_DT) for t in MICRO_PUSH_T}

    def hook(s) -> None:
        if s.counter in steps:
            s.data.qvel[0:2] += kick

    return hook


def main_micro(only: tuple[str, ...] = ()) -> None:
    from ducks import microduck as md

    templates = _Templates()
    rows = []
    check = ("reference (infer_policy.py)",)  # rerun with --only: must reproduce the stored rows
    for vx in MICRO_SPEEDS:
        for exp, name, kw in micro_configs():
            if only and name not in (*only, *check):
                continue
            for seed in SEEDS:
                cfg = md.Config(command=micro_command(vx), seed=seed, **kw)
                m, _ = measure_micro(cfg, templates)
                rows.append({"exp": exp, "config": name, "vx": vx, "seed": seed,
                             "control_hz": cfg.control_hz, "params": repr(kw), **m})  # fmt: skip
        if vx < ROLLING_VX and not only:
            for seed in SEEDS:  # E8: is "won't start" also "won't keep going"?
                cfg = md.Config(command=micro_command(vx, ROLLING_VX), seed=seed)
                m, _ = measure_micro(cfg, templates, t_from=STAND + 5.0)
                rows.append({"exp": "E8", "config": ROLLING, "vx": vx, "seed": seed,
                             "control_hz": cfg.control_hz, "params": "{}", **m})  # fmt: skip
    df = pd.DataFrame(rows)
    out = out_path("micro")
    if only:
        df = splice(pd.read_parquet(out), df, only, check)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    print(f"wrote {out.name}: {len(df)} runs")
    print(summarize_micro(df).to_string())
    if only:
        return

    push = []
    for vx in MICRO_SPEEDS:
        for mag in MICRO_PUSH_MAGNITUDES:
            for d in range(8):
                cfg = md.Config(command=micro_command(vx), seed=0)
                _, recs = measure_micro(cfg, templates, seconds=12.0, stop_on_fall=False,
                                        on_physics=micro_shove(mag, d))  # fmt: skip
                down = [r["t"] for r in recs if r["fallen"]]
                push.append({
                    "vx": vx, "magnitude": mag, "direction": d, "fell": bool(down),
                    "fall_t": down[0] if down else np.nan,
                    "fell_70": any(r["tilt"] > 70 for r in recs),
                    "tilt_end": recs[-1]["tilt"], "z_end": recs[-1]["qpos"][2],
                    "upright_end": recs[-1]["tilt"] < RECOVERED_TILT
                                   and recs[-1]["qpos"][2] > RECOVERED_Z,
                    "max_tilt": max(r["tilt"] for r in recs),
                })  # fmt: skip
    push = pd.DataFrame(push)
    push.to_parquet(shove_path("micro"))
    print(f"\nwrote {shove_path('micro').name}: {len(push)} runs")
    print(shove_table(push).to_string())


def splice(old: pd.DataFrame, new: pd.DataFrame, only, check) -> pd.DataFrame:
    """old with the `only` configs' rows replaced by new's (same order), after asserting that
    the `check` configs, rerun now, equal their stored rows exactly."""
    key = ["config", "vx", "seed"]
    for name in check:
        a = old[old.config == name].sort_values(key).reset_index(drop=True)
        b = new[new.config == name].sort_values(key).reset_index(drop=True)[a.columns]
        pd.testing.assert_frame_equal(a, b, check_exact=True, check_dtype=False)
        print(f"check: {name!r} rerun equals the stored {len(a)} rows exactly")
    missing = set(only) - set(old.config)
    if missing:
        raise SystemExit(f"--only: not in {out_path('micro').name}: {sorted(missing)}")
    out = old.copy()
    for name in only:
        rows = new[new.config == name].set_index(key)
        idx = out.index[out.config == name]
        cur = out.loc[idx].set_index(key)
        out.loc[idx, rows.columns] = rows.loc[cur.index].to_numpy()
        print(f"spliced {len(idx)} rows of {name!r}")
    return out


def summarize_micro(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["vx", "exp", "config"], sort=False)
    return pd.DataFrame(
        {
            "hz": g.control_hz.first().round(1),
            "falls": g.fell.sum().astype(int).astype(str) + "/" + g.fell.size().astype(str),
            "survived_s": g.survived_s.mean().round(2),
            "speed_mean": g.speed.mean().round(4),
            "speed_sd": g.speed.std().round(4),
            "speed_fwd": g.speed_fwd.mean().round(4),
            "yaw_deg": g.yaw_deg.mean().round(1),
            "lateral_m": g.lateral.mean().round(3),
            "stride_hz": g.stride_hz.mean().round(3),
            "max_tilt": g.max_tilt.max().round(1),
            "torque_sat": g.torque_sat.mean().round(4),
        }
    )


def shove_table(push: pd.DataFrame) -> pd.DataFrame:
    """Per speed and shove, out of 8: trunk past horizontal, past 70 deg, recovered at 12 s
    (tilt < 25 deg and trunk z > 0.09 m, velstand's own definition)."""
    g = push.groupby(["vx", "magnitude"])
    return pd.DataFrame(
        {
            "falls": g.fell.sum().astype(int),
            "past_70deg": g.fell_70.sum().astype(int),
            "upright_at_end": g.upright_end.sum().astype(int),
            "of": g.fell.size(),
            "max_tilt": g.max_tilt.max().round(1),
        }
    )


def main(duck: str = "open", only: tuple[str, ...] = ()) -> None:
    get_duck(duck).require("experiments")
    if duck == "micro":
        return main_micro(tuple(only))
    if only:
        raise SystemExit("--only is for --duck micro")
    out = out_path(duck)
    rows = []
    for exp, name, kw in configs():
        for seed in SEEDS:
            cfg = Config(command=command, seed=seed, **kw)
            rows.append({"exp": exp, "config": name, "seed": seed,
                         "control_hz": cfg.control_hz, **kw, **measure(cfg)})  # fmt: skip
    df = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    summary = summarize(df)
    print(f"wrote {out.name}: {len(df)} runs")
    print(summary.to_string())


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["exp", "config"], sort=False)
    return pd.DataFrame(
        {
            "hz": g.control_hz.first().round(2),
            "falls": g.fell.sum().astype(int).astype(str) + "/" + g.fell.size().astype(str),
            "survived_s": g.survived_s.mean().round(2),
            "speed_mean": g.speed.mean().round(4),
            "speed_sd": g.speed.std().round(4),
            "lateral_m": g.lateral.mean().round(3),
            "stride_hz": g.stride_hz.mean().round(3),
            "clock_hz": (g.control_hz.first() * g.phase_scale.first().fillna(1.0) / 27).round(3),
        }
    )


if __name__ == "__main__":
    ap = add_duck_arg(argparse.ArgumentParser())
    ap.add_argument(
        "--only",
        nargs="+",
        default=(),
        metavar="CONFIG",
        help="Microduck: rerun just these config names and splice them in",
    )
    a = ap.parse_args()
    main(a.duck, a.only)
