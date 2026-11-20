"""What the stack is sensitive to: control rate, and each sim-vs-robot difference.

uv run python experiments.py [--duck open]   -> data/<duck>/experiments.parquet, summary printed

Every run: 1 s standing, then 15 s walking forward at 0.15 m/s. Five seeds per config;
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


def main(duck: str = "open") -> None:
    get_duck(duck).require("experiments")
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
    main(add_duck_arg(argparse.ArgumentParser()).parse_args().duck)
