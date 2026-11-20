"""Trace one walk through the whole stack, one row per 20 ms control step.

uv run python trace.py [--duck open|micro]   -> data/<duck>/trace.parquet
uv run python trace.py --view     also open a live viewer (needs a display, e.g. DISPLAY=:0);
                                  paced to real time, so us_physics then includes the sleeps

Same schedule for both ducks: stand 2 s, walk forward at 0.15 m/s for 10 s, turn on the spot
at 0.6 rad/s for 4 s (the twist sits in the first three command slots of both).

Per step, Open Duck: raw sensors (gyro, accelerometer, joint pos/vel, foot contacts) -> the
101-D observation (obs_000..obs_100, named slices in duck.OBS_SLICES) -> raw policy output
(action.*) -> scaled target (target.*) -> speed-clipped ctrl (ctrl.*) -> resulting state.
Microduck: gyro, projected gravity, joint pos/vel -> the 61-D observation -> action.* ->
target.* -> ctrl.* (the BAM firmware target) -> torque.* (the BAM motor torque) -> state,
plus tilt and the (unobserved) foot contacts. Both: wall-clock time per stage (us_*).
"""

import argparse
import time
from pathlib import Path

import numpy as np
from ducks import add_duck_arg, data_dir, get_duck

SECONDS = 16.0


def trace_path(duck: str = "open") -> Path:
    """data/<duck>/trace.parquet"""
    return data_dir(duck) / "trace.parquet"


def walk_command(t: float, n: int = 7) -> np.ndarray:
    """Stand 2 s, walk forward at 0.15 m/s for 10 s, then turn on the spot (n-D command)."""
    c = np.zeros(n)
    if 2.0 <= t < 12.0:
        c[0] = 0.15
    elif t >= 12.0:
        c[2] = 0.6
    return c


def run(view: bool = False, themed: bool = True, duck: str = "open"):
    d = get_duck(duck)
    cfg = d.config(command=lambda t: walk_command(t, d.command_dim))
    sim = d.make_sim(cfg, model=d.load_model(themed=themed))
    viewer = None
    if view:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(sim.model, sim.data)
        start = time.perf_counter()

        def on_physics(s) -> None:
            viewer.sync()
            lag = s.data.time - (time.perf_counter() - start)
            if lag > 0:
                time.sleep(lag)
    else:
        on_physics = None
    sim.records = sim.run(SECONDS, on_physics=on_physics)
    if viewer is not None:
        viewer.close()
    return sim


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--view", action="store_true", help="watch it live in a viewer window")
    args = add_duck_arg(p).parse_args()
    d = get_duck(args.duck)
    d.require("trace")
    trace = trace_path(args.duck)
    sim = run(view=args.view, duck=args.duck)
    df = d.to_frame(sim.records)
    trace.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(trace)
    x0, x1 = df["qpos_00"].iloc[[0, -1]]
    walk = df[(df.t >= 4) & (df.t < 12)]
    speed = (walk["qpos_00"].iloc[-1] - walk["qpos_00"].iloc[0]) / (
        walk.t.iloc[-1] - walk.t.iloc[0]
    )
    print(f"wrote {trace.relative_to(Path.cwd()) if trace.is_relative_to(Path.cwd()) else trace}")
    shape = f"{len(df)} control steps x {len(df.columns)} columns"
    print(f"  {shape}, obs dim {d.obs_dim}, {len(d.joints)} joints")
    print(f"  fell: {bool(df.fallen.any())}; base x {x0:.3f} -> {x1:.3f} m")
    print(f"  forward speed 4-12 s: {speed:.4f} m/s (commanded 0.15)")
    for s in d.stages:
        us = df[f"us_{s}"].dropna()
        print(f"  {s:8s} median {us.median():7.1f} us   p99 {us.quantile(0.99):7.1f} us")


if __name__ == "__main__":
    main()
