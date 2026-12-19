"""Checkpoint 1: each racer's drop test and a random-action wiggle (CPU MuJoCo), filmed with a
fixed camera, plus a still of the five in their lanes.

  cd projects/91-desk-derby
  uv run --no-sync python -m experiments.review.models_check [--out review_clips/1-models]

Drop: 2 s with the actuators holding the rest pose; reports how far the root moved, its up
value and the largest joint speed at the end. Wiggle: 6 s of uniform random actuator targets,
a new one every 0.1 s (seed 0); reports the root's displacement. Writes <out>/<name>_wiggle.mp4,
<out>/lineup.png and <out>/models.json (the numbers above).
"""

from __future__ import annotations

import argparse
import json

import common  # noqa: F401  (headless GL; import before mujoco)
from common import compose, render, theme, video

import mujoco
import numpy as np

from ..core import objects, world
from ..core.paths import HERE, REVIEW

FPS = 30
SIZE = (720, 720)
CAM = {  # lookat, distance, elevation per racer (fixed camera)
    "laptop": ((0.15, 0, 0.08), 1.3, -25),
    "office_chair": ((0.1, 0, 0.45), 2.8, -18),
    "stapler": ((0.15, 0, 0.04), 0.8, -25),
    "filing_cabinet": ((0.3, 0, 0.55), 3.4, -15),
    "cardboard_box": ((0.1, 0, 0.2), 1.9, -25),
}


def check(name: str, seconds: float = 6.0, seed: int = 0) -> tuple[list, dict]:
    m = world.build([name])
    world.paint(m, theme.ACCENT)
    d = mujoco.MjData(m)
    world.reset(m, d, [name])
    b = world.root_ids(m, 1)[0]
    p0 = d.xpos[b].copy()
    for _ in range(round(2.0 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    drop = {"drop_moved_mm": float(np.linalg.norm(d.xpos[b] - p0) * 1000),
            "drop_up": world.up(d, b), "drop_max_qvel": float(np.abs(d.qvel).max()),
            "drop_finite": bool(np.isfinite(d.qpos).all())}  # fmt: skip
    world.reset(m, d, [name])
    rng = np.random.default_rng(seed)
    lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
    every = round(0.1 / m.opt.timestep)
    step = [0]

    def control(model, data):
        if step[0] % every == 0:
            data.ctrl[:] = rng.uniform(lo, hi)
        step[0] += 1

    look, dist, elev = CAM[name]
    cam = render.free_camera(look, dist, azimuth=150, elevation=elev)
    stats = []

    def on_frame(data, i):
        stats.append((data.xpos[b, 0] - p0[0], data.xpos[b, 1] - p0[1], world.up(data, b)))

    frames = render.rollout(m, d, seconds=seconds, fps=FPS, size=SIZE, camera=cam,
                            control=control, on_frame=on_frame)  # fmt: skip
    title = objects.RACERS[name][0].title
    out = []
    for f, (dx, dy, u) in zip(frames, stats, strict=True):
        f = compose.label(f, f"{title}  random actions", "tl", caps=True)
        f = compose.label(f, f"dx {dx:+.2f} m   dy {dy:+.2f} m   up {u:+.2f}", "bl",
                          mono=True, color=theme.MUTED)  # fmt: skip
        out.append(f)
    res = {**drop, "wiggle_s": seconds, "wiggle_dx_m": float(stats[-1][0]),
           "wiggle_dy_m": float(stats[-1][1]), "wiggle_end_up": float(stats[-1][2]),
           "wiggle_finite": bool(np.isfinite(d.qpos).all())}  # fmt: skip
    return out, res


def lineup(size=(1080, 1920)) -> np.ndarray:
    names = list(objects.ORDER)
    m = world.build(names)
    world.paint(m, {0: theme.ACCENT})
    d = mujoco.MjData(m)
    world.reset(m, d, names)
    for _ in range(250):
        mujoco.mj_step(m, d)
    cam = render.free_camera((0.4, 0, 0.35), 6.2, azimuth=145, elevation=-20)
    with render.Renderer(m, size, cam) as r:
        f = r.render(d)
    f = compose.label(f, "desk-derby: the five racers", "tl", caps=True)
    return f


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(REVIEW / "1-models"))
    a = p.parse_args()
    out = HERE / a.out if not a.out.startswith("/") else a.out
    from pathlib import Path

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for name in objects.ORDER:
        frames, res = check(name)
        video.write_mp4(out / f"{name}_wiggle.mp4", frames, fps=FPS, crf=23)
        report[name] = res
        print(name, json.dumps({k: round(v, 4) if isinstance(v, float) else v
                                for k, v in res.items()}), flush=True)  # fmt: skip
    video.write_png(out / "lineup.png", lineup())
    (out / "models.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
