"""Films of trained racers, replayed on the CPU from their ONNX checkpoints (policy.Driver):

  solo(...)          one racer, a camera that follows it along the lane, a stats overlay
                     (step count of the checkpoint, t, dist, vx, up)
  before_after(...)  iteration 0 next to a later checkpoint, same seconds, side by side
  race(...)          all five in their lanes (race.py builds the film around it)

  cd projects/91-desk-derby
  uv run --no-sync python -m experiments.race.films solo --racer laptop \
      --onnx data/training/race_laptop_pilot_s42/iter_0199.onnx --out review_clips/x.mp4
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import common  # noqa: F401  (headless GL; import before mujoco)
from common import compose, render, theme, video

import mujoco
import numpy as np

from ..core import objects, world
from ..core.paths import HERE
from .policy import DECIMATION, Driver

FPS = 30
VIEW = {  # lookat height, distance, elevation per racer (camera follows x)
    "laptop": (0.08, 1.6, -22),
    "office_chair": (0.45, 3.2, -16),
    "stapler": (0.04, 1.0, -24),
    "filing_cabinet": (0.55, 3.8, -14),
    "cardboard_box": (0.2, 2.1, -22),
}


def project(cam, fovy: float, size, pts):
    """Pixel (x, y) of world points seen from a free camera, None where behind it."""
    h, w = size
    az, el = np.deg2rad(cam.azimuth), np.deg2rad(cam.elevation)
    f = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    eye = np.array(cam.lookat) - cam.distance * f
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    k = (h / 2) / np.tan(np.deg2rad(fovy) / 2)
    out = []
    for p in pts:
        v = np.asarray(p, float) - eye
        z = v @ f
        out.append(None if z < 0.05 else (w / 2 + k * (v @ r) / z, h / 2 - k * (v @ u) / z))
    return out


def metre_labels(frame, cam, fovy: float, y_edges, size: int | None = None):
    """'1 m', '2 m', ... beside the metre lines (world.markers_xml), at the outer lane edges
    (whichever is in frame)."""
    h, w = frame.shape[:2]
    ms = [m for m in range(1, world.MARK_TO + 1) for _ in y_edges]
    pts = [(m, y, 0.0) for m in range(1, world.MARK_TO + 1) for y in y_edges]
    for m, xy in zip(ms, project(cam, fovy, (h, w), pts), strict=True):
        if xy is None or not (20 < xy[0] < w - 60 and h * 0.12 < xy[1] < h - 30):
            continue
        frame = compose.label(frame, f"{m} m", (int(xy[0]) + 6, int(xy[1]) - 4), mono=True,
                              color=theme.FG, size=size or max(18, h // 32))  # fmt: skip
    return frame


@dataclass
class Track:
    t: list = field(default_factory=list)
    dist: list = field(default_factory=list)
    vx: list = field(default_factory=list)
    up: list = field(default_factory=list)
    lateral: list = field(default_factory=list)


def steps_label(env_steps: int | None) -> str:
    if env_steps is None:
        return ""
    if env_steps >= 1e9:
        return f"{env_steps / 1e9:.2f}B steps"
    if env_steps >= 1e6:
        return f"{env_steps / 1e6:.0f}M steps"
    return f"{env_steps:,} steps"


def checkpoint_info(onnx: Path) -> dict:
    """The exports.jsonl row of an ONNX (iteration, env_steps), or {} for a stray file."""
    rows = onnx.parent / "exports.jsonl"
    if rows.exists():
        for line in rows.read_text().splitlines():
            r = json.loads(line)
            if r["onnx"] == onnx.name:
                return r
    return {}


def simulate(names, onnxs, seconds: float, *, size=(720, 720), cams=None, colors=None,
             on_frame=None, yaws=None, floor_extra: str = "", before_frame=None,
             labels: bool = True, label_px: int | None = None, look: str | None = None,
             overlay=None):  # fmt: skip
    """Run racers (in lanes when several) for `seconds`, rendering FPS frames per second from
    each camera in `cams` (a list of callables (data, drivers) -> MjvCamera). `before_frame`
    (model, data, drivers) runs before each frame is rendered (live recolouring);
    `floor_extra` is worldbody XML (a finish line). `look` (world.LOOKS) films the racers with
    their detail parts and materials instead of `colors`; `overlay` (frame, cam, model, data,
    drivers) -> frame draws on each rendered frame. Returns (frames per camera, tracks)."""
    m = world.build(names, yaws=yaws, floor_extra=floor_extra, look=look)
    y_edge = world.lane_edges(len(names))[:: len(names)]  # the two outer lane edges
    if look is None:
        world.paint(m, colors if colors is not None else theme.ACCENT)
    else:
        world.paint(m, look=look, names=names)
    d = mujoco.MjData(m)
    world.reset(m, d, names)
    n = len(names)
    drivers = []
    for k, (name, onnx) in enumerate(zip(names, onnxs, strict=True)):
        b = m.body(f"r{k}_base").id
        drivers.append(Driver(m, k, name, onnx, (d.xpos[b, 0], world.lane_y(k, n) if n > 1
                                                  else 0.0)))  # fmt: skip
    tracks = [Track() for _ in names]
    per_frame = round(1.0 / (FPS * m.opt.timestep))
    frames = [[] for _ in cams]
    rs = [render.Renderer(m, size) for _ in cams]
    step = 0
    try:
        for i in range(round(seconds * FPS)):
            if before_frame:
                before_frame(m, d, drivers)
            for c, r in zip(cams, rs, strict=True):
                cam = c(d, drivers)
                if look is not None:
                    world.aim_lights(m, d, cam.lookat, max(1.5, 1.2 * cam.distance))
                f = r.render(d, cam)
                if labels:
                    f = metre_labels(f, cam, m.vis.global_.fovy, y_edge, label_px)
                if overlay:
                    f = overlay(f, cam, m, d, drivers)
                frames[cams.index(c)].append(f)
            for dr, tr in zip(drivers, tracks, strict=True):
                tr.t.append(d.time)
                tr.dist.append(dr.progress(d))
                tr.vx.append(dr.vx(d))
                tr.up.append(dr.up(d))
                tr.lateral.append(dr.lateral(d))
            if on_frame:
                on_frame(d, i)
            for _ in range(per_frame):
                if step % DECIMATION == 0:
                    for dr in drivers:
                        dr.act_now(d)
                mujoco.mj_step(m, d)
                step += 1
    finally:
        for r in rs:
            r.close()
    return frames, tracks


def follow_cam(name: str, k: int = 0, azimuth: float = 140.0):
    h, dist, elev = VIEW[name]
    state = {"x": None}

    def cam(d, drivers):
        x = drivers[k].progress(d) + drivers[k].lane[0]
        y = drivers[k].lane[1]
        # follow smoothly: the camera never jitters with a flapping racer
        state["x"] = x if state["x"] is None else 0.9 * state["x"] + 0.1 * x
        return render.free_camera((state["x"] + 0.1, y, h), dist, azimuth, elev)

    return cam


def stats_overlay(frames, tr: Track, title: str, steps: str = "", accent: bool = True):
    out = []
    for i, f in enumerate(frames):
        f = compose.label(f, title, "tl", caps=True, color=theme.FG)
        lines = (f"t     {tr.t[i]:5.1f} s\ndist  {tr.dist[i]:+5.2f} m\n"
                 f"vx    {tr.vx[i]:+5.2f} m/s\nup    {tr.up[i]:+5.2f}")  # fmt: skip
        f = compose.label(f, lines, "bl", mono=True, color=theme.FG)
        if steps:
            f = compose.label(f, steps, "tr", caps=True, color=theme.ACCENT if accent
                              else theme.MUTED)  # fmt: skip
        out.append(f)
    return out


def solo(name: str, onnx, seconds: float = 10.0, size=(720, 720), title: str | None = None,
         look: str | None = None):  # fmt: skip
    onnx = Path(onnx) if onnx else None
    info = checkpoint_info(onnx) if onnx else {}
    frames, tracks = simulate([name], [onnx], seconds, size=size, cams=[follow_cam(name)],
                              look=look)  # fmt: skip
    label = title or objects.RACERS[name][0].title
    steps = steps_label(info.get("env_steps")) if info else "untrained"
    if info and info.get("iteration") == 0:
        steps = "iteration 0"
    return stats_overlay(frames[0], tracks[0], label, steps), tracks[0], info


def before_after(name: str, onnx_before, onnx_after, seconds: float = 10.0, size=(720, 720)):
    a, ta, ia = solo(name, onnx_before, seconds, size, title="before")
    b, tb, ib = solo(name, onnx_after, seconds, size, title="after")
    row = compose.side_by_side([a, b], highlight=1)
    title = objects.RACERS[name][0].title
    row = [compose.label(f, title, "tc", caps=True) for f in row]
    return row, (ta, tb), (ia, ib)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("solo", "before_after"))
    p.add_argument("--racer", required=True, choices=objects.ORDER)
    p.add_argument("--onnx", nargs="+", required=True)
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--out", required=True)
    p.add_argument("--look", choices=world.LOOKS, help="solo: film with detail parts/materials")
    a = p.parse_args()
    out = HERE / a.out
    if a.mode == "solo":
        frames, tr, _ = solo(a.racer, HERE / a.onnx[0], a.seconds, look=a.look)
        print(f"{a.racer}: dist {tr.dist[-1]:+.3f} m after {tr.t[-1]:.1f} s, up {tr.up[-1]:+.2f}")
    else:
        frames, (ta, tb), _ = before_after(a.racer, HERE / a.onnx[0], HERE / a.onnx[1],
                                           a.seconds)  # fmt: skip
        print(f"{a.racer}: before {ta.dist[-1]:+.3f} m, after {tb.dist[-1]:+.3f} m")
    video.write_mp4(out, frames, fps=FPS, crf=23)
    print(out)


if __name__ == "__main__":
    main()
