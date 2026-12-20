"""The shots: every joint in turn, and a dance with each joint lit by how hard it works."""

from functools import cache

import common  # noqa: F401  (before mujoco)
from common import compose, render, theme

import mujoco
import numpy as np

from ..core import g1, use
from ..strength import factory

FPS = 30
# (joint, what it is called on screen); one side stands for both
TOUR = (
    ("left_hip_pitch", "hip pitch"), ("left_hip_roll", "hip roll"), ("left_hip_yaw", "hip yaw"),
    ("left_knee", "knee"), ("left_ankle_pitch", "ankle pitch"), ("left_ankle_roll", "ankle roll"),
    ("waist_yaw", "waist yaw"), ("waist_roll", "waist roll"), ("waist_pitch", "waist pitch"),
    ("left_shoulder_pitch", "shoulder pitch"), ("left_shoulder_roll", "shoulder roll"),
    ("left_shoulder_yaw", "shoulder yaw"), ("left_elbow", "elbow"),
    ("left_wrist_roll", "wrist roll"), ("left_wrist_pitch", "wrist pitch"),
    ("left_wrist_yaw", "wrist yaw"),
)  # fmt: skip
# two joints move a part too small to see; the part right after it is lit as well
ALSO = {"left_ankle_pitch": "left_ankle_roll", "waist_roll": "waist_pitch"}
# joint kinds that share motors are shown as one
GROUPS = {
    "ankle": ("ankle_pitch", "ankle_roll"),
    "knee": ("knee",),
    "hip pitch": ("hip_pitch",),
    "hip roll": ("hip_roll",),
    "hip yaw": ("hip_yaw",),
    "waist lean": ("waist_roll", "waist_pitch"),
    "waist yaw": ("waist_yaw",),
    "shoulder": ("shoulder_pitch", "shoulder_roll", "shoulder_yaw"),
    "elbow": ("elbow",),
    "wrist": ("wrist_roll", "wrist_pitch", "wrist_yaw"),
}


def plain_view() -> mujoco.MjvOption:
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 0
    return opt


def drawn(model, joint: str) -> list[int]:
    """The visible geoms of the part this joint moves."""
    body = model.joint(f"{joint}_joint").bodyid[0]
    return [g for g in range(model.ngeom)
            if model.geom_bodyid[g] == body and model.geom_group[g] == 2]  # fmt: skip


def tour(size, seconds_each: float, fps: int = FPS, distance: float = 2.7) -> list[np.ndarray]:
    """Every kind of joint swept over its range in the model, the part it moves lit."""
    model = g1.load(themed=True)
    data = mujoco.MjData(model)
    camera = render.free_camera((0.0, 0.0, 0.88), distance, 150, -8)
    base, frames, n = model.geom_rgba.copy(), [], round(seconds_each * fps)
    rest = g1.angles(g1.STAND)
    with render.Renderer(model, size, camera, plain_view()) as view:
        for name, title in TOUR:
            joint = g1.JOINTS[g1.INDEX[name]]
            model.geom_rgba[:] = base
            for part in filter(None, (name, ALSO.get(name))):
                model.geom_rgba[drawn(model, part)] = theme.rgba01(theme.ACCENT)
            low, high = model.joint(joint.mjcf).range
            for i in range(n):
                q = rest.copy()
                q[joint.index] = np.interp(
                    i / n, (0, 0.25, 0.75, 1), (rest[joint.index], low, high, rest[joint.index])
                )
                data.qpos[:3], data.qpos[3:7], data.qpos[7:] = (0, 0, 0.95), (1, 0, 0, 0), q
                mujoco.mj_forward(model, data)
                f = view.render(data)
                f = compose.label(f, f"motor {joint.index}  {title}", "tl", caps=True)
                text = (
                    f"{np.degrees(q[joint.index]):+5.0f}°  "
                    f"of {np.degrees(low):.0f} to {np.degrees(high):.0f}°"
                )
                frames.append(compose.label(f, text, "bl", mono=True, color=theme.MUTED))
    return frames


@cache
def danced(name: str) -> dict:
    """One of Unitree's dances with its own controller, and each joint's share at 50 Hz."""
    who = factory.Dancer(name)
    run = factory.run(who, who.seconds)
    share = use.shares(run["torque"], run["speed"])["motor"]
    per_tick = round(factory.STEP_S / run["dt"])
    run["share"] = share.reshape(-1, per_tick, 29).max(1)  # the peak within each 1/50 s
    return run


def bars(frame: np.ndarray, levels: dict[str, float], x: int, width: int) -> np.ndarray:
    """A row per kind of joint: how much of its motor it is using. The fullest one is lit."""
    h = frame.shape[0]
    top, step = round(0.17 * h), round(0.073 * h)
    size = max(round(0.026 * h), theme.min_text(h))
    full = x + round(0.42 * width)
    scale = round(0.46 * width)  # pixels for 100 %
    busiest = max(levels, key=levels.get)
    for k, (name, level) in enumerate(levels.items()):
        y, hot = top + k * step, name == busiest
        frame = compose.label(
            frame, name, (x, y), size=size, color=theme.FG if hot else theme.MUTED
        )
        end = full + round(scale * min(level, 1.15))
        bar = slice(y, y + size)
        frame[bar, full : full + scale] = theme.rgb(theme.PANEL)
        frame[bar, full:end] = theme.rgb(theme.ACCENT if hot else theme.DIM)
        frame[y - size // 3 : y + size + size // 3, full + scale] = theme.rgb(theme.FG)
    frame = compose.label(frame, "share of what its motors can give", (x, round(0.07 * h)),
                          size=size, caps=True, color=theme.MUTED)  # fmt: skip
    return compose.label(frame, "100%", (full + scale - size, top - round(1.7 * size)), size=size,
                         mono=True, color=theme.MUTED)  # fmt: skip


def effort(name: str, start: float, seconds: float, size, fps: int = FPS) -> list[np.ndarray]:
    """Part of a dance: each part glows with the load on the joint that moves it."""
    run = danced(name)
    model = g1.load(themed=True)
    data = mujoco.MjData(model)
    h, w = size
    wide = round(0.56 * w)
    camera = render.free_camera((0, 0, 0.70), 2.5, 150, -8)
    geoms = {j.index: drawn(model, j.name) for j in g1.JOINTS}
    grey = {g: model.geom_rgba[g].copy() for ids in geoms.values() for g in ids}
    hot = np.array(theme.rgba01(theme.ACCENT))
    frames = []
    level = np.zeros(29)
    with render.Renderer(model, (h, wide), camera, plain_view()) as view:
        for k in range(round(seconds * fps)):
            t = (start + k / fps) / factory.STEP_S
            i = min(int(t), len(run["states"]) - 1)
            # rises at once, fades over about a quarter of a second, or it would only flicker
            level = np.maximum(run["share"][i], level * np.exp(-1 / (0.25 * fps)))
            data.qpos[:] = run["states"][i][:36]
            mujoco.mj_forward(model, data)
            for j, ids in geoms.items():
                part = np.clip((level[j] - 0.15) / 0.85, 0, 1)
                for g in ids:
                    model.geom_rgba[g] = grey[g] + part * (hot - grey[g])
            camera.lookat[:2] = data.qpos[:2]
            canvas = compose.solid((h, w))
            canvas[:, :wide] = view.render(data)
            by = use.by_part(level)
            rows = {g: max(by[p] for p in parts) for g, parts in GROUPS.items()}
            frames.append(bars(canvas, rows, wide + round(0.01 * w), w - wide - round(0.03 * w)))
    return frames


def weak_ankles(name: str, levels: tuple[float, ...], start: float, seconds: float, size,
                fps: int = FPS) -> list[np.ndarray]:  # fmt: skip
    """The same dance with the ankles held to a share of the model's limit, side by side."""
    model = g1.load(themed=True)
    data = mujoco.MjData(model)
    ankles = [g for j in g1.JOINTS if "ankle" in j.name for g in drawn(model, j.name)]
    model.geom_rgba[ankles] = theme.rgba01(theme.ACCENT)
    h, w = size
    wide = w // len(levels)
    clips = []
    for level in levels:
        who = factory.Dancer(name)
        limit = np.array([j.limit * (level if j.part == "ankle_pitch" else 1) for j in g1.JOINTS])
        run = factory.run(who, who.seconds, after_fall_s=2.5, limit=limit)
        camera = render.free_camera((0, 0, 0.72), 3.0, 150, -8)
        frames = []
        with render.Renderer(model, (h, wide), camera, plain_view()) as view:
            for k in range(round(seconds * fps)):
                t = start + k / fps
                i = min(int(t / factory.STEP_S), len(run["states"]) - 1)
                data.qpos[:] = run["states"][i][:36]
                mujoco.mj_forward(model, data)
                camera.lookat[:2] = data.qpos[:2]
                f = compose.label(view.render(data), f"ankles at {level:.0%}", "tl", caps=True)
                if run["fell_at"] is not None and t >= run["fell_at"]:
                    f = compose.label(f, "fell", "bl", caps=True, color=theme.BAD)
                frames.append(f)
        clips.append(frames)
    return compose.side_by_side(clips)
