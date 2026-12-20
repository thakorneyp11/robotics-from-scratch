"""Falls on film: one fall, one contestant, replayed from the poses the test recorded, with what it
sent to its servos drawn underneath.

The physics never runs here. ``shoot`` runs the attempt in the test's own arena, then draws it.
"""

import common  # noqa: F401  (before mujoco)
from common import compose, render, theme

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from rfs11.review import film as balance_film

from ..bench.arena import STEP, TOPPLED, UPRIGHT, Arena, Attempt
from ..bench.score import contestant
from ..bench.world import Fall

FPS = 25  # every other recorded pose, so nothing is in between
ARROW_S = balance_film.ARROW_S
STRIP = 0.24  # of the tile's height
RANGES = ((-0.7, 0.7), (-1.2, 1.9), (-1.2, 1.2))  # rad: hips, thighs, calves
FINE = 3  # the strip is drawn this much larger and scaled down, for smooth lines


def track(runs: list[Attempt], lazy: float = 0.35) -> np.ndarray:
    """Where one camera looks, pose by pose, while the same fall is met by several contestants:
    smoothly after the middle of their trunks. The same for all, so the tiles can be compared."""
    at = np.mean([r.poses[:, :2] for r in runs], 0)
    reach = round(3 * lazy / STEP)
    bell = np.exp(-0.5 * (np.arange(-reach, reach + 1) * STEP / lazy) ** 2)
    wide = np.pad(at, ((reach, reach), (0, 0)), mode="edge")
    return np.stack([np.convolve(c, bell / bell.sum(), "valid") for c in wide.T], -1)


def run(name: str, w: Fall, seconds: float) -> Attempt:
    return Arena().run(contestant(name), w, seconds)


def strip(sent: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Where the 12 leg commands go on a strip of (h, w) pixels: (12, n, 2). Three bands: hips,
    thighs, calves, each as wide as its joint's usual range."""
    h, w = size
    legs = sent[:, :12].T.reshape(4, 3, -1).transpose(1, 0, 2)
    pad, band = h * 0.08, h * 0.84 / 3
    x, out = np.linspace(0, w - 1, legs.shape[2]), []
    for k, (joint, (low, high)) in enumerate(zip(legs, RANGES, strict=True)):
        y = pad + band * (k + 1 - 0.9 * np.clip((joint - low) / (high - low), 0, 1))
        out += [np.stack([x, row], -1) for row in y]
    return np.array(out)


def paper(lines: np.ndarray, size: tuple[int, int], color: str) -> np.ndarray:
    h, w = size
    sheet = Image.new("RGB", (w * FINE, h * FINE), theme.BG)
    pen = ImageDraw.Draw(sheet)
    for line in lines:
        if len(line) > 1:
            pen.line([tuple(p) for p in line * FINE], fill=color, width=round(1.4 * FINE))
    return np.asarray(sheet.resize((w, h), Image.Resampling.LANCZOS))


def shoot(got: Attempt, w: Fall, size, path, *, distance: float = 0.75,
          start: float = 0.0, color: str = theme.FG, fps: float = FPS) -> list:  # fmt: skip
    """The attempt from ``start`` on: the dog, what it is doing, its 12 leg commands. The camera
    looks along ``path`` (``track``)."""
    view = render.free_camera((*path[0], 0.07), distance, 125, -20)
    high = round(size[0] * STRIP)
    scene_size = (size[0] - high, size[1])
    model = balance_film.stage(False)
    data, opt = mujoco.MjData(model), mujoco.MjvOption()
    opt.sitegroup[:] = 0
    base = model.body("dog/base").id
    first, every = round(start / STEP), round(1 / STEP / fps)
    lines = strip(got.sent[first:], (high, size[1]))
    frames = []
    with render.Renderer(model, scene_size, view, opt) as r:
        for k in range(first, len(got.poses), every):
            t = k * STEP
            data.qpos[:] = got.poses[k]
            mujoco.mj_forward(model, data)
            view.lookat[:2] = path[k]
            r.update(data)
            for at, jx, jy, z in w.shoves:
                if at <= t < at + ARROW_S:
                    push = np.array([jx, jy])
                    tip = data.xpos[base] + [0, 0, 0.03 + z]
                    way = np.array([jx, jy, 0]) / np.hypot(jx, jy)
                    size_ = min(np.hypot(jx, jy), 1.4) / np.hypot(jx, jy)  # or it leaves the frame
                    balance_film.arrow(r, tip - 0.05 * way, size_ * push)
            f = r.render()
            up = data.xmat[base][8]
            doing = [p for at, p in got.phases if at <= t + 1e-9][-1]
            if doing == "balance":
                doing = "falling" if up < UPRIGHT else "balancing"
            down = up < TOPPLED and doing != "get up"
            f = compose.label(f, doing, "bl", caps=True, color=theme.BAD if down else theme.FG)
            sheet = paper(lines[:, : k - first + 1], (high, size[1]), color)
            frames.append(compose.hairline(np.vstack([f, sheet]), y=scene_size[0]))
    return frames
