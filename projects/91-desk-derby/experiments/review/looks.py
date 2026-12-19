"""Checkpoint 5 review: the racers' looks side by side, and the review clips in the new look.

  cd projects/91-desk-derby
  uv run --no-sync python -m experiments.review.looks compare  # 6-looks/compare.png
  uv run --no-sync python -m experiments.review.looks solos    # 6-looks/<racer>_best.mp4

compare: one still per racer and look, same pose and camera: the original flat look (look=None,
the leader's accent painted on the racer), "detail" (detail parts, key/fill/rim light, theme
greys) and "material" (the same in theme.OBJECT_MATERIALS). Zipped to
data/zips/rfs-91-desk-derby-looks-compare.zip. solos: each racer's race checkpoint alone for
10 s in the material look (as review_clips/3-full/<racer>_best.mp4). The race film in the new
look is race.py: --look material --out review_clips/6-looks/race_looks.mp4.
"""

from __future__ import annotations

import argparse
import zipfile

import common  # noqa: F401  (headless GL; import before mujoco)
from common import compose, render, theme, video

import mujoco
import numpy as np
from PIL import Image

from ..core import objects, world
from ..core.paths import DATA, REVIEW
from ..race import films, race

OUT = REVIEW / "6-looks"
CELL = 600
# a pose that shows the moving parts: lid open, arm lifted, the middle drawer out, flaps flared
POSE = {
    "laptop": {"lid": 1.9},
    "stapler": {"arm": 0.35},
    "filing_cabinet": {"drawer1": 0.25},
    "cardboard_box": {f"flap_{s}": 2.1 for s in ("front", "back", "left", "right")},
}
ROWS = ((None, "current"), ("detail", "level 1"), ("material", "level 1+2"))


def still(name: str, look: str | None, size: int = CELL) -> np.ndarray:
    m = world.build([name], lanes=False, look=look)
    if look is None:
        world.paint(m, theme.ACCENT)
    else:
        world.paint(m, look=look, names=[name])
    d = mujoco.MjData(m)
    world.reset(m, d, [name])
    for j, v in POSE.get(name, {}).items():
        d.qpos[m.jnt_qposadr[m.joint(f"r0_{j}").id]] = v
    mujoco.mj_forward(m, d)
    h, dist, el = films.VIEW[name]
    cam = render.free_camera((0.0, 0.0, h), dist * 0.62, 140.0, el)
    if look is not None:
        world.aim_lights(m, d, cam.lookat, max(1.5, 1.2 * cam.distance))
    with render.Renderer(m, (size, size)) as r:
        return r.render(d, cam)


def compare() -> None:
    names = list(objects.ORDER)
    rows = len(ROWS)
    head = 190
    H = head + rows * CELL + rows - 1
    text = H // 40 + 1
    cells, labels = [], []
    for look, row in ROWS:
        for k, nm in enumerate(names):
            cells.append([still(nm, look)])
            labels.append(objects.RACERS[nm][0].title if look is None else "")
            if k == 0:
                cells[-1] = [compose.label(cells[-1][0], row, "bl", caps=True, size=text,
                                           color=theme.FG)]  # fmt: skip
    body = compose.grid(cells, cols=len(names), labels=labels, label_size=text)[0]
    top = compose.solid((head, body.shape[1]))
    top = compose.label(top, "Desk Derby · how the racers look", "tl", size=round(text * 1.4),
                        color=theme.FG)  # fmt: skip
    top = compose.label(top, "level 1: detail parts, lights · level 1+2: + materials",
                        "bl", caps=True, size=text, color=theme.MUTED)  # fmt: skip
    img = np.vstack([top, compose.solid((1, body.shape[1]), theme.LINE), body])
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "compare.png"
    Image.fromarray(img).save(path, optimize=True)
    z = DATA / "zips" / "rfs-91-desk-derby-looks-compare.zip"
    z.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        f.write(path, "compare.png")
    print(path, f"{img.shape[1]}x{img.shape[0]}")
    print(z, f"{z.stat().st_size / 1e6:.1f} MB")


def solos(seconds: float = 10.0) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for nm in objects.ORDER:
        frames, tr, _ = films.solo(nm, race.race_onnx(nm), seconds, look="material")
        path = OUT / f"{nm}_best.mp4"
        video.write_mp4(path, frames, fps=films.FPS, crf=23)
        print(path, f"dist {tr.dist[-1]!r} m after {tr.t[-1]:.1f} s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("compare", "solos"))
    a = p.parse_args()
    if a.what == "compare":
        compare()
    else:
        solos()
