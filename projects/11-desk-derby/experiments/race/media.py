"""The project's three media files (demo.py calls main):

  chart.png  the learning ladder (chart.py)
  hero.gif   the race's first seconds from one fixed camera over the first metres, all five
             lanes, leader in ACCENT, a clock and each finisher's place (< 5 MB)
  long.mp4   title card, the full race film (race.py layout), the chart, end card

Every frame is a CPU replay of the racers' best checkpoints (race.RACE_RUNS, picked by
cpu_eval); every number is measured by the replay on screen or read from data/eval.

  cd projects/11-desk-derby
  uv run --no-sync python -m experiments.race.media [--quick]
"""

from __future__ import annotations

import argparse
import json

import common  # noqa: F401  (headless GL; import before mujoco)
from common import cards, compose, paths, render, theme, video

import numpy as np
from PIL import Image

from ..core import objects
from ..core.paths import DATA, HERE, MEDIA
from . import chart, films, race

NN = paths.project_number(HERE / "demo.py")
TITLE = "Desk Derby"
QUESTION = "Five office objects, their own motors, one PPO recipe: which one learns to race?"
FINISH = 3.0  # m; set from the CPU evals (data/eval/*/best.json): leaders reach it in 10-15 s
HERO_S = 13.0  # + a 1 s hold: a 14 s loop; the cabinet finishes at 9.5 s, the next two by 13.7 s


def hero(quick: bool = False) -> None:
    names = list(objects.ORDER)
    onnxs = [race.race_onnx(nm) for nm in names]

    def fixed(d, drivers):
        return render.free_camera((1.4, 0.0, 0.25), 6.0, 196.0, -21.0)

    secs = 4.0 if quick else HERO_S
    wide, _, tracks, orders = race.race(names, onnxs, FINISH, secs, wide_size=(720, 1280),
                                        wide_cam=fixed, tiles=False, label_px=None)  # fmt: skip
    out = []
    for i, f in enumerate(wide):
        order, fin = orders[i]
        f = compose.label(f, "DESK DERBY", "tl", caps=True, color=theme.FG)
        f = compose.label(f, f"t {tracks[0].t[i]:4.1f} s", "tr", mono=True, color=theme.FG)
        lines = [f"{race.ORD[p]}  {objects.RACERS[names[k]][0].title.lower():15s}"
                 f"{fin[k]:5.1f} s" for p, k in enumerate(sorted(fin, key=fin.get))]  # fmt: skip
        if lines:
            f = compose.label(f, "\n".join(lines), "bl", mono=True, color=theme.FG)
        out.append(f)
    out += video.hold(out[-1], 1.0, films.FPS)
    path = MEDIA / "hero.gif"
    video.write_gif(path, out, fps=films.FPS, gif_fps=15, width=720)
    print(path, f"{path.stat().st_size / 1e6:.1f} MB")


def long(quick: bool = False) -> None:
    names = list(objects.ORDER)
    onnxs = [race.race_onnx(nm) for nm in names]
    secs = 4.0 if quick else 24.0
    wide, tiles, tracks, orders = race.race(names, onnxs, FINISH, secs)
    film = race.compose_film(names, wide, tiles, tracks, orders, FINISH)
    h, w = film[0].shape[:2]
    img = Image.open(MEDIA / "chart.png").convert("RGB")
    s = min((w - 160) / img.width, (h - 120) / img.height)
    img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    chart_frame = compose.letterbox(np.asarray(img), (h, w))
    path = MEDIA / "long.mp4"
    video.write_mp4(path, video.concat(
        cards.title_card(NN, TITLE, QUESTION, size=(h, w), seconds=2.5, fps=films.FPS),
        film,
        video.hold(film[-1], 1.5, films.FPS),
        video.fade(video.hold(chart_frame, 5.0, films.FPS), n_in=8),
        cards.end_card(NN, size=(h, w), seconds=1.5, fps=films.FPS),
    ), fps=films.FPS)  # fmt: skip
    (DATA / "race").mkdir(parents=True, exist_ok=True)
    order, fin = orders[-1]
    res = [{"racer": names[k], "time_s": fin.get(k), "dist_end_m": tracks[k].dist[-1]}
           for k in order]  # fmt: skip
    (DATA / "race" / "long.json").write_text(json.dumps(
        {"finish_m": FINISH, "seconds": secs, "places": res,
         "checkpoints": {nm: str(o.relative_to(HERE)) for nm, o in zip(names, onnxs, strict=True)}},
        indent=1) + "\n")  # fmt: skip
    print(path)


def main(quick: bool = False, only: str = "chart,hero,long") -> None:
    parts = only.split(",")
    if "chart" in parts:
        chart.main()
    if "hero" in parts:
        hero(quick)
    if "long" in parts:
        long(quick)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="chart,hero,long")
    a = ap.parse_args()
    main(a.quick, a.only)
