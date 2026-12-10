"""The project's three media files (demo.py calls main):

  chart.png  the learning ladder (chart.py)
  hero.gif   the race film (race.py layout) at 960x540: until the fourth racer is home (< 5 MB)
  run_*.gif  one per racer: its best checkpoint's solo run (films.solo, 10 s)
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
from common import cards, compose, paths, render, video

import numpy as np
from PIL import Image

from ..core import objects
from ..core.paths import DATA, HERE, MEDIA
from . import chart, films, race

NN = paths.project_number(HERE / "demo.py")
TITLE = "Desk Derby"
QUESTION = "Five office objects, their own motors, one PPO recipe: which one learns to race?"
FINISH = 3.0  # m; set from the CPU evals (data/eval/*/best.json): leaders reach it in 10-15 s
HERO_S = 15.3  # + a 1 s hold: the cabinet finishes at 9.5 s, the laptop (4th) at 15.1 s
HERO_SIZE = (540, 960)  # h, w
HERO_FPS = 10
RUN_S = 10.0  # s, each racer's solo run (as review_clips/3-full)
RUN_SIZE = (480, 480)
RUN_FPS = 10
LOOK = "material"  # world.LOOKS: the racers' detail parts in their object materials


def fixed_cam(d, drivers):
    # back far enough that the winner stays in frame as it runs on past the line
    return render.free_camera((2.2, 0.0, 0.3), 6.6, 196.0, -20.0)


def hero(quick: bool = False) -> None:
    """The race film (race.py layout: wide shot over five follow-cam tiles) rendered natively
    at HERO_SIZE, so its labels stay at 1/40 of the GIF's height."""
    names = list(objects.ORDER)
    onnxs = [race.race_onnx(nm) for nm in names]
    secs = 4.0 if quick else HERO_S
    # a fixed wide camera over the course (the film's follows the pack): halves the GIF
    wide, tiles, tracks, orders = race.race(names, onnxs, FINISH, secs, film=HERO_SIZE,
                                            wide_cam=fixed_cam, look=LOOK)  # fmt: skip
    film = race.compose_film(names, wide, tiles, tracks, orders, FINISH, film=HERO_SIZE)
    film += video.hold(film[-1], 1.0, films.FPS)
    path = MEDIA / "hero.gif"
    video.write_gif(path, film, fps=films.FPS, gif_fps=HERO_FPS, width=HERO_SIZE[1],
                    colors=64, dither="none")  # fmt: skip
    print(path, f"{path.stat().st_size / 1e6:.1f} MB")


def runs(quick: bool = False) -> None:
    """media/run_<racer>.gif: each racer alone on its lane, driven by the checkpoint it races
    with (race.race_onnx), a camera that follows it and the replay's live numbers. The 10 s
    distances go to data/race/runs.json for the README."""
    names = list(objects.ORDER)
    secs = 3.0 if quick else RUN_S
    res = {}
    for nm in names:
        onnx = race.race_onnx(nm)
        frames, tr, info = films.solo(nm, onnx, secs, size=RUN_SIZE, look=LOOK)
        frames += video.hold(frames[-1], 1.0, films.FPS)
        path = MEDIA / f"run_{nm}.gif"
        video.write_gif(path, frames, fps=films.FPS, gif_fps=RUN_FPS, width=RUN_SIZE[1],
                        colors=64, dither="none")  # fmt: skip
        res[nm] = {"checkpoint": str(onnx.relative_to(HERE)), "seconds": secs,
                   "iteration": info.get("iteration"), "env_steps": info.get("env_steps"),
                   "dist_end_m": tr.dist[-1], "up_end": tr.up[-1]}  # fmt: skip
        print(path, f"{path.stat().st_size / 1e6:.1f} MB  dist {tr.dist[-1]:+.2f} m")
    (DATA / "race").mkdir(parents=True, exist_ok=True)
    (DATA / "race" / "runs.json").write_text(json.dumps(res, indent=1) + "\n")


def long(quick: bool = False) -> None:
    names = list(objects.ORDER)
    onnxs = [race.race_onnx(nm) for nm in names]
    secs = 4.0 if quick else 24.0
    wide, tiles, tracks, orders = race.race(names, onnxs, FINISH, secs, look=LOOK)
    film = race.compose_film(names, wide, tiles, tracks, orders, FINISH, free=True)
    del wide, tiles
    h, w = film[0].shape[:2]
    img = Image.open(MEDIA / "chart.png").convert("RGB")
    s = min((w - 160) / img.width, (h - 120) / img.height)
    img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    chart_frame = compose.letterbox(np.asarray(img), (h, w))
    path = MEDIA / "long.mp4"
    # streamed to ffmpeg (an iterator): stacking the 1080p film into one array needs >12 GB
    video.write_mp4(path, iter(video.concat(
        cards.title_card(NN, TITLE, QUESTION, size=(h, w), seconds=2.5, fps=films.FPS),
        film,
        video.hold(film[-1], 1.5, films.FPS),
        video.fade(video.hold(chart_frame, 5.0, films.FPS), n_in=8),
        cards.end_card(NN, size=(h, w), seconds=1.5, fps=films.FPS),
    )), fps=films.FPS)  # fmt: skip
    (DATA / "race").mkdir(parents=True, exist_ok=True)
    order, fin = orders[-1]
    res = [{"racer": names[k], "time_s": fin.get(k), "dist_end_m": tracks[k].dist[-1]}
           for k in order]  # fmt: skip
    (DATA / "race" / "long.json").write_text(json.dumps(
        {"finish_m": FINISH, "seconds": secs, "places": res,
         "checkpoints": {nm: str(o.relative_to(HERE)) for nm, o in zip(names, onnxs, strict=True)}},
        indent=1) + "\n")  # fmt: skip
    print(path)


def main(quick: bool = False, only: str = "chart,hero,runs,long") -> None:
    parts = only.split(",")
    if "chart" in parts:
        chart.main()
    if "hero" in parts:
        hero(quick)
    if "runs" in parts:
        runs(quick)
    if "long" in parts:
        long(quick)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="chart,hero,runs,long")
    a = ap.parse_args()
    main(a.quick, a.only)
