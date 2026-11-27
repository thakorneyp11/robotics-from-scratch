"""03 · duck-sprint-jump: TODO one-line question.

Writes into media/:
  hero.gif   6-15 s loop that makes sense with the sound off
  long.mp4   30-60 s: title card, experiment, result chart, end card
  chart.png  the result chart

Run:  make demo P=03-duck-sprint-jump
"""

import common  # noqa: F401  (headless GL + ffmpeg setup; import before mujoco)
from common import cards, compose, paths, scene, theme, video

import matplotlib.pyplot as plt
import mujoco
import numpy as np

FPS = 30
NN = paths.project_number(__file__)
MEDIA = paths.media_dir(__file__)
TITLE = "duck-sprint-jump"
QUESTION = "TODO: the one-line question this project answers."


def build_model() -> mujoco.MjModel:
    """TODO: the scene. scene.themed() adds the skybox, floor, lights and offscreen size."""
    return mujoco.MjModel.from_xml_string(
        scene.themed('<body pos="0 0 0.3"><freejoint/><geom type="sphere" size="0.1" '
                     'material="accent"/></body>')
    )  # fmt: skip


def experiment() -> tuple[list[list[np.ndarray]], list[str], np.ndarray, list[np.ndarray]]:
    """TODO: run the variants. Return (clips, labels, t, metric per variant)."""
    raise NotImplementedError("write the experiment for 03-duck-sprint-jump")


def main() -> None:
    clips, labels, t, metrics = experiment()
    colors = [theme.MUTED, theme.FG, theme.ACCENT][-len(clips) :]

    # chart rules (common/theme.py): ACCENT = the result, baselines MUTED / FG / DIM, each
    # line labelled at its end (no legend), horizontal grid only, mono ticks, a title that
    # states the finding, one finding per image
    def draw(ax, i):
        for y, c, n in zip(metrics, colors, labels, strict=True):
            ax.plot(t[: i + 1], y[: i + 1], color=c)
            theme.end_label(ax, t[i], y[i], n, c)
        ax.set_xlim(t[0], t[-1] + 0.18 * (t[-1] - t[0]))  # room for the end labels
        theme.style_axes(ax)

    # tiles split by hairlines; the result's tile carries the accent
    row = compose.side_by_side(clips, labels=labels, highlight=len(clips) - 1)
    body = compose.chart_strip(row, draw)

    video.write_gif(MEDIA / "hero.gif", video.loop_crossfade(row, 8), fps=FPS)
    video.write_mp4(
        MEDIA / "long.mp4",
        video.concat(
            cards.title_card(NN, TITLE, QUESTION, size=body[0].shape[:2], fps=FPS),
            body,
            video.hold(body[-1], 1.5, FPS),
            cards.end_card(NN, size=body[0].shape[:2], fps=FPS),
        ),
        fps=FPS,
    )
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for y, c, n in zip(metrics, colors, labels, strict=True):
        ax.plot(t, y, color=c)
        theme.end_label(ax, t[-1], y[-1], n, c)
    ax.set_title(QUESTION, loc="left")  # replace with a title that states the finding
    theme.style_axes(ax)
    fig.savefig(MEDIA / "chart.png")


if __name__ == "__main__":
    main()
