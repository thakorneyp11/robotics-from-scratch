"""02 · duck-jump: how high and how far can a 0.74 kg robot duck jump?

Writes into media/:
  hero.gif   6-15 s loop that makes sense with the sound off
  long.mp4   30-60 s: title card, experiment, result chart, end card
  chart.png  the result chart

Run:  make demo P=02-duck-jump
"""

import common  # noqa: F401  (headless GL + ffmpeg setup; import before mujoco)
from common import cards, compose, paths, scene, theme, video

import matplotlib.pyplot as plt
import mujoco
import numpy as np

FPS = 30
NN = paths.project_number(__file__)
MEDIA = paths.media_dir(__file__)
TITLE = "duck-jump"
QUESTION = "How high and how far can a 0.74 kg robot duck jump?"


def build_model() -> mujoco.MjModel:
    """TODO: the scene. scene.themed() adds the skybox, floor, lights and offscreen size."""
    return mujoco.MjModel.from_xml_string(
        scene.themed('<body pos="0 0 0.3"><freejoint/><geom type="sphere" size="0.1" '
                     'material="accent"/></body>')
    )  # fmt: skip


def experiment() -> tuple[list[list[np.ndarray]], list[str], np.ndarray, list[np.ndarray]]:
    """TODO: run the variants. Return (clips, labels, t, metric per variant)."""
    raise NotImplementedError("write the experiment for 02-duck-jump")


def main() -> None:
    clips, labels, t, metrics = experiment()
    colors = [theme.MUTED, theme.FG, theme.ACCENT][-len(clips) :]

    def draw(ax, i):
        for y, c, n in zip(metrics, colors, labels, strict=True):
            ax.plot(t[: i + 1], y[: i + 1], color=c, label=n)
        ax.set_xlim(t[0], t[-1])
        ax.legend(loc="upper left", ncol=len(labels), fontsize=10)

    row = compose.side_by_side(clips, labels=labels)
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
        ax.plot(t, y, color=c, label=n)
    ax.set_title(QUESTION, loc="left")
    ax.legend()
    fig.savefig(MEDIA / "chart.png")


if __name__ == "__main__":
    main()
