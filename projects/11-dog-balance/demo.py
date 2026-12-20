"""11 · dog-balance: keep a small robot dog on its feet on a board that tilts under it.

Writes into media/:
  hero.gif   one world, four contestants: do nothing, the factory balance mode, trained, by hand
  ground.gif the same four shoved on flat ground
  long.mp4   three harder worlds, then the scores
  chart.png  how many attempts each contestant survives as the test gets harder

No robot needed: the trained policy and the scores are in policies/ and results/.

Run:  make demo P=11-dog-balance
"""

import json

import common  # noqa: F401  (headless GL + ffmpeg setup; import before mujoco)
from common import cards, compose, paths, render, theme, video

import matplotlib.pyplot as plt
from experiments.bench import world
from experiments.core.paths import RESULTS
from experiments.review import film

FPS = film.FPS
NN = paths.project_number(__file__)
MEDIA = paths.media_dir(__file__)
TITLE = "dog-balance"
QUESTION = "Can a small robot dog keep its feet on a board that tilts under it, while being shoved?"
WIDE = (720, 1280)
GIF_FPS = 12
# the GIFs' cameras, closer than film.camera: on the board, on the ground
CLOSE = {
    "hero": render.free_camera((0.01, 0, 0.05), 0.58, 125, -17),
    "ground": render.free_camera((0.04, 0.03, 0.075), 0.48, 125, -17),
}
# contestant on the scoreboard, its name on screen; the winner is last and lit
CAST = (
    ("hold", "do nothing"),
    ("factory", "factory balance mode"),
    ("policy", "our trained policy"),
    ("leveller", "written by hand"),
)
# in the chart: its name, colour, and where its label goes (panel, x, y, side of the point)
LINES = (
    ("hold", "do nothing", theme.DIM, ("tilt", 25, 28, 1)),
    ("factory", "factory mode", theme.DIM, ("tilt", 19.4, 14, -1)),
    ("stance", "wide stance, held still", theme.MUTED, ("both", 30, 23, 1)),
    ("policy", "trained", theme.FG, ("both", 30, 2, 1)),
    ("leveller", "written by hand", theme.ACCENT, ("both", 30, 33, 1)),
)
TESTS = {"tilt": "board tilts", "shove": "shoved on flat ground", "both": "both at once"}


def draw_chart(axes, scores: dict, worlds: int, text: float) -> None:
    for ax, (test, title) in zip(axes, TESTS.items(), strict=True):
        ladder = world.LADDERS[test]
        x = [push if test == "shove" else deg for deg, push in ladder]
        for name, label, color, (panel, lx, ly, side) in LINES:
            y = [100 * r["survived"] / worlds for r in scores[name][test].values()]
            lead = name == "leveller"
            ax.plot(x, y, color=color, marker="o", ms=4, lw=2.4 if lead else 1.5,
                    zorder=3 if lead else 2)  # fmt: skip
            if test == panel:
                theme.end_label(ax, lx, ly, label, color, dx=6 * side,
                                ha="left" if side > 0 else "right")  # fmt: skip
        ax.set_title(title, loc="left", fontsize=text, color=theme.MUTED)
        ax.set_ylim(-4, 104)
        ax.set_yticks([0, 50, 100])
        ax.set_xlabel("one shove, N·s" if test == "shove" else "furthest tilt, degrees",
                      fontsize=text)  # fmt: skip
        theme.style_axes(ax)
    axes[0].set_ylabel("survived 10 s, %", fontsize=text)


def chart(scores: dict, worlds: int, title: str, text: float = 10.0):
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.2), dpi=160, layout="constrained", sharey=True)
    with plt.rc_context({"font.size": text}):
        draw_chart(axes, scores, worlds, text)
    fig.suptitle(title, x=0.01, ha="left")
    return fig


def side_by_side(w, size, names=CAST, **camera) -> list:
    """The contestants in the same world, the winner lit."""
    tiles = [film.shoot(name, w, size, **camera) for name, _ in names]
    cols = 2 if len(names) == 4 else len(names)
    return compose.grid(tiles, cols=cols, labels=[label for _, label in names],
                        highlight=len(names) - 1)  # fmt: skip


def main() -> None:
    board = json.loads((RESULTS / "score.json").read_text())
    shots = json.loads((RESULTS / "shots.json").read_text())

    for name, view in CLOSE.items():
        clip = side_by_side(world.draw(*shots[name]), (540, 960), view=view, fps=GIF_FPS)
        video.write_gif(MEDIA / f"{name}.gif", clip, fps=GIF_FPS, gif_fps=GIF_FPS, width=800,
                        colors=128)  # fmt: skip

    fig = chart(board["scores"], board["worlds"], shots["finding"])
    fig.savefig(MEDIA / "chart.png")
    frame = compose.figure_to_array(fig)
    high = round(frame.shape[0] * WIDE[1] / frame.shape[1])
    frame = compose.letterbox(compose.resize(frame, (high, WIDE[1])), WIDE)
    plt.close(fig)

    parts = [cards.title_card(NN, TITLE, QUESTION, size=WIDE, fps=FPS)]
    for shot in shots["long"]:
        tiles = side_by_side(world.draw(*shot), (360, 640))
        parts.append([f[: WIDE[0], : WIDE[1]] for f in tiles])  # minus the hairline's pixel
    parts.append(video.hold(frame, 5, FPS))
    parts.append(cards.end_card(NN, size=WIDE, fps=FPS))
    video.write_mp4(MEDIA / "long.mp4", video.concat(*parts), fps=FPS)


if __name__ == "__main__":
    main()
