"""11 · dog-balance: keep a small robot dog on its feet on a board that tilts under it.

Writes into media/:
  hero.gif   one world, four contestants: do nothing, the stock balance mode, by hand, trained
  long.mp4   the same on harder worlds, then what training looked like, then the scores
  chart.png  how many attempts each contestant survives as the test gets harder

No robot needed: the trained policy and the scores are in policies/ and results/.

Run:  make demo P=11-dog-balance
"""

import json

import common  # noqa: F401  (headless GL + ffmpeg setup; import before mujoco)
from common import cards, compose, paths, theme, video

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
# contestant on the scoreboard, its name on screen, its colour in charts
CAST = (
    ("hold", "do nothing", theme.DIM),
    ("stock", "stock balance mode", theme.MUTED),
    ("leveller", "written by hand", theme.FG),
    ("policy", "trained", theme.ACCENT),
)
TESTS = {"tilt": "board tilts", "shove": "shoved on flat ground", "both": "both at once"}


def draw_chart(axes, scores: dict, worlds: int, text: float) -> None:
    for ax, (test, title) in zip(axes, TESTS.items(), strict=True):
        ladder = world.LADDERS[test]
        x = [push if test == "shove" else deg for deg, push in ladder]
        for name, label, color in CAST:
            y = [100 * r["survived"] / worlds for r in scores[name][test].values()]
            lead = name == "policy"
            ax.plot(x, y, color=color, marker="o", ms=4, lw=2.4 if lead else 1.5,
                    zorder=3 if lead else 2)  # fmt: skip
            if test == "both":
                theme.end_label(ax, x[-1], y[-1], label, color)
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


def side_by_side(w, size, names=CAST) -> list:
    """The contestants in the same world, the trained one lit."""
    tiles = [film.shoot(name, w, size) for name, _, _ in names]
    cols = 2 if len(names) == 4 else len(names)
    return compose.grid(tiles, cols=cols, labels=[label for _, label, _ in names],
                        highlight=len(names) - 1)  # fmt: skip


def main() -> None:
    board = json.loads((RESULTS / "score.json").read_text())
    shots = json.loads((RESULTS / "shots.json").read_text())

    hero = side_by_side(world.draw(*shots["hero"]), (400, 400))
    video.write_gif(MEDIA / "hero.gif", hero, fps=FPS, gif_fps=15, width=720)

    fig = chart(board["scores"], board["worlds"], shots["finding"])
    fig.savefig(MEDIA / "chart.png")
    frame = compose.letterbox(compose.figure_to_array(fig), WIDE)
    plt.close(fig)

    parts = [cards.title_card(NN, TITLE, QUESTION, size=WIDE, fps=FPS)]
    for shot in shots["long"]:
        parts.append(side_by_side(world.draw(*shot), (360, 640)))
    parts.append(video.hold(frame, 5, FPS))
    parts.append(cards.end_card(NN, size=WIDE, fps=FPS))
    video.write_mp4(MEDIA / "long.mp4", video.concat(*parts), fps=FPS)


if __name__ == "__main__":
    main()
