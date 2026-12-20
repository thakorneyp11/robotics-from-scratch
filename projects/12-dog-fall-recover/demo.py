"""12 · dog-fall-recover: a small robot dog catches its fall, then gets up slowly.

Writes into media/:
  hero.gif   one fall, two ways up: the community's get-up policy and ours
  catch.gif  one shove in slow motion, without and with the catch
  shoves.gif one dog, three shoves: what balance, the catch and the get-up each do
  long.mp4   three more falls, then the scores
  chart.png  how many dogs stand again, in every test

No robot needed: the motions, the scores and the community's policy are in results/ and policies/.

Run:  make demo P=12-dog-fall-recover
"""

import json

import common  # noqa: F401  (headless GL + ffmpeg setup; import before mujoco)
from common import cards, compose, paths, theme, video

import matplotlib.pyplot as plt
from experiments.bench import world
from experiments.core.paths import RESULTS
from experiments.review import explain, film

NN = paths.project_number(__file__)
MEDIA = paths.media_dir(__file__)
TITLE = "dog-fall-recover"
QUESTION = "Can a small robot dog get up after a fall the way a person does: slowly, not thrashing?"
WIDE = (720, 1280)
GIF_FPS = 12.5
COMMUNITY, OURS = "community policy", "ours"


def two_ways(shot: dict, size, ours: str, other: str = "community",
             labels=(COMMUNITY, OURS), **more) -> list:  # fmt: skip
    """The same fall for both, with each dog's 12 leg commands drawn under it."""
    w = world.draw(shot["test"], shot["number"])
    runs = [film.run(name, w, shot["until"]) for name in (other, ours)]
    tiles = [film.shoot(r, w, size, start=shot["from"], color=color, **more)
             for r, color in zip(runs, (theme.FG, theme.ACCENT), strict=True)]  # fmt: skip
    return compose.grid(tiles, cols=2, labels=labels, highlight=1)


def chart(board: dict, ours: str, title: str):
    """One row a test: how many of the dogs stand at the end."""
    worlds, scores = board["worlds"], board["scores"]
    rows, by_hand = list(scores[ours]), "ours, without the training"
    fig, ax = plt.subplots(figsize=(10, 5), dpi=160, layout="constrained")
    for y, test in enumerate(rows):
        a, b = (100 * scores[name][test]["stood"] / worlds for name in ("community", ours))
        ax.plot([a, b], [y, y], color=theme.LINE, lw=2, zorder=1)
        ax.scatter([a], [y], s=46, color=theme.MUTED, zorder=2)
        hand = 100 * scores["recover"][test]["stood"] / worlds
        ax.scatter([hand], [y], s=46, color=theme.FG, zorder=2)
        ax.scatter([b], [y], s=60, color=theme.ACCENT, zorder=3)
        if b - hand > 5:
            ax.annotate(by_hand, (hand, y), (0, 9), textcoords="offset points", ha="center",
                        color=theme.FG)  # fmt: skip
    first = [100 * scores[name][rows[0]]["stood"] / worlds for name in ("community", ours)]
    ax.annotate(COMMUNITY, (first[0], 0), (0, 9), textcoords="offset points", ha="center",
                color=theme.MUTED)  # fmt: skip
    ax.annotate(OURS, (first[1], 0), (0, 9), textcoords="offset points", ha="right",
                color=theme.ACCENT)  # fmt: skip
    names = {"floor": "dropped on the floor"}
    labels = [names.get(t, f"one shove of {t}" if "N·s" in t else t) for t in rows]
    ax.set_yticks(range(len(rows)), labels)
    ax.set_ylim(len(rows) - 0.5, -0.8)
    ax.set_xlim(0, 103)
    ax.set_xlabel(f"dogs standing at the end, % of {worlds}")
    theme.style_axes(ax)
    ax.grid(False)
    ax.set_title(title, loc="left")
    return fig


def main() -> None:
    board = json.loads((RESULTS / "score.json").read_text())
    shots = json.loads((RESULTS / "shots.json").read_text())
    ours = shots["ours"]

    clip = two_ways(shots["hero"], (540, 480), ours, fps=GIF_FPS)
    video.write_gif(MEDIA / "hero.gif", clip, fps=GIF_FPS, gif_fps=GIF_FPS, width=800,
                    colors=128)  # fmt: skip

    # all 50 recorded poses a second, shown at 12.5 a second: four times slower
    clip = two_ways(shots["catch"], (540, 480), "catch", "balance",
                    labels=("no catch", "with the catch"), fps=50)  # fmt: skip
    video.write_gif(MEDIA / "catch.gif", clip + video.hold(clip[-1], 1.5, GIF_FPS), fps=GIF_FPS,
                    gif_fps=GIF_FPS, width=800, colors=128)  # fmt: skip

    video.write_gif(MEDIA / "shoves.gif", explain.the_film(opening=1), fps=explain.FPS,
                    gif_fps=GIF_FPS, width=720, colors=64)  # fmt: skip

    fig = chart(board, ours, shots["finding"])
    fig.savefig(MEDIA / "chart.png")
    frame = compose.letterbox(compose.resize(compose.figure_to_array(fig), (640, 1280)), WIDE)
    plt.close(fig)

    parts = [cards.title_card(NN, TITLE, QUESTION, size=WIDE, fps=film.FPS)]
    for shot in shots["long"]:
        tiles = two_ways(shot, (720, 640), ours)
        parts.append([f[: WIDE[0], : WIDE[1]] for f in tiles])  # minus the hairline's pixel
    parts.append(video.hold(frame, 5, film.FPS))
    parts.append(cards.end_card(NN, size=WIDE, fps=film.FPS))
    video.write_mp4(MEDIA / "long.mp4", video.concat(*parts), fps=film.FPS)


if __name__ == "__main__":
    main()
