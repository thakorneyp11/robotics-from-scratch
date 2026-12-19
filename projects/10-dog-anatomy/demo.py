"""10 · dog-anatomy: what is inside a small wheel-legged robot dog, and can it get itself up?

Writes into media/:
  hero.gif   the dog getting up from its side and from its back, at its servos' rated torque
  joints.gif every kind of joint, one at a time, over the range it has in the model
  long.mp4   every kind of joint, then the get-ups, then the torque chart
  chart.png  how little torque the get-up still works with

No robot needed. The get-up motions are replayed from results/ (found by
experiments/rollover/search.py, which takes about an hour).

Run:  make demo P=10-dog-anatomy
"""

import json

import common  # noqa: F401  (headless GL + ffmpeg setup; import before mujoco)
from common import cards, compose, paths, theme, video

import matplotlib.pyplot as plt
from experiments.core import dog
from experiments.review import film
from experiments.rollover import audit, motion, search

FPS = film.FPS
NN = paths.project_number(__file__)
MEDIA = paths.media_dir(__file__)
TITLE = "dog-anatomy"
QUESTION = (
    "What is a small robot dog made of, and can its servos get it back on its feet after a fall?"
)
WIDE = (720, 1280)


def rates(rows: list[dict], start: str) -> tuple[list[float], list[float]]:
    """Torque limit -> share of perturbed worlds the best motion stood up in (0: none found)."""
    levels = sorted({r["torque"] for r in rows if r["start"] == start})
    best = [audit.best(rows, start, t) for t in levels]
    return levels, [100 * b["clean"] / b["tests"] if b else 0.0 for b in best]


def draw_chart(ax, rows: list[dict], text: float) -> None:
    for start, color in (("back", theme.FG), ("side", theme.ACCENT)):
        x, y = rates(rows, start)
        ax.plot(x, y, color=color, marker="o", ms=5)
        theme.end_label(
            ax, x[-1], y[-1] + (5 if start == "side" else -5), f"from its {start}", color
        )
    ax.axvline(dog.RATED_TORQUE, color=theme.LINE, lw=1)
    ax.set_xlim(0.08, 0.53)
    ax.set_ylim(-4, 112)
    ax.set_yticks([0, 50, 100])
    ax.set_xlabel("servo torque limit, N·m (Luwu's model: 0.45)", fontsize=text)
    ax.set_ylabel("stood up, % of 200 tries", fontsize=text)
    theme.style_axes(ax)


def chart(rows: list[dict], text=10.0):
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=160, layout="constrained")
    with plt.rc_context({"font.size": text}):
        draw_chart(ax, rows, text)
    side, back = (audit.lowest_found(rows, s)["torque"] for s in ("side", "back"))
    share = round(100 * max(side, back) / dog.RATED_TORQUE)
    ax.set_title(f"In simulation, it still gets up on {share}% of its servos' torque", loc="left")
    return fig


def main() -> None:
    rows = json.loads(search.path(motion.PUBLISHED).read_text())["rows"]
    picks = {s: audit.best(rows, s, dog.RATED_TORQUE) for s in ("side", "back")}

    tiles = [
        film.get_up(s, r["x"], r["torque"], (540, 540), lead=0.9, title=f"from its {s}")
        for s, r in picks.items()
    ]
    hero = compose.side_by_side(tiles)
    hero += video.hold(hero[-1], 1.3, FPS)
    video.write_gif(MEDIA / "hero.gif", hero, fps=FPS, width=720)

    tour = film.tour(WIDE)
    video.write_gif(MEDIA / "joints.gif", tour[::2], fps=FPS // 2, width=720)

    shots = [tour]
    for s, r in picks.items():
        shots.append(film.get_up(s, r["x"], r["torque"], WIDE, title=f"from its {s}"))
    fig = chart(rows)
    fig.savefig(MEDIA / "chart.png")
    frame = compose.resize(compose.figure_to_array(fig), WIDE)
    plt.close(fig)
    video.write_mp4(
        MEDIA / "long.mp4",
        video.concat(
            cards.title_card(NN, TITLE, QUESTION, size=WIDE, fps=FPS),
            *shots,
            video.hold(frame, 4.0, FPS),
            cards.end_card(NN, size=WIDE, fps=FPS),
        ),
        fps=FPS,
    )


if __name__ == "__main__":
    main()
