"""The explainer: how balance (11), the catch and the get-up (12) work as one controller, how they
compare, and in which order they go onto the real dog. Simulation only.

    uv run --no-sync python -m experiments.review.explain              writes media/explainer.mp4

The film shows one dog of the practice worlds, shoved three times, with 11's controller alone and
with all stages. It was chosen because each shove wakes another stage (results/shots.json); how
often that goes well is in the tables after it, which draw the stored scores.
"""

import json
from dataclasses import replace

import common  # noqa: F401  (before mujoco)
from common import cards, compose, theme, video

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from ..bench import world
from ..bench.arena import STEP
from ..core.paths import HERE, RESULTS
from . import film

SIZE, FPS = (720, 1280), 25
TOP, TILE = 92, (500, 640)
SLOW, BEFORE, AFTER = 4, 0.15, 1.25  # times slower, from so long before shove 2 to so long after
OPENING = 3.0  # s
STAGES = {"balance": "balance", "catch": "catch", "settle": "hold still", "get up": "get up"}


def read(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def three_shoves(shot: dict) -> world.Fall:
    way = np.radians(shot["way_deg"])
    pushes = zip(shot["at"], shot["strength"], way, strict=True)
    shoves = tuple((t, j * np.cos(a), j * np.sin(a), 0.0) for t, j, a in pushes)
    return replace(world.draw(*shot["dog"]), shoves=shoves)


def ribbon(now: str) -> np.ndarray:
    """The four stages under the film; the one at work is lit."""
    h, w = SIZE[0] - TOP - TILE[0], SIZE[1] // len(STAGES)
    cells = []
    for stage, name in STAGES.items():
        lit = stage == now
        cell = compose.solid((h, w), theme.PANEL if lit else theme.BG)
        cell = compose.label(cell, name, "c", size=36, caps=True,
                             color=theme.FG if lit else theme.DIM)  # fmt: skip
        if lit:
            compose.accent_bar(cell, width=6)
        compose.hairline(cell, x=w - 1)
        cells.append(compose.hairline(cell, y=0))
    return np.hstack(cells)


def says(t: float, shot: dict, stage: str, up_again: float) -> str:
    (one, two, three), (a, b, c) = shot["at"], shot["strength"]
    if t < one:
        return "The same dog and the same three shoves. The lines are its 12 leg commands."
    if t < two - BEFORE:
        return f"Shove 1, {a} N·s: balance is enough. The other stages stay off."
    if t < two + AFTER:
        return f"Shove 2, {b} N·s: the catch drops the body low and spreads the legs."
    if t < three - 0.1:
        return "Caught: it never rolled over. Without the catch it did, and it stays down."
    if stage in ("balance", "catch") and t < up_again:
        return f"Shove 3, {c} N·s: too hard to catch, so the dog rolls over."
    if t < up_again:
        return "It waits until it lies still, then gets up slowly."
    return "Standing, and balancing again."


def the_film(opening: float = OPENING) -> list[np.ndarray]:
    shot = read("shots")["three shoves"]
    w = three_shoves(shot)
    runs = [film.run(name, w, shot["until"]) for name in ("balance", "policy")]
    tiles = [film.shoot(r, w, TILE, color=color, fps=1 / STEP, distance=0.55)
             for r, color in zip(runs, (theme.FG, theme.ACCENT), strict=True)]  # fmt: skip
    names = ("project 11: balance alone", "projects 11 + 12 together")
    both = compose.grid(tiles, cols=2, labels=names, highlight=1)
    phases, two, out, k = runs[1].phases, shot["at"][1], [], 0.0
    ribbons = {stage: ribbon(stage) for stage in STAGES}
    k = -opening / STEP  # the first frame stays a moment, to read
    while k < len(both):
        t = max(int(k), 0) * STEP
        stage = [p for at, p in phases if at <= t + 1e-9][-1]
        top = compose.solid((TOP, SIZE[1]))
        top = compose.label(top, says(t, shot, stage, phases[-1][0]), (24, 30), size=28)
        slow = two - BEFORE <= t < two + AFTER
        if slow:
            top = compose.label(top, f"{SLOW}x slower", (SIZE[1] - 170, 36), size=18, caps=True,
                                color=theme.MUTED)  # fmt: skip
        out.append(np.vstack([top, both[max(int(k), 0)][: TILE[0], : SIZE[1]], ribbons[stage]]))
        k += 1 / STEP / FPS / (SLOW if slow else 1)
    return out


def table(title: str, head: list[str], rows: list[list[str]], at: list[int], note: str = "",
          lit: int | None = None) -> np.ndarray:  # fmt: skip
    """A still with a title, a table and a line under it. ``at``: where each column starts."""
    h, w = SIZE
    sheet = Image.new("RGB", (w, h), theme.rgb(theme.BG))
    pen = ImageDraw.Draw(sheet)
    pen.text((60, 52), title, font=theme.font(38, weight="semibold"), fill=theme.rgb(theme.FG))
    y, step = 140, min(84, (h - 270) // len(rows))
    for x, text in zip(at, head, strict=True):
        compose.draw_tracked(pen, (x, y), text.upper(), theme.font(18, mono=True),
                             theme.rgb(theme.MUTED))  # fmt: skip
    y += 40
    for k, row in enumerate(rows):
        pen.line((60, y, w - 60, y), fill=theme.rgb(theme.LINE))
        if k == lit:
            pen.rectangle((60, y + 1, w - 60, y + step - 1), fill=theme.rgb(theme.PANEL))
            pen.rectangle((60, y + 1, 65, y + step - 1), fill=theme.rgb(theme.ACCENT))
        for c, (x, text) in enumerate(zip(at, row, strict=True)):
            fnt = theme.font(24, weight="regular" if c else "semibold")
            pen.text((x, y + step // 2), text, font=fnt, anchor="lm",
                     fill=theme.rgb(theme.FG))  # fmt: skip
        y += step
    pen.line((60, y, w - 60, y), fill=theme.rgb(theme.LINE))
    pen.multiline_text((60, y + 22), note, font=theme.font(22), fill=theme.rgb(theme.MUTED),
                       spacing=8)  # fmt: skip
    return np.asarray(sheet)


def how_it_fits() -> np.ndarray:
    lean = read("catch")["numbers"]["lean"]
    rows = [
        ["Balance", "as long as the dog stands", "keeps the body level", "11"],
        ["Catch", f"about to lean past {lean:.0f}°", "drops low and spreads the legs", "12"],
        ["Hold still", "after a catch or a fall", "waits until the dog lies still", "12"],
        ["Get up", "once it lies still", "stands up slowly, then back to balance", "12"],
    ]
    note = "Only one stage sends commands at a time, 50 times a second, to the same 15 joints."
    return table("One controller, four stages", ["stage", "when", "what it does", "project"],
                 rows, [84, 270, 620, 1110], note)  # fmt: skip


def shoved() -> np.ndarray:
    """Dogs standing at the end, by how hard the shove was."""
    board = read("score")
    shoves = [t for t in board["scores"]["policy"] if "N·s" in t]
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=160, layout="constrained")
    for name, text, color in (("balance", "balance alone", theme.MUTED),
                              ("policy", "all stages", theme.ACCENT)):  # fmt: skip
        y = [100 * board["scores"][name][t]["stood"] / board["worlds"] for t in shoves]
        x = [float(t.split()[0]) for t in shoves]
        ax.plot(x, y, color=color, lw=2.4, marker="o")
        off = (0, 12 if y[-1] > 50 else -22)
        ax.annotate(text, (x[-1], y[-1]), off, textcoords="offset points", ha="right",
                    color=color)  # fmt: skip
    ax.set_xticks(x)
    ax.set_xlim(1.5, 4.1)
    ax.set_ylim(0, 112)
    ax.set_xlabel("one shove, N·s")
    ax.set_ylabel(f"standing at the end, % of {board['worlds']}")
    theme.style_axes(ax)
    ax.set_title(
        "With all stages the dog ended on its feet after every one of 1000 shoves", loc="left"
    )
    img = compose.letterbox(compose.resize(compose.figure_to_array(fig), (630, 1120)), SIZE)
    plt.close(fig)
    return img


def options() -> list[list[str]]:
    """The ways to get up that we have, with the same catch before them (not the community's)."""
    score, dropped = read("score")["scores"], read("dropped")["scores"]
    out = []
    for name, tests in (("Written by hand", score["recover"]), ("Trained, kept", score["policy"]),
                        ("Trained, longer", dropped["policy"]),
                        ("Community", score["community"])):  # fmt: skip
        *usual, worst = (t["stood"] for t in tests.values())
        turns, jump = tests["floor"]["reversals"], tests["floor"]["jump_deg"]
        out.append([name, f"{sum(usual)}", f"{worst}", f"{turns[0]:.2f}  ({turns[1]:.2f})",
                    f"{jump[0]:.1f}°"])  # fmt: skip
    return out


def on_the_dog() -> np.ndarray:
    steps = read("steps")
    catch, rise = steps["catch"][0], steps["get up"][0]
    rows = [
        ["1  Measure", "how strong, fast and late the real servos are, with the dog hanging"],
        ["2  Listen", "the controller runs on the dog's computer and sends nothing"],
        ["3  In the air", "the get-up written by hand, played while the dog hangs"],
        ["4  Balance", "on the floor, then small pushes by hand"],
        ["5  Get up", "from its side and its back, on a soft mat"],
        ["6  Catch", f"last: its commands jump about {catch:.0f}°, the get-up's about {rise:.0f}°"],
        ["7  Trained", "only if the get-up written by hand needs correcting"],
    ]
    return table(
        "The order on the real dog",
        ["step", "what happens"],
        rows,
        [84, 300],
        "None of this has been done yet. Each step waits for the one before it.",
    )


def main() -> None:
    kinds = table(
        "Four ways to get up, in simulation. By hand goes first on the real dog",
        ["get-up", "stood of 2200", "all wrong, of 200", "direction changes", "largest step"],
        options(), [84, 350, 560, 820, 1070],
        "All wrong: weak, late servos, a slippery floor and extra weight, all at once.\n"
        "Direction changes per joint and second: the middle dog (nine in ten stay under).",
        lit=0,
    )  # fmt: skip
    parts = [
        cards.title_card(12, "dog-fall-recover", "Balance, catch, get up: how the parts work "
                         "as one, in simulation", size=SIZE, seconds=3, fps=FPS),
        video.hold(how_it_fits(), 9, FPS),
        the_film(),
        video.hold(shoved(), 8, FPS),
        video.hold(kinds, 12, FPS),
        video.hold(on_the_dog(), 13, FPS),
        cards.end_card(12, size=SIZE, fps=FPS),
    ]  # fmt: skip
    video.write_mp4(HERE / "media" / "explainer.mp4", video.concat(*parts), fps=FPS)


if __name__ == "__main__":
    main()
