"""The charts, drawn from results/*.json."""

import json

import common  # noqa: F401
from common import theme

import matplotlib.pyplot as plt

from ..core.paths import RESULTS
from .film import GROUPS

# the runs with a controller in them; our dances are shown in their calmest setting
MOTIONS = ("Walk 0.5 m/s", "Walk 1 m/s", "Dance 102", "Gangnam Style",
           "Street, Baseline", "Temple, Baseline")  # fmt: skip


def read(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def grouped(by_part: dict[str, float]) -> dict[str, float]:
    """The busiest of the joints that make up each group; groups the robot lacks are left out."""
    out = {g: [by_part[p] for p in parts if p in by_part] for g, parts in GROUPS.items()}
    return {g: max(v) for g, v in out.items() if v}


def headroom(text: float = 10.0):
    """Every motion's demand on every kind of joint, against the 29-joint robot's motor curves."""
    rows = read("strength")
    levels = {m: grouped(rows[m].get("on_rev_1_0", {"motor": rows[m]["motor"]["p99"]})["motor"])
              for m in MOTIONS}  # fmt: skip
    worst = {g: max(v.get(g, 0) for v in levels.values()) for g in GROUPS}
    order = sorted(GROUPS, key=worst.get)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=160, layout="constrained")
    for y, g in enumerate(order):
        hot = g == order[-1]
        points = [100 * v[g] for v in levels.values() if g in v]
        color = theme.ACCENT if hot else theme.MUTED
        ax.plot([0, max(points)], [y, y], color=theme.LINE, lw=1, zorder=1)
        ax.plot(points, [y] * len(points), "o", ms=6, color=color, zorder=2)
        theme.end_label(ax, max(points), y, f"{max(points):.0f}", color, dx=9, fontsize=text)
    ax.axvline(100, color=theme.FG, lw=1)
    ax.set_yticks(range(len(order)), order)
    ax.set_xlim(0, 125)
    ax.set_xlabel("torque asked for, % of what the motors can give at that speed", fontsize=text)
    theme.style_axes(ax)
    ax.grid(False)
    ax.set_title("The ankle is the first to run out: one dot per walk or dance", loc="left")
    return fig


def weakest(finished: dict[str, list[int]], levels: list[float], tries: int) -> dict[str, float]:
    """For each joint, the lowest level at which it and every level above finished every try."""
    out = {}
    for part, row in finished.items():
        good = None
        for level, done in zip(levels, row, strict=True):
            if done < tries:
                break
            good = level
        out[part] = good
    return out
