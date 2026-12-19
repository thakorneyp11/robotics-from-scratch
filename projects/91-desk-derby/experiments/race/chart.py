"""media/chart.png: the learning ladder. For each racer's race run, every saved checkpoint's
CPU-replay distance along the lane after 20 s (mean of 7 spawn yaws, data/eval/<run>/cpu.jsonl)
against the training it had seen (env steps). The race winner is ACCENT, the rest FG/MUTED/DIM
by final rank, each labelled at its line end.

  cd projects/91-desk-derby
  uv run --no-sync python -m experiments.race.chart
"""

from __future__ import annotations

import json

import common  # noqa: F401
from common import theme

import matplotlib.pyplot as plt

from ..core import objects
from ..core.paths import DATA, MEDIA
from .race import RACE_RUNS


def ladder(racer: str) -> list[dict]:
    kind, seed = RACE_RUNS.get(racer, ("full", 42))
    path = DATA / "eval" / f"race_{racer}_{kind}_s{seed}" / "cpu.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines()]


def main() -> None:
    rows = {nm: ladder(nm) for nm in objects.ORDER}
    best = {nm: max(r["dist_mean"] for r in rs) for nm, rs in rows.items()}
    rank = sorted(best, key=best.get, reverse=True)
    colors = [theme.ACCENT, theme.FG, theme.FG, theme.MUTED, theme.DIM]
    fig, ax = plt.subplots(figsize=(12, 6.4), layout="constrained")
    ends = []
    for i, nm in enumerate(rank):
        rs = rows[nm]
        x = [r["env_steps"] / 1e6 for r in rs]
        y = [r["dist_mean"] for r in rs]
        ax.plot(x, y, color=colors[i], lw=2.6 if i == 0 else 1.8, zorder=10 - i)
        ends.append(
            (x[-1], y[-1], f"{objects.RACERS[nm][0].title}  best {best[nm]:.2f} m", colors[i])
        )
    # nudge end labels apart where lines finish close together
    ends.sort(key=lambda e: e[1])
    last = None
    for x, y, txt, c in ends:
        dy = 0
        if last is not None and y - last < 0.18:
            dy = 9
        theme.end_label(ax, x, y, txt, c, dy=dy)
        last = y
    w = objects.RACERS[rank[0]][0].title.lower()
    if rank[0] == "filing_cabinet":
        w += f", on ±{objects.DRAWER_N:.0f} N drawer motors,"
    ax.set_title(f"The {w} goes furthest: {best[rank[0]]:.2f} m in 20 s", loc="left")
    ax.set_xlabel("training seen (million env steps)")
    ax.set_ylabel("distance after 20 s, CPU replay (m)")
    ax.set_ylim(bottom=min(0.0, min(min(r["dist_mean"] for r in rs) for rs in rows.values())))
    theme.style_axes(ax)
    MEDIA.mkdir(parents=True, exist_ok=True)
    fig.savefig(MEDIA / "chart.png", dpi=150)
    print(MEDIA / "chart.png", {nm: round(best[nm], 3) for nm in rank})


if __name__ == "__main__":
    main()
