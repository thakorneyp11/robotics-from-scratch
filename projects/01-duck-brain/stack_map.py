"""One-page map of the duck's control stack: every arrow, in sim and on the robot.

uv run python stack_map.py [--duck open]   -> media/<duck>/stack_map.png

The rows, headers and pins come from the duck (`Duck.stack_map`, e.g. ducks/open_duck.py);
citations are file:line at the SHAs pinned in fetch_vendor.py.
"""

import argparse

import common  # noqa: F401
from common import theme

import matplotlib.pyplot as plt
from ducks import Duck, add_duck_arg, get_duck
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def draw(path, duck: Duck | None = None) -> None:
    duck = duck or get_duck()
    duck.require("stack_map")
    sm = duck.stack_map
    W, H = 19.2, 12.0
    fig = plt.figure(figsize=(W, H), dpi=100)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    fig.patch.set_facecolor(theme.BG)

    ax.text(0.6, 0.55, "#RoboticsFromScratch 01", color=theme.ACCENT, fontsize=15,
            family="JetBrains Mono", va="top")  # fmt: skip
    ax.text(0.6, 1.0, f"{duck.title}: from IMU to motor", color=theme.FG,
            fontsize=34, weight="bold", va="top")  # fmt: skip
    ax.text(0.6, 1.85, sm.subtitle, color=theme.MUTED, fontsize=15, va="top")  # fmt: skip

    x_stage, x_sim, x_real = 0.6, 3.55, 11.45
    col_w = 7.6
    top, row_h = 3.05, 0.8
    ax.text(x_sim, top - 0.35, sm.sim_head, color=theme.MUTED,
            fontsize=12, family="JetBrains Mono", weight="bold", va="bottom")  # fmt: skip
    ax.text(x_real, top - 0.35, sm.real_head, color=theme.MUTED,
            fontsize=12, family="JetBrains Mono", weight="bold", va="bottom")  # fmt: skip

    for i, s in enumerate(sm.stages):
        y = top + i * row_h
        edge = theme.ACCENT if s.differs else theme.MUTED
        box = FancyBboxPatch((x_stage, y + 0.06), 2.55, row_h - 0.2,
                             boxstyle="round,pad=0,rounding_size=0.12",
                             fc=theme.PANEL, ec=edge, lw=2.0)  # fmt: skip
        ax.add_patch(box)
        ax.text(
            x_stage + 1.275,
            y + row_h / 2 - 0.04,
            s.name,
            ha="center",
            va="center",
            color=theme.ACCENT if s.differs else theme.FG,
            fontsize=14,
            weight="semibold",
        )
        if i < len(sm.stages) - 1:
            ax.add_patch(FancyArrowPatch((x_stage + 1.275, y + row_h - 0.14),
                                         (x_stage + 1.275, y + row_h + 0.06),
                                         arrowstyle="-|>", mutation_scale=12,
                                         color=theme.MUTED, lw=1.2))  # fmt: skip
        for x, text, ref in ((x_sim, s.sim, s.sim_ref), (x_real, s.real, s.real_ref)):
            ax.text(x, y + 0.2, _fit(text, col_w), color=theme.FG, fontsize=12, va="center")
            ax.text(x, y + 0.5, ref, color=theme.ACCENT_2, fontsize=10.5,
                    family="JetBrains Mono", va="center")  # fmt: skip
        ax.plot([x_sim, W - 0.6], [y + row_h - 0.07] * 2, color=theme.PANEL, lw=1)

    foot = top + len(sm.stages) * row_h + 0.25
    ax.text(0.6, foot, sm.pins, color=theme.MUTED, fontsize=11,
            family="JetBrains Mono", va="top")  # fmt: skip
    fig.savefig(path, facecolor=theme.BG, dpi=100)
    plt.close(fig)


def _fit(text: str, width_in: float, size: float = 12) -> str:
    """Hard cap: about 0.55 em per character at this size."""
    max_chars = int(width_in * 72 / (size * 0.55))
    return text if len(text) <= max_chars else text[: max_chars - 1] + "…"


if __name__ == "__main__":
    duck = get_duck(add_duck_arg(argparse.ArgumentParser()).parse_args().duck)
    duck.require("stack_map")
    out = duck.media_dir / "stack_map.png"
    draw(out, duck)
    print(f"wrote {out}")
