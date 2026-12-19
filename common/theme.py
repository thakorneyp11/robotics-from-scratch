"""One visual style for every demo, chart and card in the series: an instrument panel.

Neutral black, hairlines instead of boxes, square corners, one orange accent.
- BG      every canvas, figure and sky
- PANEL   lifted surfaces, the zero of a sequential heatmap
- LINE    hairlines, dividers, grid, axes (1 px)
- DIM     third-rank series and marks
- FG      primary text and the primary series
- MUTED   secondary text, ticks, baselines, file paths (mono)
- ACCENT  the one thing to look at in a frame
- BAD     explicit failure only (a fall, a crash)
OBJECT_MATERIALS (below) colour props in a 3D scene only, never overlays, charts or text.
Live numbers and small labels are mono (labels uppercase); sentences and titles are sans.
This file is the only place in the repo that holds a colour literal (tests/test_style.py).
"""

from functools import cache
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
from PIL import ImageFont

BG = "#08090A"
PANEL = "#111214"
LINE = "#24262A"
DIM = "#4A4D52"
FG = "#EDEDEA"
MUTED = "#7D8085"
ACCENT = "#FF6B35"
BAD = "#E5484D"
FLOOR_LINE = "#1D1F22"  # the scene floor's grid lines (common/scene.py)
# Object materials: the one exception to the palette, for props and objects in a 3D scene only
# (91's racers: cardboard, a laptop, a chair, a steel cabinet, a stapler). Muted and darker
# than ACCENT and BAD, so an object never reads as the highlight or a failure. Overlays, charts,
# cards and text keep the tokens above. Opt-in: nothing in common/ uses them by default.
OBJECT_MATERIALS = {
    "cardboard": "#A58B65",
    "cardboard_edge": "#7E6A4E",
    "tape": "#B0A07F",
    "paper": "#C9C7C0",
    "aluminium": "#A2A5A9",
    "aluminium_dark": "#55585D",
    "screen": "#101215",
    "plastic": "#3B3E43",
    "fabric": "#4E5F73",
    "chrome": "#BEC1C4",
    "steel": "#8A9198",
    "steel_dark": "#50555B",
    "red": "#8A3A33",
}
# Retired: one accent per frame. Kept as an alias only until 01-duck-brain's ~55 uses are
# migrated one by one (design requirements 4.1); new code must not use it.
ACCENT_2 = FG

FONT_DIR = Path(__file__).parent / "assets" / "fonts"
FONT_FILES = {
    ("sans", "regular"): "IBMPlexSans-Regular.ttf",
    ("sans", "semibold"): "IBMPlexSans-SemiBold.ttf",
    ("sans", "bold"): "IBMPlexSans-Bold.ttf",
    ("mono", "regular"): "IBMPlexMono-Regular.ttf",
    ("mono", "medium"): "IBMPlexMono-Medium.ttf",
    ("mono", "semibold"): "IBMPlexMono-SemiBold.ttf",
    ("mono", "bold"): "IBMPlexMono-Bold.ttf",
}
SANS_FAMILY, MONO_FAMILY = "IBM Plex Sans", "IBM Plex Mono"
TRACKING = 0.08  # letter-spacing of uppercase mono labels, in em


def rgb(hex_color: str) -> tuple[int, int, int]:
    """'#RRGGBB' -> (r, g, b) in 0..255."""
    h = hex_color.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def rgba01(hex_color: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    """'#RRGGBB' -> (r, g, b, a) in 0..1, the format MJCF rgba attributes use."""
    r, g, b = rgb(hex_color)
    return (r / 255, g / 255, b / 255, alpha)


def mjcf_rgba(hex_color: str, alpha: float = 1.0) -> str:
    """'#RRGGBB' -> 'r g b a' string for MJCF attributes."""
    return " ".join(f"{c:.3f}" for c in rgba01(hex_color, alpha))


def mix(a: str, b: str, t: float) -> str:
    """Blend two theme colours: t = 0 gives a, t = 1 gives b (as '#RRGGBB')."""
    ca, cb = rgb(a), rgb(b)
    return "#" + "".join(f"{round(x + (y - x) * t):02X}" for x, y in zip(ca, cb, strict=True))


def font_path(mono: bool = False, weight: str = "regular") -> Path:
    family = "mono" if mono else "sans"
    key = (family, weight)
    if key not in FONT_FILES:
        key = (family, "bold" if weight in ("semibold", "bold") else "regular")
    return FONT_DIR / FONT_FILES[key]


@cache
def font(size: int, mono: bool = False, weight: str = "regular") -> ImageFont.FreeTypeFont:
    """Pillow font from the bundled TTFs. weight: regular | semibold | bold (mono: + medium)."""
    return ImageFont.truetype(str(font_path(mono, weight)), size)


def min_text(frame_h: int) -> int:
    """Smallest text size allowed in an asset posted on its own: 1/40 of the frame height."""
    return max(10, -(-frame_h // 40))


def ramp(n: int = 256) -> mpl.colors.Colormap:
    """Sequential colormap PANEL -> ACCENT (heatmaps)."""
    return mpl.colors.LinearSegmentedColormap.from_list("rfs_seq", [PANEL, ACCENT], N=n)


def diverging(n: int = 256) -> mpl.colors.Colormap:
    """Diverging colormap FG -> PANEL -> ACCENT."""
    return mpl.colors.LinearSegmentedColormap.from_list("rfs_div", [FG, PANEL, ACCENT], N=n)


def failure_ramp(n: int = 256) -> mpl.colors.Colormap:
    """Failure-count heatmaps only: BG -> BAD."""
    return mpl.colors.LinearSegmentedColormap.from_list("rfs_bad", [BG, BAD], N=n)


_MPL_APPLIED = False


def apply_mpl() -> None:
    """Register bundled fonts with matplotlib and set the rcParams (idempotent).

    Horizontal grid only, axes and grid in LINE, ticks and axis labels in mono MUTED, colour
    cycle ACCENT, FG, MUTED, DIM. Label lines at their end (``end_label``) instead of a legend.
    """
    global _MPL_APPLIED
    if _MPL_APPLIED:
        return
    for f in FONT_DIR.glob("*.ttf"):
        font_manager.fontManager.addfont(str(f))
    mpl.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": BG,
            "savefig.facecolor": BG,
            "axes.edgecolor": LINE,
            "axes.linewidth": 1.0,
            "axes.labelcolor": MUTED,
            "axes.titlecolor": FG,
            "axes.titleweight": "semibold",
            "axes.titlesize": 13,
            "axes.titlelocation": "left",
            "axes.labelsize": 10,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.prop_cycle": mpl.cycler(color=[ACCENT, FG, MUTED, DIM]),
            "grid.color": LINE,
            "grid.alpha": 1.0,
            "grid.linewidth": 1.0,
            "xtick.color": LINE,
            "ytick.color": LINE,
            "xtick.labelcolor": MUTED,
            "ytick.labelcolor": MUTED,
            "ytick.left": False,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "text.color": FG,
            "legend.frameon": False,
            "legend.labelcolor": FG,
            "lines.linewidth": 2.0,
            "patch.edgecolor": LINE,
            "font.family": "sans-serif",
            "font.sans-serif": [SANS_FAMILY, "DejaVu Sans"],
            "font.monospace": [MONO_FAMILY, "DejaVu Sans Mono"],
            "font.size": 11,
            "image.cmap": "rfs_seq",
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )
    for cmap in (ramp(), diverging(), failure_ramp()):
        if cmap.name not in mpl.colormaps:
            mpl.colormaps.register(cmap)
    _MPL_APPLIED = True


def style_axes(ax) -> None:
    """Mono tick labels and axis labels (rcParams can't set the tick font family)."""
    for t in (*ax.get_xticklabels(), *ax.get_yticklabels()):
        t.set_fontfamily(MONO_FAMILY)
    ax.xaxis.label.set_fontfamily(MONO_FAMILY)
    ax.yaxis.label.set_fontfamily(MONO_FAMILY)


def end_label(ax, x, y, text: str, color: str, dx: float = 6, **kw) -> None:
    """Label a line at its last point (offset ``dx`` points right) instead of a legend."""
    size = kw.pop("fontsize", mpl.rcParams["xtick.labelsize"])
    dy = kw.pop("dy", 0)  # points; nudge labels apart where two lines end close together
    va = kw.pop("va", "center")
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", va=va,
                color=color, fontsize=size, fontfamily=MONO_FAMILY,
                annotation_clip=False, **kw)  # fmt: skip


apply_mpl()
