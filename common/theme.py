"""One visual style for every demo, chart and card in the series.

Dark background, one light primary element (FG), one accent colour (ACCENT).
MUTED is for grids, baselines and secondary labels. ACCENT_2 and BAD exist for the
rare second highlighted series or an explicit failure state; prefer ACCENT alone.
"""

from functools import cache
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
from PIL import ImageFont

BG = "#0E1116"
FG = "#E8EAED"
MUTED = "#5F6B7A"
ACCENT = "#FF6B35"
ACCENT_2 = "#7DD3FC"
BAD = "#F43F5E"
PANEL = "#161B22"  # slightly lifted background for chart panels and label pills

FONT_DIR = Path(__file__).parent / "assets" / "fonts"
FONT_FILES = {
    ("sans", "regular"): "Inter-Regular.ttf",
    ("sans", "semibold"): "Inter-SemiBold.ttf",
    ("sans", "bold"): "Inter-Bold.ttf",
    ("mono", "regular"): "JetBrainsMono-Regular.ttf",
    ("mono", "bold"): "JetBrainsMono-Bold.ttf",
}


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


def font_path(mono: bool = False, weight: str = "regular") -> Path:
    family = "mono" if mono else "sans"
    key = (family, weight)
    if key not in FONT_FILES:
        key = (family, "bold" if weight in ("semibold", "bold") else "regular")
    return FONT_DIR / FONT_FILES[key]


@cache
def font(size: int, mono: bool = False, weight: str = "regular") -> ImageFont.FreeTypeFont:
    """Pillow font from the bundled TTFs. weight: regular | semibold | bold."""
    return ImageFont.truetype(str(font_path(mono, weight)), size)


_MPL_APPLIED = False


def apply_mpl() -> None:
    """Register bundled fonts with matplotlib and set the dark rcParams (idempotent)."""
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
            "axes.edgecolor": MUTED,
            "axes.labelcolor": FG,
            "axes.titlecolor": FG,
            "axes.titleweight": "semibold",
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "axes.grid": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.prop_cycle": mpl.cycler(color=[ACCENT, FG, MUTED, ACCENT_2]),
            "grid.color": MUTED,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": FG,
            "ytick.labelcolor": FG,
            "text.color": FG,
            "legend.frameon": False,
            "legend.labelcolor": FG,
            "lines.linewidth": 2.0,
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "DejaVu Sans"],
            "font.monospace": ["JetBrains Mono", "DejaVu Sans Mono"],
            "font.size": 11,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )
    _MPL_APPLIED = True


apply_mpl()
