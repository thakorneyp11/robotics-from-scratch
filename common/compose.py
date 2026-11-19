"""Compositing: labels, side-by-side and grid comparisons, chart strips, overlays.

Most demos in the series are comparisons, so ``side_by_side`` and ``grid`` are the
workhorses. ``chart_strip`` renders a matplotlib chart per frame and stacks it under
the video so the curve grows in sync with the motion.
"""

from collections.abc import Callable, Sequence
from typing import Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from .theme import BG, FG, PANEL, font, rgb  # noqa: E402
from .video import Clip  # noqa: E402

Anchor = Literal["tl", "tc", "tr", "bl", "bc", "br", "c"]


def solid(size: tuple[int, int], color: str = BG) -> np.ndarray:
    """A (h, w, 3) frame filled with ``color``."""
    h, w = size
    f = np.empty((h, w, 3), np.uint8)
    f[:] = rgb(color)
    return f


def _anchor_xy(
    anchor: Anchor | tuple[int, int], box: tuple[int, int], frame: tuple[int, int], margin: int
) -> tuple[int, int]:
    if not isinstance(anchor, str):
        return anchor
    bw, bh = box
    fh, fw = frame
    x = {"l": margin, "c": (fw - bw) // 2, "r": fw - bw - margin}
    y = {"t": margin, "c": (fh - bh) // 2, "b": fh - bh - margin}
    if anchor == "c":
        return x["c"], y["c"]
    return x[anchor[1]], y[anchor[0]]


def label(
    frame: np.ndarray,
    text: str,
    pos: Anchor | tuple[int, int] = "tl",
    size: int | None = None,
    color: str = FG,
    mono: bool = False,
    weight: str = "semibold",
    pill: bool = True,
    pill_color: str = PANEL,
    pill_alpha: float = 0.85,
    margin: int | None = None,
) -> np.ndarray:
    """Draw ``text`` on a copy of ``frame``. ``pos`` is an anchor or pixel (x, y).

    ``size`` defaults to ~1/28 of the frame height. ``pill`` puts a rounded,
    semi-transparent panel behind the text so it reads on any background.
    """
    h, w = frame.shape[:2]
    size = size or max(14, h // 28)
    margin = size // 2 if margin is None else margin
    fnt = font(size, mono=mono, weight=weight)
    img = Image.fromarray(frame).convert("RGBA")
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    x0, y0, x1, y1 = draw.multiline_textbbox((0, 0), text, font=fnt, spacing=size // 4)
    pad_x, pad_y = (size // 2, size // 3) if pill else (0, 0)
    box = (x1 - x0 + 2 * pad_x, y1 - y0 + 2 * pad_y)
    x, y = _anchor_xy(pos, box, (h, w), margin)
    if pill:
        draw.rounded_rectangle(
            (x, y, x + box[0], y + box[1]),
            radius=min(box[1] // 2, size // 2),
            fill=(*rgb(pill_color), int(255 * pill_alpha)),
        )
    draw.multiline_text(
        (x + pad_x - x0, y + pad_y - y0), text, font=fnt, fill=(*rgb(color), 255), spacing=size // 4
    )
    return np.asarray(Image.alpha_composite(img, layer).convert("RGB"))


def label_clip(clip: Clip, text: str | Callable[[int], str], **kw) -> list[np.ndarray]:
    """``label`` every frame; ``text`` may be a function of the frame index (counters)."""
    return [label(f, text(i) if callable(text) else text, **kw) for i, f in enumerate(clip)]


def _pad_length(clips: Sequence[Clip]) -> list[list[np.ndarray]]:
    """Hold each clip's last frame so all clips are as long as the longest."""
    lists = [list(c) for c in clips]
    n = max(len(c) for c in lists)
    return [c + [c[-1]] * (n - len(c)) for c in lists]


def letterbox(frame: np.ndarray, size: tuple[int, int], color: str = BG) -> np.ndarray:
    """Centre ``frame`` on a ``size`` (h, w) canvas (no scaling)."""
    h, w = size
    fh, fw = frame.shape[:2]
    if fh > h or fw > w:
        raise ValueError(f"frame {fw}x{fh} does not fit in {w}x{h}")
    out = solid(size, color)
    y, x = (h - fh) // 2, (w - fw) // 2
    out[y : y + fh, x : x + fw] = frame
    return out


def resize(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize to (h, w) with Lanczos."""
    h, w = size
    return np.asarray(Image.fromarray(frame).resize((w, h), Image.Resampling.LANCZOS))


def side_by_side(
    clips: Sequence[Clip],
    labels: Sequence[str] | None = None,
    gap: int = 8,
    label_pos: Anchor = "tl",
    label_size: int | None = None,
    bg: str = BG,
) -> list[np.ndarray]:
    """Clips placed left-to-right. Shorter clips hold their last frame; shorter
    frames are letterboxed to the tallest height."""
    return grid(clips, cols=len(clips), labels=labels, gap=gap, label_pos=label_pos,
                label_size=label_size, bg=bg)  # fmt: skip


def grid(
    clips: Sequence[Clip],
    cols: int,
    labels: Sequence[str] | None = None,
    gap: int = 8,
    label_pos: Anchor = "tl",
    label_size: int | None = None,
    bg: str = BG,
) -> list[np.ndarray]:
    """Clips in a ``cols``-wide grid, row-major. Cells are sized to the largest clip."""
    if labels is not None and len(labels) != len(clips):
        raise ValueError("need one label per clip")
    padded = _pad_length(clips)
    ch = max(c[0].shape[0] for c in padded)
    cw = max(c[0].shape[1] for c in padded)
    rows = -(-len(padded) // cols)
    H = rows * ch + (rows - 1) * gap
    W = cols * cw + (cols - 1) * gap
    out = []
    for i in range(len(padded[0])):
        canvas = solid((H, W), bg)
        for k, clip in enumerate(padded):
            cell = clip[i]
            if cell.shape[:2] != (ch, cw):
                cell = letterbox(cell, (ch, cw), bg)
            if labels is not None and labels[k]:
                cell = label(cell, labels[k], pos=label_pos, size=label_size)
            r, c = divmod(k, cols)
            y, x = r * (ch + gap), c * (cw + gap)
            canvas[y : y + ch, x : x + cw] = cell
        out.append(canvas)
    return out


def figure_to_array(fig: plt.Figure) -> np.ndarray:
    """Render a matplotlib figure to an (h, w, 3) uint8 array."""
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def chart_frames(
    n: int,
    draw_fn: Callable[[plt.Axes, int], None],
    size: tuple[int, int],
    dpi: int = 100,
    setup_fn: Callable[[plt.Figure, plt.Axes], None] | None = None,
) -> list[np.ndarray]:
    """``n`` chart images of ``size`` (h, w): ``draw_fn(ax, i)`` draws frame ``i``.

    One figure is reused and the axes are cleared between frames, so a few hundred
    frames take seconds, not minutes.
    """
    h, w = size
    fig, ax = plt.subplots(figsize=(w / dpi, h / dpi), dpi=dpi)
    if setup_fn is not None:
        setup_fn(fig, ax)
    out = []
    try:
        for i in range(n):
            ax.clear()
            draw_fn(ax, i)
            img = figure_to_array(fig)
            if img.shape[:2] != (h, w):
                img = resize(img, (h, w))
            out.append(img)
    finally:
        plt.close(fig)
    return out


def chart_strip(
    frames: Clip,
    draw_fn: Callable[[plt.Axes, int], None],
    height: int | None = None,
    dpi: int = 100,
    setup_fn: Callable[[plt.Figure, plt.Axes], None] | None = None,
) -> list[np.ndarray]:
    """Stack a per-frame chart under each video frame.

    ``draw_fn(ax, i)`` should draw the data up to frame ``i`` (e.g. ``ax.plot(t[:i+1],
    y[:i+1])`` with fixed limits), so the chart grows in sync with the video.
    ``height`` defaults to 35% of the frame height.
    """
    frames = list(frames)
    fh, fw = frames[0].shape[:2]
    height = height or int(round(fh * 0.35))
    charts = chart_frames(len(frames), draw_fn, (height, fw), dpi=dpi, setup_fn=setup_fn)
    return [np.concatenate([f, c], axis=0) for f, c in zip(frames, charts, strict=True)]


def vstack(top: Clip, bottom: Clip) -> list[np.ndarray]:
    """Stack two equal-width clips vertically (shorter one holds its last frame)."""
    a, b = _pad_length([top, bottom])
    return [np.concatenate([x, y], axis=0) for x, y in zip(a, b, strict=True)]


def overlay(
    frame: np.ndarray,
    img: np.ndarray,
    pos: Anchor | tuple[int, int] = "br",
    alpha: float = 1.0,
    margin: int = 16,
) -> np.ndarray:
    """Paste ``img`` onto a copy of ``frame`` (picture-in-picture, inset charts)."""
    out = frame.copy()
    ih, iw = img.shape[:2]
    x, y = _anchor_xy(pos, (iw, ih), frame.shape[:2], margin)
    region = out[y : y + ih, x : x + iw]
    if alpha >= 1.0:
        region[:] = img[: region.shape[0], : region.shape[1]]
    else:
        src = img[: region.shape[0], : region.shape[1]].astype(np.float32)
        region[:] = (alpha * src + (1 - alpha) * region.astype(np.float32)).astype(np.uint8)
    return out
