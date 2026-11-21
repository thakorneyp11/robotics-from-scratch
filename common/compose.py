"""Compositing: labels, side-by-side and grid comparisons, chart strips, overlays.

Most demos in the series are comparisons, so ``side_by_side`` and ``grid`` are the
workhorses. ``chart_strip`` renders a matplotlib chart per frame and stacks it under
the video so the curve grows in sync with the motion.

Shape rules (common/theme.py): square corners, 1 px LINE hairlines between things, no
pills. Labels over footage have no background; ``backing=True`` puts a square BG panel at
partial alpha behind one that would not read. Small labels are mono uppercase with
letter-spacing (``caps=True``). A highlighted ("lit") tile or panel gets a solid ACCENT bar
on its left edge (``accent_bar``).
"""

from collections.abc import Callable, Sequence
from typing import Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from .theme import ACCENT, BG, FG, LINE, TRACKING, font, rgb  # noqa: E402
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


def tracked_length(text: str, fnt, tracking: float = TRACKING) -> float:
    """Width of ``text`` drawn with ``tracking`` em of extra space between characters."""
    if not text:
        return 0.0
    gap = tracking * fnt.size
    return sum(fnt.getlength(c) for c in text) + gap * (len(text) - 1)


def draw_tracked(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, fnt,
                 fill, tracking: float = TRACKING, anchor: str = "la") -> None:  # fmt: skip
    """Draw one line with letter-spacing (Pillow has none). ``anchor``: la / ra / ma, or
    the same with ``m`` / ``s`` as the vertical part (the horizontal part sets the start)."""
    x, y = xy
    width = tracked_length(text, fnt, tracking)
    if anchor[0] == "r":
        x -= width
    elif anchor[0] == "m":
        x -= width / 2
    # one shared baseline for every character (a per-glyph top or middle anchor wobbles)
    ascent, descent = fnt.getmetrics()
    base = {"t": y + ascent, "a": y + ascent, "m": y + (ascent - descent) / 2,
            "s": y, "b": y - descent, "d": y - descent}[anchor[1]]  # fmt: skip
    gap = tracking * fnt.size
    for c in text:
        draw.text((x, base), c, font=fnt, fill=fill, anchor="ls")
        x += fnt.getlength(c) + gap


def label(
    frame: np.ndarray,
    text: str,
    pos: Anchor | tuple[int, int] = "tl",
    size: int | None = None,
    color: str = FG,
    mono: bool = False,
    weight: str = "semibold",
    backing: bool = False,
    backing_alpha: float = 0.75,
    caps: bool = False,
    margin: int | None = None,
    pill: bool | None = None,
    **_retired,
) -> np.ndarray:
    """Draw ``text`` on a copy of ``frame``. ``pos`` is an anchor or pixel (x, y).

    ``size`` defaults to ~1/28 of the frame height (never under 1/40). No background unless
    ``backing``: a square BG panel at ``backing_alpha``. ``caps`` = a small label: mono,
    uppercase, letter-spaced. ``pill`` is the retired name of ``backing``.
    """
    if pill is not None:
        backing = pill
    h, w = frame.shape[:2]
    size = max(size or max(14, h // 28), max(10, -(-h // 40)))
    margin = size // 2 if margin is None else margin
    if caps:
        mono, text = True, text.upper()
        weight = "medium" if weight == "semibold" else weight
    fnt = font(size, mono=mono, weight=weight)
    img = Image.fromarray(frame).convert("RGBA")
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    lines = text.split("\n")
    line_h = size + size // 4
    if caps:
        tw = max(tracked_length(ln, fnt) for ln in lines)
        x0, y0, th = 0, 0, line_h * len(lines) - size // 4
    else:
        x0, y0, x1, y1 = draw.multiline_textbbox((0, 0), text, font=fnt, spacing=size // 4)
        tw, th = x1 - x0, y1 - y0
    pad_x, pad_y = (size // 2, size // 3) if backing else (0, 0)
    box = (int(tw) + 2 * pad_x, int(th) + 2 * pad_y)
    x, y = _anchor_xy(pos, box, (h, w), margin)
    if backing:
        draw.rectangle((x, y, x + box[0], y + box[1]), fill=(*rgb(BG), int(255 * backing_alpha)))
    fill = (*rgb(color), 255)
    if caps:
        for i, ln in enumerate(lines):
            draw_tracked(draw, (x + pad_x, y + pad_y + i * line_h), ln, fnt, fill, anchor="lt")
    else:
        draw.multiline_text((x + pad_x - x0, y + pad_y - y0), text, font=fnt, fill=fill,
                            spacing=size // 4)  # fmt: skip
    # a writable array: callers draw hairlines / accent bars on it in place
    return np.array(Image.alpha_composite(img, layer).convert("RGB"))


def accent_bar(frame: np.ndarray, x: int = 0, y0: int = 0, y1: int | None = None,
               width: int | None = None) -> np.ndarray:  # fmt: skip
    """The lit state: a solid ACCENT bar on a tile's or panel's left edge (in place)."""
    h = frame.shape[0]
    width = width or max(3, h // 180)
    frame[y0 : (h if y1 is None else y1), x : x + width] = rgb(ACCENT)
    return frame


def hairline(frame: np.ndarray, *, x: int | None = None, y: int | None = None,
             color: str = LINE) -> np.ndarray:  # fmt: skip
    """A 1 px LINE separator across the frame at column ``x`` or row ``y`` (in place)."""
    if x is not None:
        frame[:, x] = rgb(color)
    if y is not None:
        frame[y, :] = rgb(color)
    return frame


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
    gap: int = 1,
    label_pos: Anchor = "tl",
    label_size: int | None = None,
    bg: str = BG,
    highlight: int | None = None,
) -> list[np.ndarray]:
    """Clips placed left-to-right, split by 1 px hairlines. Shorter clips hold their last
    frame; shorter frames are letterboxed to the tallest height. ``highlight``: see grid."""
    return grid(clips, cols=len(clips), labels=labels, gap=gap, label_pos=label_pos,
                label_size=label_size, bg=bg, highlight=highlight)  # fmt: skip


def grid(
    clips: Sequence[Clip],
    cols: int,
    labels: Sequence[str] | None = None,
    gap: int = 1,
    label_pos: Anchor = "tl",
    label_size: int | None = None,
    bg: str = BG,
    highlight: int | None = None,
) -> list[np.ndarray]:
    """Clips in a ``cols``-wide grid, row-major, split by ``gap`` px LINE hairlines. Cells
    are sized to the largest clip. Labels are tile titles: mono uppercase FG, no backing.
    ``highlight`` = the one tile carrying the accent (ACCENT title + left accent bar)."""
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
        canvas = solid((H, W), LINE if gap else bg)
        for k, clip in enumerate(padded):
            cell = clip[i]
            if cell.shape[:2] != (ch, cw):
                cell = letterbox(cell, (ch, cw), bg)
            lit = highlight == k
            if labels is not None and labels[k]:
                cell = label(cell, labels[k], pos=label_pos, size=label_size, caps=True,
                             color=ACCENT if lit else FG)  # fmt: skip
            if lit:
                cell = accent_bar(cell.copy())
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
    min_text_px: int | None = None,
) -> list[np.ndarray]:
    """``n`` chart images of ``size`` (h, w): ``draw_fn(ax, i)`` draws frame ``i``.

    One figure is reused and the axes are cleared between frames, so a few hundred
    frames take seconds, not minutes. ``min_text_px``: the smallest text in the chart
    (ticks, axis labels, end labels) in pixels; default 1/40 of ``h``.
    """
    h, w = size
    pt = (min_text_px or max(10, -(-h // 40))) * 72 / dpi
    with plt.rc_context({"xtick.labelsize": pt, "ytick.labelsize": pt,
                         "axes.labelsize": pt, "font.size": pt}):  # fmt: skip
        return _chart_frames(n, draw_fn, (h, w), dpi, setup_fn)


def _chart_frames(n, draw_fn, size, dpi, setup_fn) -> list[np.ndarray]:
    h, w = size
    # constrained layout keeps the (1/40-of-frame) tick labels inside a short strip
    fig, ax = plt.subplots(figsize=(w / dpi, h / dpi), dpi=dpi, layout="constrained")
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
    # text is sized against the whole stacked frame (1/40 of its height), not the strip
    charts = chart_frames(len(frames), draw_fn, (height, fw), dpi=dpi, setup_fn=setup_fn,
                          min_text_px=max(10, -(-(fh + height) // 40)))  # fmt: skip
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
