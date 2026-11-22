"""Title and end cards with the series tag.

title_card("02", "wok-toss", "How much rice comes back?")
end_card("02")

Layout: series tag (mono uppercase, ACCENT), big project number (ACCENT), title (FG),
question (MUTED); at the bottom a full-width LINE hairline with the repo URL on the left and
"NN / 30" on the right in mono MUTED.
"""

import numpy as np
from PIL import Image, ImageDraw

from .compose import draw_tracked
from .render import SQUARE
from .theme import ACCENT, BG, FG, LINE, MUTED, font, rgb
from .video import fade

SERIES_TAG = "#RoboticsFromScratch"
REPO_URL = "github.com/thakorneyp11/robotics-from-scratch"
SERIES_LEN = 30


def series_tag(nn: str | int) -> str:
    return f"{SERIES_TAG} {int(nn):02d}"


def _wrap(draw: ImageDraw.ImageDraw, text: str, fnt, max_width: int) -> list[str]:
    lines: list[str] = []
    for para in text.split("\n"):
        line = ""
        for word in para.split():
            trial = f"{line} {word}".strip()
            if draw.textlength(trial, font=fnt) <= max_width or not line:
                line = trial
            else:
                lines.append(line)
                line = word
        lines.append(line)
    return lines


def _canvas(size: tuple[int, int]) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    h, w = size
    img = Image.new("RGB", (w, h), rgb(BG))
    return img, ImageDraw.Draw(img)


def _footer(draw: ImageDraw.ImageDraw, nn, size: tuple[int, int], u: float, left: int,
            repo_url: str = REPO_URL) -> None:  # fmt: skip
    """Full-width hairline; repo URL left, "NN / 30" right, mono MUTED."""
    h, w = size
    y = h - int(110 * u)
    draw.line((left, y, w - left, y), fill=rgb(LINE), width=max(1, round(u)))
    f = font(max(int(27 * u), -(-h // 40)), mono=True)
    ty = y + int(26 * u)
    draw.text((left, ty), repo_url, font=f, fill=rgb(MUTED), anchor="la")
    draw.text((w - left, ty), f"{int(nn):02d} / {SERIES_LEN}", font=f, fill=rgb(MUTED),
              anchor="ra")  # fmt: skip


def title_frame(
    nn: str | int, title: str, question: str = "", size: tuple[int, int] = SQUARE
) -> np.ndarray:
    """One still title card: series tag, big project title, the one-line question."""
    h, w = size
    u = min(h, w) / 1080  # layout unit: designed at 1080 px
    img, draw = _canvas(size)
    left = int(96 * u)
    max_w = w - 2 * left

    tag_f = font(max(int(30 * u), -(-h // 40)), mono=True, weight="medium")
    num_f = font(int(220 * u), weight="bold")
    title_f = font(int(76 * u), weight="semibold")
    q_f = font(int(40 * u))

    title_lines = _wrap(draw, title, title_f, max_w)
    q_lines = _wrap(draw, question, q_f, max_w) if question else []

    num_h = int(200 * u)
    block_h = (
        num_h
        + int(36 * u)
        + len(title_lines) * int(90 * u)
        + (int(28 * u) + len(q_lines) * int(56 * u) if q_lines else 0)
    )
    y = max(int(150 * u), (h - block_h) // 2)

    draw_tracked(draw, (left, int(72 * u)), series_tag(nn).upper(), tag_f, rgb(ACCENT),
                 tracking=0.1, anchor="lt")  # fmt: skip
    draw.text((left, y), f"{int(nn):02d}", font=num_f, fill=rgb(ACCENT), anchor="lt")
    y += num_h + int(36 * u)
    for line in title_lines:
        draw.text((left, y), line, font=title_f, fill=rgb(FG))
        y += int(90 * u)
    if q_lines:
        y += int(28 * u)
        for line in q_lines:
            draw.text((left, y), line, font=q_f, fill=rgb(MUTED))
            y += int(56 * u)
    _footer(draw, nn, size, u, left)
    return np.asarray(img)


def end_frame(
    nn: str | int,
    repo_url: str = REPO_URL,
    message: str = "Code, data and write-up",
    size: tuple[int, int] = SQUARE,
) -> np.ndarray:
    """One still end card: message, repo URL, series tag."""
    h, w = size
    u = min(h, w) / 1080
    img, draw = _canvas(size)
    cx = w // 2
    msg_f = font(int(44 * u))
    url_f = font(int(40 * u), mono=True)
    tag_f = font(int(40 * u), mono=True, weight="medium")
    max_w = w - int(160 * u)
    url_lines = _wrap(draw, repo_url.replace("/", "/ "), url_f, max_w)
    url_lines = [ln.replace("/ ", "/") for ln in url_lines]

    y = h // 2 - int(120 * u)
    draw.text((cx, y), message, font=msg_f, fill=rgb(MUTED), anchor="mm")
    y += int(80 * u)
    for line in url_lines:
        draw.text((cx, y), line, font=url_f, fill=rgb(FG), anchor="mm")
        y += int(56 * u)
    y += int(60 * u)
    draw_tracked(draw, (cx, y), series_tag(nn).upper(), tag_f, rgb(ACCENT), tracking=0.1,
                 anchor="mm")  # fmt: skip
    _footer(draw, nn, size, u, int(96 * u), repo_url)
    return np.asarray(img)


def title_card(
    nn: str | int,
    title: str,
    question: str = "",
    size: tuple[int, int] = SQUARE,
    seconds: float = 1.5,
    fps: float = 30,
    fade_in: float = 0.25,
) -> list[np.ndarray]:
    """Title card clip (default 1.5 s) with a short fade in from the background."""
    n = max(1, round(seconds * fps))
    return fade([title_frame(nn, title, question, size)] * n, n_in=round(fade_in * fps))


def end_card(
    nn: str | int,
    repo_url: str = REPO_URL,
    message: str = "Code, data and write-up",
    size: tuple[int, int] = SQUARE,
    seconds: float = 1.0,
    fps: float = 30,
    fade_in: float = 0.2,
) -> list[np.ndarray]:
    """End card clip (default 1 s): repo URL + series tag."""
    n = max(1, round(seconds * fps))
    return fade([end_frame(nn, repo_url, message, size)] * n, n_in=round(fade_in * fps))
