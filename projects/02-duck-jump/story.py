"""Shared plumbing for 02's explainer media (stack map, sensor map, skills, training, explainer,
how-it-works): the two-panel chapter layout of 01's explainer (the duck on the left, what the
stage does, its live numbers and where it lives in the code on the right), streamed frame by
frame, plus loaders for the replays and gap trials those films show.

Every number drawn comes from a replay or trial rendered here, from data/results.json
(results.py), or from the data files named where they are read. Code locations are looked up in
the source at render time (`ref`), and constants are imported or parsed from the code (`const`).
"""

from __future__ import annotations

import json
import math
import re
import textwrap
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import common  # noqa: F401  (headless GL setup; import before mujoco)
from common import cards, compose, render, theme, video

import gap_perception as gp
import gap_scene as gs
import gap_trial as gt
import imageio_ffmpeg
import matplotlib.pyplot as plt
import media
import numpy as np
import replay as rp
from ducks import microduck as md
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
MEDIA = media.MEDIA
FPS = media.FPS
NN = media.NN
SIZE = render.WIDE  # (720, 1280)
DUCK = (720, 720)
PANEL = (720, 560)
PW, PH = PANEL[1], PANEL[0]
LINE = theme.LINE  # hairlines
MONO = dict(family=theme.MONO_FAMILY)
# nothing smaller than 1/40 of the frame height (common.theme.min_text): in points at 100 dpi
MIN_PT = theme.min_text(SIZE[0]) * 72 / 100
CTRL_DT = md.SIM_DT * md.DECIMATION


# --- code locations and constants, read from the source -----------------------------------------
def ref(path: str | Path, pattern: str, label: str | None = None) -> str:
    """ "file.py:LINE name" for the first line of `path` matching the regex `pattern`."""
    p = Path(path)
    p = p if p.is_absolute() else HERE / p
    for i, line in enumerate(p.read_text().splitlines(), 1):
        if re.search(pattern, line):
            name = label if label is not None else ""
            return f"{p.name}:{i}" + (f" {name}" if name else "")
    raise SystemExit(f"ref: no line matching {pattern!r} in {p}")


def fn_ref(path: str | Path, name: str) -> str:
    """file:line of `def name` / `class name`."""
    return ref(path, rf"^\s*(def|class) {re.escape(name)}\b", name)


def const(path: str | Path, name: str) -> float:
    """A module-level numeric constant parsed from source (for modules that need mjlab)."""
    p = Path(path)
    p = p if p.is_absolute() else HERE / p
    m = re.search(rf"^{re.escape(name)}\s*=\s*([-+0-9.e]+)", p.read_text(), re.M)
    if not m:
        raise SystemExit(f"const: {name} not found in {p}")
    return float(m.group(1))


def rel(p: str | Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(HERE))
    except ValueError:
        return str(p)


# --- results.json -------------------------------------------------------------------------------
_RES: dict = {}


def res() -> dict:
    if not _RES:
        _RES.update(media.require_inputs())
    return _RES


def slot(task: str, amps: float) -> dict:
    r = media.slot_run(res(), task, amps)
    if r is None or r["best_iter"] is None:
        raise SystemExit(f"results.json has no evaluated {task} run at {amps} A")
    return r


def history(task: str) -> dict | None:
    return next((r for r in res()["runs"] if r["role"] == "history" and r["task"] == task), None)


def row(run: dict, it: int, source: str = "gpu", sim: str = "") -> dict:
    rr = media.rows(res(), run=run["name"], iter=it, source=source, sim=sim)
    return rr[0] if rr else {}


def fmt(x, spec: str = ".1f", unit: str = "", none: str = "-") -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return none
    return f"{x:{spec}}" + (f" {unit}" if unit else "")


# --- drawing in pixel coordinates (y down) ------------------------------------------------------
def txt(ax, x, y, s, size=13, color=theme.FG, mono=False, caps=False, **kw):
    """Text in pixel coordinates; never under MIN_PT. caps = a small label: mono, uppercase."""
    if caps:
        mono, s = True, s.upper()
        kw.setdefault("weight", "medium")
    ax.text(
        x,
        y,
        s,
        fontsize=max(size, MIN_PT),
        color=color,
        va=kw.pop("va", "center"),
        **(MONO if mono else {}),
        **kw,
    )


def box(ax, x, y, w, h, lit=False):
    """A panel: a LINE hairline above it, and (lit) a solid ACCENT bar on its left edge. No fill,
    no border, no radius."""
    ax.plot([x, x + w], [y, y], color=LINE, lw=1, solid_capstyle="butt")
    if lit:
        ax.add_patch(plt.Rectangle((x - 12, y), 4, h, color=theme.ACCENT, lw=0))


def header(ax, x, y, w, text, lit=False, h=0) -> float:
    """A panel header: hairline, mono uppercase MUTED title; returns the y of the first value."""
    box(ax, x, y, w, h, lit)
    txt(ax, x, y + 15, text, caps=True, color=theme.MUTED)
    return y + 40


def spark(ax, x, y, w, h, series, colors, lo, hi, n_max=None, hlines=()):
    """Line plot between two hairlines; series are 1-D arrays drawn left to right."""
    for yy in (y, y + h):
        ax.plot([x, x + w], [yy, yy], color=LINE, lw=1)
    for v, c in hlines:
        yy = y + h - 4 - (np.clip(v, lo, hi) - lo) / (hi - lo) * (h - 8)
        ax.plot([x + 2, x + w - 2], [yy, yy], color=c, lw=1, ls="--")
    for s, c in zip(series, colors, strict=True):
        s = np.asarray(s, float)
        if len(s) < 2:
            continue
        n = n_max or len(s)
        xs = x + 4 + np.arange(len(s)) / max(n - 1, 1) * (w - 8)
        ys = y + h - 4 - (np.clip(s, lo, hi) - lo) / (hi - lo) * (h - 8)
        ax.plot(xs, ys, color=c, lw=1.8)


def lines(ax, x, y, text, width=52, size=13, color=theme.FG, step=None, mono=False) -> float:
    """Wrapped paragraph; returns the y below it."""
    step = step or max(size, MIN_PT) * 1.85
    for ln in textwrap.wrap(text, width):
        txt(ax, x, y, ln, size, color, mono=mono)
        y += step
    return y


def image(ax, img: np.ndarray, x, y, w):
    """An RGB image placed with its top-left at (x, y), w pixels wide."""
    h = w * img.shape[0] / img.shape[1]
    ax.imshow(img, extent=(x, x + w, y + h, y), interpolation="lanczos", zorder=1)
    return y + h


def load_png(path: Path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"))


class Panel:
    """One reused matplotlib figure, PANEL-sized, axes in pixel coordinates (y down).
    `inset(x, y, w, h)` adds a data axes for a chart; insets are removed on the next frame."""

    def __init__(self, size=PANEL):
        self.h, self.w = size
        self.fig = plt.figure(figsize=(self.w / 100, self.h / 100), dpi=100)
        self.fig.patch.set_facecolor(theme.BG)
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.insets: list = []

    def inset(self, x, y, w, h):
        theme.apply_mpl()
        a = self.fig.add_axes((x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h))
        a.set_facecolor(theme.BG)
        a.tick_params(labelsize=MIN_PT)
        a.xaxis.set_major_locator(MaxNLocator(4))
        a.yaxis.set_major_locator(MaxNLocator(3))
        self.insets.append(a)
        return a

    def render(self, draw: Callable) -> np.ndarray:
        for a in self.insets:
            a.remove()
        self.insets = []
        ax = self.ax
        ax.clear()
        ax.set_xlim(0, self.w)
        ax.set_ylim(self.h, 0)
        ax.axis("off")
        draw(ax)
        for a in self.insets:
            theme.style_axes(a)
            a.xaxis.label.set_size(MIN_PT)
            a.yaxis.label.set_size(MIN_PT)
            a.title.set_size(MIN_PT)
        img = compose.figure_to_array(self.fig)
        return img if img.shape[:2] == (self.h, self.w) else compose.resize(img, (self.h, self.w))

    def close(self):
        plt.close(self.fig)


# --- duck-side clips (streamed) -------------------------------------------------------------------
@dataclass
class Clip:
    """n frames of the duck side, and for each frame the physics step it shows (or -1)."""

    frames: Iterator[np.ndarray]
    n: int
    phys: Callable[[int], int] = lambda j: -1
    tag: str = ""


def film_clip(
    film: media.Film,
    t0: float,
    t1: float,
    cam: dict,
    speed: float = 1.0,
    overlay: Callable | None = None,
    size=DUCK,
) -> Clip:
    n = max(1, round((t1 - t0) / speed * FPS))

    def phys(j: int) -> int:
        return min(int(round((t0 + j * speed / FPS) / md.SIM_DT)), len(film.qpos) - 1)

    tag = (
        "real time"
        if speed == 1
        else (f"slow motion {speed:g}x" if speed < 1 else f"{speed:g}x speed")
    )
    return Clip(film.frames(t0, t1, size, cam, speed=speed, overlay=overlay), n, phys, tag)


def mp4_clip(path: Path, seconds: float, size=DUCK, loop: bool = True) -> Clip:
    """An existing film (its own labels and attribution), letterboxed into `size`, looped."""
    if not path.exists():
        raise SystemExit(f"missing {rel(path)} (made by ceiling.py / media.py)")
    n = round(seconds * FPS)

    def gen():
        k = 0
        while k < n:
            g = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
            meta = next(g)
            w, h = meta["size"]
            any_ = False
            for b in g:
                f = np.frombuffer(b, np.uint8).reshape(h, w, 3)
                s = min(size[0] / h, size[1] / w)
                if s != 1:
                    f = compose.resize(f, (int(h * s) // 2 * 2, int(w * s) // 2 * 2))
                yield compose.letterbox(f, size)
                any_ = True
                k += 1
                if k >= n:
                    return
            if not (loop and any_):
                return

    return Clip(gen(), n)


def still_clip(img: np.ndarray, seconds: float, size=DUCK) -> Clip:
    if img.shape[:2] != tuple(size):
        s = min(size[0] / img.shape[0], size[1] / img.shape[1])
        img = compose.letterbox(
            compose.resize(img, (int(img.shape[0] * s) // 2 * 2, int(img.shape[1] * s) // 2 * 2)),
            size,
        )
    n = round(seconds * FPS)
    return Clip(iter([img] * n), n)


def chain(*clips: Clip) -> Clip:
    """Clips one after another; phys() maps into the clip playing at frame j."""
    flat = []  # (start offset, tag) of every leaf clip, nested chains included
    off = 0
    for c in clips:
        sub = getattr(c, "tags", None)
        if sub is not None:
            flat += [(off + int(a), t) for a, t in zip(sub[0][:-1], sub[1], strict=True)]
        else:
            flat.append((off, c.tag))
        off += c.n
    starts = np.cumsum([0] + [c.n for c in clips])

    def phys(j: int) -> int:
        i = int(np.searchsorted(starts, j, side="right")) - 1
        i = min(i, len(clips) - 1)
        return clips[i].phys(j - starts[i])

    def gen():
        for c in clips:
            yield from _take(c.frames, c.n)

    clip = Clip(gen(), int(starts[-1]), phys)
    clip.tags = (
        np.array([a for a, _ in flat] + [int(starts[-1])]),  # type: ignore[attr-defined]
        [t for _, t in flat],
    )
    return clip


def _take(frames: Iterator[np.ndarray], n: int) -> Iterator[np.ndarray]:
    last = None
    for _ in range(n):
        last = next(frames, last)
        if last is None:
            return
        yield last


# --- the chapter --------------------------------------------------------------------------------
@dataclass
class Chapter:
    title: str
    text: str
    refs: list[str]
    clip: Callable[[], Clip]  # built lazily, when the chapter is rendered
    body: Callable  # body(ax, ctx) draws the stage-specific part of the panel
    seconds: float | None = None  # at least this long (the duck holds its last frame)
    key: Callable[[Ctx], object] | None = None  # redraw the panel only when this changes
    kicker: str = ""  # small grey line above the title (default "n / total")
    text_width: int = 50
    body_top: float | None = None


@dataclass
class Ctx:
    i: int  # frame in chapter
    n: int  # frames in chapter
    p: int  # physics step shown (-1 if the duck side is not a replay)
    panel: Panel
    data: dict = field(default_factory=dict)

    @property
    def k(self) -> int:  # control step
        return max(self.p, 0) // md.DECIMATION

    @property
    def u(self) -> float:  # progress 0..1
        return self.i / max(self.n - 1, 1)


def chapter_frames(
    ch: Chapter, num: int, total: int, data: dict | None = None, fade_in: int = 6, fade_out: int = 5
) -> Iterator[np.ndarray]:
    """The chapter, streamed: duck | panel, 1280 x 720."""
    clip = ch.clip()
    n = max(clip.n, round((ch.seconds or 0) * FPS))
    panel = Panel()
    tl = textwrap.wrap(ch.text, ch.text_width)
    top = ch.body_top if ch.body_top is not None else 122 + len(tl) * 24 + 18
    cache_key, cache_img = object(), None
    tags = getattr(clip, "tags", None)
    frames = _take(clip.frames, clip.n)
    last = None
    bg = np.empty((SIZE[0], SIZE[1], 3), np.float32)
    bg[:] = theme.rgb(theme.BG)
    try:
        for i in range(n):
            f = next(frames, None)
            if f is not None:
                last = f
            duck = last if last is not None else compose.solid(DUCK)
            j = min(i, clip.n - 1)
            tag = clip.tag
            if tags is not None:
                k = min(int(np.searchsorted(tags[0], j, side="right")) - 1, len(tags[1]) - 1)
                tag = tags[1][k]
            if tag:
                duck = compose.label(duck, tag, pos="bl", size=20, caps=True)
            ctx = Ctx(i, n, clip.phys(j), panel, data or {})
            key = ch.key(ctx) if ch.key is not None else i
            if cache_img is None or key != cache_key:

                def draw(ax, ctx=ctx):
                    txt(ax, 24, 34, ch.kicker or f"{num} / {total}", color=theme.MUTED, caps=True)
                    txt(ax, 24, 74, ch.title, 25, theme.FG, weight="semibold")
                    for jj, ln in enumerate(tl):
                        txt(ax, 24, 118 + jj * 24, ln, 13)
                    ctx.data["top"] = top
                    ch.body(ax, ctx)
                    for jj, r in enumerate(ch.refs):
                        y = PH - 24 * len(ch.refs) - 6 + jj * 24
                        txt(ax, 24, y, r, color=theme.MUTED, mono=True)

                cache_img, cache_key = panel.render(draw), key
            out = np.concatenate([duck, cache_img], axis=1)
            compose.hairline(out, x=DUCK[1])  # scene | HUD
            a = min(
                1.0, (i + 1) / fade_in if fade_in else 1.0, (n - i) / fade_out if fade_out else 1.0
            )
            if a < 1.0:
                out = (out * a + bg * (1 - a)).astype(np.uint8)
            yield out
    finally:
        panel.close()


def film(
    path: Path,
    chapters: list[Chapter],
    title: str,
    sub: str,
    data: dict | None = None,
    finale: Iterator[np.ndarray] | None = None,
) -> Path:
    """title card -> chapters -> (finale) -> end card, streamed into one mp4."""

    spans = data.setdefault("spans", []) if data is not None else []

    def gen():
        k = 0
        for f in cards.title_card(NN, title, sub, size=SIZE, fps=FPS, seconds=2.5):
            k += 1
            yield f
        for n, ch in enumerate(chapters, 1):
            print(f"  {path.name} chapter {n}/{len(chapters)}: {ch.title}", flush=True)
            k0 = k
            for f in chapter_frames(ch, n, len(chapters), data):
                k += 1
                yield f
            spans.append((k0, k - k0))
        if finale is not None:
            yield from finale
        yield from cards.end_card(NN, size=SIZE, fps=FPS, seconds=2.0)

    return video.write_mp4(path, gen(), fps=FPS)


def text_frame(title: str, rows: list[str], kicker: str = "", size=SIZE) -> np.ndarray:
    f = compose.solid(size)
    if kicker:
        f = compose.label(f, kicker, pos=(60, 40), size=18, caps=True, color=theme.MUTED)
    f = compose.label(f, title, pos=(60, 74), size=34, color=theme.FG).copy()  # label: read-only
    compose.hairline(f, y=134)
    y = 150
    for ln in rows:
        f = compose.label(f, ln, pos=(60, y), size=20, mono=True)
        y += 38
    return f


# --- replays and trials -------------------------------------------------------------------------
_REPLAYS: dict = {}


def replay(run: dict, it: int, seed: int = 0, sim: str = media.FILM_SIM, **kw):
    """(Film, out) of one CPU replay, with its per-control-step arrays (replay.run, record)."""
    key = (run["name"], it, seed, sim, tuple(sorted(kw.items())))
    if key not in _REPLAYS:
        spec = rp.ReplaySpec(
            media.onnx(run, it),
            run["task"],
            run["amps"],
            seed,
            backlash=True,
            as_trained=sim == "as_trained",
            record=True,
            themed=True,
            post_s=0.5,
            **kw,
        )
        out = rp.run(spec)
        f = media.Film(out.pop("model"), out.pop("qpos"))
        out["t_trigger"] = out["n_pre"] * out["dt"]
        _REPLAYS[key] = (f, out)
    return _REPLAYS[key]


GAP_TAGS = {0.05: "media_perception", 0.15: "media_refusal"}


def gap_trial(width: float, forced: bool = False, amps: float = 1.0):
    """The gap chapter's trials (media.gap_chapter's specs): perception + planner with the
    measured table, or (forced) the planner overridden by a film-only 'every gap feasible'
    table. Returns (row, film, arr, scene, spec)."""
    run = slot("gap", amps)
    tab = res()["gap_tables"][f"gap@{amps:.2f}A"]["path"]
    table = str(media._forced_table()) if forced else str(HERE / tab)
    tag = "media_forced" if forced else GAP_TAGS.get(width, f"media_w{width:.2f}")
    if amps != 1.0:
        tag += f"_{amps:.2f}A"
    spec = gt.TrialSpec(
        width,
        gp.PlannerConfig().d_target,
        0,
        mode="v1",
        max_current=amps,
        gap_onnx=media.onnx(run, run["best_iter"]),
        table=table,
        backlash=True,
        tag=tag,
        start_d=0.30,
    )
    row_, qpos, arr = media._trial(spec)
    arr = dict(arr)
    arr["mode_v1"] = True
    scene = gs.build(width, spec.resolved_start_d(), backlash=True, themed=True)
    return row_, media.Film(scene.model, qpos), arr, scene, spec


def gap_cam(scene, **kw) -> dict:
    return dict(media.GAP_CAM, lookat=(scene.edge_x + scene.width / 2 - 0.12, 0.0, 0.0), **kw)


def tilt_deg(quat: np.ndarray) -> np.ndarray:
    q = np.atleast_2d(quat)
    c = 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def landing_stats(arr: dict, scene) -> dict:
    """After a gap trial's jump, with the trunk past the far edge: how long the duck stood
    (trunk above SUCCESS_MIN_TRUNK_Z, tilt under gap_trial.UPRIGHT_TILT) in its longest run,
    and how many of those steps were too low / too tilted. From the trial's own log."""
    from gap_geometry import HOLD_S, SUCCESS_MIN_TRUNK_Z

    jj = np.flatnonzero(arr["state"] == "jump")
    if not jj.size:
        return {}
    base, tilt = arr["base"][jj[0] :], tilt_deg(arr["quat"])[jj[0] :]
    past = base[:, 0] > scene.far_x
    low = past & (base[:, 2] <= SUCCESS_MIN_TRUNK_Z)
    tilted = past & (tilt >= gt.UPRIGHT_TILT)
    ok = past & ~low & ~tilted
    run = best = 0
    for v in ok:
        run = run + 1 if v else 0
        best = max(best, run)
    return dict(
        past_s=past.sum() * CTRL_DT,
        low_s=low.sum() * CTRL_DT,
        tilted_s=tilted.sum() * CTRL_DT,
        stood_s=best * CTRL_DT,
        hold_s=HOLD_S,
        min_z=SUCCESS_MIN_TRUNK_Z,
        max_tilt=gt.UPRIGHT_TILT,
    )


def landing_text(ls: dict) -> str:
    if not ls:
        return ""
    return (
        f"trunk past the far edge for {ls['past_s']:.2f} s: below "
        f"{100 * ls['min_z']:.0f} cm for {ls['low_s']:.2f} s, tilted {ls['max_tilt']:.0f} deg "
        f"or more for {ls['tilted_s']:.2f} s; longest standing run {ls['stood_s']:.2f} s "
        f"(the success hold needs {ls['hold_s']} s)"
    )


# --- checks -------------------------------------------------------------------------------------
def seconds(path: Path) -> float:
    return float(imageio_ffmpeg.count_frames_and_secs(str(path))[1])


def contact_sheet(path: Path, out: Path, n: int = 16, cols: int = 4) -> Path:
    """n evenly spaced frames of a film on one PNG (streamed decode)."""
    total = imageio_ffmpeg.count_frames_and_secs(str(path))[0]
    want = set(np.linspace(0, total - 1, n).round().astype(int).tolist())
    g = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    meta = next(g)
    w, h = meta["size"]
    tw = 480
    th = int(h * tw / w) // 2 * 2
    tiles = []
    for i, b in enumerate(g):
        if i in want:
            f = np.frombuffer(b, np.uint8).reshape(h, w, 3)
            tiles.append(
                compose.label(
                    compose.resize(f, (th, tw)), f"{i / FPS:.1f}s", pos="tr", size=14, mono=True
                )
            )
    rows_n = math.ceil(len(tiles) / cols)
    sheet = compose.solid((rows_n * th, cols * tw))
    for k, t in enumerate(tiles):
        r, c = divmod(k, cols)
        sheet[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = t
    return video.write_png(out, sheet)


def write_gif(
    path: Path,
    make: Callable[[], Iterator[np.ndarray]],
    width: int = 640,
    gif_fps: int = 12,
    max_mb: float = 5.0,
) -> Path:
    """GIF from a frame factory; retries smaller / slower until it is under max_mb."""
    for w, gf in ((width, gif_fps), (int(width * 0.8), 10), (int(width * 0.65), 8)):
        video.write_gif(path, make(), fps=FPS, gif_fps=gf, width=w)
        mb = path.stat().st_size / 1e6
        print(f"  {path.name}: {mb:.2f} MB at {w} px, {gf} fps", flush=True)
        if mb <= max_mb:
            return path
    raise SystemExit(f"{path.name} is {mb:.1f} MB (> {max_mb} MB)")


def mp4_windows(path: Path, windows: list[tuple[int, int]]) -> Callable[[], Iterator[np.ndarray]]:
    """A frame factory over [start, start + n) windows of a written film (for GIF excerpts)."""
    keep = set()
    for a, n in windows:
        keep.update(range(a, a + n))

    def make():
        g = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
        meta = next(g)
        w, h = meta["size"]
        for i, b in enumerate(g):
            if i in keep:
                yield np.frombuffer(b, np.uint8).reshape(h, w, 3)

    return make


def dump(obj) -> str:
    return json.dumps(obj, default=lambda o: str(o) if isinstance(o, Path) else float(o))
