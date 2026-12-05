"""03 part 2's media, the leap: media/leap/chart.png, feasibility.png, hero.gif, hero_1a0.gif,
compare.mp4.

Every frame is a CPU chain replay (chain.py: walk back, settle, sprint, leap, in the training-like
sim), rendered from its recorded physics-step states with fixed cameras. Every number drawn is
read from data/leap (feasibility.py, leap_step0.py, leap_ceiling.py) or from the replay on screen.
A missing data file skips what needs it and says which command makes it.

  chart        the finding: crossed-and-stayed share vs gap width at each width's best run-up
               (feasibility_<run>.json), one line per run; the sprint alone (step-0 baselines)
               and the open-loop ceiling (ceiling_<sprint>.json) for scale
  feasibility  the planner's tables, one panel per run: stayed rate per (width, run-up), k/n
  hero         one full stunt from the edge (start "walk"): the walk back sped up, the settle and
               the sprint in real time, the leap at 0.25x (states rendered densely, not blended).
               hero.gif: 1.75 A at 20 cm from 0.3 m; hero_1a0.gif: 1.0 A at 15 cm (the real
               servos' current) from its table's best run-up
  compare      one width, standing at R = 1.2 m: the sprint alone, the sprint then 02's leap, the
               new leap at 1.0 A and at 1.75 A; then one planner card per run

  uv run --no-sync python -m experiments.leap.leap_media [--quick] \
      [--only chart,feasibility,hero,compare]
      [--hero-run leap_any_1a75] [--hero-width 0.20] [--hero-runup 0.3] [--seed N]
      [--compare-width 0.15] [--data DIR] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Iterator
from pathlib import Path

import common  # noqa: F401  (MUJOCO_GL before mujoco)
from common import compose, paths, render, theme, video

import matplotlib.pyplot as plt
import mujoco
import numpy as np
import pandas as pd
from ducks import microduck as md

from ..core import chain
from ..core.kit02 import media as m02
from ..core.kit02 import story as st
from ..core.paths import HERE
from . import feasibility as fz
from . import leap_geometry as lg
from . import leap_results as lr
from . import leap_step0 as l0

NN = paths.project_number(__file__)
st.NN = NN
DATA = HERE / "data/leap"  # --data
OUT = paths.media_dir(__file__) / "leap"  # --out
FPS = st.FPS
DT = md.SIM_DT * md.DECIMATION  # one control step (chain.py's steps)
SLOW = 0.25
WALK_SPEED = 2.0
STAND_R = lr.SELECT_R  # the standing comparisons' run-up (m)
ORDER = ("leap_upright_1a0", "leap_any_1a0", "leap_any_1a75")
HERO = ("leap_any_1a75", 0.20, 0.3)  # (run, width, run-up): the widest reliable stunt
HERO_1A0 = ("leap_any_1a0", 0.15, None)  # the real servos' current; run-up: the table's best
COMPARE_1A0, COMPARE_HI = "leap_any_1a0", "leap_any_1a75"
HERO_SIZE = (360, 640)
HERO_TEXT = 15  # > 1/40 of 360 px
HERO_SEEDS = range(10)
OUTCOME = "stayed"  # the planner's outcome: crossed and never in the pit
D_SLOW = 0.15  # the slow motion starts when the live distance falls to this (m)
PHASE = {"walkback": "walk back", "settle": "settle", "sprint": "sprint", "leap": "leap"}
CHART_PT = 12  # chart text (pt): >= 1/40 of the saved height at 150 dpi


# --- data ------------------------------------------------------------------------------------
def _parquet(name: str) -> pd.DataFrame | None:
    p = DATA / name
    return pd.read_parquet(p) if p.exists() else None


def _json(name: str) -> dict | None:
    p = DATA / name
    return json.loads(p.read_text()) if p.exists() else None


def _missing(what: str, name: str, make: str) -> None:
    print(f"  skip {what}: {rel(name)} is missing (make it: uv run --no-sync python {make})",
          flush=True)  # fmt: skip


def rel(name: str) -> str:
    """A data file's path as the reader would type it (relative to the project when inside)."""
    p = DATA / name
    return str(p.relative_to(HERE)) if p.is_relative_to(HERE) else str(p)


def table_runs() -> list[str]:
    """Runs with a feasibility table, ORDER first."""
    found = {p.stem.removeprefix("feasibility_") for p in DATA.glob("feasibility_*.json")}
    return [r for r in ORDER if r in found] + sorted(found - set(ORDER))


def table(run: str) -> tuple[fz.Table, dict] | None:
    js = _json(f"feasibility_{run}.json")
    return (fz.Table(js), js) if js is not None else None


def run_iter(run: str) -> int:
    """The checkpoint the table was measured with, else results.json's best, else the latest."""
    js = _json(f"feasibility_{run}.json")
    if js and "iter" in js:
        return int(js["iter"])
    res = _json("results.json") or {}
    if run in res:
        return int(res[run]["best"])
    its = lr.checkpoints(run)
    if not its:
        raise SystemExit(f"no checkpoints in data/training/{run}/ (iter_NNNN.onnx)")
    return its[-1]


def sprint_of(run: str) -> tuple[str, float]:
    return fz.RUNS[run]


def sprint_name(sprint: str) -> str | None:
    """leap_step0's name of a sprint ONNX (its baseline labels are '<name>/sprint', '/02')."""
    return next((k for k, (p, _) in l0.SPRINTS.items() if p == sprint), None)


def amps_txt(a: float) -> str:
    s = f"{a:g}"
    return f"{s if '.' in s else s + '.0'} A"


def style(name: str) -> str:
    return "upright" if "upright" in name else "any-pose"


def label(run: str) -> str:
    return f"{amps_txt(sprint_of(run)[1])} · {style(run)} run-up"


def best_cell(tab: fz.Table, w: float, key: str = OUTCOME) -> tuple[float, float, int]:
    """(rate, run-up, n) of the width's best run-up (ties: the shortest)."""
    R = max(sorted(tab.runups), key=lambda r: tab.rate[key][(float(w), r)])
    return tab.rate[key][(float(w), R)], R, tab.n[(float(w), R)]


def widest_ok(tab: fz.Table, key: str = OUTCOME) -> tuple[float, float] | None:
    """(width, run-up) of the widest gap whose best run-up reaches fz.MIN_RATE."""
    ok = [(float(w), best_cell(tab, w, key)[1]) for w in tab.widths
          if best_cell(tab, w, key)[0] >= fz.MIN_RATE - 1e-9]  # fmt: skip
    return max(ok) if ok else None


def cm(w: float | None, none: str = "none") -> str:
    return none if w is None else f"{round(w * 100, 1):g} cm"


def pct(x: float) -> str:
    return f"{x:.0%}".replace("%", " %")


# --- replays ---------------------------------------------------------------------------------
_RUNS: dict = {}


def stunt(width: float, runup: float, leap: str | None, start: str, seed: int,
          sprint: str, amps: float) -> dict:  # fmt: skip
    """chain.run with recording, cached; out["film"] = 02's Film over its physics-step states."""
    key = (width, runup, leap, start, seed, sprint, amps)
    if key not in _RUNS:
        out = chain.run(chain.Trial(width, runup, sprint, leap, start, amps, seed, record=True,
                                    themed=True))  # fmt: skip
        out["film"] = m02.Film(out.pop("model"), out.pop("qpos"))
        _RUNS[key] = out
    return _RUNS[key]


def step_at(out: dict, t: float) -> dict:
    s = out["steps"]
    return s[min(max(int(t / DT), 0), len(s) - 1)]


def t_first(out: dict, cond: Callable[[dict], bool], default: float | None = None) -> float | None:
    return next((s["t"] for s in out["steps"] if cond(s)), default)


def t_last(out: dict) -> float:
    return out["steps"][-1]["t"] + DT


def in_pit(s: dict) -> bool:
    return float(s["base"][2]) < -lg.PIT_MARGIN


def good(out: dict) -> bool:
    sm = out["summary"]
    return bool(sm["crossed"] and sm.get(OUTCOME, not sm["fell_in_pit"]))


def outcome(out: dict) -> tuple[str, str]:
    sm = out["summary"]
    if sm["crossed"] and sm["fell_in_pit"]:  # chain.py latches crossed; it may fall after
        return "crossed, then fell", theme.BAD
    if sm["crossed"]:
        return ("crossed · at rest" if sm["at_rest"] else "crossed · stayed on"), theme.ACCENT
    if sm["fell_in_pit"]:
        return "in the pit", theme.BAD
    return "did not cross", theme.FG


def t_calm(out: dict) -> float | None:
    """Start of the final stretch with the whole-robot COM slower than REST_SPEED (chain.py's
    at-rest test), or None if it is still moving at the end."""
    com = np.array([s["com"] for s in out["steps"]])
    speed = np.r_[0.0, np.linalg.norm(np.diff(com, axis=0), axis=1) / DT]
    k = len(speed)
    while k > 0 and speed[k - 1] < lg.REST_SPEED:
        k -= 1
    return out["steps"][k]["t"] if k < len(speed) else None


def edge_marks(scene: dict) -> Callable[[int], list]:
    """The take-off edge and the landing edge: FG ticks down the platforms' near faces (the pit
    reads as a dark slot side-on; the ticks make its two edges explicit)."""
    prims = [("line", (x, -0.02, 0.0), (x, -0.02, -0.05), 2, theme.FG)
             for x in (scene["edge_x"], scene["far_x"])]  # fmt: skip
    return lambda _i: prims


def segment_frames(out: dict, segs: list[tuple[float, float, float, dict]], size,
                   text: Callable[[np.ndarray, float, float], np.ndarray],
                   attrib: bool = True) -> Iterator[np.ndarray]:  # fmt: skip
    """(t0, t1, speed, cam) segments of one replay; text(frame, t, speed) labels each frame."""
    ov = edge_marks(out["scene"])
    for t0, t1, sp, cam in segs:
        if t1 <= t0:
            continue
        if "track_max" in cam:
            gen = tracked_frames(out, t0, t1, size, cam, sp, ov, attrib)
        else:
            gen = out["film"].frames(t0, t1, size, cam, speed=sp, overlay=ov, attrib=attrib)
        for j, f in enumerate(gen):
            yield text(f, t0 + j * sp / FPS, sp)


def tracked_frames(out: dict, t0: float, t1: float, size, cam: dict, speed: float,
                   overlay: Callable, attrib: bool) -> Iterator[np.ndarray]:  # fmt: skip
    """02's Film.frames with the camera's x following the trunk (0.4 s moving average of the
    20 ms steps' base x), never past cam["track_max"]: the leap tiles keep the duck large."""
    film = out["film"]
    bx = np.array([float(s["base"][0]) for s in out["steps"]])
    k = max(1, round(0.4 / DT))
    xs = np.convolve(np.pad(bx, (k // 2, k - k // 2 - 1), mode="edge"), np.ones(k) / k, "valid")
    c = render.free_camera(**{a: v for a, v in cam.items() if a != "track_max"})
    d = mujoco.MjData(film.model)
    n = max(1, round((t1 - t0) / speed * FPS))
    with render.Renderer(film.model, size, camera=c) as r:
        for j in range(n):
            i = min(max(int(round((t0 + j * speed / FPS) / md.SIM_DT)), 0), len(film.qpos) - 1)
            d.qpos[:] = film.qpos[i]
            mujoco.mj_forward(film.model, d)
            c.lookat[0] = min(xs[min(i // md.DECIMATION, len(xs) - 1)], cam["track_max"])
            r.update(d)
            img = m02.draw2d(r._r.render().copy(), r.scene, overlay(i), size)
            yield m02.attribute(img) if attrib else img


def seconds_of(segs) -> float:
    return sum(max(t1 - t0, 0.0) / sp for t0, t1, sp, _ in segs)


def view_cam(x0: float, x1: float, z: float, size, min_dist: float = 0.9,
             elevation: float = -8.0) -> dict:  # fmt: skip
    """A fixed side camera whose view spans world x in [x0, x1] (fovy 45)."""
    per_m = 2 * math.tan(math.radians(22.5)) * size[1] / size[0]  # view width per metre away
    return dict(lookat=((x0 + x1) / 2, 0.0, z), distance=max((x1 - x0) / per_m, min_dist),
                azimuth=90.0, elevation=elevation)  # fmt: skip


# --- hero ------------------------------------------------------------------------------------
def pick_stunt(run: str, it: int, width: float | None, runup: float | None,
               seed: int | None) -> tuple[float, float, int, str]:  # fmt: skip
    """(width, run-up, seed, where they came from). A width without a run-up gets its table's
    best run-up; a seed: the first of HERO_SEEDS whose stunt crosses and stays (at rest if any
    does). If none does (or
    no width is given): the planner's widest jumped width, its run-up and a seed that stayed."""
    sprint, amps = sprint_of(run)
    leap = fz.leap_onnx(run, it)
    tb = table(run)
    src = "given"
    if width is not None and runup is None:
        runup, src = (
            (best_cell(tb[0], width)[1], "table's best run-up") if tb else (STAND_R, "default")
        )
    if width is not None and seed is None:
        outs = {s: stunt(width, runup, leap, "walk", s, sprint, amps) for s in HERO_SEEDS}
        ok = [s for s, o in outs.items() if good(o)]
        seed = next((s for s in ok if outs[s]["summary"]["at_rest"]), ok[0] if ok else None)
        print(f"  seeds {HERO_SEEDS.start}-{HERO_SEEDS.stop - 1} at {cm(width)}, R {runup:g} m:"
              f" {len(ok)} crossed and stayed on", flush=True)  # fmt: skip
        if seed is not None:
            return width, runup, seed, f"{src}, seed search"
        print(f"  hero: no seed in {HERO_SEEDS} crosses and stays at {cm(width)}, R {runup:g} m;"
              " falling back to the planner", flush=True)  # fmt: skip
    elif width is not None:
        return width, runup, seed, src
    pl = _parquet(f"planner_{run}.parquet")
    if pl is not None and OUTCOME in pl:
        j = pl[pl["jumped"].astype(bool) & pl[OUTCOME].fillna(False).astype(bool)]
        if len(j):
            j = j[j["at_rest"].astype(bool)] if j["at_rest"].any() else j
            r = j.sort_values(["width", "seed"], ascending=[False, True]).iloc[0]
            return float(r["width"]), float(r["runup"]), int(r["seed"]), f"planner_{run}.parquet"
    return (width or 0.15), (runup or STAND_R), (seed or 0), "default"


def hero(run: str, width: float | None = None, runup: float | None = None,
         seed: int | None = None, quick: bool = False, name: str = "hero.gif",
         it: int | None = None, *, amps: float | None = None, note: str | None = None,
         verdict_backing: bool = False) -> Path:  # fmt: skip
    """Keyword-only: amps = the current limit (default the run's sprint's; give width, run-up
    and seed with it), note = MUTED caps line(s) under the title, verdict_backing = the outcome
    label on a BG backing (readable over the light platform)."""
    it = run_iter(run) if it is None else it
    if amps is not None:
        assert None not in (width, runup, seed), "amps needs width, run-up and seed"
    width, runup, seed, src = pick_stunt(run, it, width, runup, seed)
    sprint, run_amps = sprint_of(run)
    amps = run_amps if amps is None else amps
    out = stunt(width, runup, fz.leap_onnx(run, it), "walk", seed, sprint, amps)
    print(f"  {name}: {run} it {it}, {cm(width)}, R {runup:g} m, seed {seed} ({src}): "
          f"{outcome(out)[0]}", flush=True)  # fmt: skip
    sm, sc = out["summary"], out["scene"]
    wide = view_cam(sc["edge_x"] - runup - 0.25, sc["far_x"] + 0.35, 0.08, HERO_SIZE, 1.15)
    close = view_cam(sc["edge_x"] - 0.5, sc["far_x"] + 0.5, 0.09, HERO_SIZE)
    t_settle = t_first(out, lambda s: s["phase"] != "walkback", 0.0)
    t_switch = t_first(out, lambda s: s["phase"] == "leap", t_last(out))
    t_slow = t_first(out, lambda s: s["phase"] == "leap" and s["d"] <= D_SLOW, t_switch)
    slow_s = 0.5 if quick else 0.8
    t_pit = t_first(out, in_pit)
    t_rest = t_calm(out) if sm["at_rest"] else None
    t_end = t_slow + slow_s + (0.5 if quick else 1.2)
    if t_rest is not None:  # stay until the at-rest test has passed on screen
        t_end = max(t_end, t_rest + lg.REST_S + 0.4)
    t_end = min(t_last(out), t_end, t_pit + 0.4 if t_pit is not None else math.inf)
    t_cross = t_first(out, lambda s: s["phase"] == "leap" and not in_pit(s)
                      and s["com"][0] >= sc["far_x"] + lg.CROSS_MARGIN)  # fmt: skip
    # the tail: the close camera, widened if the duck runs on past its right side
    x_tail = max(float(s["base"][0]) for s in out["steps"] if s["t"] >= t_slow)
    tail = close if x_tail <= sc["far_x"] + 0.3 else view_cam(sc["edge_x"] - 0.4, x_tail + 0.3,
                                                             0.09, HERO_SIZE)  # fmt: skip

    def plan(walk: float) -> list:
        return [(0.0, t_settle, walk, wide), (t_settle, t_switch, 1.0, wide),
                (t_switch, t_slow, 1.0, close), (t_slow, min(t_slow + slow_s, t_end), SLOW, close),
                (t_slow + slow_s, t_end, 1.0, tail)]  # fmt: skip

    # the walk-back at 2x if that fits 6-15 s, else real time (short run-ups) or faster (long)
    speeds = (4.0,) if quick else (WALK_SPEED, 1.0, 3.0, 4.0)
    walk = next((w for w in speeds if 6.0 <= seconds_of(plan(w)) <= 15.0), speeds[0])
    segs = plan(walk)
    if not quick and seconds_of(segs) < 6.0:  # hold the last state (Film clamps past the end)
        segs.append((t_end, t_end + 6.0 - seconds_of(segs), 1.0, tail))
    out["segs"] = segs  # the shot list, for callers' in-frame checks (jump_media.fits)
    secs = seconds_of(segs)
    print(f"  {name}: {secs:.1f} s, walk-back at {walk:g}x", flush=True)
    if not quick and secs > 15.0:
        raise SystemExit(f"{name} would be {secs:.1f} s (> 15 s), walk-back at {walk}x")
    head = f"{amps_txt(amps)} · {style(run)} · gap {cm(width)} · run-up {runup:g} m · it {it}"
    end_txt, end_col = outcome(out)

    def verdict(t: float) -> tuple[str, str] | None:
        """The outcome once the replay has shown it: the pit, crossing, then at rest."""
        if t_pit is not None:
            return (end_txt, end_col) if t >= t_pit else None
        if t_rest is not None and t >= t_rest + lg.REST_S:
            return end_txt, end_col
        if sm["crossed"] and t >= t_end - 0.5:
            return end_txt, end_col
        if sm["crossed"] and t_cross is not None and t >= t_cross:
            return "crossed", theme.ACCENT
        return (end_txt, end_col) if not sm["crossed"] and t >= t_end - 0.5 else None

    def text(f, t, sp):
        s = step_at(out, t)
        tag = "" if sp == 1.0 else f" · {sp:g}x"
        f = compose.label(f, head, pos="tl", size=HERO_TEXT, caps=True, color=theme.MUTED,
                          margin=12)  # fmt: skip
        y = 12 + HERO_TEXT * 2
        if note:
            f = compose.label(f, note, pos=(12, y), size=HERO_TEXT, caps=True, color=theme.MUTED)
            y += round(HERO_TEXT * 1.25) * (note.count("\n") + 1) + HERO_TEXT // 2
        live = f"{PHASE[s['phase']]}{tag}   d {s['d']:+.2f} m   vx {s['vx']:+.2f} m/s"
        f = compose.label(f, live, pos=(12, y), size=HERO_TEXT + 1, mono=True)
        v = verdict(t)
        if v is not None:
            f = compose.label(f, v[0], pos="bl", size=HERO_TEXT + 3, caps=True, color=v[1],
                              margin=12, backing=verdict_backing)  # fmt: skip
        return f

    OUT.mkdir(parents=True, exist_ok=True)
    return st.write_gif(OUT / name, lambda: segment_frames(out, segs, HERO_SIZE, text),
                        width=HERO_SIZE[1], gif_fps=12)  # fmt: skip


# --- charts ----------------------------------------------------------------------------------
def _spread(ax, ys: list[float], gap_pt: float) -> list[float]:
    """dy offsets (points) that keep end labels at least gap_pt apart (in label order)."""
    fig = ax.figure
    px = [ax.transData.transform((0, y))[1] for y in ys]
    order = sorted(range(len(ys)), key=lambda i: px[i])
    gap = gap_pt * fig.dpi / 72
    new = list(px)
    for a, b in zip(order, order[1:], strict=False):
        new[b] = max(new[b], new[a] + gap)
    return [(new[i] - px[i]) * 72 / fig.dpi for i in range(len(ys))]


def x_limit(series: list[pd.Series], grid: list[float]) -> float:
    """The widest width any series is above zero, plus one grid step (everything wider is 0)."""
    nz = [float(w) for s in series for w, v in s.items() if v > 0]
    top = max(nz) if nz else grid[0]
    wider = [w for w in grid if w > top + 1e-9]
    return wider[0] if wider else grid[-1]


def ceilings() -> list[tuple[str, float, pd.DataFrame]]:
    """(sprint name, amps, per-width crossed k / n / rate) of each open-loop ceiling check."""
    out = []
    for p in sorted(DATA.glob("ceiling_*.json")):
        js = json.loads(p.read_text())
        rows = pd.DataFrame(js.get("check", []))
        if not len(rows):
            continue
        g = rows.groupby("width")["crossed"].agg(k="sum", n="size").sort_index()
        g["rate"] = g["k"] / g["n"]
        out.append((js.get("sprint", p.stem.removeprefix("ceiling_")), float(js.get("amps", 0)), g))
    return out


def chart(path: Path | None = None) -> Path | None:
    """Crossed-and-stayed share vs gap width at each width's best run-up, one line per run."""
    path = path or OUT / "chart.png"
    runs = table_runs()
    if not runs:
        _missing("chart", "feasibility_<run>.json", "feasibility.py table --run R --iter N")
        return None
    theme.apply_mpl()
    leap = {}
    for run in runs:
        tab, _ = table(run)
        cells = [best_cell(tab, w) for w in tab.widths]
        leap[run] = pd.DataFrame({"rate": [c[0] for c in cells], "R": [c[1] for c in cells],
                                  "n": [c[2] for c in cells]}, index=tab.widths)  # fmt: skip
    one = [r for r in runs if sprint_of(r)[1] == 1.0]
    best1 = max(one, key=lambda r: ((widest_ok(table(r)[0]) or (0, 0))[0],
                                    leap[r]["rate"].sum()), default=None)  # fmt: skip
    hi_cols = iter([theme.FG, theme.DIM])
    lines = []  # (label, series, colour, linestyle, marker, filled, lw)
    for run in runs:
        a = sprint_of(run)[1]
        col = (
            theme.ACCENT
            if run == best1
            else (theme.MUTED if a == 1.0 else next(hi_cols, theme.DIM))
        )
        lines.append((label(run), leap[run]["rate"], col, "-", "o", True,
                      2.8 if run == best1 else 2.0))  # fmt: skip
    bl = _parquet("step0_baselines.parquet")
    nb = set()
    if bl is None:
        _missing("chart baselines", "step0_baselines.parquet", "leap_step0.py")
    else:
        bl = bl[(bl["runup"] == STAND_R) & (bl["start"] == "stand")]
        for name in dict.fromkeys(sprint_name(sprint_of(r)[0]) for r in runs):
            b = bl[bl["label"] == f"{name}/sprint"]
            if name and len(b):
                g = b.groupby("width")["crossed"].agg(["sum", "size"])
                nb |= set(g["size"])
                amps = l0.SPRINTS[name][1]
                lines.append((f"sprint alone · {amps_txt(amps)} {style(name)}",
                              g["sum"] / g["size"], theme.DIM, "--", "o", True, 1.4))  # fmt: skip
    nc = set()
    for name, amps, g in ceilings():
        nc |= set(g["n"])
        lines.append((f"open-loop ceiling · {amps_txt(amps)} {style(name)}", g["rate"],
                      theme.MUTED, ":", "o", False, 1.2))  # fmt: skip
    grid = sorted({float(w) for _, s, *_ in lines for w in s.index})
    xmax = x_limit([s for _, s, *_ in lines], grid)
    lines = [(lb, s[s.index <= xmax + 1e-9], *rest) for lb, s, *rest in lines]
    fig, ax = plt.subplots(figsize=(13, 7.2), layout="constrained")
    for _lb, s, col, ls, mk, filled, lw in sorted(lines, key=lambda ln: ln[2] == theme.ACCENT):
        ax.plot(s.index * 100, s.values, color=col, ls=ls, lw=lw, marker=mk, ms=7 if filled else 8,
                mfc=col if filled else theme.BG, mec=col, mew=1.5,
                zorder=4 if col == theme.ACCENT else 3)  # fmt: skip
    ax.axhline(fz.MIN_RATE, color=theme.LINE, lw=1, zorder=1)
    xs = [w for w in grid if w <= xmax + 1e-9]
    ax.text(xs[-1] * 100, fz.MIN_RATE + 0.015, f"planner bar {pct(fz.MIN_RATE)}", ha="right",
            color=theme.MUTED, fontsize=CHART_PT, family=theme.MONO_FAMILY)  # fmt: skip
    ax.set_xlim(xs[0] * 100 - 1, xs[-1] * 100 + 1)
    ax.set_ylim(-0.04, 1.08)
    ax.set_xticks([w * 100 for w in xs], [f"{round(w * 100, 1):g}" for w in xs])
    ax.tick_params(labelsize=CHART_PT)
    ax.set_xlabel("gap width (cm)", fontsize=CHART_PT)
    ax.set_ylabel("share of runs that crossed and stayed on", fontsize=CHART_PT)
    theme.style_axes(ax)
    ends = [float(s.values[-1]) for _, s, *_ in lines]
    for (lb, s, col, *_), dy in zip(lines, _spread(ax, ends, CHART_PT + 3), strict=True):
        theme.end_label(ax, s.index[-1] * 100, s.values[-1], lb, col, dx=12, dy=dy,
                        fontsize=CHART_PT)  # fmt: skip
    by_amps = {}
    for run in runs:
        a = sprint_of(run)[1]
        w = widest_ok(table(run)[0])
        if w and (a not in by_amps or w[0] > by_amps[a][0]):
            by_amps[a] = (w[0], run)
    parts = [f"{cm(w)} at {amps_txt(a)}" + (" (the real servos)" if a == 1.0 else "")
             for a, (w, _) in sorted(by_amps.items())]  # fmt: skip
    title = (f"With its best run-up, the duck crosses and stays on in >= {pct(fz.MIN_RATE)} of "
             "runs up to " + ", ".join(parts) if parts else
             f"No gap is crossed and stayed on in >= {pct(fz.MIN_RATE)} of runs")  # fmt: skip
    nl = sorted({int(v) for d in leap.values() for v in d["n"]})
    sub = (f"Leap lines: each width at its best run-up in the feasibility table (CPU chain, "
           f"training-like sim, walk-back start, n = {'/'.join(map(str, nl))} per cell). "
           f"Sprint alone: step-0 baselines, standing at R = {STAND_R:g} m, crossed, n = "
           f"{'/'.join(map(str, sorted(nb))) or '-'}. Open-loop ceiling: the best scripted "
           f"take-off (leap_ceiling.py), crossed, n = {'/'.join(map(str, sorted(nc))) or '-'}. "
           f"Every series is 0 beyond {cm(xs[-1])}.")  # fmt: skip
    ax.set_title(title, loc="left", fontsize=15)
    fig.suptitle(sub, x=0.01, ha="left", fontsize=CHART_PT, color=theme.MUTED, wrap=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def feasibility(path: Path | None = None) -> Path | None:
    """The planner's tables, one panel per run: stayed rate per (width, run-up), k/n."""
    path = path or OUT / "feasibility.png"
    runs = table_runs()
    if not runs:
        _missing("feasibility", "feasibility_<run>.json", "feasibility.py table --run R --iter N")
        return None
    tabs = {r: table(r) for r in runs}
    grid = sorted({float(w) for t, _ in tabs.values() for w in t.widths})
    rates = [pd.Series({float(w): best_cell(t, w)[0] for w in t.widths}) for t, _ in tabs.values()]
    xmax = x_limit(rates, grid)
    theme.apply_mpl()
    fig, axes = plt.subplots(1, len(runs), figsize=(6.4 * len(runs), 6.6), layout="constrained",
                             sharey=True)  # fmt: skip
    axes = np.atleast_1d(axes)
    wider_all_zero = True
    for ax, run in zip(axes, runs, strict=True):
        tab, js = tabs[run]
        ws = [float(w) for w in tab.widths if w <= xmax + 1e-9]
        wider_all_zero &= all(tab.rate[OUTCOME][(float(w), R)] == 0 for w in tab.widths
                              if w > xmax + 1e-9 for R in tab.runups)  # fmt: skip
        rs = sorted(tab.runups)
        m = np.array([[tab.rate[OUTCOME][(w, R)] for w in ws] for R in rs])
        ax.imshow(m, cmap=theme.ramp(), vmin=0, vmax=1, origin="lower", aspect="auto")
        for i, R in enumerate(rs):
            for j, w in enumerate(ws):
                nn = tab.n[(w, R)]
                ax.text(j, i, f"{round(m[i, j] * nn)}/{nn}", ha="center", va="center",
                        fontsize=CHART_PT, family=theme.MONO_FAMILY,
                        color=theme.BG if m[i, j] >= 0.6 else theme.FG)  # fmt: skip
        ax.grid(False)
        ax.set_xticks(range(len(ws)), [f"{round(w * 100, 1):g}" for w in ws])
        ax.set_yticks(range(len(rs)), [f"{R:g}" for R in rs])
        ax.tick_params(length=0, labelsize=CHART_PT)
        ax.set_xlabel("gap width (cm)", fontsize=CHART_PT)
        ok = widest_ok(tab)
        sub = (f"{pct(fz.MIN_RATE)} up to {cm(ok[0])} (from R {ok[1]:g} m)" if ok else
               f"no cell reaches {pct(fz.MIN_RATE)}")  # fmt: skip
        ax.set_title(f"{label(run)} · it {js.get('iter', '?')}\n{sub}", loc="left", fontsize=13)
        theme.style_axes(ax)
    axes[0].set_ylabel("run-up R (m)", fontsize=CHART_PT)
    rule = (f"The planner's rule: jump a gap w from the shortest run-up R whose cell at "
            f"w + {fz.MARGIN * 100:g} cm crossed and stayed on in >= {pct(fz.MIN_RATE)} of runs; "
            "if no run-up does, refuse")  # fmt: skip
    note = ("each cell: runs that crossed and stayed on / runs (walk back from the edge to R, "
            "sprint, leap) · CPU chain, training-like sim"
            + (" · every wider gap: 0 at every run-up" if wider_all_zero else ""))  # fmt: skip
    fig.suptitle(f"{rule}\n{note}", x=0.01, ha="left", fontsize=13, color=theme.FG)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# --- compare ---------------------------------------------------------------------------------
def planner_card(run: str, seconds: float) -> list[np.ndarray]:
    it = run_iter(run)
    pl = _parquet(f"planner_{run}.parquet")
    kicker = f"PLANNER · {label(run)} · it {it} · walk back to R, sprint, leap"
    if pl is None:
        _missing("planner card", f"planner_{run}.parquet", f"feasibility.py trials --run {run}")
        return [st.text_frame(f"{label(run)}: the planner's trials have not been run yet",
                              [f"missing: {rel(f'planner_{run}.parquet')}"],
                              kicker=kicker)] * round(min(seconds, 2.0) * FPS)  # fmt: skip
    tb = table(run)
    rows, jumped_w, refused = [], [], []
    for w, g in pl.groupby("width"):
        j = g[g["jumped"].astype(bool)]
        if not len(j):
            refused.append(w)
            best = ""
            if tb is not None and float(w) in {float(x) for x in tb[0].widths}:
                r, R, n = best_cell(tb[0], w)
                best = f"   table best: {round(r * n)}/{n} from R {R:g} m"
            rows.append(f"{cm(w):>7}   refused {len(g)}/{len(g)}{best}")
        else:
            jumped_w.append(w)
            k = {c: int(j[c].sum()) for c in ("crossed", OUTCOME, "at_rest")}
            rows.append(f"{cm(w):>7}   jumped {len(j)}/{len(g)} from R {j['runup'].iloc[0]:g} m"
                        f"   crossed {k['crossed']}   stayed {k[OUTCOME]}   at rest "
                        f"{k['at_rest']}")  # fmt: skip
    if not jumped_w:
        title = f"{label(run)}: the planner refuses every width"
    elif not refused:
        title = f"{label(run)}: the planner jumps every width"
    else:
        title = (f"{label(run)}: jumps up to {cm(max(jumped_w))}, refuses "
                 f"{cm(min(w for w in refused if w > max(jumped_w)))} and wider"
                 if all(w > max(jumped_w) for w in refused) else
                 f"{label(run)}: jumps " + ", ".join(cm(w) for w in jumped_w))  # fmt: skip
    rows.append(f"bar: >= {pct(fz.MIN_RATE)} crossed and stayed at w + {fz.MARGIN * 100:g} cm in "
                "the table")  # fmt: skip
    return [st.text_frame(title, rows[:13], kicker=kicker)] * round(seconds * FPS)


def compare(width: float = 0.15, seed: int = 0, quick: bool = False) -> Path | None:
    """2 x 2 tiles at one width, standing at R = STAND_R, each tile on its own clock aligned at
    the edge (the 1.75 A sprint is faster); then one planner card per run."""
    cells = []  # (title, leap, sprint, amps)
    if COMPARE_1A0 in fz.RUNS and lr.checkpoints(COMPARE_1A0):
        s1, a1 = sprint_of(COMPARE_1A0)
        cells += [(f"{amps_txt(a1)} · sprint alone", None, s1, a1),
                  (f"{amps_txt(a1)} · sprint, then 02's leap", "02", s1, a1),
                  (f"{amps_txt(a1)} · sprint, then the new leap",
                   fz.leap_onnx(COMPARE_1A0, run_iter(COMPARE_1A0)), s1, a1)]  # fmt: skip
    if COMPARE_HI in fz.RUNS and lr.checkpoints(COMPARE_HI):
        s2, a2 = sprint_of(COMPARE_HI)
        cells.append((f"{amps_txt(a2)} · sprint, then the new leap",
                      fz.leap_onnx(COMPARE_HI, run_iter(COMPARE_HI)), s2, a2))  # fmt: skip
    if not cells:
        print("  skip compare: no leap checkpoints", flush=True)
        return None
    outs = [stunt(width, STAND_R, lp, "stand", seed, s, a) for _, lp, s, a in cells]
    lit = next((i for i, c in enumerate(cells) if c[0].endswith("new leap")), None)
    size = render.WIDE
    cols, ch, cw = m02.tile_grid(len(cells), size)
    sc = outs[0]["scene"]
    # a 1.3 m wide view that follows the trunk, and stops 0.6 m past the landing edge
    cam = dict(view_cam(0.0, 1.3, 0.12, (ch, cw), 0.6, -6.0), track_max=sc["far_x"] + 0.6)
    moving = ("sprint", "leap")
    t_go = [t_first(o, lambda s: s["phase"] == "sprint", 0.0) for o in outs]
    t_sl = [t_first(o, lambda s: s["phase"] in moving and s["d"] <= D_SLOW, t_last(o))
            for o in outs]  # fmt: skip
    pre = max(b - a for a, b in zip(t_go, t_sl, strict=True)) + 0.3
    slow_s = 0.4 if quick else 0.9
    post = 0.6 if quick else 1.6
    segs = [[(ts - pre, ts, 1.0, cam), (ts, ts + slow_s, SLOW, cam),
             (ts + slow_s, ts + slow_s + post, 1.0, cam)] for ts in t_sl]  # fmt: skip
    ends = [outcome(o) for o in outs]
    t_out = [t_first(o, in_pit) or (ts + slow_s) for o, ts in zip(outs, t_sl, strict=True)]

    def text_for(k):
        def text(f, t, sp):
            s = step_at(outs[k], t)
            f = compose.label(f, f"{PHASE[s['phase']]}   d {s['d']:+.2f} m   vx {s['vx']:+.2f}"
                              " m/s", pos=(10, 36), size=18, mono=True)  # fmt: skip
            if t >= t_out[k]:
                f = compose.label(f, ends[k][0], pos=(10, 62), size=20, caps=True,
                                  color=ends[k][1])  # fmt: skip
            return f

        return text

    def gen() -> Iterator[np.ndarray]:
        rows = [f"standing start at R = {STAND_R:g} m from the edge, seed {seed}"]
        rows += [f"{i + 1}. {c[0]}" for i, c in enumerate(cells)]
        rows += [f"02's leap: trained from standing, at its own trigger, toe "
                 f"{chain.GAP02_TRIGGER_TOE * 100:g} cm out; the new leap from d = "
                 f"{lg.D_SWITCH:g} m",
                 "each tile on its own clock, aligned at the edge; the camera follows the duck",
                 f"CPU BAM sim, training-like physics · slow motion {SLOW:g}x at the "
                 "edge"]  # fmt: skip
        yield from [st.text_frame(f"{cm(width)} gap: the sprint, 02's leap and the new leap",
                                  rows, kicker="03 · LEAP · COMPARE")] * round(
            (1.5 if quick else 5.0) * FPS)  # fmt: skip
        gens = [segment_frames(o, segs[k], (ch, cw), text_for(k), attrib=False)
                for k, o in enumerate(outs)]  # fmt: skip
        n_slow = round(pre * FPS)
        n_fast = n_slow + round(slow_s / SLOW * FPS)
        for i, frames in enumerate(zip(*gens, strict=True)):
            sp = f"slow motion {SLOW:g}x" if n_slow <= i < n_fast else "real time"
            yield m02.tile_frame(size, list(frames), [c[0] for c in cells], lit, cols,
                                 foot=f"{cm(width)} gap · R {STAND_R:g} m · {sp}")  # fmt: skip
        for run in table_runs():
            yield from planner_card(run, 1.0 if quick else 3.5)

    OUT.mkdir(parents=True, exist_ok=True)
    for c, o in zip(cells, outs, strict=True):
        print(f"  compare: {c[0]}: {outcome(o)[0]}", flush=True)
    return video.write_mp4(OUT / "compare.mp4", gen(), fps=FPS)


# --- main ------------------------------------------------------------------------------------
def main(quick: bool = False, only: str | None = None, hero_run: str | None = None,
         hero_width: float | None = None, hero_runup: float | None = None,
         seed: int | None = None, compare_width: float = 0.15) -> None:  # fmt: skip
    want = set(only.split(",")) if only else {"chart", "feasibility", "hero", "compare"}
    print(f"leap media: data {DATA}, out {OUT}", flush=True)
    if "chart" in want:
        print(chart(), flush=True)
    if "feasibility" in want:
        print(feasibility(), flush=True)
    if "hero" in want:
        custom = hero_run or hero_width is not None or hero_runup is not None
        jobs = [((hero_run or HERO[0]), hero_width if custom else HERO[1],
                 hero_runup if custom else HERO[2], "hero.gif")]  # fmt: skip
        if not custom:
            jobs.append((*HERO_1A0, "hero_1a0.gif"))
        for run, w, R, name in jobs:
            if not lr.checkpoints(run):
                print(f"  skip {name}: no checkpoints for {run}", flush=True)
                continue
            p = hero(run, w, R, seed, quick, name)
            print(f"{p} ({p.stat().st_size / 1e6:.2f} MB)", flush=True)
    if "compare" in want:
        print(compare(compare_width, seed or 0, quick), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", help="comma list: chart,feasibility,hero,compare")
    ap.add_argument("--hero-run", help=f"hero.gif's run (default {HERO[0]}; also skips "
                    "hero_1a0.gif)")  # fmt: skip
    ap.add_argument("--hero-width", type=float, help=f"hero gap (m; default {HERO[1]})")
    ap.add_argument("--hero-runup", type=float, help="hero run-up (m; default: the table's best)")
    ap.add_argument("--seed", type=int, help="hero / compare seed (default: search / 0)")
    ap.add_argument("--compare-width", type=float, default=0.15)
    ap.add_argument("--data", type=Path, help=f"leap data dir (default {DATA})")
    ap.add_argument("--out", type=Path, help=f"output dir (default {OUT})")
    a = ap.parse_args()
    DATA = a.data.resolve() if a.data else DATA
    OUT = a.out.resolve() if a.out else OUT
    main(a.quick, a.only, a.hero_run, a.hero_width, a.hero_runup, a.seed, a.compare_width)
