"""03 part 2's media, the leap: media/leap/hero.gif, chart.png, feasibility.png, compare.mp4.

Every frame is a CPU chain replay (chain.py: walk back, settle, sprint, leap, in the training-like
sim), rendered from its recorded physics-step states with a fixed camera. Every number drawn is
read from data/leap (leap_results.py, feasibility.py, leap_step0.py) or from the replay on screen.
A missing data file skips what needs it and says which command makes it.

  hero         one full stunt from the edge (start "walk"): the walk back at 2x, the settle and
               the sprint in real time, the leap at 0.25x (states rendered densely, not blended)
  chart        crossed rate vs gap width at R = 1.2 m: each leap run's best checkpoint
               (results.json, select_<run>.parquet) and the step-0 baselines for its sprint
  feasibility  the planner's table (feasibility_<run>.json): at rest and crossed, width x run-up
  compare      one width, standing at R = 1.2 m: the sprint alone, the sprint then 02's leap, the
               sprint then the new leap; then the planner's refusals (planner_<run>.parquet)

  uv run --no-sync python leap_media.py [--quick] [--only hero,chart,feasibility,compare]
      [--run leap_upright_1a0] [--iter 1200] [--width 0.15] [--data DIR] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Iterator
from pathlib import Path

import common  # noqa: F401  (MUJOCO_GL before mujoco)
from common import compose, paths, render, theme, video

import chain
import feasibility as fz
import leap_geometry as lg
import leap_results as lr
import leap_step0 as l0
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ducks import microduck as md
from kit02 import media as m02
from kit02 import story as st

HERE = Path(__file__).resolve().parent
NN = paths.project_number(__file__)
st.NN = NN
DATA = HERE / "data/leap"  # --data
OUT = paths.media_dir(__file__) / "leap"  # --out
FPS = st.FPS
DT = md.SIM_DT * md.DECIMATION  # one control step (chain.py's steps)
SLOW = 0.25
WALK_SPEED = 2.0
CHART_R = lr.SELECT_R
DEFAULT_RUN = "leap_upright_1a0"
HERO_SIZE = (360, 640)
HERO_TEXT = 15  # > 1/40 of 360 px
NEED_K, NEED_N = 2, 3  # "crossed in >= 2 of 3": leap_results.widest's bar
NEED, NEED_TXT = NEED_K / NEED_N, f"{NEED_K}/{NEED_N}"
D_SLOW = 0.15  # the slow motion starts when the live distance falls to this (m)
PHASE = {"walkback": "walk back", "settle": "settle", "sprint": "sprint", "leap": "leap"}


# --- data ------------------------------------------------------------------------------------
def _parquet(name: str) -> pd.DataFrame | None:
    p = DATA / name
    return pd.read_parquet(p) if p.exists() else None


def _json(name: str) -> dict | None:
    p = DATA / name
    return json.loads(p.read_text()) if p.exists() else None


def _missing(what: str, name: str, make: str) -> None:
    print(f"  skip {what}: {DATA / name} is missing (make it: uv run --no-sync python {make})",
          flush=True)  # fmt: skip


def results() -> dict:
    return _json("results.json") or {}


def select(run: str) -> pd.DataFrame | None:
    return _parquet(f"select_{run}.parquet")


def leap_runs() -> list[str]:
    """Runs with CPU selection trials, feasibility.RUNS order first."""
    found = {p.stem.removeprefix("select_") for p in DATA.glob("select_*.parquet")
             if not p.stem.endswith("_reference")}  # fmt: skip
    return [r for r in fz.RUNS if r in found] + sorted(found - set(fz.RUNS))


def best_of(run: str) -> int | None:
    if run in results():
        return int(results()[run]["best"])
    sel = select(run)
    return lr.best_iter(sel) if sel is not None and len(sel) else None


def default_run() -> str:
    """DEFAULT_RUN if it has results, else the first run with results, else one with ONNX."""
    known = [*results(), *leap_runs()]
    if known:
        return DEFAULT_RUN if DEFAULT_RUN in known else known[0]
    trained = [r for r in fz.RUNS if lr.checkpoints(r)]
    return DEFAULT_RUN if DEFAULT_RUN in trained else (trained[0] if trained else DEFAULT_RUN)


def default_iter(run: str) -> int:
    b = best_of(run)
    if b is not None:
        return b
    its = lr.checkpoints(run)
    if not its:
        raise SystemExit(f"no checkpoints in data/training/{run}/ (iter_NNNN.onnx)")
    return its[-1]


def sprint_of(run: str) -> tuple[str, float]:
    return fz.RUNS.get(run, fz.RUNS[DEFAULT_RUN])


def sprint_name(sprint: str) -> str | None:
    """leap_step0's name of a sprint ONNX (its baseline labels are '<name>/sprint', '/02')."""
    return next((k for k, (p, _) in l0.SPRINTS.items() if p == sprint), None)


def rate(df: pd.DataFrame, key: str = "crossed") -> pd.DataFrame:
    """Per width: k (count), n (trials), rate."""
    g = df.groupby("width")[key].agg(k="sum", n="size").sort_index()
    g["rate"] = g["k"] / g["n"]
    return g


def widest(g: pd.DataFrame, need: float = NEED) -> float | None:
    ok = g.index[g["rate"] >= need - 1e-9]
    return float(ok.max()) if len(ok) else None


def rel(name: str) -> str:
    """A data file's path as the reader would type it (relative to the project when inside)."""
    p = DATA / name
    return str(p.relative_to(HERE)) if p.is_relative_to(HERE) else str(p)


def cm(w: float | None, none: str = "none") -> str:
    return none if w is None else f"{w * 100:.0f} cm"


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


def outcome(out: dict) -> tuple[str, str]:
    sm = out["summary"]
    if sm["crossed"] and sm["fell_in_pit"]:  # chain.py latches crossed; it may fall after
        return "crossed, then fell", theme.BAD
    if sm["crossed"]:
        return ("crossed · at rest" if sm["at_rest"] else "crossed, still moving"), theme.ACCENT
    if sm["fell_in_pit"]:
        return "in the pit", theme.BAD
    return "did not cross", theme.FG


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
        for j, f in enumerate(out["film"].frames(t0, t1, size, cam, speed=sp, overlay=ov,
                                                 attrib=attrib)):  # fmt: skip
            yield text(f, t0 + j * sp / FPS, sp)


def seconds_of(segs) -> float:
    return sum(max(t1 - t0, 0.0) / sp for t0, t1, sp, _ in segs)


# --- hero ------------------------------------------------------------------------------------
def pick_stunt(run: str, it: int, width: float | None, runup: float | None,
               seed: int | None) -> tuple[float, float, int, str]:  # fmt: skip
    """(width, run-up, seed, where they came from). The planner's trials first (the widest width
    it jumped and crossed, at rest if any), then results.json's widest CPU gap at R = 1.2, then
    15 cm. A seed not given by the data: the first of 0-4 whose stunt crosses (else 0)."""
    src = "given"
    pl = _parquet(f"planner_{run}.parquet")
    if width is None and pl is not None and "crossed" in pl:
        j = pl[pl["jumped"].astype(bool) & pl["crossed"].fillna(False).astype(bool)]
        if len(j):
            j = j[j["at_rest"].astype(bool)] if j["at_rest"].any() else j
            r = j.sort_values(["width", "seed"], ascending=[False, True]).iloc[0]
            width = float(r["width"])
            runup = float(r["runup"]) if runup is None else runup
            seed = int(r["seed"]) if seed is None else seed
            src = f"planner_{run}.parquet"
    if width is None:
        w = results().get(run, {}).get("widest_cpu")
        sel = select(run)
        if not w and sel is not None and it in set(sel["iter"]):
            w = lr.widest(sel[sel["iter"] == it])
        width, src = (float(w), "results / select") if w else (0.15, "default 15 cm")
    runup = CHART_R if runup is None else runup
    if seed is None:
        sprint, amps = sprint_of(run)
        leap = fz.leap_onnx(run, it)
        seed = next((s for s in range(5)
                     if stunt(width, runup, leap, "walk", s, sprint, amps)["summary"]["crossed"]),
                    0)  # fmt: skip
    return width, runup, seed, src


def span_cam(x0: float, x1: float, z: float, min_dist: float = 0.9) -> dict:
    """A fixed side camera whose view spans world x in [x0, x1] (hero frame, fovy 45)."""
    per_m = 2 * math.tan(math.radians(22.5)) * HERO_SIZE[1] / HERO_SIZE[0]  # view width / dist
    return dict(lookat=((x0 + x1) / 2, 0.0, z), distance=max((x1 - x0) / per_m, min_dist),
                azimuth=90.0, elevation=-8.0)  # fmt: skip


def hero_cams(scene: dict, runup: float) -> tuple[dict, dict]:
    """Two fixed side cameras: wide (the walk-back end of the run-up to the landing platform)
    and close (the edge, the gap, the landing)."""
    wide = span_cam(scene["edge_x"] - runup - 0.25, scene["far_x"] + 0.35, 0.08, 1.15)
    close = span_cam(scene["edge_x"] - 0.5, scene["far_x"] + 0.5, 0.09)
    return wide, close


def t_calm(out: dict) -> float | None:
    """Start of the final stretch with the whole-robot COM slower than REST_SPEED (chain.py's
    at-rest test), or None if it is still moving at the end."""
    com = np.array([s["com"] for s in out["steps"]])
    speed = np.r_[0.0, np.linalg.norm(np.diff(com, axis=0), axis=1) / DT]
    k = len(speed)
    while k > 0 and speed[k - 1] < lg.REST_SPEED:
        k -= 1
    return out["steps"][k]["t"] if k < len(speed) else None


def hero(run: str | None = None, it: int | None = None, width: float | None = None,
         runup: float | None = None, seed: int | None = None,
         quick: bool = False) -> Path:  # fmt: skip
    run = run or default_run()
    it = default_iter(run) if it is None else it
    width, runup, seed, src = pick_stunt(run, it, width, runup, seed)
    sprint, amps = sprint_of(run)
    out = stunt(width, runup, fz.leap_onnx(run, it), "walk", seed, sprint, amps)
    print(f"  hero: {run} it {it}, {cm(width)}, R {runup:g} m, seed {seed} ({src}): "
          f"{outcome(out)[0]}", flush=True)  # fmt: skip
    wide, close = hero_cams(out["scene"], runup)
    t_settle = t_first(out, lambda s: s["phase"] != "walkback", 0.0)
    t_switch = t_first(out, lambda s: s["phase"] == "leap", t_last(out))
    t_slow = t_first(out, lambda s: s["phase"] == "leap" and s["d"] <= D_SLOW, t_switch)
    slow_s = 0.5 if quick else 0.8
    t_pit = t_first(out, in_pit)
    sm, sc = out["summary"], out["scene"]
    t_rest = t_calm(out) if sm["at_rest"] else None
    t_end = t_slow + slow_s + (0.5 if quick else 1.2)
    if t_rest is not None:  # stay until the at-rest test has passed on screen
        t_end = max(t_end, t_rest + lg.REST_S + 0.4)
    t_end = min(t_last(out), t_end, t_pit + 0.4 if t_pit is not None else math.inf)
    t_cross = t_first(out, lambda s: s["phase"] == "leap" and not in_pit(s)
                      and s["com"][0] >= sc["far_x"] + lg.CROSS_MARGIN)  # fmt: skip
    # the tail: the close camera, widened if the duck runs on past its right side
    x_tail = max(float(s["base"][0]) for s in out["steps"] if s["t"] >= t_slow)
    tail = close if x_tail <= sc["far_x"] + 0.3 else span_cam(sc["edge_x"] - 0.4, x_tail + 0.3,
                                                             0.09)  # fmt: skip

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
    secs = seconds_of(segs)
    print(f"  hero: {secs:.1f} s, walk-back at {walk:g}x", flush=True)
    if not quick and secs > 15.0:
        raise SystemExit(f"hero would be {secs:.1f} s (> 15 s) even with the walk-back at {walk}x")
    head = f"gap {cm(width)} · run-up {runup:g} m · {run} it {it}"
    end_txt, end_col = outcome(out)

    def verdict(t: float) -> tuple[str, str] | None:
        """The outcome once the replay has shown it: the pit, crossing, then at rest."""
        if t_pit is not None:
            return (end_txt, end_col) if t >= t_pit else None
        if t_rest is not None and t >= t_rest + lg.REST_S:
            return end_txt, end_col
        if sm["crossed"] and t_cross is not None and t >= t_cross:
            return "crossed", theme.ACCENT
        return (end_txt, end_col) if not sm["crossed"] and t >= t_end - 0.5 else None

    def text(f, t, sp):
        s = step_at(out, t)
        tag = "" if sp == 1.0 else f" · {sp:g}x"
        f = compose.label(f, head, pos="tl", size=HERO_TEXT, caps=True, color=theme.MUTED,
                          margin=12)  # fmt: skip
        live = f"{PHASE[s['phase']]}{tag}   d {s['d']:+.2f} m   vx {s['vx']:+.2f} m/s"
        f = compose.label(f, live, pos=(12, 12 + HERO_TEXT * 2), size=HERO_TEXT + 1, mono=True)
        v = verdict(t)
        if v is not None:
            f = compose.label(f, v[0], pos="bl", size=HERO_TEXT + 3, caps=True, color=v[1],
                              margin=12)  # fmt: skip
        return f

    OUT.mkdir(parents=True, exist_ok=True)
    return st.write_gif(OUT / "hero.gif", lambda: segment_frames(out, segs, HERO_SIZE, text),
                        width=HERO_SIZE[1], gif_fps=12)  # fmt: skip


# --- charts ----------------------------------------------------------------------------------
def _spread(ax, ys: list[float], gap_pt: float = 13.0) -> list[float]:
    """dy offsets (points) that keep end labels at least gap_pt apart (in label order)."""
    fig = ax.figure
    px = [ax.transData.transform((0, y))[1] for y in ys]
    order = sorted(range(len(ys)), key=lambda i: px[i])
    gap = gap_pt * fig.dpi / 72
    new = list(px)
    for a, b in zip(order, order[1:], strict=False):
        new[b] = max(new[b], new[a] + gap)
    return [(new[i] - px[i]) * 72 / fig.dpi for i in range(len(ys))]


def chart(path: Path | None = None) -> Path:
    """Crossed rate vs gap width (CPU chain, standing at R = 1.2 m)."""
    path = path or OUT / "chart.png"
    theme.apply_mpl()
    lines = []  # (label, widths, rates, colour, style, run or None)
    best_run, best_key = None, None
    for run in leap_runs():
        sel = select(run)
        b = best_of(run)
        if sel is None or b is None or b not in set(sel["iter"]):
            continue
        g = rate(sel[sel["iter"] == b])
        lines.append([f"{run} · it {b}", g, None, "-", run])
        key = (widest(g) or 0.0, int(g["k"].sum()))
        if best_key is None or key > best_key:
            best_run, best_key = run, key
    leap_cols = iter([theme.FG, theme.MUTED, theme.DIM])
    for ln in lines:
        ln[2] = theme.ACCENT if ln[4] == best_run else next(leap_cols, theme.DIM)
    sprint, _ = sprint_of(best_run or default_run())
    name = sprint_name(sprint)
    bl = _parquet("step0_baselines.parquet")
    base = {}
    if bl is not None and name:
        bl = bl[(bl["runup"] == CHART_R) & (bl["start"] == "stand")]
        for tag, lab, col, ls in (("sprint", "sprint alone", theme.MUTED, "--"),
                                  ("02", "sprint, then 02's leap", theme.FG, ":")):  # fmt: skip
            b = bl[bl["label"] == f"{name}/{tag}"]
            if len(b):
                base[tag] = rate(b)
                lines.append([lab, base[tag], col, ls, None])
    elif bl is None:
        _missing("chart baselines", "step0_baselines.parquet", "leap_step0.py")
    if not lines:
        print("  skip chart: no leap selection and no baselines", flush=True)
        return path
    fig, ax = plt.subplots(figsize=(11, 6.2), layout="constrained")
    xs_all = sorted({w for _, g, *_ in lines for w in g.index})
    for _lab, g, col, ls, run in sorted(lines, key=lambda ln: ln[2] == theme.ACCENT):
        ax.plot(g.index * 100, g["rate"], color=col, ls=ls, lw=2.6 if run == best_run else 1.8,
                marker="o", ms=4 if run else 3, zorder=3 if run else 2)  # fmt: skip
    ax.axhline(NEED, color=theme.LINE, lw=1, zorder=1)
    ax.text(xs_all[-1] * 100, NEED + 0.02, NEED_TXT, color=theme.MUTED, fontsize=10, ha="right",
            family=theme.MONO_FAMILY)  # fmt: skip
    ax.set_xlim(xs_all[0] * 100 - 1, xs_all[-1] * 100 + 1)
    ax.set_ylim(-0.04, 1.06)
    ax.set_xticks([w * 100 for w in xs_all])
    ax.set_xlabel("gap width (cm)")
    ax.set_ylabel("crossed (share of CPU runs)")
    theme.style_axes(ax)
    ends = [float(g["rate"].iloc[-1]) for _, g, *_ in lines]
    for (lab, g, col, _, _), dy in zip(lines, _spread(ax, ends), strict=True):
        theme.end_label(ax, g.index[-1] * 100, g["rate"].iloc[-1], lab, col, dy=dy, fontsize=10)
    n = sorted({int(v) for _, g, *_ in lines for v in g["n"]})
    bw = {k: widest(g) for k, g in base.items()}
    if best_run:
        g = next(ln[1] for ln in lines if ln[4] == best_run)
        lo, hi = g.index.min() * 100, g.index.max() * 100
        lw = widest(g)
        title = (f"The trained leap crosses gaps up to {cm(lw)}" if lw is not None else
                 f"The trained leap crosses none of the {lo:.0f}-{hi:.0f} cm gaps")  # fmt: skip
        title += f" in >= {NEED_TXT} of runs"
        if base:
            title += (f"; the sprint alone {cm(bw.get('sprint'))}, then 02's leap "
                      f"{cm(bw.get('02'))}")  # fmt: skip
        sub = (f"Best checkpoint per run (results.json / leap_results.py). CPU chain, training-like"
               f" sim, standing at R = {CHART_R:g} m, {'/'.join(map(str, n))} seeds per "
               "width.")  # fmt: skip
    else:
        title = (f"Without a trained leap, the widest gap crossed in >= {NEED_TXT} of runs: the "
                 f"sprint alone {cm(bw.get('sprint'))}, then 02's leap "
                 f"{cm(bw.get('02'))}")  # fmt: skip
        sub = (f"No leap run selected yet ({rel('select_<run>.parquet')}: leap_results.py "
               f"--cpu). CPU chain, standing at R = {CHART_R:g} m, "
               f"{'/'.join(map(str, n))} seeds per width.")  # fmt: skip
    ax.set_title(title, loc="left", fontsize=14)
    fig.suptitle(sub, x=0.01, ha="left", fontsize=11, color=theme.MUTED)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def feasibility(run: str | None = None, path: Path | None = None) -> Path | None:
    """The planner's table: at rest and crossed rate per (width, run-up), k/n in each cell."""
    run = run or default_run()
    path = path or OUT / "feasibility.png"
    js = _json(f"feasibility_{run}.json")
    if js is None:
        _missing("feasibility", f"feasibility_{run}.json",
                 f"feasibility.py table --run {run} --iter N")  # fmt: skip
        return None
    tab = fz.Table(js)
    ws, rs = list(tab.widths), sorted(tab.runups)
    theme.apply_mpl()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), layout="constrained", sharey=True)
    found = {}
    for ax, key, name in zip(axes, ("at_rest", "crossed"), ("at rest", "crossed"), strict=True):
        m = np.array([[tab.rate[key][(float(w), R)] for w in ws] for R in rs])
        ax.imshow(m, cmap=theme.ramp(), vmin=0, vmax=1, origin="lower", aspect="auto")
        for i, R in enumerate(rs):
            for j, w in enumerate(ws):
                nn = tab.n[(float(w), R)]
                k = round(m[i, j] * nn)
                ax.text(j, i, f"{k}/{nn}", ha="center", va="center", fontsize=10,
                        family=theme.MONO_FAMILY,
                        color=theme.BG if m[i, j] >= 0.6 else theme.FG)  # fmt: skip
        ax.grid(False)
        ax.set_xticks(range(len(ws)), [f"{w * 100:.0f}" for w in ws])
        ax.set_yticks(range(len(rs)), [f"{R:g}" for R in rs])
        ax.tick_params(length=0)
        ax.set_xlabel("gap width (cm)")
        ok = [(w, R) for w in ws for R in rs if tab.rate[key][(float(w), R)] >= fz.MIN_RATE]
        found[key] = max(ok, key=lambda c: (c[0], -c[1])) if ok else None
        sub = (f"{name}: >= {fz.MIN_RATE:.0%} up to {cm(found[key][0])} (R {found[key][1]:g} m)"
               if found[key] else f"{name}: no cell reaches {fz.MIN_RATE:.0%}")  # fmt: skip
        ax.set_title(sub, loc="left", fontsize=12)
        theme.style_axes(ax)
    axes[0].set_ylabel("run-up R (m)")
    ar = found["at_rest"]
    title = (f"With the right run-up, the duck crosses and comes to rest in >= {fz.MIN_RATE:.0%} "
             f"of runs on gaps up to {cm(ar[0])}" if ar else
             f"No gap and run-up ends at rest in >= {fz.MIN_RATE:.0%} of runs: the planner "
             "refuses every width")  # fmt: skip
    fig.suptitle(f"{title}\n{run} it {js.get('iter', '?')} · CPU chain, training-like sim, from "
                 f"standing at R · each cell: runs with that outcome / runs · planner bar: "
                 f"{fz.MIN_RATE:.0%} at rest at w + {fz.MARGIN * 100:.0f} cm", x=0.01,
                 ha="left", fontsize=12, color=theme.FG)  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# --- compare ---------------------------------------------------------------------------------
def planner_card(run: str, it: int, seconds: float) -> list[np.ndarray]:
    pl = _parquet(f"planner_{run}.parquet")
    kicker = f"PLANNER · {run} it {it} · walk back to R, sprint, leap"
    if pl is None:
        _missing("planner card", f"planner_{run}.parquet", f"feasibility.py trials --run {run}")
        return [st.text_frame("The planner's trials have not been run yet",
                              [f"missing: {rel(f'planner_{run}.parquet')}",
                               f"make it: feasibility.py trials --run {run} --iter {it}"],
                              kicker=kicker)] * round(min(seconds, 2.5) * FPS)  # fmt: skip
    rows, refused = [], []
    for w, g in pl.groupby("width"):
        jumped = g[g["jumped"].astype(bool)]
        if not len(jumped):
            refused.append(w)
            tc = g["table_crossed_rmax"].iloc[0] if "table_crossed_rmax" in g else math.nan
            rows.append(
                f"{w * 100:3.0f} cm   refused {len(g)}/{len(g)}"
                + (f"   table crossed at R {lg.R_MAX:g} m: {tc:.2f}" if np.isfinite(tc) else "")
            )
        else:
            rows.append(f"{w * 100:3.0f} cm   jumped {len(jumped)}/{len(g)} at R "
                        f"{jumped['runup'].iloc[0]:g} m   crossed {int(jumped['crossed'].sum())}"
                        f"   at rest {int(jumped['at_rest'].sum())}")  # fmt: skip
    widths = sorted(pl["width"].unique())
    if len(refused) == len(widths):
        title = "The planner refuses every width: no run-up clears its bar"
    elif refused and refused == widths[len(widths) - len(refused) :]:
        title = f"The planner refuses {refused[0] * 100:.0f} cm and wider"
    elif refused:
        title = "The planner refuses " + ", ".join(f"{w * 100:.0f}" for w in refused) + " cm"
    else:
        title = "The planner jumps every width"
    rows.append(f"bar: >= {fz.MIN_RATE:.0%} at rest at w + {fz.MARGIN * 100:.0f} cm in the table")
    return [st.text_frame(title, rows[:13], kicker=kicker)] * round(seconds * FPS)


def compare(run: str | None = None, it: int | None = None, width: float = 0.15, seed: int = 0,
            quick: bool = False) -> Path:  # fmt: skip
    run = run or default_run()
    it = default_iter(run) if it is None else it
    sprint, amps = sprint_of(run)
    cells = [("sprint alone", None), ("sprint, then 02's leap", "02"),
             (f"sprint, then the new leap · it {it}", fz.leap_onnx(run, it))]  # fmt: skip
    outs = [stunt(width, CHART_R, leap, "stand", seed, sprint, amps) for _, leap in cells]
    size = render.WIDE
    cols, ch, cw = 1, (size[0] - 2) // 3 // 2 * 2, size[1]
    sc = outs[0]["scene"]
    tan = 2 * math.tan(math.radians(22.5))  # view height per metre of distance (fovy 45)
    x0, x1 = sc["edge_x"] - CHART_R - 0.3, sc["far_x"] + 0.6
    # the whole run in width, and a 0.55 m tall slice (duck + leap) in height
    dist = max((x1 - x0) / (tan * cw / ch), 0.55 / tan)
    cam = dict(lookat=((x0 + x1) / 2, 0.0, 0.12), distance=dist, azimuth=90.0, elevation=-6.0)
    ref = outs[0]  # the sprint alone: every tile is the same trial until its switch
    t0 = t_first(ref, lambda s: s["phase"] == "sprint", 0.0) - 0.3
    t_slow = t_first(ref, lambda s: s["phase"] == "sprint" and s["d"] <= D_SLOW, t_last(ref))
    slow_s = 0.4 if quick else 0.9
    t1 = t_slow + slow_s + (0.6 if quick else 1.6)
    segs = [(t0, t_slow, 1.0, cam), (t_slow, t_slow + slow_s, SLOW, cam),
            (t_slow + slow_s, t1, 1.0, cam)]  # fmt: skip
    ends = [outcome(o) for o in outs]
    t_out = [t_first(o, in_pit) or (t_slow + slow_s) for o in outs]

    def text_for(k):
        def text(f, t, sp):
            s = step_at(outs[k], t)
            f = compose.label(f, f"{PHASE[s['phase']]}   d {s['d']:+.2f} m   vx {s['vx']:+.2f}"
                              " m/s", pos="tr", size=18, mono=True, margin=10)  # fmt: skip
            if t >= t_out[k]:
                f = compose.label(f, ends[k][0], pos=(16, 40), size=20, caps=True,
                                  color=ends[k][1])  # fmt: skip
            return f

        return text

    def gen() -> Iterator[np.ndarray]:
        yield from [st.text_frame(
            f"{cm(width)} gap, the same sprint, three endings",
            [f"standing start at R = {CHART_R:g} m from the edge, seed {seed}",
             "1. the sprint alone runs off the edge",
             "2. 02's gap leap (trained from standing) at its own trigger, toe "
             f"{chain.GAP02_TRIGGER_TOE * 100:g} cm out",
             f"3. the new leap ({run} it {it}) from d = {lg.D_SWITCH:g} m",
             f"CPU BAM sim, training-like physics · slow motion {SLOW:g}x at the edge"],
            kicker="03 · LEAP · COMPARE")] * round((1.5 if quick else 4.0) * FPS)  # fmt: skip
        gens = [segment_frames(o, segs, (ch, cw), text_for(k), attrib=False)
                for k, o in enumerate(outs)]  # fmt: skip
        n_slow = round((t_slow - t0) * FPS)
        n_fast = n_slow + round(slow_s / SLOW * FPS)
        for i, frames in enumerate(zip(*gens, strict=True)):
            sp = f"slow motion {SLOW:g}x" if n_slow <= i < n_fast else "real time"
            yield m02.tile_frame(size, list(frames), [c for c, _ in cells], 2, cols,
                                 foot=f"{cm(width)} gap · R {CHART_R:g} m · {sp}")  # fmt: skip
        yield from planner_card(run, it, 1.5 if quick else 5.0)

    OUT.mkdir(parents=True, exist_ok=True)
    for (c, _), o in zip(cells, outs, strict=True):
        print(f"  compare: {c}: {outcome(o)[0]}", flush=True)
    return video.write_mp4(OUT / "compare.mp4", gen(), fps=FPS)


# --- main ------------------------------------------------------------------------------------
def main(quick: bool = False, only: str | None = None, run: str | None = None,
         it: int | None = None, width: float | None = None, seed: int | None = None,
         compare_width: float = 0.15, runup: float | None = None) -> None:  # fmt: skip
    want = set(only.split(",")) if only else {"hero", "chart", "feasibility", "compare"}
    run = run or default_run()
    print(f"leap media: run {run}, data {DATA}, out {OUT}", flush=True)
    if "chart" in want:
        print(chart(), flush=True)
    if "feasibility" in want:
        print(feasibility(run), flush=True)
    if "hero" in want:
        p = hero(run, it, width, runup, seed, quick)
        print(f"{p} ({p.stat().st_size / 1e6:.2f} MB)", flush=True)
    if "compare" in want:
        print(compare(run, it, compare_width, seed or 0, quick), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", help="comma list: hero,chart,feasibility,compare")
    ap.add_argument("--run", help=f"leap run (default: results.json's, else {DEFAULT_RUN})")
    ap.add_argument("--iter", type=int, help="checkpoint (default: the run's best, else latest)")
    ap.add_argument("--width", type=float, help="hero gap (m; default from the planner / results)")
    ap.add_argument("--runup", type=float, help="hero run-up R (m; default planner / 1.2)")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--compare-width", type=float, default=0.15)
    ap.add_argument("--data", type=Path, help=f"leap data dir (default {DATA})")
    ap.add_argument("--out", type=Path, help=f"output dir (default {OUT})")
    a = ap.parse_args()
    DATA = a.data.resolve() if a.data else DATA
    OUT = a.out.resolve() if a.out else OUT
    main(a.quick, a.only, a.run, a.iter, a.width, a.seed, a.compare_width, a.runup)
