"""03's charts and films: chart.png, training_chart.png, limits.png, hero.gif, long.mp4,
training.mp4/.gif, skills.mp4/.gif. Every frame is a CPU BAM replay (sprint_replay.py) in the
"as trained" sim setting (FILM_SIM, the one that matches the GPU), every number is read from
data/results.json / data/results.parquet (sprint_results.py) or from the replay on screen.

Built on 02's film kit (installed `story`, `media`, `skills`): the two-panel chapter film, tile
grids, GIF size control; the camera here tracks the duck (a sprint leaves any fixed frame).

  uv run --no-sync python sprint_media.py [--quick] [--only chart,hero,long,training,skills]
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Iterator
from functools import lru_cache
from pathlib import Path

import common  # noqa: F401
from common import cards, compose, paths, render, theme, video

import matplotlib.pyplot as plt
import mujoco
import numpy as np
import pandas as pd
import sprint_replay as sr
import sprint_results as rs
from ducks import microduck as md
from kit02 import media as m02
from kit02 import skills as sk
from kit02 import story as st

HERE = Path(__file__).resolve().parent
MEDIA = paths.media_dir(__file__)
NN = paths.project_number(__file__)
st.NN = NN  # 02's film kit draws the project number on its title / end cards
TITLE = "duck-sprint-jump"
QUESTION = "How fast can a 0.74 kg robot duck run on 1.0 A servos?"
FPS = st.FPS
WIDE = render.WIDE
FILM_SIM = "as_trained"
CAM = dict(distance=0.72, azimuth=90.0, elevation=-8.0)  # side-on, tracking
SLOW = 0.25
MAIN = "sprint_any_1a0"  # main_run() falls back to the pilot until the final run exists
ORDER = ("sprint_upright_1a0", "sprint_any_1a0", "sprint_any_1a75")
RUN_COLOR = {"sprint_any_1a0": theme.ACCENT, "sprint_upright_1a0": theme.FG,
             "sprint_any_1a75": theme.MUTED, "sprint_any_1a0_pilot": theme.DIM}  # fmt: skip
SIM_NAME = {"gpu": "GPU training sim (mjlab)", "as_trained": "CPU, training-like physics",
            "reference": "CPU, reference physics"}  # fmt: skip


# --- data ------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def res() -> dict:
    return json.loads(rs.OUT_JSON.read_text())


@lru_cache(maxsize=1)
def table() -> pd.DataFrame:
    return pd.read_parquet(rs.OUT_PARQUET)


def runs() -> list[str]:
    return [k for k in ORDER if k in res()["runs"]] or list(res()["runs"])


def main_run() -> str:
    return MAIN if MAIN in res()["runs"] else runs()[0]


def value(run: str, it: int, source: str, key: str = "top_speed") -> float:
    t = table()
    r = t[(t.run == run) & (t["iter"] == it) & (t.source == source)]
    return float(r[key].iloc[0]) if len(r) else math.nan


def peak(run: str, source: str) -> tuple[float, int]:
    """(top speed, iteration) of the run's fastest checkpoint in one source (median)."""
    t = table()
    r = t[(t.run == run) & (t.source == source)]
    i = r.top_speed.idxmax()
    return float(r.top_speed[i]), int(r["iter"][i])


def best(run: str) -> int:
    return int(res()["runs"][run]["best_iter"])


def base(amps: float, source: str, key: str = "top_speed") -> float:
    return float(res()["baseline"].get(f"{amps:g}A", {}).get(source, {}).get(key, math.nan))


def label(run: str) -> str:
    return res()["runs"][run]["label"] if run in res()["runs"] else "velstand · walk"


# --- films -----------------------------------------------------------------------------------
class TrackFilm(m02.Film):
    """02's Film with a camera that follows the trunk (0.4 s moving average of its x, y)."""

    def frames(self, t0, t1, size, cam, speed=1.0, overlay=None, fps=FPS, attrib=True,
               text: Callable[[float], str] | None = None,
               text_pos: str = "tl") -> Iterator[np.ndarray]:  # fmt: skip
        n = max(1, round((t1 - t0) / speed * fps))
        k = max(1, round(0.4 / md.SIM_DT))
        xy = self.qpos[:, :2]
        pad = np.pad(xy, ((k // 2, k - k // 2 - 1), (0, 0)), mode="edge")
        smooth = np.stack([np.convolve(pad[:, j], np.ones(k) / k, "valid") for j in (0, 1)], 1)
        d = mujoco.MjData(self.model)
        c = render.free_camera(lookat=(0, 0, 0.09), **cam)
        with render.Renderer(self.model, size, camera=c) as r:
            for j in range(n):
                t = t0 + j * speed / fps
                i = min(max(int(round(t / md.SIM_DT)), 0), len(self.qpos) - 1)
                d.qpos[:] = self.qpos[i]
                mujoco.mj_forward(self.model, d)
                c.lookat[:2] = smooth[i]
                r.update(d)
                img = r._r.render().copy()
                if overlay is not None:  # 2D-drawn primitives (02's media.draw2d)
                    img = m02.draw2d(img, r.scene, overlay(i), size)
                if text is not None:
                    img = compose.label(img, text(t), pos=text_pos, margin=14,
                                        size=max(theme.min_text(size[0]) + 4, 18),
                                        mono=True)  # fmt: skip
                yield m02.attribute(img) if attrib else img


_FILMS: dict = {}


def replay(run: str | None, it: int | None = None, seed: int = 0, sim: str = FILM_SIM,
           amps: float | None = None, post_s: float = 0.5,
           full: bool = False) -> tuple[TrackFilm, dict]:  # fmt: skip
    """(film, replay out). run None = the velstand baseline at `amps`. full: also the per-step
    obs / action / target (sprint_replay.Spec.full)."""
    key = (run, it, seed, sim, amps, post_s, full)
    if key not in _FILMS:
        path = rs.onnx(run, it) if run else None
        a = rs.RUNS[run]["amps"] if run else amps
        out = sr.run(sr.Spec(path, a, seed, sim == "as_trained", post_s=post_s, record=True,
                             themed=True, full=full))  # fmt: skip
        _FILMS[key] = (TrackFilm(out.pop("model"), out.pop("qpos")), out)
    return _FILMS[key]


def t_trig(out: dict) -> float:
    return out["n_pre"] * out["dt"]


def speed_now(out: dict, t: float) -> tuple[float, float]:
    """(1 s average forward speed, progress) at time t after the trigger."""
    p = out["steps"]["progress"]
    k = min(max(int(t / out["dt"]), 0), len(p) - 1)
    n = round(1.0 / out["dt"])
    v = (p[k] - p[k - n]) / 1.0 if k >= n else (p[k] / max(t, 1e-6) if k else 0.0)
    return float(v), float(p[k])


def speed_text(out: dict, prefix: str = "") -> Callable[[float], str]:
    tt = t_trig(out)

    def f(t):
        if t < tt:
            return f"{prefix}standing"
        v, p = speed_now(out, t - tt)
        return f"{prefix}{v:4.2f} m/s · {p:4.2f} m · {t - tt:3.1f} s"

    return f


def top_window(out: dict) -> float:
    """Start time (after the trigger) of the fastest 1 s window."""
    return max(0.0, float(out["summary"]["t_top"]) - 1.0)


def race(cells: list[tuple[str, TrackFilm, dict]], size, seconds: float, lit: int | None,
         foot: str = "") -> Iterator[np.ndarray]:  # fmt: skip
    """Tiles side by side, each tracking its own duck, all from their trigger, real time."""
    cols, ch, cw = m02.tile_grid(len(cells), size)
    gens = [f.frames(t_trig(o) - 0.3, t_trig(o) + seconds, (ch, cw), CAM, attrib=False,
                     text=speed_text(o), text_pos="tr") for _, f, o in cells]  # fmt: skip
    for frames in zip(*gens, strict=True):
        yield m02.tile_frame(size, list(frames), [t for t, _, _ in cells], lit, cols, foot)


# --- charts ----------------------------------------------------------------------------------
def chart(path: Path = MEDIA / "chart.png") -> Path:
    """Top speed: the existing walk vs the three sprints, each in the three sims."""
    theme.apply_mpl()
    groups = [("velstand walk\n(cmd 0.4 m/s)", None, 1.0)] + [
        (label(k).replace(" · ", "\n"), k, rs.RUNS[k]["amps"]) for k in runs()
    ]
    srcs = ("gpu", "as_trained", "reference")
    shade = {"gpu": theme.FG, "as_trained": theme.MUTED, "reference": theme.DIM}
    fig, ax = plt.subplots(figsize=(12, 6.4), layout="constrained")
    w = 0.26
    tops = []
    for gi, (_, k, amps) in enumerate(groups):
        for si, s in enumerate(srcs):
            v = base(amps, s) if k is None else value(k, best(k), s)
            c = theme.ACCENT if (k == main_run() and s == "as_trained") else shade[s]
            x = gi + (si - 1) * w
            ax.bar(x, v if np.isfinite(v) else 0, w * 0.9, color=c,
                   label=SIM_NAME[s] if gi == 0 else None)  # fmt: skip
            if np.isfinite(v):
                tops.append(v)
                ax.text(x, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=11,
                        color=theme.FG, family=theme.MONO_FAMILY)  # fmt: skip
            pk, it = peak(k, s) if k is not None else (math.nan, -1)
            if k is not None and it != best(k):  # the fastest checkpoint in that sim: a tick
                tops.append(pk)
                ax.plot([x - w * 0.42, x + w * 0.42], [pk, pk], color=c, lw=2)
                ax.text(x, pk + 0.01, f"peak {pk:.2f}\nit {it}", ha="center", va="bottom",
                        fontsize=11, color=theme.MUTED, family=theme.MONO_FAMILY)  # fmt: skip
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_ylabel("top speed, best 1 s (m/s)")
    ax.set_ylim(0, 1.25 * max(tops + [0.1]))
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", prop={"family": theme.MONO_FAMILY, "size": 11})
    theme.style_axes(ax)
    pk_main, _ = peak(main_run(), "as_trained")
    v_base = base(1.0, "as_trained")
    ax.set_title(f"Trained to sprint at 1.0 A, the Microduck reaches up to {pk_main:.2f} m/s, "
                 f"{pk_main / v_base:.1f}x its walk ({v_base:.2f} m/s)", loc="left",
                 fontsize=14)  # fmt: skip
    fig.suptitle("Bars: each run's best checkpoint (fast in both CPU sims). Ticks: the fastest "
                 "checkpoint in that sim. Medians of 64 GPU episodes or 3 CPU replays, 5 s from "
                 "standing. Walk: velstand.onnx at its top trained command.", x=0.01, ha="left",
                 fontsize=11, color=theme.MUTED, wrap=True)  # fmt: skip
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def training_chart(path: Path = MEDIA / "training_chart.png") -> Path:
    """Top speed per checkpoint, one panel per run, one line per sim."""
    theme.apply_mpl()
    ks = runs()
    fig, axes = plt.subplots(1, len(ks), figsize=(5.2 * len(ks), 5.6), layout="constrained",
                             sharey=True)  # fmt: skip
    axes = np.atleast_1d(axes)
    t = table()
    ymax = float(t[t.run.isin(ks)].top_speed.max()) * 1.12
    for ax, k in zip(axes, ks, strict=True):
        for s, c, ls in (("gpu", theme.FG, "-"), ("as_trained", theme.ACCENT, "-"),
                         ("reference", theme.MUTED, "--")):  # fmt: skip
            r = t[(t.run == k) & (t.source == s)].sort_values("iter")
            if not len(r):
                continue
            ax.plot(r["iter"], r.top_speed, color=c, lw=2, ls=ls)
            theme.end_label(ax, r["iter"].iloc[-1], r.top_speed.iloc[-1],
                            {"gpu": "GPU", "as_trained": "CPU train-like",
                             "reference": "CPU reference"}[s], c)  # fmt: skip
        amps = rs.RUNS[k]["amps"]
        ax.axhline(base(amps, "as_trained"), color=theme.DIM, lw=1, ls=":")
        ax.text(0.55 * max(rs.iters(k)), base(amps, "as_trained") + 0.01, "velstand walk",
                color=theme.MUTED,
                fontsize=10, family=theme.MONO_FAMILY)  # fmt: skip
        b = best(k)
        ax.axvline(b, color=theme.LINE, lw=1)
        v0, vb = value(k, 0, "as_trained"), value(k, b, "as_trained")
        ax.set_title(f"{label(k)}: {v0:.2f} -> {vb:.2f} m/s\n(CPU train-like, iteration {b})",
                     loc="left", fontsize=12)  # fmt: skip
        ax.set_xlabel("PPO iteration")
        ax.set_ylim(0, ymax)
        theme.style_axes(ax)
    axes[0].set_ylabel("top speed, best 1 s (m/s)")
    fig.suptitle("How each sprint learned: median top speed per checkpoint (vertical line = the "
                 "best checkpoint)", x=0.01, ha="left", fontsize=11, color=theme.MUTED)  # fmt: skip
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


LIMIT_JOINTS = (("knee", ("left_knee", "right_knee")),
                ("hip pitch", ("left_hip_pitch", "right_hip_pitch")),
                ("ankle", ("left_ankle", "right_ankle")))  # fmt: skip


def limits_chart(path: Path = MEDIA / "limits.png", run: str | None = None) -> Path:
    """Torque vs speed of the legs' pitch servos against the XL330 envelope, sprint vs walk."""
    import limits

    run = run or main_run()
    theme.apply_mpl()
    amps = rs.RUNS[run]["amps"]
    _, o = replay(run, best(run))
    _, ob = replay(None, amps=amps)
    mt = limits.motor()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), layout="constrained", sharey=True)
    w = np.linspace(0, mt["no_load"], 200)
    names = list(md.JOINTS)
    an = {j["joint"]: j for j in limits.analyse(o, amps)}
    for ax, (title, js) in zip(axes, LIMIT_JOINTS, strict=True):
        for out, c, a in ((ob, theme.DIM, 0.5), (o, theme.ACCENT, 0.35)):
            n = out["n_ep"]
            idx = [names.index(j) for j in js]
            qd = np.abs(out["steps"]["qd"][:n, idx]).ravel()
            tau = np.abs(out["steps"]["tau"][:n, idx]).ravel()
            ax.scatter(qd, tau, s=6, color=c, alpha=a, lw=0)
        ax.plot(w, limits.envelope(w, amps, mt), color=theme.FG, lw=1.5)
        ax.plot(w, limits.envelope(w, None, mt), color=theme.MUTED, lw=1, ls="--")
        share = np.mean([an[j]["at_envelope"] for j in js])
        ax.set_title(f"{title}: on the {amps:g} A envelope {share:.0%} of the sprint",
                     loc="left", fontsize=12)  # fmt: skip
        ax.set_xlabel("|joint speed| (rad/s)")
        ax.set_xlim(0, mt["no_load"] * 1.02)
        ax.set_ylim(0, mt["stall"] * 0.6)
        theme.style_axes(ax)
    axes[0].set_ylabel("|servo torque| (N m)")
    theme.end_label(axes[0], 1.0, mt["kt"] * amps, f"{amps:g} A limit", theme.FG, dy=8)
    knee = np.mean([an[j]["at_envelope"] for j in LIMIT_JOINTS[0][1]])
    fig.suptitle(f"What caps the sprint: the knees sit on the servo's {amps:g} A torque limit "
                 f"{knee:.0%} of the time (orange: best sprint, grey: walk; solid line: "
                 f"{amps:g} A limit, dashed: the motor at full voltage). CPU BAM sim, "
                 f"training-like physics, 5 s from standing.", x=0.01, ha="left", fontsize=11,
                 color=theme.MUTED, wrap=True)  # fmt: skip
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def chart_frame(path: Path, size=WIDE) -> np.ndarray:
    img = st.load_png(path)
    s = min(size[0] / img.shape[0], size[1] / img.shape[1])
    h, w = int(img.shape[0] * s) // 2 * 2, int(img.shape[1] * s) // 2 * 2
    return compose.letterbox(compose.resize(img, (h, w)), size)


# --- hero / long -----------------------------------------------------------------------------
def hero(quick: bool = False) -> Path:
    f, o = replay(main_run(), best(main_run()))
    tt, tw = t_trig(o), top_window(o)
    size = (480, 640)

    def make():
        yield from f.frames(tt - 0.3, tt + (2.0 if quick else 5.0), size, CAM,
                            text=speed_text(o, "1.0 A · "))  # fmt: skip
        yield from f.frames(tt + tw, tt + tw + (0.25 if quick else 0.6), size, CAM, speed=SLOW,
                            text=lambda t: f"slow motion {SLOW:g}x · top speed")  # fmt: skip

    stills(f, o)
    return st.write_gif(MEDIA / "hero.gif", make, width=640, gif_fps=12)


def stills(f: TrackFilm, o: dict) -> list[Path]:
    """media/stills/: the start, the first stride and the top-speed stride, full size."""
    d = MEDIA / "stills"
    d.mkdir(exist_ok=True)
    tt, tw = t_trig(o), top_window(o)
    out = []
    for name, t in (("sprint_start", tt), ("sprint_0p5s", tt + 0.5), ("sprint_top", tt + tw + 0.5)):
        img = next(f.frames(t, t + 1 / FPS, WIDE, CAM, text=speed_text(o, "1.0 A · ")))
        out.append(video.write_png(d / f"{name}.png", img))
    return out


def text_card(title: str, rows: list[str], seconds: float, kicker: str = "") -> list[np.ndarray]:
    return [st.text_frame(title, rows, kicker=kicker)] * round(seconds * FPS)


def numbers() -> list[str]:
    out = []
    for k in runs():
        b = best(k)
        out.append(f"{label(k)}  (iteration {b})")
        out.append(
            f"   top {value(k, b, 'as_trained'):.2f} m/s CPU train-like · "
            f"{value(k, b, 'reference'):.2f} CPU reference · {value(k, b, 'gpu'):.2f} GPU"
        )
        out.append(f"   90 % of it after {value(k, b, 'as_trained', 't_top90'):.1f} s and "
                   f"{value(k, b, 'as_trained', 'd_top90'):.2f} m (CPU train-like)")  # fmt: skip
    out.append("velstand walk · 1.0 A  (its top trained command, 0.4 m/s)")
    out.append(f"   top {base(1.0, 'as_trained'):.2f} m/s CPU train-like · "
               f"{base(1.0, 'reference'):.2f} CPU reference")  # fmt: skip
    return out


def cells() -> list[tuple[str, TrackFilm, dict]]:
    out = [("velstand walk · 1.0 A", *replay(None, amps=1.0))]
    for k in runs():
        out.append((label(k), *replay(k, best(k))))
    return out


def long_cut(quick: bool = False) -> Path:
    cs = cells()
    lit = next(i for i, c in enumerate(cs) if c[0] == label(main_run()))
    f, o = replay(main_run(), best(main_run()))
    tt, tw = t_trig(o), top_window(o)

    def gen():
        yield from cards.title_card(NN, TITLE, QUESTION, size=WIDE, fps=FPS, seconds=2.5)
        yield from text_card("The question", [
            "Every walk policy we have tops out near a brisk walk at the real 1.0 A servo limit.",
            "Here a policy is trained for one thing: forward ground per second, any pose.",
            "Four ducks start standing; each tile follows its own duck (CPU BAM sim).",
        ], 2 if quick else 5)  # fmt: skip
        yield from race(cs, WIDE, 2.0 if quick else 5.0, lit, foot="real time · 5 s from standing")
        yield from f.frames(tt + tw, tt + tw + (0.25 if quick else 1.0), WIDE, CAM, speed=SLOW,
                            text=lambda t: f"best sprint · slow motion {SLOW:g}x")  # fmt: skip
        for p, s in ((MEDIA / "limits.png", 5), (MEDIA / "chart.png", 5)):
            yield from [chart_frame(p)] * round((1 if quick else s) * FPS)
        yield from text_card("Measured", numbers(), 2 if quick else 7)
        yield from cards.end_card(NN, size=WIDE, fps=FPS, seconds=2.0)

    return video.write_mp4(MEDIA / "long.mp4", gen(), fps=FPS)


# --- training --------------------------------------------------------------------------------
def progress_iters(run: str, k: int = 6) -> list[int]:
    its = rs.iters(run)
    pick = sorted({its[round(i * (len(its) - 1) / (k - 1))] for i in range(k)} | {best(run)})
    while len(pick) > k:  # drop the one nearest its neighbour, never the best / ends
        gaps = [(pick[i + 1] - pick[i - 1], i) for i in range(1, len(pick) - 1)
                if pick[i] != best(run)]  # fmt: skip
        pick.pop(min(gaps)[1])
    return pick


def training_video(quick: bool = False) -> Path:
    def gen():
        yield from cards.title_card(NN, "how the sprint learned", "", size=WIDE, fps=FPS,
                                    seconds=2.0)  # fmt: skip
        for k in runs():
            its = progress_iters(k, 4 if quick else 6)
            cs = [(f"iteration {it} · {value(k, it, 'as_trained'):.2f} m/s", *replay(k, it))
                  for it in its]  # fmt: skip
            yield from text_card(label(k), [
                f"{len(rs.iters(k))} checkpoints, PPO, 4096 envs, warm start: VelStand",
                f"top speed (CPU train-like): {value(k, its[0], 'as_trained'):.2f} m/s at "
                f"iteration {its[0]} -> {value(k, best(k), 'as_trained'):.2f} at {best(k)}",
                "each tile: one checkpoint, 5 s from standing, real time",
            ], 1.5 if quick else 3.5)  # fmt: skip
            yield from race(cs, WIDE, 2.0 if quick else 5.0, its.index(best(k)),
                            foot=label(k))  # fmt: skip
        yield from [chart_frame(MEDIA / "training_chart.png")] * round((1 if quick else 5) * FPS)
        yield from cards.end_card(NN, size=WIDE, fps=FPS, seconds=1.5)

    path = video.write_mp4(MEDIA / "training.mp4", gen(), fps=FPS)
    k = main_run()
    its = progress_iters(k, 4)

    def gif():
        cs = [(f"iteration {it}", *replay(k, it)) for it in its]
        yield from race(cs, (540, 960), 2.0 if quick else 5.0, its.index(best(k)), foot=label(k))

    st.write_gif(MEDIA / "training.gif", gif, width=720, gif_fps=10)
    return path


# --- skills ----------------------------------------------------------------------------------
def live(out: dict) -> Callable:
    s, dt, tt = out["steps"], out["dt"], t_trig(out)

    def f(ctx: st.Ctx):
        t = ctx.p * md.SIM_DT - tt if ctx.p >= 0 else 0.0
        if t < 0:
            return [("state", "standing (velstand)")]
        k = min(int(t / dt), len(s["progress"]) - 1)
        v, p = speed_now(out, t)
        feet = s["feet"][k]
        lim = 0.98 * (out["spec"]["max_current"] or np.inf)
        at = int((s["current"][k] >= lim).sum())
        return [("time", f"{t:4.2f} s"), ("speed, 1 s avg", f"{v:4.2f} m/s"),
                ("forward", f"{p:4.2f} m"), ("tilt", f"{s['tilt'][k]:4.0f} deg"),
                ("feet down", f"{'L' if feet[0] else '-'}{'R' if feet[1] else '-'}"
                              f"{'  airborne' if s['airborne'][k] else ''}"),
                ("servos at limit", f"{at} / 14")]  # fmt: skip

    return f


def skill_chapter(run: str | None, quick: bool) -> st.Chapter:
    amps = rs.RUNS[run]["amps"] if run else 1.0
    f, o = replay(run, best(run) if run else None, amps=amps, post_s=0.5)
    tt, tw = t_trig(o), top_window(o)

    def clip():
        return st.chain(
            st.film_clip(f, tt - 0.3, tt + (2.0 if quick else 5.0), CAM),
            st.film_clip(f, tt + tw, tt + tw + (0.25 if quick else 0.75), CAM, speed=SLOW),
        )

    if run:
        b = best(run)
        pol = [f"{Path(rs.onnx(run, b)).parent.name}/iter_{b:04d}.onnx", "command: twist vx 0.4"]
        meas = [f"top speed (median): {value(run, b, 'as_trained'):.2f} m/s CPU train-like, "
                f"{value(run, b, 'reference'):.2f} CPU reference, {value(run, b, 'gpu'):.2f} GPU",
                f"90 % of it after {value(run, b, 'as_trained', 't_top90'):.1f} s, "
                f"{value(run, b, 'as_trained', 'd_top90'):.2f} m; airborne "
                f"{value(run, b, 'as_trained', 'airborne_frac'):.0%} of the time"]  # fmt: skip
        title = f"sprint · {label(run)}"
        text = {"sprint_any_1a0": "Trained for forward ground only, at the real servo limit. "
                "Any pose was allowed; this is what it chose.",
                "sprint_upright_1a0": "Same reward, but the episode ends if the trunk tilts "
                "past 70 deg: the gait a leap could start from.",
                "sprint_any_1a75": "Same as any pose, with 1.75 A servos (mjlab's default): "
                "what the 1.0 A limit costs."}.get(run, "")  # fmt: skip
        verdict = f"{value(run, b, 'as_trained') / base(amps, 'as_trained'):.1f}x the walk"
    else:
        pol = ["microduck-policies/velstand.onnx", "command: twist vx 0.4 (its top)"]
        meas = [
            f"top speed (median): {base(1.0, 'as_trained'):.2f} m/s CPU train-like, "
            f"{base(1.0, 'reference'):.2f} CPU reference, {base(1.0, 'gpu'):.2f} GPU"
        ]
        title, text, verdict = ("the walk we had", "Pollen's walk-and-stand policy at its top "
                                "trained command, from the same standing start.", "")  # fmt: skip
    return st.Chapter(title, text, [st.fn_ref(HERE / "sprint_replay.py", "run"),
                                    f"CPU BAM sim, '{FILM_SIM}', {amps:g} A, backlash"], clip,
                      sk.body(pol, live(o), meas, verdict),
                      kicker=f"MICRODUCK · SPRINT · {amps:g} A")  # fmt: skip


def skills_film(quick: bool = False) -> Path:
    chs = [skill_chapter(None, quick)] + [skill_chapter(k, quick) for k in runs()]
    out = MEDIA / "skills.mp4"
    data: dict = {}
    st.film(
        out,
        chs,
        "duck-sprint-jump: the sprints",
        "Each sprint from its best checkpoint, CPU BAM sim, beside the walk.",
        data,
    )
    wins = [(a + n // 5, min(round(3.0 * FPS), n // 2)) for a, n in data["spans"]]
    st.write_gif(MEDIA / "skills.gif", st.mp4_windows(out, wins), width=640, gif_fps=10)
    return out


def main(quick: bool = False, only: str | None = None) -> None:
    want = set(only.split(",")) if only else {"chart", "hero", "long", "training", "skills"}
    if "chart" in want:
        for fn in (chart, training_chart, limits_chart):
            print(fn(), flush=True)
    if "hero" in want:
        print(hero(quick), flush=True)
    if "long" in want:
        print(long_cut(quick), flush=True)
    if "training" in want:
        print(training_video(quick), flush=True)
    if "skills" in want:
        print(skills_film(quick), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only")
    a = ap.parse_args()
    main(a.quick, a.only)
