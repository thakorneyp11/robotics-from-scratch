"""02's media, from results.py's measurements: chart, training-progress films, gap chapter,
hero GIF and long cut. Every Microduck frame is a CPU BAM sim replay (replay.py / gap_trial.py)
rendered from recorded physics-step states with a fixed camera, and carries the meshes'
licence line. Every number drawn on a frame comes from data/results.json or from the replay
that produced the frame.

Entry points (demo.py calls `main`):
  require_inputs()          fail early, naming what is missing and the command that makes it
  chart(res, path)          media/chart.png, "RL vs physical limit"
  progress_film(res, run)   media/progress_<run>.mp4: checkpoints side by side + slow motion
  gap_chapter(res)          the ToF rays, estimated vs true edge, planned vs actual arc, a fall
  main(quick=False)         all of the above + media/hero.gif + media/long.mp4

  uv run --no-sync python media.py [--quick] [--only chart|progress|gap]
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import common  # noqa: F401  (headless GL setup; import before mujoco)
from common import cards, compose, paths, render, theme, video

import gap_scene as gs
import gap_trial as gt
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import replay as rp
import results as rs
from ducks import microduck as md
from gap_geometry import TOE_X

HERE = Path(__file__).resolve().parent
MEDIA = paths.media_dir(__file__)
NN = paths.project_number(__file__)
TITLE = "duck-jump"
QUESTION = "How high and how far can a 0.74 kg robot duck jump?"
ATTRIBUTION = "Microduck © Pollen Robotics · meshes CC BY-NC-SA 4.0"
FPS = 30
WIDE = render.WIDE  # (720, 1280)
HERO_W = 640
HERO_MAX_MB = 5.0
FILM_SIM = "as_trained"  # the CPU sim setting the films replay (results.SIM_MODES)
TBD = "TBD (pending final run)"
FORCED_TABLE = HERE / "data" / "media_tables" / "every_gap_feasible.json"
JUMP_CAM = dict(lookat=(0.02, 0.0, 0.13), distance=0.85, azimuth=120.0, elevation=-8.0)
CELL_CAM = dict(lookat=(0.03, 0.0, 0.14), distance=0.8, azimuth=120.0, elevation=-8.0)


# --- inputs ---------------------------------------------------------------------------------
def require_inputs() -> dict:
    """results.json, the ceiling, and every ONNX the films replay. Exits with what to run."""
    need = [rs.OUT_JSON, HERE / "data" / "ceiling.parquet"]
    missing = [p for p in need if not p.exists()]
    if missing:
        raise SystemExit(
            "media needs results.py's outputs first; missing: "
            + ", ".join(str(p.relative_to(HERE)) for p in missing)
            + "\n  run: uv run --no-sync python results.py --gpu   (ceiling: ceiling.py)"
        )
    res = json.loads(rs.OUT_JSON.read_text())
    runs = {r["name"]: r for r in res["runs"]}
    if not any(r["task"] == "jump_high" and r["best_iter"] is not None for r in runs.values()):
        raise SystemExit("results.json has no JumpHigh run with an evaluated best checkpoint: "
                         "run results.py --gpu once a JumpHigh export exists")  # fmt: skip
    bad = []
    for r in runs.values():
        for it in r["iters"]:
            p = rs.TRAINING / r["name"] / f"iter_{it:04d}.onnx"
            if not p.exists():
                bad.append(str(p.relative_to(HERE)))
    if bad:
        raise SystemExit("ONNX exports listed in results.json are missing (re-run "
                         "train_jumps.py --export, then results.py): "
                         + ", ".join(bad))  # fmt: skip
    return res


def onnx(run: dict, it: int) -> str:
    return str(rs.TRAINING / run["name"] / f"iter_{it:04d}.onnx")


def rows(res: dict, **kw) -> list[dict]:
    return [r for r in res["rows"] if all(r.get(k) == v for k, v in kw.items())]


def best_row(res: dict, run: dict, source: str = "gpu", sim: str = "") -> dict | None:
    if run["best_iter"] is None:
        return None
    rr = rows(res, run=run["name"], iter=run["best_iter"], source=source, sim=sim)
    return rr[0] if rr else None


def slot_run(res: dict, task: str, amps: float) -> dict | None:
    """The run results.py used for a slot (final or stand-in; never history)."""
    for r in res["runs"]:
        if r["task"] == task and abs(r["amps"] - amps) < 1e-6 and r["role"] != "history":
            return r
    return None


# --- the chart ------------------------------------------------------------------------------
CHART_LIMITS = ((1.0, "1.00A", "1.0 A (real robot)"), (1.75, "1.75A", "1.75 A (mjlab default)"))
RL_MEDIAN = theme.mix(theme.ACCENT, theme.BG, 0.45)  # the RL median bar: the accent, darker


def _chart_panel(ax, res: dict, obj: str) -> str:
    """One panel of chart.png, RL's best checkpoint vs the step-0 open-loop best, both limits.
    Returns its title (the finding, from the numbers drawn)."""
    ce = res.get("ceiling", {})
    w = 0.2
    if obj == "rise":
        task, m = "jump_high", "com_rise_cm"
        ylabel = "COM rise above take-off (cm)"

        def rl_vals(r):
            return (r.get("rise200_surv_max_cm"), r.get("rise200_surv_med_cm"))

        rl_names = ("RL best, CPU replay, max of survivors", "RL best, CPU replay, median")
        src = ("cpu", FILM_SIM)
    else:
        task, m = "gap", "dist_trunk_cm"
        ylabel = "horizontal distance (cm)"

        def rl_vals(r):
            return (r.get("widest_ok_cm"), None)

        rl_names = (f"RL widest gap cleared in >= {rs.GAP_MIN_SUCCESS:.0%} of episodes", None)
        src = ("gpu", "")
    tops = [v[m] for k, v in ce.items() if k.startswith(f"{obj}") and np.isfinite(v.get(m, np.nan))]
    found = {}
    for gi, (amps, key, _name) in enumerate(CHART_LIMITS):
        any_, upr = ce.get(f"{obj}@{key}", {}), ce.get(f"{obj}_upright@{key}", {})
        bars = [
            (any_.get(m), theme.MUTED, "open loop (step 0), best, any landing"),
            (upr.get(m), theme.FG, "open loop (step 0), best, landing upright"),
        ]
        run = slot_run(res, task, amps)
        br = best_row(res, run, *src) if run else None
        final = run is not None and run["role"] == "final"
        vals = rl_vals(br) if (br and final) else (None, None)
        for v, nm, c in zip(vals, rl_names, (theme.ACCENT, RL_MEDIAN), strict=True):
            if nm:
                bars.append((v, c, nm))
        found[key] = [b[0] for b in bars]
        tops += [v for v, _, _ in bars if v is not None and np.isfinite(v)]
        n = len(bars)
        for bi, (v, c, nm) in enumerate(bars):
            x = gi + (bi - (n - 1) / 2) * w
            lab = nm if gi == 0 else None
            if v is None or not np.isfinite(v):
                ax.bar(x, 0.0, w * 0.9, color=c, label=lab)
                ax.text(x, 0.03 * max(tops + [1.0]), ("none\ncleared" if final else "TBD")
                        if c in (theme.ACCENT, RL_MEDIAN) else "n/a", ha="center", va="bottom",
                        fontsize=11, color=theme.MUTED, family=theme.MONO_FAMILY)  # fmt: skip
                continue
            ax.bar(x, v, w * 0.9, color=c, label=lab)
            ax.text(x, max(v, 0) + 0.02 * max(tops + [1.0]), f"{v:.1f}", ha="center",
                    va="bottom", fontsize=11, color=theme.FG, family=theme.MONO_FAMILY)  # fmt: skip
    ymax = max(tops + [1.0])
    ax.set_xticks(range(len(CHART_LIMITS)), [n for _, _, n in CHART_LIMITS])
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.15 * ymax)
    ax.set_axisbelow(True)  # the grid hairlines behind the bars, not across them
    # bars can't be labelled at a line end: the legend stays (the one exception)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1, fontsize=11,
              prop={"family": theme.MONO_FAMILY, "size": 11})  # fmt: skip
    theme.style_axes(ax)
    ax.tick_params(labelsize=11)
    f = found["1.00A"]
    if obj == "rise":
        rl = f[3] if len(f) > 3 else None
        if rl is None or not np.isfinite(rl):
            return "High jump"
        return f"High jump at 1.0 A: the policy rises {rl:.1f} cm (median), open loop {f[0]:.1f} cm"
    rl = f[2] if len(f) > 2 else None
    return (f"Gap at 1.0 A: RL clears {rl:.0f} cm; the open-loop long jump goes\n{f[0]:.1f} cm "
            f"but lands upright at {f[1]:.1f} cm" if rl is not None and np.isfinite(rl)
            else "Gap jump vs open-loop long jump")  # fmt: skip


CHART_SUB = ("RL vs physical limit. High jump: best checkpoint (by GPU eval) replayed in the CPU "
             "BAM sim, take-off rise at 200 Hz, as step 0 measures it. Gap: GPU eval.")  # fmt: skip


def chart(res: dict, path: Path = MEDIA / "chart.png") -> Path:
    """RL vs physical limit: COM rise above take-off and gap distance, 1.0 vs 1.75 A, RL's best
    checkpoint against the step-0 open-loop best (CPU, CMA-ES). Also writes each panel on its
    own: media/charts/chart_rise.png, chart_gap.png."""
    theme.apply_mpl()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.6), layout="constrained")
    for ax, obj in zip(axes, ("rise", "distance"), strict=True):
        ax.set_title(_chart_panel(ax, res, obj), loc="left", fontsize=13, wrap=True)
    sub = CHART_SUB
    if res.get("pending_slots"):
        sub += f"\nRL bars pending final runs: {', '.join(res['pending_slots'])}"
    fig.suptitle(sub, x=0.01, ha="left", fontsize=12, color=theme.MUTED)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    for obj, name in (("rise", "chart_rise"), ("distance", "chart_gap")):
        fig, ax = plt.subplots(figsize=(8, 6.6), layout="constrained")
        ax.set_title(_chart_panel(ax, res, obj), loc="left", fontsize=13, wrap=True)
        fig.suptitle(CHART_SUB, x=0.01, ha="left", fontsize=11, color=theme.MUTED, wrap=True)
        (MEDIA / "charts").mkdir(parents=True, exist_ok=True)
        fig.savefig(MEDIA / "charts" / f"{name}.png", dpi=150)
        plt.close(fig)
    return path


# --- rendering ------------------------------------------------------------------------------
def project(scn, size, pts) -> np.ndarray:
    """World points (n, 3) -> pixels (n, 2) for the scene's camera (viz.DuckRenderer.project).
    Drawing overlays in 2D keeps the GPU render cheap: a few hundred extra mjvGeoms made each
    frame 15x slower on the shared GPU."""
    cam = mujoco.mjv_averageCamera(scn.camera[0], scn.camera[1])
    pos, fwd, up = (np.array(v, float) for v in (cam.pos, cam.forward, cam.up))
    right = np.cross(fwd, up)
    v = np.atleast_2d(np.asarray(pts, float)) - pos
    z = v @ fwd
    xn, yn = (v @ right) * cam.frustum_near / z, (v @ up) * cam.frustum_near / z
    h, w = size
    top, bottom = cam.frustum_top, cam.frustum_bottom
    half = cam.frustum_width or (top - bottom) / 2 * w / h
    left = cam.frustum_center - half
    return np.stack([(xn - left) / (2 * half) * w, (top - yn) / (top - bottom) * h], 1)


def draw2d(img: np.ndarray, scn, prims: list, size) -> np.ndarray:
    """prims: ("line", a, b, width_px, color) and ("dot", p, radius_px, color), world coords."""
    from PIL import Image, ImageDraw

    if not prims:
        return img
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    pts = []
    for pr in prims:
        pts += [pr[1], pr[2]] if pr[0] == "line" else [pr[1]]
    px = project(scn, size, np.asarray(pts))
    k = 0
    for pr in prims:
        if pr[0] == "line":
            (x0, y0), (x1, y1) = px[k], px[k + 1]
            dr.line((x0, y0, x1, y1), fill=theme.rgb(pr[4]), width=int(pr[3]))
            k += 2
        else:
            (x, y), r = px[k], pr[2]
            dr.ellipse((x - r, y - r, x + r, y + r), fill=theme.rgb(pr[3]))
            k += 1
    return np.asarray(im)


def attribute(frame: np.ndarray) -> np.ndarray:
    h = frame.shape[0]
    return compose.label(frame, ATTRIBUTION, pos="br", size=theme.min_text(h), color=theme.FG,
                         weight="regular", margin=8)  # fmt: skip


@dataclass
class Film:
    """Recorded physics-step states of one replay, renderable at any speed."""

    model: mujoco.MjModel
    qpos: np.ndarray  # (n, nq), one per physics step (5 ms)

    def frames(self, t0: float, t1: float, size, cam: dict, speed: float = 1.0,
               overlay: Callable | None = None, fps: int = FPS,
               attrib: bool = True) -> Iterator[np.ndarray]:  # fmt: skip
        """Frames for sim time [t0, t1) at `speed` (0.25 = 4x slow motion: denser states,
        not blended frames). overlay(i_phys) returns 2D-drawn primitives (see draw2d)."""
        n = max(1, round((t1 - t0) / speed * fps))
        d = mujoco.MjData(self.model)
        cam_o = render.free_camera(**cam)
        with render.Renderer(self.model, size, camera=cam_o) as r:
            for j in range(n):
                i = min(int(round((t0 + j * speed / fps) / md.SIM_DT)), len(self.qpos) - 1)
                d.qpos[:] = self.qpos[max(i, 0)]
                mujoco.mj_forward(self.model, d)
                r.update(d)
                img = r._r.render().copy()
                if overlay is not None:
                    img = draw2d(img, r.scene, overlay(max(i, 0)), size)
                yield attribute(img) if attrib else img


_FILMS: dict = {}
_TRIALS: dict = {}


def replay_film(run: dict, it: int, seed: int = 0, sim: str = FILM_SIM, **kw) -> tuple[Film, dict]:
    key = (run["name"], it, seed, sim, tuple(sorted(kw.items())))
    if key in _FILMS:
        return _FILMS[key]
    spec = rp.ReplaySpec(onnx(run, it), run["task"], run["amps"], seed, backlash=True,
                         as_trained=sim == "as_trained", record=True, themed=True,
                         post_s=0.5, **kw)  # fmt: skip
    out = rp.run(spec)
    film = Film(out["model"], out["qpos"])
    meta = dict(summary=out["summary"], t_trigger=out["n_pre"] * out["dt"], spec=out["spec"])
    del out
    gc.collect()
    _FILMS[key] = (film, meta)
    return film, meta


def pick_seed(res: dict, run: dict, it: int, sim: str = FILM_SIM) -> int:
    """The film's seed: the CPU replay of this checkpoint that survived with the highest
    take-off COM rise (else the highest rise)."""
    import pandas as pd

    if not rs.OUT_EPISODES.exists():
        return 0
    ep = pd.read_parquet(rs.OUT_EPISODES)
    ep = ep[(ep.source == "cpu") & (ep.run == run["name"]) & (ep.iter == it) & (ep.sim == sim)]
    if not len(ep):
        return 0
    ep = ep.sort_values(["survived", "com_rise_to_cm"], ascending=False)
    return int(ep.iloc[0].seed)


def fmt_jump(s: dict) -> str:
    # "survived" = no fall termination (tilt > 50 deg or trunk < 5 cm) in the episode
    fate = (f"no fall, end tilt {s['end_tilt_deg']:.0f} deg" if s["survived"] else
            "fell")  # fmt: skip
    return (
        f"COM +{s['com_rise_200hz_cm']:.1f} cm above take-off · flight {s['flight_ms']:.0f} ms"
        f" · {fate}"
    )


def stand_in_tag(run: dict) -> str:
    return "" if run["role"] == "final" else (" · STAND-IN" if run["role"] == "stand_in"
                                              else f" · {run['note']}")  # fmt: skip


# --- training progress ----------------------------------------------------------------------
def progress_iters(run: dict, k: int = 6) -> list[int]:
    its = run["iters"]
    if len(its) <= k:
        return its
    pick = {its[round(i * (len(its) - 1) / (k - 1))] for i in range(k)}
    if run["best_iter"] is not None:
        pick.discard(min(pick - {its[0], its[-1]}, key=lambda i: abs(i - run["best_iter"]),
                         default=None))  # fmt: skip
        pick.add(run["best_iter"])
    return sorted(pick)[:k]


TILE_TEXT = 18  # tile titles: 1/40 of the 720 px frame


def tile_frame(size, cells: list[np.ndarray], titles: list[str], lit: int | None, cols: int,
               foot: str = "") -> np.ndarray:  # fmt: skip
    """Tiles split by 1 px LINE hairlines, mono uppercase titles; tile `lit` carries the accent
    (its title in ACCENT and a left accent bar). `foot`: a caps line over the bottom-left tile."""
    canvas = compose.solid(size, theme.BG)
    ch, cw = cells[0].shape[:2]
    for i, (f, t) in enumerate(zip(cells, titles, strict=True)):
        r, c = divmod(i, cols)
        y, x = r * (ch + 1), c * (cw + 1)
        lit_i = i == lit
        f = compose.label(f, t, pos=(16 if lit_i else 10, 10), size=TILE_TEXT, caps=True,
                          color=theme.ACCENT if lit_i else theme.FG)  # fmt: skip
        if lit_i:
            f = compose.accent_bar(f.copy())
        canvas[y : y + ch, x : x + cw] = f
        if c:
            canvas[y : y + ch, x - 1] = theme.rgb(theme.LINE)
        if r:
            canvas[y - 1, x : x + cw] = theme.rgb(theme.LINE)
    if foot:
        canvas = compose.label(canvas, foot, pos="bl", size=TILE_TEXT, caps=True,
                               color=theme.MUTED, margin=10, backing=True)  # fmt: skip
    return attribute(canvas)


def tile_grid(n: int, size) -> tuple[int, int, int]:
    """(cols, cell h, cell w) for n tiles filling `size`, 1 px hairlines between them."""
    cols = 3 if n > 4 else 2
    rows_n = math.ceil(n / cols)
    h, w = size
    cw, ch = (w - (cols - 1)) // cols, (h - (rows_n - 1)) // rows_n
    return cols, ch - ch % 2, cw - cw % 2


def progress_clips(run: dict, size, quick: bool = False) -> Iterator[np.ndarray]:
    """Checkpoints side by side, real time: from just before the trigger to the episode end.
    The cells render in lockstep (one frame of each per output frame), so nothing is buffered.
    The best checkpoint's tile carries the accent."""
    its = progress_iters(run, 4 if quick else 6)
    cols, ch, cw = tile_grid(len(its), size)
    ep = rp.EPISODE_S[run["task"]]
    gens, titles = [], []
    for it in its:
        film, meta = replay_film(run, it, seed=0)
        s = meta["summary"]
        t0 = meta["t_trigger"] - 0.2
        lab = f"iter {it}" + (" · best" if it == run["best_iter"] else "") + "\n" + (
            f"+{s['com_rise_200hz_cm']:.1f} cm · {s['flight_ms']:.0f} ms · "
            f"{'no fall' if s['survived'] else 'fell'}")  # fmt: skip
        if run["task"] == "onefoot":
            lab += f"\none foot {s['onefoot_s']:.1f} s"
        titles.append(lab)
        gens.append(film.frames(t0, t0 + (1.5 if quick else ep + 0.2), (ch, cw), CELL_CAM,
                                attrib=False))  # fmt: skip
    lit = its.index(run["best_iter"]) if run["best_iter"] in its else None
    # short enough to clear the attribution on the same bottom row
    foot = (f"{rs.TITLES[run['task']]} · {run['amps']:.2f} A · iter 0-"
            f"{run['iters'][-1]} · CPU BAM sim{stand_in_tag(run)}")  # fmt: skip
    for cells in zip(*gens, strict=False):
        yield tile_frame(size, list(cells), titles, lit, cols, foot)


def slowmo_clip(run: dict, it: int, size, res: dict, label: str = "",
                speed: float = 0.25) -> Iterator[np.ndarray]:  # fmt: skip
    """The take-off and landing of one checkpoint, true slow motion."""
    seed = pick_seed(res, run, it)
    film, meta = replay_film(run, it, seed=seed)
    s = meta["summary"]
    to = s["takeoff_s"] if np.isfinite(s.get("takeoff_s", math.nan)) else 0.3
    t0 = meta["t_trigger"] + to - 0.3
    head = label or (f"{rs.TITLES[run['task']]} · {run['amps']:.2f} A · iter {it} · "
                     f"{speed:g}x speed{stand_in_tag(run)}")  # fmt: skip
    for f in film.frames(t0, t0 + 1.1, size, JUMP_CAM, speed=speed):
        f = compose.label(f, head, pos="tl", size=22)
        yield compose.label(f, fmt_jump(s), pos="bl", size=20, mono=True, color=theme.ACCENT,
                            margin=44)  # fmt: skip


def progress_film(res: dict, run: dict, quick: bool = False) -> Path:
    path = MEDIA / f"progress_{run['name']}.mp4"
    clips = [progress_clips(run, WIDE, quick)]
    if run["best_iter"] is not None:
        clips.append(slowmo_clip(run, run["best_iter"], WIDE, res))
    video.write_mp4(path, (f for c in clips for f in c), fps=FPS)
    return path


# --- gap chapter ----------------------------------------------------------------------------
def _trial(spec: gt.TrialSpec) -> tuple[dict, np.ndarray, dict]:
    """gap_trial.run_trial, unmodified, with make_sim wrapped to record qpos per physics step."""
    if (spec.tag, spec.id) in _TRIALS:
        return _TRIALS[(spec.tag, spec.id)]
    cap: list[np.ndarray] = []
    orig = gt.gs.make_sim

    def make_sim(scene, cfg=None):
        sim = orig(scene, cfg)
        run0 = sim.run

        def run(seconds, on_physics=None, stop_on_fall=True):
            def both(s):
                if on_physics is not None:
                    on_physics(s)
                cap.append(s.data.qpos.copy())

            return run0(seconds, on_physics=both, stop_on_fall=stop_on_fall)

        sim.run = run
        return sim

    gt.gs.make_sim = make_sim
    try:
        row = gt.run_trial(spec)
    finally:
        gt.gs.make_sim = orig
    z = np.load(gt.OUT / spec.tag / f"trial_{spec.id}.npz")
    arr = {k: z[k] for k in z.files}
    _TRIALS[(spec.tag, spec.id)] = (row, np.asarray(cap), arr)
    return _TRIALS[(spec.tag, spec.id)]


def _forced_table() -> Path:
    FORCED_TABLE.parent.mkdir(parents=True, exist_ok=True)
    FORCED_TABLE.write_text(json.dumps({
        "placeholder": True,
        "note": "FILM ONLY: the planner overridden, every gap 'feasible', to show a jump into "
                "a gap the policy cannot clear. Not a measurement.",
        "source": "media.py",
        "widths_m": [0.0, 1.0], "success_rate": [1.0, 1.0],
    }, indent=2))  # fmt: skip
    return FORCED_TABLE


def gap_overlay(arr: dict, scene: gs.GapScene, planned: np.ndarray | None,
                com_trace: np.ndarray, rays: bool = True) -> Callable:  # fmt: skip
    """ToF rays (MUTED) + hit points (FG), true near/far edges (FG bars), the estimated edge
    brackets (ACCENT bars: the one accent), the planned COM arc (FG dots), the COM trace (MUTED)."""
    tof_k = arr["tof_k"]
    origin_w = arr["odom_origin_world"]
    hy = 0.18

    def overlay(i_phys: int) -> list:
        out = []
        k = i_phys // md.DECIMATION
        ks = min(k, len(arr["state"]) - 1)
        j = int(np.searchsorted(tof_k, k, side="right")) - 1
        if rays and j >= 0 and k - tof_k[j] <= 6 and arr["state"][ks] != "jump":
            o, dist, dirs = arr["tof_origin"][j], arr["tof_distance"][j], arr["tof_dirs"][j]
            hits = [o + dirs[z] * dist[z] for z in range(dirs.shape[0]) if np.isfinite(dist[z])]
            out += [("line", o, p, 1, theme.MUTED) for p in hits]
            out += [("dot", p, 2, theme.FG) for p in hits]
        for x in (scene.edge_x, scene.far_x):  # true edges, across the platform top
            out.append(("line", (x, -hy, 0.002), (x, hy, 0.002), 4, theme.FG))
        for key in ("near_lo", "near_hi", "far_lo", "far_hi"):  # estimated edge brackets
            v = float(arr[key][ks])
            if np.isfinite(v):
                x = v + origin_w[0] if arr["mode_v1"] else v
                out.append(("line", (x, -hy, 0.006), (x, hy, 0.006), 3, theme.ACCENT))
        if planned is not None and arr["state"][ks] == "jump":
            out += [("dot", p, 3, theme.FG) for p in planned]
        out += [("dot", p, 2, theme.MUTED) for p in com_trace[: max(1, k)][::3]]
        return out

    return overlay


def planned_arc(arr: dict, row: dict, rise_cm: float | None) -> np.ndarray | None:
    """The plan, drawn: a ballistic COM arc from the COM at the jump decision to the far
    platform (far edge + TOE_X, using the decision's w and d), apex = rise_cm (RL's best measured
    take-off COM rise at this limit). A drawing of the decision, not a simulation."""
    if not (row.get("decision") == "jump" and rise_cm and np.isfinite(rise_cm)):
        return None
    jj = np.flatnonzero(arr["state"] == "jump")
    if not jj.size:
        return None
    c0 = arr["com"][jj[0]]
    x_edge = c0[0] + TOE_X + row["d_cmd_policy"]
    x1 = x_edge + row["w_cmd"] + TOE_X
    xs = np.linspace(c0[0], x1, 24)
    u = (xs - xs[0]) / max(x1 - xs[0], 1e-6)
    zs = c0[2] + 4 * (rise_cm / 100) * u * (1 - u)
    return np.stack([xs, np.zeros_like(xs) + c0[1], zs], 1)


LEGEND = (
    "rays grey, returns white · edges: true white, estimated orange\n"
    "dots: planned arc white, COM path grey"
)
GAP_CAM = dict(distance=1.0, azimuth=90.0, elevation=-12.0)


def gap_clip(spec: gt.TrialSpec, size, title: str, rise_cm: float | None,
             speed_approach: float = 2.0) -> tuple[Iterator[np.ndarray], dict]:  # fmt: skip
    row, qpos, arr = _trial(spec)
    arr = dict(arr)
    arr["mode_v1"] = spec.mode == "v1"
    scene = gs.build(spec.width, spec.resolved_start_d(), backlash=spec.backlash, themed=True)
    film = Film(scene.model, qpos)
    com = arr["com"]
    plan = planned_arc(arr, row, rise_cm)
    ov = gap_overlay(arr, scene, plan, com)
    cam = dict(GAP_CAM, lookat=(scene.edge_x + spec.width / 2 - 0.12, 0.0, 0.0))
    dt = md.SIM_DT * md.DECIMATION
    states = arr["state"]
    jj = np.flatnonzero(states == "jump")
    t_end = len(qpos) * md.SIM_DT
    t_dec = (jj[0] * dt) if jj.size else (row["t_decision"] if np.isfinite(row["t_decision"])
                                          else t_end)  # fmt: skip
    fell = bool((arr["base"][:, 2] < gt.PIT_Z).any())

    def text(i_state: int) -> str:
        st = states[min(i_state, len(states) - 1)]
        dh, wh = (
            arr["d_hat"][min(i_state, len(states) - 1)],
            arr["w_hat"][min(i_state, len(states) - 1)],
        )
        est = f"d_hat {100 * dh:5.1f} cm  w_hat " + (f"{100 * wh:4.1f} cm" if np.isfinite(wh)
                                                     else "  ?  ")  # fmt: skip
        return f"{st:9s} {est}   true d {100 * arr['d_true'][min(i_state, len(states) - 1)]:5.1f}" \
               f" cm  w {100 * spec.width:4.1f} cm"  # fmt: skip

    def gen() -> Iterator[np.ndarray]:
        segs = [(0.0, max(t_dec - 0.3, 0.0), speed_approach), (max(t_dec - 0.3, 0.0), t_end, 0.5)]
        for t0, t1, sp in segs:
            if t1 <= t0:
                continue
            for j, f in enumerate(film.frames(t0, t1, size, cam, speed=sp, overlay=ov)):
                ti = int(round((t0 + j * sp / FPS) / dt))
                f = compose.label(f, f"{title} · {sp:g}x", pos="tl", size=20)
                f = compose.label(f, text(ti), pos="bl", size=18, mono=True, margin=44)
                if ti * dt >= row["t_decision"] if np.isfinite(row["t_decision"]) else False:
                    dec = f"decision: {row['decision']} ({row['reason']}) -> {row['outcome']}"
                    f = compose.label(f, dec, pos="tr", size=20, color=theme.FG)
                if fell and arr["base"][min(ti, len(arr["base"]) - 1), 2] < gt.PIT_Z:
                    f = compose.label(f, "fell into the pit", pos="c", size=34, color=theme.BAD)
                if j < 2 * FPS:
                    f = compose.label(
                        f, LEGEND, pos=(16, 60), size=18, caps=True, color=theme.MUTED
                    )
                yield f

    return gen(), dict(row=row, fell=fell, film_s=t_end)


def walk_off_clip(width: float, size, amps: float | None) -> tuple[Iterator[np.ndarray], bool]:
    """No perception, no planner: the walk policy at vx 0.3 walks off the edge."""
    scene = gs.build(width, 0.25, backlash=False, themed=True)
    cap: list[np.ndarray] = []
    cfg = md.Config(ort_threads=1, max_current=amps, command=md.const_command(vx=0.3))
    sim = gs.make_sim(scene, cfg)
    bz = sim.base_q + 2
    for _ in range(round(10.0 / sim.control_dt)):  # walk until 1 s after the trunk is in the pit
        sim.run(sim.control_dt, on_physics=lambda s: cap.append(s.data.qpos.copy()),
                stop_on_fall=False)  # fmt: skip
        if sim.data.qpos[bz] < gt.PIT_Z and len(cap) * md.SIM_DT > 1.0:
            if not hasattr(sim, "_t_pit"):
                sim._t_pit = len(cap)
            elif len(cap) - sim._t_pit > round(1.0 / md.SIM_DT):
                break
    del sim
    gc.collect()
    q = np.asarray(cap)
    fell = bool((q[:, bz] < gt.PIT_Z).any())
    film = Film(scene.model, q)
    cam = dict(GAP_CAM, lookat=(scene.edge_x + width / 2 - 0.12, 0.0, 0.0))

    def gen():
        for j, f in enumerate(film.frames(0.0, len(q) * md.SIM_DT, size, cam)):
            f = compose.label(f, "no perception: the walk policy walks on (vx 0.3)", pos="tl",
                              size=20)  # fmt: skip
            if q[min(int(j / FPS / md.SIM_DT), len(q) - 1), bz] < gt.PIT_Z:
                f = compose.label(f, "fell into the pit", pos="c", size=34, color=theme.BAD)
            yield f

    return gen(), fell


def gap_chapter(res: dict, size=WIDE, quick: bool = False) -> tuple[list, dict]:
    """[(name, frame iterator)] for the gap chapter + facts. Needs a gap run in results.json."""
    run = slot_run(res, "gap", 1.0)
    jh = slot_run(res, "jump_high", 1.0)
    rise = None
    if jh is not None and jh["role"] == "final":
        br = best_row(res, jh)
        rise = br.get("rise_to_surv_max_cm") if br else None
    elif jh is not None:  # stand-in: still a measured number of that checkpoint, labelled
        br = best_row(res, jh)
        rise = br.get("rise_to_surv_max_cm") if br else None
    tab = res.get("gap_tables", {}).get(f"gap@{run['amps']:.2f}A", {}).get("path") if run else None
    out, facts = [], {}
    if run is None or run["best_iter"] is None or tab is None:
        raise SystemExit("gap chapter: results.json has no evaluated gap run / table")
    g_onnx = onnx(run, run["best_iter"])
    tag = stand_in_tag(run)
    # the planner's stop target (inside the gap policy's trained D_RANGE)
    d_stop = gt.gp.PlannerConfig().d_target
    # 1) perception + planner, the measured table (v1: estimates only): a gap it should jump
    s1 = gt.TrialSpec(0.05, d_stop, 0, mode="v1",
                      max_current=run["amps"], gap_onnx=g_onnx, table=str(HERE / tab),
                      backlash=True, tag="media_perception", start_d=0.30)  # fmt: skip
    c1, f1 = gap_clip(s1, size, f"gap 5 cm · ToF -> edge -> plan -> jump{tag}", rise)
    out.append(("perception", c1))
    facts["perception"] = f1["row"]
    # 1b) the same loop at a gap the table rates below the bar: a refusal
    s1b = gt.TrialSpec(0.15, d_stop, 0, mode="v1",
                       max_current=run["amps"], gap_onnx=g_onnx, table=str(HERE / tab),
                       backlash=True, tag="media_refusal", start_d=0.30)  # fmt: skip
    c1b, f1b = gap_clip(s1b, size, f"gap 15 cm · ToF -> edge -> plan -> refuse{tag}", rise)
    out.append(("refusal", c1b))
    facts["refusal"] = f1b["row"]
    # 2) the planner overridden: jump at a wide gap anyway; expect the pit
    s2 = gt.TrialSpec(0.20, d_stop, 0, mode="v1", max_current=run["amps"], gap_onnx=g_onnx,
                      table=str(_forced_table()), backlash=True, tag="media_forced",
                      start_d=0.30)  # fmt: skip
    c2, f2 = gap_clip(s2, size, f"gap 20 cm · planner overridden: jump anyway{tag}", rise)
    facts["forced"] = f2["row"]
    if f2["fell"]:
        out.append(("forced_fall", c2))
    else:
        # the forced jump did not reach the pit (e.g. a smoke policy that never jumps): film
        # the perception-free baseline instead, which walks into it
        out.append(("forced", c2))
        c3, fell = walk_off_clip(0.20, size, run["amps"])
        if not fell:
            raise SystemExit("gap chapter: no clip shows a fall into the pit")
        out.append(("walk_off_fall", c3))
    return out, facts


# --- cards, hero, long cut ------------------------------------------------------------------
def text_card(size, title: str, lines: list[str], seconds: float = 3.0) -> list[np.ndarray]:
    f = compose.solid(size)
    f = compose.label(f, title, pos=(60, 50), size=34, color=theme.FG).copy()  # label: read-only
    compose.hairline(f, y=112)
    y = 130
    for ln in lines:
        f = compose.label(f, ln, pos=(60, y), size=20, mono=True)
        y += 38
    return video.hold(f, seconds, FPS)


def numbers_lines(res: dict) -> list[str]:
    """GPU eval vs CPU replays at each final run's best checkpoint (results.json), one line
    per run, in the metric the task is judged on: take-off rise (50 Hz samples, surviving
    jumpers, median) for the high jump, commanded-foot hold (survivors, median) otherwise."""

    def fmt(x, unit):
        return "-" if x is None or not np.isfinite(x) else f"{x:.1f} {unit}"

    out = []
    for run in res["runs"]:
        if run["best_iter"] is None or run["task"] == "gap" or run["role"] == "history":
            continue
        key, unit = (
            ("rise_to_surv_med_cm", "cm") if run["task"] == "jump_high" else
            ("onefoot_surv_med_s", "s")
        )  # fmt: skip
        vals = []
        for src, sim, name in (("gpu", "", "GPU"), ("cpu", "reference", "CPU ref"),
                               ("cpu", "as_trained", "CPU as-trained")):  # fmt: skip
            rr = rows(res, run=run["name"], iter=run["best_iter"], source=src, sim=sim)
            if rr:
                vals.append(f"{name} {fmt(rr[0].get(key), unit)}")
        title = rs.TITLES[run["task"]].replace(" (stage A)", "")
        out.append(f"{title} {run['amps']:.2f} A: " + " · ".join(vals))
    return out


def chart_frame(size) -> np.ndarray:
    from PIL import Image

    img = np.asarray(Image.open(MEDIA / "chart.png").convert("RGB"))
    h, w = size
    s = min(h / img.shape[0], w / img.shape[1])
    img = compose.resize(img, (int(img.shape[0] * s) // 2 * 2, int(img.shape[1] * s) // 2 * 2))
    return compose.letterbox(img, size)


def hero(res: dict, quick: bool = False) -> Path:
    """6-15 s loop: the best JumpHigh take-off in slow motion, then the gap fall. Fixed cameras."""
    jh = slot_run(res, "jump_high", 1.0)
    size = WIDE  # labels are laid out for 1280x720; frames are downscaled as they come
    parts = [slowmo_clip(jh, jh["best_iter"], size, res, speed=0.35)]
    gap_parts, _ = gap_chapter(res, size, quick)
    fall = [c for n, c in gap_parts if n.endswith("fall")]
    if fall:
        parts.append(_trim(fall[0], 6.0))
    small = (HERO_W * 9 // 16, HERO_W)
    frames = [compose.resize(f, small) for p in parts for f in p]
    frames = video.loop_crossfade(frames, 8)
    path = MEDIA / "hero.gif"
    video.write_gif(path, frames, fps=FPS, gif_fps=15, width=HERO_W)
    mb = path.stat().st_size / 1e6
    if mb > HERO_MAX_MB:
        video.write_gif(path, frames, fps=FPS, gif_fps=12, width=520)
        mb = path.stat().st_size / 1e6
    if mb > HERO_MAX_MB:
        raise SystemExit(f"hero.gif is {mb:.1f} MB (> {HERO_MAX_MB} MB)")
    return path


def _trim(frames: Iterator[np.ndarray], seconds: float) -> Iterator[np.ndarray]:
    """The last `seconds` of a clip (buffers it)."""
    buf = list(frames)
    return iter(buf[-round(seconds * FPS) :])


def long_cut(res: dict, quick: bool = False) -> Path:
    size = WIDE
    jh = slot_run(res, "jump_high", 1.0)
    # the "hackable reward" clip is JumpHigh v1's; one-foot v1 is history in the tables only
    hist = [r for r in res["runs"] if r["role"] == "history" and r["task"] == "jump_high"]

    def gen():
        yield from cards.title_card(NN, TITLE, QUESTION, size=size, fps=FPS)
        ce = res.get("ceiling", {})
        r1, r2 = ce.get("rise@1.00A", {}), ce.get("rise@1.75A", {})
        d1, d2 = ce.get("distance@1.00A", {}), ce.get("distance@1.75A", {})
        yield from text_card(size, "Step 0: open loop, what the servos allow", [
            "CMA-ES over scripted jumps, CPU BAM sim (ceiling.py)",
            f"1.0 A : COM rise {r1.get('com_rise_cm', math.nan):.1f} cm, "
            f"long jump {d1.get('dist_trunk_cm', math.nan):.1f} cm",
            f"1.75 A: COM rise {r2.get('com_rise_cm', math.nan):.1f} cm, "
            f"long jump {d2.get('dist_trunk_cm', math.nan):.1f} cm",
            "no open-loop jump with >= 50 ms flight lands upright",
        ], 3.0)  # fmt: skip
        yield from progress_clips(jh, size, quick)
        yield from slowmo_clip(jh, jh["best_iter"], size, res)
        for h in hist:
            last = h["iters"][-1]
            yield from slowmo_clip(
                h,
                last,
                size,
                res,
                speed=0.35,
                label=f"{h['note']} · iter {last}: the reward was hackable",
            )
        of = slot_run(res, "onefoot", 1.0)
        if of is not None and of["best_iter"] is not None:
            yield from slowmo_clip(of, of["best_iter"], size, res, speed=0.5)
        yield from text_card(
            size,
            "GPU vs CPU sims (rise: 50 Hz; hold: commanded foot)",
            numbers_lines(res),
            5.0,
        )
        parts, _ = gap_chapter(res, size, quick)
        for _, c in parts:
            yield from c
        yield from video.hold(chart_frame(size), 5.0, FPS)
        yield from cards.end_card(NN, size=size, fps=FPS)

    path = MEDIA / "long.mp4"
    video.write_mp4(path, gen(), fps=FPS)
    return path


def video_seconds(path: Path) -> float:
    import imageio_ffmpeg

    n, secs = imageio_ffmpeg.count_frames_and_secs(str(path))
    return float(secs)


def main(quick: bool = False, only: str | None = None) -> None:
    res = require_inputs()
    MEDIA.mkdir(parents=True, exist_ok=True)
    if only in (None, "chart"):
        print("chart ->", chart(res), flush=True)
    if only in (None, "progress"):
        for run in res["runs"]:
            if run["task"] != "gap":
                print("progress ->", progress_film(res, run, quick), flush=True)
    if only == "gap":
        parts, facts = gap_chapter(res, WIDE, quick)
        video.write_mp4(MEDIA / "gap_chapter.mp4", (f for _, c in parts for f in c), fps=FPS)
        print(json.dumps({k: {kk: v[kk] for kk in ("decision", "reason", "outcome", "w_hat",
                                                     "d_hat", "d_true")}
                          for k, v in facts.items()}, default=float), flush=True)  # fmt: skip
    if only is None:
        h = hero(res, quick)
        print(f"hero -> {h} ({h.stat().st_size / 1e6:.2f} MB)", flush=True)
        lc = long_cut(res, quick)
        secs = video_seconds(lc)
        print(f"long -> {lc} ({secs:.1f} s)", flush=True)
        if not quick and not 30.0 <= secs <= 60.0:
            raise SystemExit(f"long.mp4 is {secs:.1f} s; the contract wants 30-60 s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", choices=("chart", "progress", "gap"))
    a = ap.parse_args()
    main(a.quick, a.only)
