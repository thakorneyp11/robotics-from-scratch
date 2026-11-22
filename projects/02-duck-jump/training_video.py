"""training.mp4 / training.gif / training_chart.png: how every final run learned.

training.mp4: for each run, a title card with its measured numbers, then its progress film
(media/progress_<run>.mp4: checkpoints side by side in the CPU BAM sim, then the best checkpoint
in true slow motion). Two history runs are kept because they explain the final ones: JumpHigh's
v1 reward (it learned to dive) and gap v1 (it collapsed). The gap runs' progress films are
rendered here (media.py renders the others): each checkpoint replayed from standing at a 5 cm
gap, labelled with its measured outcome.

training_chart.png: per checkpoint, each task's main GPU-eval metric (results.py's definitions):
take-off rise of surviving jumpers and survival for the high jump, the commanded-foot hold for
one foot, success over gaps > 0 and success by width for the gap. Gap v1 is aggregated here with
results.py's own functions (it is not in results.json).

  uv run --no-sync python training_video.py [--quick] [--only chart|films|video]
"""

from __future__ import annotations

import argparse
import json
import math
import textwrap

import common  # noqa: F401  (headless GL setup; import before mujoco)
from common import cards, compose, theme, video

import gap_scene as gs
import imageio_ffmpeg
import matplotlib as mpl
import matplotlib.pyplot as plt
import media
import numpy as np
import replay as rp
import results as rs
import story as st

OUT = st.MEDIA / "training.mp4"
GIF = st.MEDIA / "training.gif"
CHART = st.MEDIA / "training_chart.png"
GAP_W = 0.05
GAP_V1 = (("jump_gap_1a0", 1.0), ("jump_gap_1a75", 1.75))
ORDER = (
    ("jump_high", 1.0),
    ("jump_high", 1.75),
    ("onefoot_stand", 1.0),
    ("onefoot_stand", 1.75),
    ("onefoot", 1.0),
    ("onefoot", 1.75),
    ("gap", 1.0),
    ("gap", 1.75),
)


# --- data ---------------------------------------------------------------------------------------
def gap_v1_runs() -> list[dict]:
    """Gap v1 (collapsed) as results.json-like run dicts + rows, via results.py's aggregation."""
    out = []
    for name, amps in GAP_V1:
        r = rs.load_run(name, "gap", amps, "history", "gap v1 (collapsed)")
        if r is None:
            continue
        ep = rs.gpu_episodes(r)
        if not len(ep):
            continue
        rows = rs.aggregate(ep, r, "gpu")
        out.append(
            dict(
                name=r.name,
                task="gap",
                amps=amps,
                role="history",
                note=r.note,
                iters=r.iters,
                best_iter=None,
                rows=rows,
            )
        )
    return out


def series(run: dict, key: str, rows: list[dict] | None = None) -> tuple[np.ndarray, np.ndarray]:
    rr = rows if rows is not None else media.rows(st.res(), run=run["name"], source="gpu", sim="")
    rr = sorted(rr, key=lambda r: r["iter"])
    return (
        np.array([r["iter"] for r in rr]),
        np.array([np.nan if r.get(key) is None else r[key] for r in rr], float),
    )


# --- the chart ----------------------------------------------------------------------------------
def _line(ax, run, key, color, label, rows=None, ls="-", scale=1.0):
    """One run's metric per checkpoint, labelled at its end; a star on the best checkpoint."""
    x, y = series(run, key, rows)
    ax.plot(x, y * scale, ls, color=color, lw=2, marker="o", ms=4)
    if run.get("best_iter") is not None and run["best_iter"] in x:
        i = int(np.flatnonzero(x == run["best_iter"])[0])
        ax.plot(x[i], y[i] * scale, "*", color=color, ms=16, mec=theme.BG)
    ok = np.flatnonzero(np.isfinite(y))
    if label and ok.size:
        theme.end_label(ax, x[ok[-1]], y[ok[-1]] * scale, label, color, fontsize=11)
    return x, y * scale


def _spread_labels(ax, min_px: float = 21) -> None:
    """Nudge end labels apart vertically where two would overlap (same end, close values)."""
    fig = ax.figure
    fig.canvas.draw()  # final layout, so the data -> pixel transform is the saved one
    k = fig.dpi / 100  # min_px and the 160 px "same end" window are given at 100 dpi
    min_px, near = min_px * k, 160 * k
    anns = [t for t in ax.texts if isinstance(t, mpl.text.Annotation)]
    pts = sorted(((a, *ax.transData.transform(a.xy)) for a in anns), key=lambda p: p[2])
    placed: list[tuple[float, float]] = []
    for a, x, y in pts:
        y_new = y
        for px, py in placed:
            if abs(px - x) < near and y_new - py < min_px:
                y_new = py + min_px
        placed.append((x, y_new))
        a.xyann = (a.xyann[0], (y_new - y) * 72 / fig.dpi)


def _lab(run):
    return f"{run['amps']:.2f} A" + ("" if run["role"] == "final" else f" {run['note']}")


def _p_rise(ax) -> str:
    r1, r7 = st.slot("jump_high", 1.0), st.slot("jump_high", 1.75)
    _line(ax, r1, "rise_to_surv_med_cm", theme.ACCENT, _lab(r1))
    _line(ax, r7, "rise_to_surv_med_cm", theme.FG, _lab(r7))
    h = st.history("jump_high")
    if h:
        _line(ax, h, "rise_to_med_cm", theme.MUTED, "1.00 A v1 (all jumpers)", ls="--")
    ax.set_ylabel("COM rise above take-off, cm")
    b1, b7 = st.row(r1, r1["best_iter"]), st.row(r7, r7["best_iter"])
    return (
        f"High jump: take-off rise {b1['rise_to_surv_med_cm']:.2f} cm at 1.0 A, "
        f"{b7['rise_to_surv_med_cm']:.2f} cm at 1.75 A (best, median of survivors)"
    )


def _p_survival(ax) -> str:
    r1, r7 = st.slot("jump_high", 1.0), st.slot("jump_high", 1.75)
    _line(ax, r1, "survived", theme.ACCENT, _lab(r1) + " v2", scale=100)
    _line(ax, r7, "survived", theme.FG, _lab(r7) + " v2", scale=100)
    h = st.history("jump_high")
    t = "High jump: episodes that survive (%)"
    if h:
        x, y = _line(ax, h, "survived", theme.MUTED, "1.00 A v1", ls="--", scale=100)
        x2, y2 = series(r1, "survived")
        late = y2[x2 >= 400] * 100
        t = (
            f"High jump: v1 learned to dive, {y[-1]:.0f}% survive at iteration {x[-1]}; "
            f"v2 keeps >= {late.min():.0f}% from iteration 400"
        )
    ax.set_ylim(-5, 105)
    ax.set_ylabel("episodes surviving, %")
    return t


def _p_stand(ax) -> str:
    r1, r7 = st.slot("onefoot_stand", 1.0), st.slot("onefoot_stand", 1.75)
    _line(ax, r1, "onefoot_surv_med_s", theme.ACCENT, _lab(r1))
    _line(ax, r7, "onefoot_surv_med_s", theme.FG, _lab(r7))
    ax.set_ylabel("commanded-foot hold, s (median)")
    b = st.row(r1, r1["best_iter"])
    return (
        f"Stand on one foot: {b['onefoot_surv_med_s']:.1f} s of a "
        f"{rp.EPISODE_S['onefoot_stand']:.0f} s episode at 1.0 A (best, median of survivors)"
    )


def _p_onefoot(ax) -> str:
    confirm = st.const(st.HERE / "rfs_duck_tasks/tasks/onefoot_env_cfg.py", "CONFIRM_S")
    best_max = 0.0
    for amps, c in ((1.0, theme.ACCENT), (1.75, theme.FG)):
        r = st.slot("onefoot", amps)
        _line(ax, r, "onefoot_surv_med_s", c, _lab(r) + " median")
        _, ym = _line(ax, r, "onefoot_max_s", c, None, ls=":")
        best_max = max(best_max, float(np.nanmax(ym)))
    ho = st.history("onefoot")
    if ho:
        _line(ax, ho, "onefoot_surv_med_s", theme.MUTED, "1.00 A v1", ls="--")
    ax.axhline(confirm, color=theme.MUTED, ls="--", lw=1.2)
    ax.text(ax.get_xlim()[0], confirm, f" {confirm:.0f} s confirms a one-foot landing",
            color=theme.MUTED, va="bottom", ha="left", fontsize=11,
            fontfamily=theme.MONO_FAMILY)  # fmt: skip
    ax.set_ylim(0, confirm * 1.15)
    ax.set_ylabel("hold after landing, s (dotted: max)")
    return (
        f"Jump onto one foot: no checkpoint reaches the {confirm:.0f} s hold "
        f"(longest GPU episode {best_max:.2f} s)"
    )


def _p_gap(ax, v1: list[dict]) -> str:
    r1, r7 = st.slot("gap", 1.0), st.slot("gap", 1.75)
    _, y1 = _line(ax, r1, "success_w_gt0", theme.ACCENT, "v2 " + _lab(r1))
    _line(ax, r7, "success_w_gt0", theme.FG, "v2 " + _lab(r7))
    peak = None
    for r, c in zip(v1, (theme.MUTED, theme.DIM), strict=False):
        x, y = _line(ax, r, "success_w_gt0", c, f"v1 {r['amps']:.2f} A", rows=r["rows"], ls="--")
        if r["amps"] == 1.0:
            peak = (float(np.nanmax(y)), int(x[np.nanargmax(y)]))
    ax.set_ylim(-0.03, 1.0)
    ax.set_ylabel("success over gaps > 0")
    b = st.row(r1, r1["best_iter"])["success_w_gt0"]
    if peak:
        return (
            f"Gap: v1 peaks at {peak[0]:.2f} (iteration {peak[1]}) and collapses; "
            f"v2 reaches {b:.2f} at 1.0 A"
        )
    return f"Gap: v2 reaches {b:.2f} at 1.0 A"


def _p_heat(ax) -> str:
    r = st.slot("gap", 1.0)
    rr = sorted(media.rows(st.res(), run=r["name"], source="gpu", sim=""), key=lambda x: x["iter"])
    widths = sorted({float(k) for x in rr for k in json.loads(x["success_by_width"])})
    m = np.array([[json.loads(x["success_by_width"]).get(f"{w:g}", np.nan) for x in rr]
                  for w in widths])  # fmt: skip
    ax.imshow(m, aspect="auto", cmap="rfs_seq", vmin=0, vmax=1, origin="lower")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m[i, j]:.1f}", ha="center", va="center", fontsize=9,
                    color=theme.BG if m[i, j] > 0.6 else theme.FG,
                    fontfamily=theme.MONO_FAMILY)  # fmt: skip
    ax.set_yticks(range(len(widths)), [f"{w:g}" for w in widths])
    ax.set_xticks(range(len(rr)), [str(x["iter"]) for x in rr], rotation=60)
    ax.set_ylabel("gap width, cm")
    ax.grid(False)
    bi = [x["iter"] for x in rr].index(r["best_iter"])
    by = {w: m[k, bi] for k, w in enumerate(widths)}
    return (
        f"Gap v2 1.0 A, iteration {r['best_iter']}: success {by.get(5.0, np.nan):.2f} at "
        f"5 cm, {by.get(10.0, np.nan):.2f} at 10 cm"
    )


def chart(path=CHART) -> dict:
    """training_chart.png (all six panels) and each panel alone in media/charts/training_*.png."""
    theme.apply_mpl()
    v1 = gap_v1_runs()
    panels = (
        ("rise", _p_rise),
        ("survival", _p_survival),
        ("stand", _p_stand),
        ("onefoot", _p_onefoot),
        ("gap", lambda ax: _p_gap(ax, v1)),
        ("gap_width", _p_heat),
    )

    def finish(ax, title, size, width):
        # wrapped by hand: matplotlib's wrap=True ignores the neighbouring panel
        ax.set_title(textwrap.fill(title, width), loc="left", fontsize=size)
        ax.set_xlabel("PPO iteration (checkpoint)")
        ax.tick_params(labelsize=11)
        theme.style_axes(ax)

    fig, axes = plt.subplots(2, 3, figsize=(22, 11), layout="constrained")
    for ax, (_, fn) in zip(axes.flat, panels, strict=True):
        finish(ax, fn(ax), 12, 64)
    fig.suptitle("duck-jump training, per checkpoint (GPU eval, results.py; stars = best "
                 "checkpoint)", x=0.01, ha="left", fontsize=13, color=theme.MUTED)  # fmt: skip
    for ax in axes.flat:
        _spread_labels(ax)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    (st.MEDIA / "charts").mkdir(parents=True, exist_ok=True)
    for name, fn in panels:
        fig, ax = plt.subplots(figsize=(10, 5.4), layout="constrained")
        finish(ax, fn(ax), 13, 90)
        _spread_labels(ax)
        fig.savefig(st.MEDIA / "charts" / f"training_{name}.png", dpi=150)
        plt.close(fig)
    return {r["name"]: [round(v, 3) for v in series(r, "success_w_gt0", r["rows"])[1]] for r in v1}


# --- gap progress films -------------------------------------------------------------------------
def gap_progress(run: dict, quick: bool = False):
    """media.progress_clips for a gap run: each checkpoint from standing at GAP_W, outcome.
    Hairline tiles (media.tile_frame); the best checkpoint's tile carries the accent."""
    size = st.SIZE
    its = media.progress_iters(run, 4 if quick else 6)
    cols, ch, cw = media.tile_grid(len(its), size)
    edge = gs.build(GAP_W, rs.CPU_GAP_D).edge_x
    cam = dict(media.GAP_CAM, lookat=(edge + GAP_W / 2, 0.0, 0.02), distance=0.75)
    # the tiles look a little higher, so the duck sits below the two-line tile title
    tcam = dict(cam, lookat=(edge + GAP_W / 2, 0.0, 0.09))
    ep = rp.EPISODE_S["gap"]
    best = run.get("best_iter")
    gens, titles = [], []
    for it in its:
        film, meta = media.replay_film(run, it, seed=0, width=GAP_W, d=rs.CPU_GAP_D)
        s = meta["summary"]
        t0 = meta["t_trigger"] - 0.2
        titles.append(
            f"iter {it}" + (" · best" if it == best else "") + f" · {s['outcome']}\n"
            f"flight {s['flight_ms']:.0f} ms · travel {s['com_travel_cm']:.1f} cm"
        )
        gens.append(
            film.frames(t0, t0 + (1.5 if quick else ep + 0.2), (ch, cw), tcam, attrib=False)
        )
    lit = its.index(best) if best in its else None
    tag = "" if run["role"] == "final" else f" · {run['note']}"
    # short enough to clear the attribution on the same bottom row
    foot = (
        f"gap {100 * GAP_W:.0f} cm · {run['amps']:.2f} A · iter 0-{run['iters'][-1]} · CPU sim{tag}"
    )
    for cells in zip(*gens, strict=False):
        yield media.tile_frame(size, list(cells), titles, lit, cols, foot)
    if best is not None:
        film, meta = media.replay_film(run, best, seed=0, width=GAP_W, d=rs.CPU_GAP_D)
        s = meta["summary"]
        to = s["takeoff_s"] if np.isfinite(s.get("takeoff_s", math.nan)) else 0.3
        t0 = meta["t_trigger"] + to - 0.3
        bcam = dict(cam, distance=0.85)
        lb = (
            f"gap · {run['amps']:.2f} A · iter {best} (best) · 0.25x speed · "
            f"{100 * GAP_W:.0f} cm gap"
        )
        for f in film.frames(t0, t0 + 1.2, size, bcam, speed=0.25):
            f = compose.label(f, lb, pos="tl", size=22)
            yield compose.label(
                f,
                f"outcome: {s['outcome']} · flight {s['flight_ms']:.0f} ms",
                pos="bl",
                size=20,
                mono=True,
                color=theme.ACCENT,
                margin=44,
            )


def progress_path(run: dict):
    return st.MEDIA / f"progress_{run['name']}.mp4"


def ensure_films(runs: list[dict], quick: bool = False, force_gap: bool = False) -> None:
    for run in runs:
        p = progress_path(run)
        if run["task"] == "gap":
            if force_gap or not p.exists():
                print("  gap progress ->", p.name, flush=True)
                video.write_mp4(p, gap_progress(run, quick), fps=st.FPS)
        elif not p.exists():
            print("  progress ->", p.name, flush=True)
            media.progress_film(st.res(), run, quick)


# --- the video ----------------------------------------------------------------------------------
def runs_in_order() -> list[dict]:
    out = []
    for task, amps in ORDER:
        out.append(st.slot(task, amps))
        if task == "jump_high" and amps == 1.0 and st.history("jump_high"):
            out.append(st.history("jump_high"))
        if task == "gap" and amps == 1.0:
            v1 = rs.load_run(GAP_V1[0][0], "gap", 1.0, "history", "gap v1 (collapsed)")
            if v1 is not None:
                out.append(
                    dict(
                        name=v1.name,
                        task="gap",
                        amps=1.0,
                        role="history",
                        note=v1.note,
                        iters=v1.iters,
                        best_iter=None,
                    )
                )
    return out


def card_rows(run: dict, v1_rows: dict) -> list[str]:
    best = run.get("best_iter")
    rows_ = [
        f"run {run['name']} · {len(run['iters'])} checkpoints, iterations 0-{run['iters'][-1]}"
    ]
    if run["task"] == "gap":
        rr = v1_rows.get(run["name"]) or media.rows(st.res(), run=run["name"], source="gpu", sim="")
        rr = sorted(rr, key=lambda r: r["iter"])
        rows_.append(
            "success over gaps > 0, GPU: "
            + " ".join(f"{r['iter']}:{r['success_w_gt0']:.2f}" for r in rr[:: max(1, len(rr) // 8)])
        )
        rows_.append(f"film: each checkpoint from standing at {100 * GAP_W:.0f} cm, CPU sim")
    else:
        key, unit = (
            ("rise_to_surv_med_cm", "cm")
            if run["task"] == "jump_high"
            else ("onefoot_surv_med_s", "s")
        )
        rr = sorted(
            media.rows(st.res(), run=run["name"], source="gpu", sim=""), key=lambda r: r["iter"]
        )
        what = "take-off rise" if run["task"] == "jump_high" else "one-foot hold"
        rows_.append(
            f"{what}, GPU median ({unit}): "
            + " ".join(
                f"{r['iter']}:{st.fmt(r.get(key), '.2f')}" for r in rr[:: max(1, len(rr) // 8)]
            )
        )
        rows_.append(
            "survived, GPU: "
            + " ".join(
                f"{r['iter']}:{round(r['survived'] * r['n'])}/{r['n']}"
                for r in rr[:: max(1, len(rr) // 8)]
            )
        )
    if best is not None:
        rows_.append(f"best checkpoint (results.py's rule): iteration {best}")
    return [w for r in rows_ for w in textwrap.wrap(r, 92, subsequent_indent="    ")]


def make_video(quick: bool = False) -> dict:
    runs = runs_in_order()
    ensure_films(runs, quick)
    v1_rows = {r["name"]: r["rows"] for r in gap_v1_runs()}
    spans: list[tuple[int, int]] = []

    def gen():
        k = 0
        for f in cards.title_card(
            st.NN,
            "duck-jump: training",
            "Every final run, checkpoint by checkpoint, in the CPU BAM sim.",
            size=st.SIZE,
            fps=st.FPS,
            seconds=2.5,
        ):
            k += 1
            yield f
        for run in runs:
            title = f"{rs.TITLES[run['task']]} · {run['amps']:.2f} A"
            if run["role"] != "final":
                title += f" · {run['note']}"
            card = st.text_frame(
                title,
                card_rows(run, v1_rows),
                kicker="TRAINING · " + ("history run" if run["role"] != "final" else "final run"),
            )
            for f in video.fade(video.hold(card, 3.0, st.FPS), n_in=6, n_out=4):
                k += 1
                yield f
            k0 = k
            g = imageio_ffmpeg.read_frames(str(progress_path(run)), pix_fmt="rgb24")
            meta = next(g)
            w, h = meta["size"]
            for b in g:
                f = np.frombuffer(b, np.uint8).reshape(h, w, 3)
                k += 1
                yield f if (h, w) == st.SIZE else compose.letterbox(f, st.SIZE)
            spans.append((k0, k - k0))
        img = st.load_png(CHART)
        s = min(st.SIZE[0] / img.shape[0], st.SIZE[1] / img.shape[1])
        img = compose.resize(img, (int(img.shape[0] * s) // 2 * 2, int(img.shape[1] * s) // 2 * 2))
        for f in video.hold(compose.letterbox(img, st.SIZE), 7.0, st.FPS):
            k += 1
            yield f
        for f in cards.end_card(st.NN, size=st.SIZE, fps=st.FPS, seconds=2.0):
            k += 1
            yield f

    video.write_mp4(OUT, gen(), fps=st.FPS)
    # GIF: the first seconds of the high jump (1.0 A) and gap (1.0 A) progress grids
    pick = [
        i
        for i, r in enumerate(runs)
        if r["role"] == "final" and r["amps"] == 1.0 and r["task"] in ("jump_high", "gap")
    ]
    wins = [(spans[i][0], min(spans[i][1], round(4.0 * st.FPS))) for i in pick]
    st.write_gif(GIF, st.mp4_windows(OUT, wins), width=720, gif_fps=10)
    return dict(mp4=OUT, seconds=st.seconds(OUT), gif_mb=GIF.stat().st_size / 1e6)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", choices=("chart", "films", "video"))
    a = ap.parse_args()
    if a.only in (None, "chart"):
        print("chart ->", CHART, chart(), flush=True)
    if a.only == "films":
        ensure_films(runs_in_order(), a.quick, force_gap=True)
    if a.only in (None, "video"):
        print(make_video(a.quick))
