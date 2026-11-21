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
def chart(path=CHART) -> dict:
    theme.apply_mpl()
    fig, axes = plt.subplots(2, 3, figsize=(19.8, 10.4))
    confirm = st.const(st.HERE / "rfs_duck_tasks/tasks/onefoot_env_cfg.py", "CONFIRM_S")
    v1 = gap_v1_runs()

    def line(ax, run, key, color, label, rows=None, ls="-", scale=1.0):
        x, y = series(run, key, rows)
        ax.plot(x, y * scale, ls, color=color, lw=2, marker="o", ms=4, label=label)
        if run.get("best_iter") is not None and run["best_iter"] in x:
            i = int(np.flatnonzero(x == run["best_iter"])[0])
            ax.plot(x[i], y[i] * scale, "*", color=color, ms=16, mec=theme.BG)

    def lab(run):
        return f"{run['amps']:.2f} A" + ("" if run["role"] == "final" else f" · {run['note']}")

    a = axes[0, 0]
    for amps, c in ((1.0, theme.ACCENT), (1.75, theme.FG)):
        line(
            a, st.slot("jump_high", amps), "rise_to_surv_med_cm", c, lab(st.slot("jump_high", amps))
        )
    h = st.history("jump_high")
    if h:
        line(a, h, "rise_to_med_cm", theme.MUTED, lab(h) + " (all jumpers)", ls="--")
    a.set_title("High jump: COM rise above take-off (median, surviving jumpers)", loc="left")
    a.set_ylabel("cm (GPU eval, 50 Hz)")

    a = axes[0, 1]
    for amps, c in ((1.0, theme.ACCENT), (1.75, theme.FG)):
        r = st.slot("jump_high", amps)
        line(a, r, "survived", c, lab(r), scale=100)
    if h:
        line(a, h, "survived", theme.BAD, lab(h), ls="--", scale=100)
    a.set_title("High jump: episodes that survive (%)", loc="left")
    a.set_ylim(-5, 105)

    a = axes[0, 2]
    for amps, c in ((1.0, theme.ACCENT), (1.75, theme.FG)):
        r = st.slot("onefoot_stand", amps)
        line(a, r, "onefoot_surv_med_s", c, lab(r))
    a.set_title("Stand on one foot (stage A): commanded-foot hold", loc="left")
    a.set_ylabel("s (median of survivors, of a 4 s episode)")

    a = axes[1, 0]
    for amps, c in ((1.0, theme.ACCENT), (1.75, theme.FG)):
        r = st.slot("onefoot", amps)
        line(a, r, "onefoot_surv_med_s", c, lab(r))
        line(a, r, "onefoot_max_s", c, None, ls=":")
    ho = st.history("onefoot")
    if ho:
        line(a, ho, "onefoot_surv_med_s", theme.MUTED, lab(ho), ls="--")
    a.axhline(confirm, color=theme.BAD, ls="--", lw=1.2)
    a.text(
        a.get_xlim()[0],
        confirm,
        f"  {confirm:.0f} s confirms a one-foot landing (CONFIRM_S)",
        color=theme.BAD,
        va="bottom",
        ha="left",
        fontsize=9,
    )
    a.set_title("Jump onto one foot: commanded-foot hold after landing", loc="left")
    a.set_ylim(0, confirm * 1.12)
    a.set_ylabel("s (solid: median of survivors; dotted: max)")

    a = axes[1, 1]
    for amps, c in ((1.0, theme.ACCENT), (1.75, theme.FG)):
        r = st.slot("gap", amps)
        line(a, r, "success_w_gt0", c, "v2 " + lab(r))
    for r, c in zip(v1, (theme.BAD, theme.MUTED), strict=False):
        line(
            a,
            r,
            "success_w_gt0",
            c,
            f"v1 {r['amps']:.2f} A" + (" (collapsed)" if r["amps"] == 1.0 else ""),
            rows=r["rows"],
            ls="--",
        )
    a.set_title("Gap: success over gaps > 0 (GPU eval, 63 episodes)", loc="left")
    a.set_ylim(-0.03, 1.0)

    a = axes[1, 2]
    r = st.slot("gap", 1.0)
    rr = sorted(media.rows(st.res(), run=r["name"], source="gpu", sim=""), key=lambda x: x["iter"])
    widths = sorted({float(k) for x in rr for k in json.loads(x["success_by_width"])})
    m = np.array(
        [[json.loads(x["success_by_width"]).get(f"{w:g}", np.nan) for x in rr] for w in widths]
    )
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("acc", [theme.PANEL, theme.ACCENT])
    a.imshow(m, aspect="auto", cmap=cmap, vmin=0, vmax=1, origin="lower")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            a.text(
                j,
                i,
                f"{m[i, j]:.1f}",
                ha="center",
                va="center",
                fontsize=7,
                color=theme.FG,
                family="JetBrains Mono",
            )
    a.set_yticks(range(len(widths)), [f"{w:g}" for w in widths])
    a.set_xticks(range(len(rr)), [str(x["iter"]) for x in rr], rotation=60)
    a.set_ylabel("gap width (cm)")
    a.set_title(f"Gap v2 1.00 A: success by width (best: iteration {r['best_iter']})", loc="left")
    a.grid(False)
    for ax in axes.flat:
        if ax is not axes[1, 2]:
            ax.set_xlabel("PPO iteration (checkpoint)")
            ax.legend(fontsize=9, frameon=False, loc="center right" if ax is axes[1, 0] else "best")
    axes[1, 2].set_xlabel("PPO iteration (checkpoint)")
    fig.suptitle(
        "duck-jump training: what each checkpoint does (GPU eval, results.py; "
        "stars = results.py's best checkpoint)",
        x=0.01,
        ha="left",
        fontsize=14,
        color=theme.FG,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return {r["name"]: [round(v, 3) for v in series(r, "success_w_gt0", r["rows"])[1]] for r in v1}


# --- gap progress films -------------------------------------------------------------------------
def gap_progress(run: dict, quick: bool = False):
    """media.progress_clips for a gap run: each checkpoint from standing at GAP_W, outcome."""
    size = st.SIZE
    its = media.progress_iters(run, 4 if quick else 6)
    cols, rows_n = (3, 2) if len(its) > 4 else (2, 2)
    gap, top = 6, 60
    h, w = size
    cw, ch = (w - gap * (cols - 1)) // cols, (h - top - gap * (rows_n - 1)) // rows_n
    cw -= cw % 2
    ch -= ch % 2
    edge = gs.build(GAP_W, rs.CPU_GAP_D).edge_x
    cam = dict(media.GAP_CAM, lookat=(edge + GAP_W / 2, 0.0, 0.02), distance=0.75)
    ep = rp.EPISODE_S["gap"]
    gens = []
    for it in its:
        film, meta = media.replay_film(run, it, seed=0, width=GAP_W, d=rs.CPU_GAP_D)
        s = meta["summary"]
        t0 = meta["t_trigger"] - 0.2
        lab = (
            f"iter {it}\n{s['outcome']} · flight {s['flight_ms']:.0f} ms · "
            f"travel {s['com_travel_cm']:.1f} cm"
        )
        gens.append((film.frames(t0, t0 + (1.5 if quick else ep + 0.2), (ch, cw), cam), lab))
    tag = "" if run["role"] == "final" else f" · {run['note']}"
    head = (
        f"gap jump · {run['amps']:.2f} A · {100 * GAP_W:.0f} cm gap from standing · "
        f"checkpoints 0 -> {run['iters'][-1]} · CPU BAM sim replay{tag}"
    )
    for cells in zip(*(g for g, _ in gens), strict=False):
        canvas = compose.solid(size)
        for i, (f, (_, lb)) in enumerate(zip(cells, gens, strict=True)):
            r, c = divmod(i, cols)
            y, x = top + r * (ch + gap), c * (cw + gap)
            canvas[y : y + ch, x : x + cw] = compose.label(f, lb, pos="tl", size=14, mono=True)
        yield compose.label(canvas, head, pos="tl", size=20, pill=False)
    best = run.get("best_iter")
    if best is not None:
        film, meta = media.replay_film(run, best, seed=0, width=GAP_W, d=rs.CPU_GAP_D)
        s = meta["summary"]
        to = s["takeoff_s"] if np.isfinite(s.get("takeoff_s", math.nan)) else 0.3
        t0 = meta["t_trigger"] + to - 0.3
        bcam = dict(cam, distance=0.85)
        lb = (
            f"gap jump · {run['amps']:.2f} A · iter {best} (best) · 0.25x speed · "
            f"{100 * GAP_W:.0f} cm gap"
        )
        for f in film.frames(t0, t0 + 1.2, size, bcam, speed=0.25):
            f = compose.label(f, lb, pos="tl", size=20)
            yield compose.label(
                f,
                f"outcome: {s['outcome']} · flight {s['flight_ms']:.0f} ms",
                pos="bl",
                size=18,
                mono=True,
                color=theme.ACCENT,
                margin=40,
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
