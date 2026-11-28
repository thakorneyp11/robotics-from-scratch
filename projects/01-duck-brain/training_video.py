"""training.mp4 / training.gif / training_chart.png: the duck learning to walk.

uv run python training_video.py [--duck open]   (after train_progress.py and training_eval.py)
  -> media/<duck>/training.mp4, training.gif, training_chart.png
uv run python training_video.py --duck micro [--run walk]
  -> media/micro/training_<run>.mp4, training_<run>.gif, training_<run>_chart.png (same parts;
     Microduck section at the bottom)

  1. every checkpoint side by side, same start, same command (0.15 m/s forward)
  2. one close-up per checkpoint: its training score, our test results and how it fails;
     falls are replayed at 0.25x around the moment the trunk tips over
  3. the chart: training reward and episode length vs PPO iteration, and what each
     checkpoint does in our test
"""

import argparse
import gc
import itertools
from collections.abc import Iterator

import common  # noqa: F401
from common import cards, compose, paths, render, theme, video

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import training_eval as te
import viz
from duck import SIM_DT, Config, DuckSim, load_model
from ducks import add_duck_arg, get_duck
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

FPS = 25
NN = paths.project_number(__file__)
SHOW = (0, 100, 200, 400, 600, 800, 1000)
CELL = (356, 316)
GRID_CAM = dict(lookat=(0.55, 0.0, 0.12), distance=1.9, azimuth=125, elevation=-14)
DUCK = (720, 720)
PANEL = (720, 560)
MONO = dict(family="JetBrains Mono")
STEP = round(1 / (FPS * SIM_DT))  # physics steps per frame at 1x
AFTER_FALL = 0.0  # hold at the fall: only the foot soles collide, so the body would sink
SHOVE, SHOVE_DIRECTION = 0.6, 2  # m/s; direction 2 of 8 = +y, the duck's left


def capture(onnx, seed: int, model, kick=None) -> tuple[viz.FineRun, dict]:
    """A checkpoint's test run, keeping state at every physics step (not stopping at a fall).
    `kick`: optional (vx, vy) shove at training_eval.PUSH_STEPS."""
    cfg = Config(command=te.command, seed=seed, onnx=str(onnx), accel_offset=0.0)
    sim = DuckSim(cfg, model=model)
    t, qpos, qvel, ctrl, k, counter = [], [], [], [], [], []
    push = te.shove(np.asarray(kick)) if kick is not None else None

    def grab(s: DuckSim) -> None:
        if push is not None:
            push(s)
        t.append(s.data.time)
        qpos.append(s.data.qpos.copy())
        qvel.append(s.data.qvel.copy())
        ctrl.append(s.data.ctrl.copy())
        k.append(s.k - 1)
        counter.append(s.counter)

    recs = sim.run(te.SECONDS, on_physics=grab, stop_on_fall=False)
    first_fall = next((r for r in recs if r["fallen"]), None)
    # classify on the run up to the first fall, exactly as training_eval does
    sim2 = DuckSim(cfg, model=model)
    m = te.classify(sim2, sim2.run(te.SECONDS, on_physics=te.shove(np.asarray(kick))
                                   if kick is not None else None))  # fmt: skip
    m["fall_t"] = None if first_fall is None else first_fall["t"]
    m["kick"] = kick
    run = viz.FineRun(model, None, np.array(t), np.array(qpos), np.array(qvel), np.array(ctrl),
                      np.array(k), np.array(counter))  # fmt: skip
    return run, m


def frame_indices(run: viz.FineRun, m: dict, speed: float = 1.0, t0=0.0, t1=None) -> np.ndarray:
    end = te.SECONDS if m["fall_t"] is None else min(te.SECONDS, m["fall_t"] + AFTER_FALL)
    t1 = end if t1 is None else min(t1, end)
    step = max(1, round(STEP * speed))
    return np.arange(run.at(t0), run.at(t1), step)


def status(m: dict, t: float) -> tuple[str, str]:
    if m["fall_t"] is not None and t >= m["fall_t"]:
        return f"FELL at {m['fall_t'] + 0.02:.1f} s", theme.BAD
    return f"t {t:4.1f} s", theme.FG


def grid_cell(it: int, run, m, row) -> list[np.ndarray]:
    idx = frame_indices(run, m)
    r = viz.DuckRenderer(run, CELL, GRID_CAM)
    out = []
    for p in idx:
        f = r.frame(int(p))
        f = compose.label(f, f"iteration {it}", pos="tl", size=20, color=theme.ACCENT)
        s, c = status(m, run.t[p] - SIM_DT)
        f = compose.label(f, s, pos="bl", size=17, mono=True, color=c)
        f = compose.label(f, f"x {run.qpos[p, 0] - run.qpos[0, 0]:+.2f} m", pos="br", size=17,
                          mono=True)  # fmt: skip
        if m.get("kick") is not None and any(
            0 <= run.counter[p] - c0 < 0.8 / SIM_DT for c0 in te.PUSH_STEPS
        ):
            mag = float(np.linalg.norm(m["kick"]))
            f = compose.label(f, f"SHOVE {mag:g} m/s", pos="tr", size=17, mono=True,
                              color=theme.ACCENT_2)  # fmt: skip
        out.append(f)
    r.close()
    n = round(te.SECONDS * FPS)
    return (out + [out[-1]] * n)[:n]


def curve_cell(tm: pd.DataFrame, summary: pd.DataFrame) -> np.ndarray:
    h, w = CELL
    fig, ax = plt.subplots(figsize=(w / 100, h / 100), dpi=100)
    ax.plot(tm.index, tm["eval/episode_reward"], color=theme.ACCENT, lw=2)
    ax.plot(SHOW, [tm.loc[i, "eval/episode_reward"] for i in SHOW], "o", color=theme.ACCENT, ms=5)
    ax.set_title("training reward", loc="left", fontsize=11)
    ax.set_xlabel("PPO iteration", fontsize=9)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    img = compose.figure_to_array(fig)
    plt.close(fig)
    return compose.resize(img, CELL)


def describe(m: dict) -> str:
    mode = m["mode"]
    if mode.startswith("falls"):
        steps = f"after {m['steps']} steps" if m["steps"] else "before taking a single step"
        return (
            f"{mode.capitalize()} {m['survived_s']:.1f} s in, {steps}. Training ends the "
            "episode here (only the foot soles have collision)."
        )
    if mode == "stands, never steps":
        return f"Stays upright but never steps: {m['distance']:+.2f} m in {te.SECONDS:.0f} s."
    if mode == "steps but barely moves":
        return f"Steps ({m['steps']} strides) but only covers {m['distance']:+.2f} m."
    if mode == "walks, drifts off course":
        return (f"Walks at {m['speed']:.3f} m/s but drifts {m['lateral']:.2f} m sideways and "
                f"turns {m['yaw_deg']:+.0f}°.")  # fmt: skip
    return f"Walks at {m['speed']:.3f} m/s, {m['steps']} strides, upright all {te.SECONDS:.0f} s."


def closeup(
    it: int, run, m, row: pd.Series, tm: pd.DataFrame, shoves: pd.Series
) -> list[np.ndarray]:
    """Real time up to 1 s before the fall, then 0.25x through it; or 5 s of walking."""
    if m["fall_t"] is not None:
        a = max(0.0, m["fall_t"] - 1.0)
        idx = np.r_[frame_indices(run, m, 1.0, 0.0, a), frame_indices(run, m, 0.25, a)]
        slow_from = len(frame_indices(run, m, 1.0, 0.0, a))
    else:
        idx, slow_from = frame_indices(run, m, 1.0, 4.0, 9.0), None
    x = run.qpos[idx, 0].mean()
    cam = dict(lookat=(x, 0.0, 0.16), distance=1.05, azimuth=150, elevation=-12)
    r = viz.DuckRenderer(run, DUCK, cam)
    duck = []
    for n, p in enumerate(idx):
        f = r.frame(int(p), viz.Overlay(contacts=True))
        speed = "slow motion 0.25×" if slow_from is not None and n >= slow_from else "real time"
        f = compose.label(f, speed, pos="bl", size=20, mono=True)
        s, c = status(m, run.t[p] - SIM_DT)
        duck.append(compose.label(f, s, pos="br", size=20, mono=True, color=c))
    r.close()

    W, H = PANEL[1], PANEL[0]
    terms = [k for k in tm.columns if not k.endswith("_std")
             and k.startswith(("eval/episode_reward/", "eval/episode_cost/"))]  # fmt: skip
    line = describe(m)

    def setup(fig, ax):
        ax.set_position((0, 0, 1, 1))
        fig.patch.set_facecolor(theme.BG)

    def draw(ax, i):
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.axis("off")
        txt = lambda x, y, s, size=12, color=theme.FG, **kw: ax.text(  # noqa: E731
            x, y, s, fontsize=size, color=color, va="center", **kw
        )
        txt(24, 34, f"PPO iteration {it} / 1000", 12, theme.MUTED, **MONO)
        txt(24, 74, f"{it * 163_840 / 1e6:.1f} M steps of practice", 24, theme.ACCENT,
            weight="semibold")  # fmt: skip
        ax.add_patch(FancyBboxPatch((20, 108), W - 40, 120, boxstyle="round,pad=0,rounding_size=8",
                                    fc=theme.PANEL, ec=theme.LINE))  # fmt: skip
        txt(36, 130, "training score (brax eval, random commands)", 10.5, theme.MUTED)
        txt(36, 166, f"reward {row.train_reward:8.1f}", 16, **MONO)
        txt(36, 202, f"episode {row.train_ep_len:5.0f} / 1000 steps before falling or timing out",
            11, theme.MUTED)  # fmt: skip
        ax.add_patch(FancyBboxPatch((20, 244), W - 40, 160, boxstyle="round,pad=0,rounding_size=8",
                                    fc=theme.PANEL, ec=theme.LINE))  # fmt: skip
        txt(36, 266, "our test: walk forward 0.15 m/s, 5 starts", 10.5, theme.MUTED)
        txt(36, 300, f"falls {row.falls}   upright {row.survived_s:4.1f} s", 15, **MONO)
        txt(36, 334, f"speed {row.speed:+.3f} m/s   strides {row.steps:4.1f}", 15, **MONO)
        bad = m["mode"].startswith("falls")
        col = theme.BAD if bad else theme.ACCENT if m["mode"] == "walks" else theme.FG
        txt(36, 374, "this start: " + m["mode"], 17, col, weight="semibold")
        y = 430
        for chunk in _wrap(line, 52):
            txt(24, y, chunk, 13)
            y += 24
        shove = "   ".join(f"{c.split()[0]}: {v}/8" for c, v in shoves.items())
        txt(24, 490, "shove test, falls of 8 directions (m/s):", 10.5, theme.MUTED)
        txt(24, 508, shove, 10.5, **MONO)
        if terms:
            txt(24, 538, "where the score comes from (per-episode totals; costs < 0)", 10.5,
                theme.MUTED)  # fmt: skip
            vals = [tm.loc[it, k] * (-1 if "/episode_cost/" in k else 1) for k in terms]
            top = max(abs(v) for v in vals) or 1.0
            for j, (k, v) in enumerate(zip(terms, vals, strict=True)):
                yy = 560 + j * 19
                txt(24, yy, k.split("/")[-1], 9.5, **MONO)
                ax.add_patch(plt.Rectangle((250, yy - 6), 200 * v / top, 12,
                             color=theme.ACCENT if v >= 0 else theme.ACCENT_2, lw=0))  # fmt: skip
                txt(W - 24, yy, f"{v:9.1f}", 9.5, theme.MUTED, ha="right", **MONO)

    return compose.chart_frames(1, draw, PANEL, setup_fn=setup)[0]


def _wrap(s: str, n: int) -> list[str]:
    import textwrap

    return textwrap.wrap(s, n)


def make_chart(tm: pd.DataFrame, summary: pd.DataFrame, push: pd.DataFrame, path) -> np.ndarray:
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.4), dpi=100,
                             gridspec_kw={"width_ratios": [1.1, 1.25, 0.9]})  # fmt: skip
    ax = axes[0]
    ax.plot(tm.index, tm["eval/episode_reward"], "o-", color=theme.ACCENT, label="reward")
    ax.set_xlabel("PPO iteration (163,840 simulated steps each)")
    ax.set_ylabel("training eval reward", color=theme.ACCENT)
    ax2 = ax.twinx()
    ax2.plot(tm.index, tm["eval/avg_episode_length"], "s--", color=theme.FG, lw=1.2, ms=4,
             label="episode length")  # fmt: skip
    ax2.set_ylabel("episode length (of 1000 steps)")
    ax2.grid(False)
    ax.set_title("Training: reward and how long it stays up", loc="left")
    ax = axes[1]
    s = summary.loc[[i for i in summary.index if i != te.PUBLISHED] + [te.PUBLISHED]]
    palette = {"falls forward": theme.BAD, "falls backward": theme.BAD, "falls sideways": theme.BAD,
               "stands, never steps": theme.MUTED, "steps but barely moves": theme.MUTED,
               "walks, drifts off course": theme.FG, "walks": theme.ACCENT}  # fmt: skip
    ax.bar(range(len(s)), s.speed.clip(lower=0), color=[palette[m] for m in s["mode"]])
    for x, (sp, fl) in enumerate(zip(s.speed, s.falls, strict=True)):
        ax.text(
            x,
            max(sp, 0) + 0.003,
            f"{sp:.3f}" + (f"\nfalls {fl}" if fl != "0/5" else ""),
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=theme.FG,
            family="JetBrains Mono",
        )
    for mode in dict.fromkeys(s["mode"]):
        ax.bar([0], [0], color=palette[mode], label=mode)
    ax.legend(loc="upper left", fontsize=9)
    ax.axhline(0.15, color=theme.MUTED, lw=0.8, ls=":")
    ax.set_xticks(range(len(s)), ["pub." if i == te.PUBLISHED else str(i) for i in s.index])
    ax.set_xlabel("checkpoint (PPO iteration)")
    ax.set_ylabel("forward speed (m/s), mean of 5 starts")
    ax.set_ylim(0, 0.2)
    ax.set_title("Our test: walk forward at 0.15 m/s (pub. = BEST_WALK_ONNX_2)", loc="left")
    ax = axes[2]
    t = te.push_table(push)
    ax.imshow(t.to_numpy(), cmap="magma", vmin=0, vmax=8, aspect="auto")
    for (r, c), v in np.ndenumerate(t.to_numpy()):
        ax.text(c, r, str(v), ha="center", va="center", fontsize=9,
                color=theme.BG if v >= 5 else theme.FG)  # fmt: skip
    ax.set_xticks(range(len(t.columns)), [c.split()[0] for c in t.columns])
    ax.set_yticks(range(len(t.index)), [str(i) for i in t.index])
    ax.set_xlabel("shove (m/s), at 4 s and 8 s")
    ax.set_title("Shove test: falls of 8 directions", loc="left")
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    img = compose.figure_to_array(fig)
    plt.close(fig)
    return img


def caption(text: str, sub: str, seconds: float = 2.2) -> list[np.ndarray]:
    from PIL import Image, ImageDraw

    h, w = render.WIDE
    img = Image.new("RGB", (w, h), theme.rgb(theme.BG))
    d = ImageDraw.Draw(img)
    d.text((w // 2, h // 2 - 30), text, font=theme.font(44, weight="semibold"),
           fill=theme.rgb(theme.FG), anchor="mm")  # fmt: skip
    d.text((w // 2, h // 2 + 30), sub, font=theme.font(24), fill=theme.rgb(theme.MUTED),
           anchor="mm")  # fmt: skip
    return video.fade(video.hold(np.asarray(img), seconds, FPS), n_in=6)


def fit(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    k = min(render.WIDE[0] / h, render.WIDE[1] / w)
    return compose.letterbox(compose.resize(img, (round(h * k), round(w * k))), render.WIDE)


def main(duck: str = "open") -> None:
    get_duck(duck).require("training_video")
    media = get_duck(duck).media_dir
    ev = pd.read_parquet(te.out_path(duck))
    push = pd.read_parquet(te.push_path(duck))
    summary = te.summarize(ev)
    shoves = te.push_table(push)
    tm = te.training_metrics(duck)
    print(summary.to_string())
    chart = make_chart(tm, summary, push, media / "training_chart.png")

    paths_by_it = dict(te.checkpoints(duck))
    model = load_model(themed=True)
    runs = {}
    for it in SHOW:
        # film the start whose outcome is this checkpoint's most common one
        typical = ev[(ev.iteration == it) & (ev["mode"] == summary.loc[it, "mode"])]
        seed = int(typical.seed.min())
        print(f"capturing iteration {it} (seed {seed}: {summary.loc[it, 'mode']}) ...", flush=True)
        runs[it] = capture(paths_by_it[it], seed, model)

    print("grid ...", flush=True)
    cells = [grid_cell(it, *runs[it], summary.loc[it]) for it in SHOW]
    curve = curve_cell(tm, summary)
    cells.append([curve] * len(cells[0]))
    grid = compose.grid(cells, cols=4, gap=4)
    grid = [compose.letterbox(f, render.WIDE) for f in grid]
    video.write_gif(media / "training.gif", grid[: round(8 * FPS)], fps=FPS, gif_fps=12,
                    width=720)  # fmt: skip

    print("shove grid ...", flush=True)
    kick = te.push_kick(SHOVE, SHOVE_DIRECTION)
    pushed = {it: capture(paths_by_it[it], 0, model, kick=kick) for it in SHOW}
    pcells = [grid_cell(it, *pushed[it], summary.loc[it]) for it in SHOW]
    pcells.append([curve] * len(pcells[0]))
    pgrid = [compose.letterbox(f, render.WIDE) for f in compose.grid(pcells, cols=4, gap=4)]

    parts = [cards.title_card(NN, "learning to walk",
                              "1,000 PPO iterations on one GPU: what each checkpoint does",
                              size=render.WIDE, fps=FPS),
             caption("Same start, same command", "Every checkpoint walks forward at 0.15 m/s."),
             grid,
             caption(f"Now shove it: {SHOVE:g} m/s sideways at 4 s and 8 s",
                     "Training shoves it 0.1-1.0 m/s every 5-10 s."),
             pgrid]  # fmt: skip
    for it in SHOW:
        print(f"close-up {it} ...", flush=True)
        parts.append(closeup(it, *runs[it], summary.loc[it], tm, shoves.loc[it]))
    parts += [video.fade(video.hold(fit(chart), 6.0, FPS), n_in=6),
              cards.end_card(NN, size=render.WIDE, fps=FPS)]  # fmt: skip
    cut = video.concat(*parts)
    video.write_mp4(media / "training.mp4", cut, fps=FPS)
    print(f"training.mp4: {len(cut) / FPS:.1f} s")


# --- Microduck (--duck micro --run walk|velstand) -----------------------------------------------
# The same film for a Microduck training run: media/micro/training_<run>.{mp4,gif},
# training_<run>_chart.png. Every frame with a Microduck render carries the meshes' attribution
# (viz.ATTRIBUTION): the grids in a band under the cells, the close-ups on the render itself.
M_FILM_MODE, M_FILM_VX = "as_trained", 0.3  # what the grids and close-ups show
M_CELL = (340, 316)  # 2 rows of 340 + gap leave a 36 px band for the attribution
M_BAND = 36
M_CELL_CAM = dict(distance=0.95, azimuth=135, elevation=-16)
M_CLOSE_CAM = dict(distance=0.75, azimuth=150, elevation=-12)
M_SHOVE, M_SHOVE_DIRECTION = 0.6, 2  # as for Open Duck: 0.6 m/s towards +y, the duck's left
M_EPISODE_S = 20.0  # mjlab velocity env episode_length_s: Episode_Reward/* = episode sum / 20 s
M_STEPS_PER_ITER = 2048 * 24  # num_envs x num_steps_per_env (rsl_rl), control steps
M_MODE_COLOR = {"as_trained": theme.ACCENT, "reference": theme.FG}


def m_runs_models(run: str):
    """Themed model templates per physics mode (same physics as unthemed, check_parity.py)."""
    from ducks import microduck as md

    out = {}
    for mode in te.MICRO_MODES:
        cfg = te.micro_config("x.onnx", run, mode, M_FILM_VX, 0)
        out[mode] = md.load_model(themed=True, collisions=cfg.get("collisions"),
                                  backlash=cfg.get("backlash"))  # fmt: skip
    return out


def m_capture(onnx, run: str, mode: str, seed: int, models, kick=None):
    """One test run with state at every physics step; metrics as training_eval classifies."""
    from ducks import microduck as md
    from experiments import micro_shove

    cfg = te.micro_config(onnx, run, mode, M_FILM_VX, seed)
    sim = md.MicroduckSim(cfg, model=models[mode])
    push = micro_shove(*kick) if kick is not None else None
    rows = {k: [] for k in ("t", "qpos", "qvel", "ctrl", "torque", "k", "counter")}

    def grab(s) -> None:
        if push is not None:
            push(s)
        rows["t"].append(s.data.time)
        rows["qpos"].append(s.data.qpos.copy())
        rows["qvel"].append(s.data.qvel.copy())
        rows["ctrl"].append(s.bam_ctrl.q_target.copy())
        rows["torque"].append(s.data.ctrl.copy())
        rows["k"].append(s.k - 1)
        rows["counter"].append(s.counter)

    recs = sim.run(te.SECONDS, on_physics=grab, stop_on_fall=False)
    del sim
    gc.collect()  # see te.micro_run
    ft = te.MICRO_RUNS[run].get("fall_tilt")
    m = te.classify_micro(recs, ft)
    m["fall_t"] = m["survived_s"] if m["fell"] else None
    m["kick"] = None if kick is None else te.push_kick(*kick)
    m["through"] = ft is not None  # 70-geom robot: play on past a fall, to show the recovery
    a = {k: np.array(v) for k, v in rows.items()}
    run_ = viz.FineRun(models[mode], None, a["t"], a["qpos"], a["qvel"], a["ctrl"], a["k"],
                       a["counter"], duck="micro", dt=md.SIM_DT, torque=a["torque"])  # fmt: skip
    return run_, m


def m_indices(run, m: dict, speed: float = 1.0, t0: float = 0.0, t1=None) -> np.ndarray:
    """Physics steps to show: at most up to the fall (training ends the episode there), unless
    the run plays through (velstand: the 70-geom robot can lie and get up)."""
    dur = m.get("dur", te.SECONDS)
    end = dur if m["fall_t"] is None or m.get("through") else min(dur, m["fall_t"])
    t1 = end if t1 is None else min(t1, end)
    step = max(1, round(1 / (FPS * run.dt) * speed))
    idx, end = np.arange(run.at(t0), run.at(t1), step), run.at(t1)
    return np.r_[idx, end]  # always end on the fall itself (or 12 s)


def m_upright(run, p: int) -> bool:
    """Recovered, as te.RECOVERED_*: tilt < 25 deg and trunk z > 9 cm."""
    w, x, y, z = run.qpos[p, 3:7]
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))
    return bool(tilt < te.RECOVERED_TILT and run.qpos[p, 2] > te.RECOVERED_Z)


def m_status(m: dict, t: float, run=None, p: int | None = None) -> tuple[str, str]:
    if m.get("getup"):
        if np.isfinite(m["t_up"]) and t >= m["t_up"] - 1e-9:
            return f"UP at {m['t_up']:.2f} s", theme.ACCENT
        return f"t {t:4.2f} s  lying", theme.FG
    if m["fall_t"] is not None and t >= m["fall_t"] - 1e-9:
        if m.get("through") and run is not None and m_upright(run, p):
            return f"UP again (fell at {m['fall_t']:.1f} s)", theme.ACCENT
        return f"FELL at {m['fall_t']:.1f} s", theme.BAD
    return f"t {t:4.1f} s", theme.FG


def m_label(it: int) -> str:
    return {-1: "shipped velstand", -2: "shipped alpha_walking",
            te.OUR_WALK: f"our walk {te.OUR_WALK_IT}"}.get(it, f"iteration {it}")  # fmt: skip


def m_track(run, idx, z: float = 0.1):
    """Camera target: the trunk's path, smoothed over 1 s (a straight-line fit can't follow a
    duck that walks in a curve)."""
    n = max(1, round(1.0 / run.dt))
    xy = run.qpos[:, :2]
    k = np.ones(n) / n
    pad = np.pad(xy, ((n // 2, n - 1 - n // 2), (0, 0)), mode="edge")
    sm = np.stack([np.convolve(pad[:, c], k, mode="valid") for c in range(2)], 1)
    return lambda i: (float(sm[i, 0]), float(sm[i, 1]), z)


def m_grid_cell(it: int, run, m: dict, idx=None, n=None, static: bool = False) -> np.ndarray:
    """(SECONDS x FPS, h, w, 3): the run up to its fall, then held (one cell is 97 MB).
    idx / n: the physics steps and frame count to show; static: a fixed camera (get-up)."""
    idx = m_indices(run, m) if idx is None else idx
    look = (*run.qpos[0, :2], 0.08) if static else (0, 0, 0.12)
    track = None if static else m_track(run, idx, 0.12)
    r = viz.DuckRenderer(run, M_CELL, dict(M_CELL_CAM, lookat=look), attribution=False,
                         track=track)  # fmt: skip
    n = round(te.SECONDS * FPS) if n is None else n
    out = np.empty((n, *M_CELL, 3), np.uint8)
    for j, p in enumerate(idx[:n]):
        f = r.frame(int(p))
        f = compose.label(f, m_label(it), pos="tl", size=20, color=theme.ACCENT)
        s, c = m_status(m, run.t[p], run, int(p))
        f = compose.label(f, s, pos="bl", size=17, mono=True, color=c)
        if not (m.get("getup") or m.get("through")):  # their status line needs the room
            dx, dy = run.qpos[p, :2] - run.qpos[0, :2]
            f = compose.label(f, f"x {dx:+.2f} y {dy:+.2f}", pos="br", size=15, mono=True)
        if m.get("kick") is not None and any(
            0 <= run.counter[p] - c0 < 0.8 / run.dt for c0 in M_PUSH_STEPS
        ):
            f = compose.label(f, f"SHOVE {np.linalg.norm(m['kick']):g} m/s", pos="tr", size=17,
                              mono=True, color=theme.ACCENT_2)  # fmt: skip
        out[j] = f
    r.close()
    out[min(len(idx), n) :] = out[min(len(idx), n) - 1]
    return out


M_PUSH_STEPS = tuple(round(t / 0.005) for t in (4.0, 8.0))  # experiments.MICRO_PUSH_T


def m_curve_cell(tm: pd.DataFrame, show, text_top: bool = False) -> np.ndarray:
    h, w = M_CELL
    fig, ax = plt.subplots(figsize=(w / 100, h / 100), dpi=100)
    r = tm["Train/mean_reward"]
    ax.plot(r.index, r, color=theme.MUTED, lw=0.6)
    ax.plot(r.index, r.rolling(50, min_periods=1).mean(), color=theme.ACCENT, lw=2)
    ax.plot(show, [r.loc[i] for i in show], "o", color=theme.ACCENT, ms=5)
    ax.set_title("training reward", loc="left", fontsize=11)
    ax.set_xlabel("PPO iteration", fontsize=9)
    ax.tick_params(labelsize=8)
    y, va = (0.96, "top") if text_top else (0.04, "bottom")
    ax.text(0.98, y, f"film: {M_FILM_MODE}\n{M_FILM_VX:g} m/s forward", transform=ax.transAxes,
            ha="right", va=va, fontsize=9, color=theme.FG, **MONO)  # fmt: skip
    fig.tight_layout()
    img = compose.figure_to_array(fig)
    plt.close(fig)
    return compose.resize(img, M_CELL)


def m_grid(cells: list[np.ndarray], curve: np.ndarray, gap: int = 4) -> Iterator[np.ndarray]:
    """4 x 2 cells (the last one the static reward curve) on the wide frame, with the
    attribution in a band underneath. A generator: one frame at a time."""
    H, W = render.WIDE
    ch, cw = M_CELL
    gh, gw = 2 * ch + gap, 4 * cw + 3 * gap
    y0, x0 = (H - M_BAND - gh) // 2, (W - gw) // 2
    base = compose.solid((H, W))
    base = compose.label(base, viz.ATTRIBUTION, pos=(x0 + 4, H - M_BAND + 6), size=20,
                         pill=False, weight="regular")  # fmt: skip
    slots = [divmod(k, 4) for k in range(8)]
    for i in range(len(cells[0])):
        canvas = base.copy()
        for (r, c), img in zip(slots, [*(cl[i] for cl in cells), curve], strict=True):
            y, x = y0 + r * (ch + gap), x0 + c * (cw + gap)
            canvas[y : y + ch, x : x + cw] = img
        yield canvas


def m_describe(m: dict) -> str:
    mode = m["mode"]
    if m.get("getup"):
        joints, lying = m["family"].split(" ", 1)
        how = {"face-down": "face down", "face-up": "on its back", "side": "on its side"}[lying]
        how += ", HOME joints" if joints == "home" else ", random joints"
        if m["upright_end"]:
            return f"Starts lying {how}; gets up for good at {m['t_up']:.2f} s."
        return (f"Starts lying {how}; still down after {te.GETUP_S:.0f} s (tilt "
                f"{m['tilt_end']:.0f}°).")  # fmt: skip
    if mode.startswith("falls"):
        steps = f"after {m['steps']} steps" if m["steps"] else "before taking a single step"
        if m.get("through"):
            end = "up again by" if m["upright_end"] else "still down at"
            return f"{mode.capitalize()} {m['survived_s']:.1f} s in, {steps}; {end} 12 s."
        return (f"{mode.capitalize()} {m['survived_s']:.1f} s in, {steps}. Training ends the "
                "episode once the trunk tilts past 70°.")  # fmt: skip
    if mode == "stands, never steps":
        return f"Stays upright but never steps: {m['distance']:+.2f} m in {te.SECONDS:.0f} s."
    if mode == "steps but barely moves":
        return (f"Steps ({m['steps']} strides) but only {m['speed_fwd']:+.3f} m/s along its "
                "heading.")  # fmt: skip
    if mode == "walks, drifts off course":
        return (f"Walks at {m['speed_fwd']:.3f} m/s along its heading, but turns "
                f"{m['yaw_deg']:+.0f}° and ends {m['lateral']:.2f} m to the side.")  # fmt: skip
    return (f"Walks at {m['speed_fwd']:.3f} m/s, {m['steps']} strides, on course for "
            f"{te.SECONDS:.0f} s.")  # fmt: skip


def m_closeup(it: int, run, m: dict, summ: pd.DataFrame, tm: pd.DataFrame, push: pd.DataFrame,
              last: int, panel=None) -> Iterator[np.ndarray]:  # fmt: skip
    """Real time up to 1 s before the fall, then 0.25x through it; or 5 s of walking; or (a
    get-up run) 3 s in real time, then the attempt replayed at 0.25x. A generator: the render
    beside the (static) panel, one frame at a time, faded in and out."""
    slow_name = "slow motion 0.25×"
    if m.get("getup"):
        rt = m_indices(run, m, 1.0, 0.0, 3.0)
        t1 = min(3.0, max(1.5, m["t_up"] + 0.5)) if np.isfinite(m["t_up"]) else 2.0
        idx, slow_from = np.r_[rt, m_indices(run, m, 0.25, 0.0, t1)], len(rt)
        slow_name = "replay 0.25×"
    elif m["fall_t"] is not None:
        a = max(0.0, m["fall_t"] - 1.0)
        rt = m_indices(run, m, 1.0, 0.0, a)
        idx, slow_from = np.r_[rt, m_indices(run, m, 0.25, a)], len(rt)
    else:
        idx, slow_from = m_indices(run, m, 1.0, 4.0, 9.0), None
    panel = m_panel(it, m, summ, tm, push, last) if panel is None else panel
    r = viz.DuckRenderer(run, DUCK, dict(M_CLOSE_CAM, lookat=(0, 0, 0.11)),
                         track=m_track(run, idx, 0.11))  # fmt: skip
    n_in, n_out = 5, 4
    solid = compose.solid((DUCK[0], DUCK[1] + PANEL[1]))
    try:
        for n, p in enumerate(idx):
            f = r.frame(int(p), viz.Overlay(contacts=True))
            slow = slow_from is not None and n >= slow_from
            f = compose.label(f, slow_name if slow else "real time", pos="bl", size=20,
                              mono=True)  # fmt: skip
            s, c = m_status(m, run.t[p], run, int(p))
            f = compose.label(f, s, pos="br", size=20, mono=True, color=c)
            f = np.concatenate([f, panel], axis=1)
            if n < n_in:  # as video.fade
                f = video.blend(solid, f, (n + 1) / (n_in + 1))
            elif len(idx) - 1 - n < n_out:
                f = video.blend(solid, f, (len(idx) - n) / (n_out + 1))
            yield f
    finally:
        r.close()


def m_panel(it: int, m: dict, summ: pd.DataFrame, tm: pd.DataFrame, push: pd.DataFrame,
            last: int) -> np.ndarray:  # fmt: skip
    """The close-up's right-hand panel: training score, our tests, the reward breakdown."""
    W, H = PANEL[1], PANEL[0]
    row = tm.loc[it]
    terms = sorted((k for k in tm.columns if k.startswith("Episode_Reward/")),
                   key=lambda k: -abs(row[k]))  # fmt: skip
    vals = [row[k] * M_EPISODE_S for k in terms]
    top = max(abs(v) for v in vals) or 1.0
    line = m_describe(m)
    tests = {mode: summ.loc[(mode, M_FILM_VX, it)] for mode in te.MICRO_MODES}
    slow = {mode: summ.loc[(mode, 0.15, it), "verdict"] for mode in te.MICRO_MODES}
    pt = push[(push["mode"] == M_FILM_MODE) & (push.vx == M_FILM_VX) & (push.iteration == it)]
    pt = pt.assign(recovered=pt.fell & pt.upright_end)
    g = pt.groupby("magnitude")[["fell", "recovered"]].sum().astype(int)
    shove = "  ".join(f"{mag:g}:{f}/{u}" for mag, (f, u) in g.iterrows())
    steps = (it + 1) * M_STEPS_PER_ITER
    practice = f"{steps / 1e6:.1f} M" if steps >= 1e6 else f"{steps / 1e3:.0f} k"

    def fwd(v: float) -> str:
        return f"{v:+.3f} m/s" if np.isfinite(v) else "   n/a   "

    def setup(fig, ax):
        ax.set_position((0, 0, 1, 1))
        fig.patch.set_facecolor(theme.BG)

    def draw(ax, i):
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.axis("off")
        txt = lambda x, y, s, size=12, color=theme.FG, **kw: ax.text(  # noqa: E731
            x, y, s, fontsize=size, color=color, va="center", **kw
        )
        box = lambda y, h: ax.add_patch(FancyBboxPatch(  # noqa: E731
            (20, y), W - 40, h, boxstyle="round,pad=0,rounding_size=8", fc=theme.PANEL,
            ec=theme.LINE))  # fmt: skip
        txt(24, 28, f"PPO iteration {it} / {last}", 12, theme.MUTED, **MONO)
        txt(24, 62, f"{practice} steps of practice", 24,
            theme.ACCENT, weight="semibold")  # fmt: skip
        box(88, 92)
        txt(36, 106, "training score (rsl_rl: random commands, rough floor, shoves)", 10.5,
            theme.MUTED)  # fmt: skip
        txt(36, 136, f"reward {row['Train/mean_reward']:8.1f}", 16, **MONO)
        txt(36, 164, f"episode {row['Train/mean_episode_length']:5.0f} / 1000 steps before "
            "falling or timing out", 11, theme.MUTED)  # fmt: skip
        box(190, 136)
        txt(36, 208, f"our test: walk forward {M_FILM_VX:g} m/s, 5 starts, 12 s", 10.5,
            theme.MUTED)  # fmt: skip
        for j, (mode, s) in enumerate(tests.items()):
            txt(36, 234 + j * 24, f"{mode:10s} falls {s.falls}  fwd {fwd(s.speed_fwd)}  "
                f"turn {s.yaw_deg:+4.0f}°", 12.5, M_MODE_COLOR[mode], **MONO)  # fmt: skip
        txt(36, 284, "at 0.15 m/s: " + " · ".join(f"{k} {v}" for k, v in slow.items()), 9.5,
            theme.MUTED)  # fmt: skip
        bad = m["mode"].startswith("falls")
        col = theme.BAD if bad else theme.ACCENT if m["mode"] == "walks" else theme.FG
        txt(36, 310, f"this start ({M_FILM_MODE}): " + m["mode"], 14, col, weight="semibold")
        y = 346
        for chunk in _wrap(line, 62):
            txt(24, y, chunk, 12)
            y += 21
        txt(24, 398, f"shove test ({M_FILM_MODE}, {M_FILM_VX:g} m/s): falls / recovered by 12 s,"
            " of 8", 10.5, theme.MUTED)  # fmt: skip
        txt(24, 417, shove, 10.5, **MONO)
        txt(24, 446, "where the score comes from (per-episode totals, < 0 = penalty)", 10.5,
            theme.MUTED)  # fmt: skip
        for j, (k, v) in enumerate(zip(terms, vals, strict=True)):
            yy = 466 + j * 15.6
            txt(24, yy, k.split("/")[-1], 8.5, **MONO)
            ax.add_patch(plt.Rectangle((330, yy - 5), 130 * v / top, 10,
                         color=theme.ACCENT if v >= 0 else theme.ACCENT_2, lw=0))  # fmt: skip
            txt(W - 24, yy, f"{v:8.2f}", 8.5, theme.MUTED, ha="right", **MONO)

    return compose.chart_frames(1, draw, PANEL, setup_fn=setup)[0]


def m_chart(tm: pd.DataFrame, summ: pd.DataFrame, push: pd.DataFrame, run: str, path):
    fig, axes = plt.subplots(2, 3, figsize=(20, 10.5), dpi=100,
                             gridspec_kw={"width_ratios": [1.1, 1.25, 1.25]})  # fmt: skip
    ax = axes[0, 0]
    r, ln = tm["Train/mean_reward"], tm["Train/mean_episode_length"]
    ax.plot(r.index, r, color=theme.ACCENT, lw=0.5, alpha=0.4)
    ax.plot(r.index, r.rolling(50, min_periods=1).mean(), color=theme.ACCENT, lw=2,
            label="reward (50-iteration mean)")  # fmt: skip
    ax.set_xlabel(f"PPO iteration ({M_STEPS_PER_ITER:,} simulated control steps each)")
    ax.set_ylabel("training mean episode reward", color=theme.ACCENT)
    ax2 = ax.twinx()
    ax2.plot(ln.index, ln.rolling(50, min_periods=1).mean(), "--", color=theme.FG, lw=1.2)
    ax2.set_ylabel("episode length (of 1000 steps), dashed")
    ax2.set_ylim(0, 1050)
    ax2.grid(False)
    ax.set_title("Training: reward and how long it stays up", loc="left")

    its = sorted({k[2] for k in summ.index}, key=te.micro_order)
    names = [("pub. vs" if i == -1 else "pub. α" if i == -2 else str(i)) for i in its]
    x = np.arange(len(its))
    for ax, vx, col, title in (
        (axes[0, 1], M_FILM_VX, "speed_fwd", "speed along heading (m/s)"),
        (axes[1, 0], 0.15, "speed_fwd", "speed along heading (m/s)"),
        (axes[0, 2], M_FILM_VX, "abs_yaw", "|heading change| by 12 s (deg)"),
    ):
        for j, mode in enumerate(te.MICRO_MODES):
            s = summ.loc[mode].loc[vx].reindex(its)
            ax.bar(x + (j - 0.5) * 0.4, s[col], 0.4, color=M_MODE_COLOR[mode], label=mode)
            for xi, (v, fl) in enumerate(zip(s[col], s.falls, strict=True)):
                if fl != "0/5":
                    y = max(v, 0) if np.isfinite(v) else 0
                    ax.text(xi + (j - 0.5) * 0.4, y, f"falls\n{fl}", ha="center",
                            va="bottom", fontsize=7, color=theme.BAD)  # fmt: skip
        top = np.nanmax(summ.xs(vx, level="vx")[col].to_numpy(dtype=float))
        ax.set_ylim(0, max(top, vx if col != "abs_yaw" else 45) * 1.25)
        if col == "speed_fwd" and top < te.MICRO_SPEED_MIN:
            v = summ.xs(vx, level="vx").verdict.value_counts()
            ax.text(0.5, 0.5, "no checkpoint walks at this speed:\n" + ", ".join(
                f"{k} x{n}" for k, n in v.items()), transform=ax.transAxes, ha="center",
                va="center", fontsize=10, color=theme.MUTED)  # fmt: skip
        ax.set_xticks(x, names, fontsize=8, rotation=45)
        ax.set_xlabel("checkpoint (PPO iteration); pub. vs = shipped velstand, α = alpha_walking")
        ax.set_ylabel(title)
        ax.legend(loc="upper left", fontsize=9)
        ax.set_title(f"Walk test at {vx:g} m/s: {title.split(' (')[0]}", loc="left")
        if col == "abs_yaw":
            ax.axhline(45, color=theme.MUTED, lw=0.8, ls=":")
        else:
            ax.axhline(vx, color=theme.MUTED, lw=0.8, ls=":")
    fell = te.micro_push_table(push).sort_index()
    rec = te.micro_push_table(push, "recovered").sort_index()
    cmap = LinearSegmentedColormap.from_list("falls", [theme.BG, theme.BAD])
    for ax, mode in ((axes[1, 1], M_FILM_MODE), (axes[1, 2], "reference")):
        f = fell.loc[(mode, M_FILM_VX)].reindex(its)
        u = rec.loc[(mode, M_FILM_VX)].reindex(its)
        ax.imshow(f.to_numpy().T, cmap=cmap, vmin=0, vmax=8, aspect="auto")
        for (c, rr), v in np.ndenumerate(f.to_numpy()):
            ax.text(c, rr, f"{v}\n{u.to_numpy()[c, rr]}", ha="center", va="center", fontsize=7.5,
                    color=theme.FG, linespacing=0.9)  # fmt: skip
        ax.set_xticks(range(len(its)), names, fontsize=8, rotation=45)
        ax.set_yticks(range(len(f.columns)), [f"{c} m/s" for c in f.columns])
        ax.set_title(f"Shove test, {mode}, {M_FILM_VX:g} m/s: falls (top) / recovered by 12 s, "
                     "of 8", loc="left", fontsize=10.5)  # fmt: skip
        ax.grid(False)
    fig.suptitle(f"Microduck {run} retrain ({te.MICRO_RUNS[run]['task']}): what each checkpoint "
                 "does", x=0.01, ha="left", fontsize=14)  # fmt: skip
    fig.tight_layout(rect=(0, 0.01, 1, 0.97))
    fig.savefig(path, dpi=100)
    img = compose.figure_to_array(fig)
    plt.close(fig)
    return img


# --- the velstand run (walk + get up): a get-up chapter, play-through falls, its own panel ------
V_SHOVE = 1.0  # m/s: 0.6 rarely fells the velstand checkpoints; at 1.0 most fall, then get up
V_GRID_START = ("home face-up", 0)  # the get-up grid: every policy from the same start
V_CLOSE_START = ("rj side", 0)  # the close-ups: random joints, on its side (post-fall-like)
V_GRID_SLOW, V_GRID_SIM_S = 0.25, 2.5  # the get-up grid: the first 2.5 s at 0.25x (10 s)
V_SHOW_REFS = (-1,)  # shipped velstand fills the 8th grid slot


def v_short(it: int) -> str:
    return {-1: "pub. vs", -2: "pub. α", te.OUR_WALK: "walk 3999"}.get(it, str(it))


def m_capture_getup(onnx, run: str, mode: str, start: tuple[str, int], models):
    """One get-up start (te.getup_run) with state at every physics step."""
    from ducks import microduck as md

    fam = next(f for f in te.GETUP_FAMILIES if f[0] == start[0])
    rows = {k: [] for k in ("t", "qpos", "qvel", "ctrl", "torque", "k", "counter")}

    def grab(s) -> None:
        rows["t"].append(s.data.time)
        rows["qpos"].append(s.data.qpos.copy())
        rows["qvel"].append(s.data.qvel.copy())
        rows["ctrl"].append(s.bam_ctrl.q_target.copy())
        rows["torque"].append(s.data.ctrl.copy())
        rows["k"].append(s.k - 1)
        rows["counter"].append(s.counter)

    recs = te.getup_run(onnx, run, mode, fam, start[1], lambda cfg: models[mode], grab)
    gc.collect()
    m = {**te.classify_getup(recs), "getup": True, "family": fam[0], "fall_t": None,
         "dur": te.GETUP_S, "kick": None, "mode": "gets up"}  # fmt: skip
    a = {k: np.array(v) for k, v in rows.items()}
    run_ = viz.FineRun(models[mode], None, a["t"], a["qpos"], a["qvel"], a["ctrl"], a["k"],
                       a["counter"], duck="micro", dt=md.SIM_DT, torque=a["torque"])  # fmt: skip
    return run_, m


def v_tests(it: int, summ, push, getup, bench) -> dict:
    """Every test number a velstand close-up panel shows, for one policy."""
    out = {}
    for mode in te.MICRO_MODES:
        s = summ.loc[(mode, M_FILM_VX, it)]
        p = push[(push["mode"] == mode) & (push.vx == M_FILM_VX) & (push.iteration == it)
                 & (push.magnitude == V_SHOVE)]  # fmt: skip
        g = getup[(getup["mode"] == mode) & (getup.iteration == it)]
        out[mode] = dict(falls=s.falls, fwd=s.speed_fwd, yaw=s.yaw_deg, sf=int(p.fell.sum()),
                         su=int((p.fell & p.upright_end).sum()), gu=int(g.upright_end.sum()),
                         gn=len(g), gt=float(g.t_up.median()))  # fmt: skip
    if bench is not None and it in set(bench.iteration):
        b = bench[bench.iteration == it]
        rise = b[(b.battery == "rise") & (b.metric == "rec")].value.mean()
        pb = b[(b.battery == "push") & (b.case == f"push {V_SHOVE} m/s")].set_index("metric")
        out["bench"] = dict(rise=rise, fell=pb.value.get("fell", np.nan),
                            rec=pb.value.get("rec_of_fell", np.nan))  # fmt: skip
    return out


def v_panel(it: int, m: dict, tests: dict, tm: pd.DataFrame, last: int) -> np.ndarray:
    """The velstand close-up's right-hand panel."""
    from train_progress import MICRO_TASKS

    W, H = PANEL[1], PANEL[0]
    ours = it in tm.index and it >= 0
    walk_steps = MICRO_TASKS["walk"]["iterations"] * M_STEPS_PER_ITER
    if ours:
        row = tm.loc[it]
        terms = sorted((k for k in tm.columns if k.startswith("Episode_Reward/")),
                       key=lambda k: -abs(row[k]))[:10]  # fmt: skip
        vals = [row[k] * M_EPISODE_S for k in terms]
        top = max(abs(v) for v in vals) or 1.0
        n_terms = sum(k.startswith("Episode_Reward/") for k in tm.columns)

    def num(v: float, f: str) -> str:
        return format(v, f) if np.isfinite(v) else "n/a"

    def setup(fig, ax):
        ax.set_position((0, 0, 1, 1))
        fig.patch.set_facecolor(theme.BG)

    def draw(ax, i):
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.axis("off")
        txt = lambda x, y, s, size=12, color=theme.FG, **kw: ax.text(  # noqa: E731
            x, y, s, fontsize=size, color=color, va="center", **kw
        )
        box = lambda y, h: ax.add_patch(FancyBboxPatch(  # noqa: E731
            (20, y), W - 40, h, boxstyle="round,pad=0,rounding_size=8", fc=theme.PANEL,
            ec=theme.LINE))  # fmt: skip
        if ours:
            steps = (it + 1) * M_STEPS_PER_ITER
            txt(24, 26, f"PPO iteration {it} / {last} (VelStand)", 12, theme.MUTED, **MONO)
            txt(24, 56, f"{steps / 1e6:.1f} M steps of get-up practice", 22, theme.ACCENT,
                weight="semibold")  # fmt: skip
            txt(24, 84, f"on top of our walk's {walk_steps / 1e6:.1f} M (its warm start)", 10.5,
                theme.MUTED)  # fmt: skip
            box(100, 62)
            txt(36, 118, f"training reward {row['Train/mean_reward']:6.1f}  episode "
                f"{row['Train/mean_episode_length']:4.0f}/1000 steps", 11.5, **MONO)  # fmt: skip
            txt(36, 145, "rsl_rl: random commands, rough floor, shoves, prone spawns", 10,
                theme.MUTED)  # fmt: skip
        else:
            txt(24, 26, m_label(it), 12, theme.MUTED, **MONO)
            txt(24, 56, "Pollen's shipped policy", 22, theme.FG, weight="semibold")
            txt(24, 84, "reference: not part of our run", 10.5, theme.MUTED)
        box(174, 196)
        txt(36, 192, "our tests (MicroduckSim, CPU)", 10.5, theme.MUTED)
        y = 216
        rows = (("walk 0.3", "w"), (f"shove {V_SHOVE:.1f}", "s"), ("get-up", "g"))
        for label, key in rows:
            for mode in te.MICRO_MODES:
                t = tests[mode]
                if key == "w":
                    s = f"falls {t['falls']} fwd {num(t['fwd'], '+.3f')} turn {t['yaw']:+4.0f}°"
                elif key == "s":
                    s = f"fell {t['sf']}/8, up again {t['su']}"
                else:
                    s = f"upright {t['gu']}/{t['gn']}, median {num(t['gt'], '.2f')} s"
                txt(36, y, f"{label:9s} {mode:10s} {s}", 10.5, M_MODE_COLOR[mode], **MONO)
                y += 25
        col = theme.ACCENT if m["upright_end"] else theme.BAD
        txt(24, 392, f"this start ({M_FILM_MODE}): {m['family']}", 13.5, col, weight="semibold")
        yy = 418
        for chunk in _wrap(m_describe(m), 64):
            txt(24, yy, chunk, 11.5)
            yy += 20
        txt(24, 460, "Pollen's velstand_bench.py (GPU, flat, training DR, 32 envs a case)", 10,
            theme.MUTED)  # fmt: skip
        b = tests.get("bench")
        if b is None:
            txt(24, 486, "not benchmarked", 10.5, **MONO)
        else:
            txt(24, 478, f"rise (6 families): {num(b['rise'], '.0f')} % upright at 12 s", 10.5,
                **MONO)  # fmt: skip
            txt(24, 496, f"push {V_SHOVE:.1f} m/s: {num(b['fell'], '.0f')} % fell, "
                f"{num(b['rec'], '.0f')} % of those up again", 10.5, **MONO)  # fmt: skip
        if ours:
            txt(24, 526, f"where the score comes from (10 largest of {n_terms} terms)", 10.5,
                theme.MUTED)  # fmt: skip
            for j, (k, v) in enumerate(zip(terms, vals, strict=True)):
                yy = 547 + j * 16.5
                txt(24, yy, k.split("/")[-1], 8.5, **MONO)
                ax.add_patch(plt.Rectangle((330, yy - 5), 130 * v / top, 10,
                             color=theme.ACCENT if v >= 0 else theme.ACCENT_2, lw=0))  # fmt: skip
                txt(W - 24, yy, f"{v:8.2f}", 8.5, theme.MUTED, ha="right", **MONO)

    return compose.chart_frames(1, draw, PANEL, setup_fn=setup)[0]


def v_chart(tm, summ, push, getup, bench, run: str, path) -> np.ndarray:
    fig, axes = plt.subplots(2, 3, figsize=(20, 10.5), dpi=100)
    its = sorted({k[2] for k in summ.index}, key=te.micro_order)
    names = [v_short(i) for i in its]
    x = np.arange(len(its))
    xlab = "checkpoint (PPO iteration); pub. vs / α = shipped velstand / alpha_walking"
    ax = axes[0, 0]
    r, ln = tm["Train/mean_reward"], tm["Train/mean_episode_length"]
    ax.plot(r.index, r, color=theme.ACCENT, lw=0.5, alpha=0.4)
    ax.plot(r.index, r.rolling(50, min_periods=1).mean(), color=theme.ACCENT, lw=2)
    ax.set_xlabel(f"PPO iteration ({M_STEPS_PER_ITER:,} simulated control steps each)")
    ax.set_ylabel("training mean episode reward", color=theme.ACCENT)
    ax2 = ax.twinx()
    ax2.plot(ln.index, ln.rolling(50, min_periods=1).mean(), "--", color=theme.FG, lw=1.2)
    ax2.set_ylabel("episode length (of 1000 steps), dashed")
    ax2.set_ylim(0, 1050)
    ax2.grid(False)
    ax.set_title("Training: reward and episode length", loc="left")

    for ax, col, title in ((axes[0, 1], "speed_fwd", "speed along heading (m/s)"),
                           (axes[0, 2], "abs_yaw", "|heading change| by 12 s (deg)")):  # fmt: skip
        for j, mode in enumerate(te.MICRO_MODES):
            s = summ.loc[mode].loc[M_FILM_VX].reindex(its)
            ax.bar(x + (j - 0.5) * 0.4, s[col], 0.4, color=M_MODE_COLOR[mode], label=mode)
            for xi, (v, fl) in enumerate(zip(s[col], s.falls, strict=True)):
                if fl != "0/5":
                    y = max(v, 0) if np.isfinite(v) else 0
                    ax.text(xi + (j - 0.5) * 0.4, y, f"falls\n{fl}", ha="center", va="bottom",
                            fontsize=7, color=theme.BAD)  # fmt: skip
        ax.axhline(M_FILM_VX if col == "speed_fwd" else 45, color=theme.MUTED, lw=0.8, ls=":")
        ax.set_xticks(x, names, fontsize=8, rotation=45)
        ax.set_xlabel(xlab)
        ax.set_ylabel(title)
        ax.legend(loc="upper left", fontsize=9)
        ax.set_title(f"Walk test at {M_FILM_VX:g} m/s: {title.split(' (')[0]}", loc="left")

    ax = axes[1, 0]
    p = push[push.vx == M_FILM_VX].assign(rec=lambda d: d.fell & d.upright_end)
    g = p.groupby(["mode", "iteration"])[["fell", "rec"]].sum()
    n = int(p.groupby(["mode", "iteration"]).size().max())
    for j, mode in enumerate(te.MICRO_MODES):
        gm = g.loc[mode].reindex(its)
        xx = x + (j - 0.5) * 0.4
        ax.bar(xx, gm.fell, 0.4, fc="none", ec=M_MODE_COLOR[mode], lw=1.2,
               label=f"{mode}: falls (outline)")  # fmt: skip
        ax.bar(xx, gm.rec, 0.4, color=M_MODE_COLOR[mode], label=f"{mode}: up again by 12 s")
    ax.set_xticks(x, names, fontsize=8, rotation=45)
    ax.set_xlabel(xlab)
    ax.set_ylabel(f"shove runs (of {n})")
    ax.set_ylim(0, g.fell.max() * 1.45)
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    ax.set_title(f"Shove test (0.3-1.2 m/s, 8 directions), walking {M_FILM_VX:g} m/s",
                 loc="left")  # fmt: skip

    ax = axes[1, 1]
    gu = getup.groupby(["mode", "iteration"]).upright_end.sum()
    ng = int(getup.groupby(["mode", "iteration"]).size().max())
    for j, mode in enumerate(te.MICRO_MODES):
        v = gu.loc[mode].reindex(its)
        ax.bar(x + (j - 0.5) * 0.4, v, 0.4, color=M_MODE_COLOR[mode], label=mode)
    ax.set_ylim(0, ng * 1.3)
    ax.set_xticks(x, names, fontsize=8, rotation=45)
    ax.set_xlabel(xlab)
    ax.set_ylabel(f"upright at {te.GETUP_S:g} s (of {ng})")
    ax.legend(loc="upper left", fontsize=9, ncol=2)
    ax.set_title("Get-up test: 6 lying starts x 4, zero command", loc="left")

    ax = axes[1, 2]
    if bench is not None:
        rise = bench[(bench.battery == "rise") & (bench.metric == "rec")]
        rise = rise.groupby("iteration").value.mean().reindex(its)
        pb = bench[(bench.battery == "push") & (bench.case == f"push {V_SHOVE} m/s")]
        pb = pb.pivot_table(index="iteration", columns="metric", values="value").reindex(its)
        ax.bar(x, rise, 0.6, color=theme.ACCENT, label="rise: % upright at 12 s (6 families)")
        ax.plot(x, pb["fell"], "o", color=theme.FG, ms=6,
                label=f"push {V_SHOVE:g} m/s: % fell")  # fmt: skip
        ax.plot(x, pb["rec_of_fell"], "D", color=theme.ACCENT_2, ms=5,
                label=f"push {V_SHOVE:g} m/s: % of falls up at 12 s")  # fmt: skip
        ax.set_ylim(0, 125)
        ax.legend(loc="upper left", fontsize=8, ncol=1)
    ax.set_xticks(x, names, fontsize=8, rotation=45)
    ax.set_xlabel(xlab)
    ax.set_ylabel("%")
    ax.set_title("Pollen's velstand_bench.py (GPU, 32 envs per case)", loc="left")
    fig.suptitle(f"Microduck {run} retrain ({te.MICRO_RUNS[run]['task']}, warm start from our "
                 "walk): what each checkpoint does", x=0.01, ha="left", fontsize=14)  # fmt: skip
    fig.tight_layout(rect=(0, 0.01, 1, 0.97))
    fig.savefig(path, dpi=100)
    img = compose.figure_to_array(fig)
    plt.close(fig)
    return img


def main_velstand(run: str = "velstand") -> None:
    media = get_duck("micro").media_dir
    ev = pd.read_parquet(te.out_path("micro", run))
    push = pd.read_parquet(te.push_path("micro", run))
    getup = pd.read_parquet(te.getup_path(run))
    bench = pd.read_parquet(te.bench_path()) if te.bench_path().exists() else None
    summ = te.summarize_micro(ev)
    tm = te.training_metrics("micro", run)
    paths = dict(te.micro_policies(run))
    last = max(i for i in paths if i >= 0)
    show = [i for i in te.MICRO_RUNS[run]["show"] if i in paths] + list(V_SHOW_REFS)
    chart = v_chart(tm, summ, push, getup, bench, run, media / f"training_{run}_chart.png")

    models = m_runs_models(run)
    runs, pushed, lying, close = {}, {}, {}, {}
    for it in show:
        sel = ev[(ev.iteration == it) & (ev["mode"] == M_FILM_MODE) & (ev.vx == M_FILM_VX)]
        typical = sel[sel.verdict == summ.loc[(M_FILM_MODE, M_FILM_VX, it), "verdict"]]
        seed = int(typical.seed.min())
        print(f"capturing {m_label(it)} (seed {seed}: {typical.verdict.iloc[0]}) ...", flush=True)
        runs[it] = m_capture(paths[it], run, M_FILM_MODE, seed, models)
        pushed[it] = m_capture(paths[it], run, M_FILM_MODE, 0, models,
                               kick=(V_SHOVE, M_SHOVE_DIRECTION))  # fmt: skip
        lying[it] = m_capture_getup(paths[it], run, M_FILM_MODE, V_GRID_START, models)
        close[it] = m_capture_getup(paths[it], run, M_FILM_MODE, V_CLOSE_START, models)

    curve = m_curve_cell(tm, [i for i in show if i >= 0], text_top=True)
    n_lying = round(V_GRID_SIM_S / V_GRID_SLOW * FPS)

    def grid_chapter(captured: dict, getting_up: bool = False) -> Iterator[np.ndarray]:
        if getting_up:
            cells = []
            for it in show:
                run_, m = captured[it]
                idx = m_indices(run_, m, V_GRID_SLOW, 0.0, V_GRID_SIM_S)
                cell = m_grid_cell(it, run_, m, idx=idx, n=n_lying, static=True)
                for f in cell:
                    f[:] = compose.label(f, f"{V_GRID_SLOW:g}×", pos="tr", size=15, mono=True)
                cells.append(cell)
        else:
            cells = [m_grid_cell(it, *captured[it]) for it in show]
        yield from m_grid(cells, curve)

    title = "Microduck learning to get up (velstand run)"
    sub = (f"{last + 1:,} PPO iterations, warm-started from our walk: what each checkpoint "
           "does")  # fmt: skip

    def film() -> Iterator[np.ndarray]:
        yield from cards.title_card(NN, title, sub, size=render.WIDE, fps=FPS)
        yield from caption("Same start, same command",
                           f"Every policy walks forward at {M_FILM_VX:g} m/s · physics: "
                           f"{M_FILM_MODE} (backlash, the 70-geom VelStand robot)")  # fmt: skip
        print("grid ...", flush=True)
        yield from grid_chapter(runs)
        yield from caption(f"Now shove it: {V_SHOVE:.1f} m/s sideways at 4 s and 8 s",
                           "From iteration 100 training lets it lie: the episode ends only "
                           "after 8 s down.")  # fmt: skip
        print("shove grid ...", flush=True)
        yield from grid_chapter(pushed)
        yield from caption("Lying on its back: get up",
                           f"Zero command, same start for every policy · first "
                           f"{V_GRID_SIM_S:g} s at {V_GRID_SLOW:g}× speed")  # fmt: skip
        print("get-up grid ...", flush=True)
        yield from grid_chapter(lying, getting_up=True)
        for it in show:
            print(f"close-up {it} ...", flush=True)
            panel = v_panel(it, close[it][1], v_tests(it, summ, push, getup, bench), tm, last)
            yield from m_closeup(it, *close[it], summ, tm, push, last, panel=panel)
        yield from video.fade(video.hold(fit(chart), 8.0, FPS), n_in=6)
        yield from cards.end_card(NN, size=render.WIDE, fps=FPS)

    print("gif ...", flush=True)
    gif = media / f"training_{run}.gif"
    video.write_gif(gif, grid_chapter(lying, getting_up=True), fps=FPS, gif_fps=10, width=720)
    n = [0]

    def counted(frames: Iterator[np.ndarray]) -> Iterator[np.ndarray]:
        for f in frames:
            n[0] += 1
            yield f

    mp4 = media / f"training_{run}.mp4"
    video.write_mp4(mp4, counted(film()), fps=FPS)
    print(f"{mp4.name}: {n[0] / FPS:.1f} s ({n[0]} frames, {mp4.stat().st_size / 1e6:.1f} MB); "
          f"{gif.name}: {gif.stat().st_size / 1e6:.2f} MB")  # fmt: skip


def main_micro(run: str = "walk") -> None:
    get_duck("micro").require("training_video")
    if te.MICRO_RUNS[run].get("getup"):
        return main_velstand(run)
    media = get_duck("micro").media_dir
    ev = pd.read_parquet(te.out_path("micro", run))
    push = pd.read_parquet(te.push_path("micro", run))
    summ = te.summarize_micro(ev)
    tm = te.training_metrics("micro", run)
    paths_by_it = dict(te.checkpoints("micro", run))
    show = [i for i in te.MICRO_RUNS[run]["show"] if i in paths_by_it]
    last = max(paths_by_it)
    chart = m_chart(tm, summ, push, run, media / f"training_{run}_chart.png")

    models = m_runs_models(run)
    runs, pushed = {}, {}
    for it in show:
        sel = ev[(ev.iteration == it) & (ev["mode"] == M_FILM_MODE) & (ev.vx == M_FILM_VX)]
        typical = sel[sel.verdict == summ.loc[(M_FILM_MODE, M_FILM_VX, it), "verdict"]]
        seed = int(typical.seed.min())
        print(f"capturing iteration {it} (seed {seed}: {typical.verdict.iloc[0]}) ...", flush=True)
        runs[it] = m_capture(paths_by_it[it], run, M_FILM_MODE, seed, models)
        pushed[it] = m_capture(paths_by_it[it], run, M_FILM_MODE, 0, models,
                               kick=(M_SHOVE, M_SHOVE_DIRECTION))  # fmt: skip

    curve = m_curve_cell(tm, show)
    title = f"Microduck learning to walk ({run} run)"
    sub = f"{last + 1:,} PPO iterations on one GPU: what each checkpoint does"

    def grid_chapter(captured: dict) -> Iterator[np.ndarray]:
        cells = [m_grid_cell(it, *captured[it]) for it in show]  # 7 x 97 MB
        yield from m_grid(cells, curve)

    def film() -> Iterator[np.ndarray]:
        """The whole film, streamed chapter by chapter (nothing longer than a grid's cells
        is ever held in memory)."""
        yield from cards.title_card(NN, title, sub, size=render.WIDE, fps=FPS)
        yield from caption("Same start, same command",
                           f"Every checkpoint walks forward at {M_FILM_VX:g} m/s · physics: "
                           f"{M_FILM_MODE} (backlash, the training robot)")  # fmt: skip
        print("grid ...", flush=True)
        yield from grid_chapter(runs)
        shove = f"Now shove it: {M_SHOVE:g} m/s sideways at 4 s and 8 s"
        yield from caption(shove, "Training shoves it up to 0.3 m/s along x and y every 3-6 s.")
        print("shove grid ...", flush=True)
        yield from grid_chapter(pushed)
        for it in show:
            print(f"close-up {it} ...", flush=True)
            yield from m_closeup(it, *runs[it], summ, tm, push, last)
        yield from video.fade(video.hold(fit(chart), 8.0, FPS), n_in=6)
        yield from cards.end_card(NN, size=render.WIDE, fps=FPS)

    print("gif ...", flush=True)
    gif = media / f"training_{run}.gif"
    # moving cameras over the checker floor make a heavy GIF: 7 s at 10 fps stays < 5 MB
    video.write_gif(gif, itertools.islice(grid_chapter(runs), round(7 * FPS)), fps=FPS,
                    gif_fps=10, width=720)  # fmt: skip
    n = [0]

    def counted(frames: Iterator[np.ndarray]) -> Iterator[np.ndarray]:
        for f in frames:
            n[0] += 1
            yield f

    mp4 = media / f"training_{run}.mp4"
    video.write_mp4(mp4, counted(film()), fps=FPS)
    print(f"{mp4.name}: {n[0] / FPS:.1f} s ({n[0]} frames, {mp4.stat().st_size / 1e6:.1f} MB); "
          f"{gif.name}: {gif.stat().st_size / 1e6:.2f} MB")  # fmt: skip


if __name__ == "__main__":
    ap = add_duck_arg(argparse.ArgumentParser())
    ap.add_argument("--run", default="walk", help="Microduck training run (walk, velstand)")
    a = ap.parse_args()
    if a.duck == "micro":
        main_micro(a.run)
    else:
        main(a.duck)
