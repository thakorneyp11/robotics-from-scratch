"""training.mp4 / training.gif / training_chart.png: the duck learning to walk.

uv run python training_video.py [--duck open]   (after train_progress.py and training_eval.py)
  -> media/<duck>/training.mp4, training.gif, training_chart.png

  1. every checkpoint side by side, same start, same command (0.15 m/s forward)
  2. one close-up per checkpoint: its training score, our test results and how it fails;
     falls are replayed at 0.25x around the moment the trunk tips over
  3. the chart: training reward and episode length vs PPO iteration, and what each
     checkpoint does in our test
"""

import argparse

import common  # noqa: F401
from common import cards, compose, paths, render, theme, video

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import training_eval as te
import viz
from duck import SIM_DT, Config, DuckSim, load_model
from ducks import add_duck_arg, get_duck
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
                                    fc=theme.PANEL, ec="#2A3340"))  # fmt: skip
        txt(36, 130, "training score (brax eval, random commands)", 10.5, theme.MUTED)
        txt(36, 166, f"reward {row.train_reward:8.1f}", 16, **MONO)
        txt(36, 202, f"episode {row.train_ep_len:5.0f} / 1000 steps before falling or timing out",
            11, theme.MUTED)  # fmt: skip
        ax.add_patch(FancyBboxPatch((20, 244), W - 40, 160, boxstyle="round,pad=0,rounding_size=8",
                                    fc=theme.PANEL, ec="#2A3340"))  # fmt: skip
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

    panel = compose.chart_frames(len(duck), draw, PANEL, setup_fn=setup)
    clip = [np.concatenate([a, b], axis=1) for a, b in zip(duck, panel, strict=True)]
    return video.fade(clip, n_in=5, n_out=4)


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


if __name__ == "__main__":
    main(add_duck_arg(argparse.ArgumentParser()).parse_args().duck)
