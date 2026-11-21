"""01 · duck-brain: what happens between the duck's IMU and its motors?

Two parts. First the Open Duck set, into media/open/ (only --duck open renders here):
  hero.gif        the duck walking + the live stack (IMU -> obs -> policy -> targets -> motors)
  long.mp4        title, the traced walk, the control-rate race, the ablation race,
                  results, the stack map, end card
  chart.png       control rate vs speed, sim-vs-robot settings, one joint's chain
  stack_map.png   (from stack_map.py)
  explainer.mp4   one control step, one stage per chapter (explainer.py)
  how_it_works.mp4, sensor_map.png
                  the slow, deep version: every sensor, the network layer by layer, the
                  actuators (how_it_works.py)

Then compare.py: the Open Duck vs Microduck comparison, written to media/hero.gif,
media/long.mp4 and media/chart.png, the project contract `make demo` checks.

The Microduck's own media (explainer, how_it_works, skills, training films) are not
re-rendered here: they come from their scripts (explainer.py / how_it_works.py / skills.py /
training_video.py --duck micro), and compare.py reads their data (data/micro/*.parquet, the
training checkpoints) and skills.mp4 as they are. Re-run those scripts when their inputs
change (README "Files" lists which writes what).

Run:  make demo P=01-duck-brain   (clones the pinned vendor repos on first run)
      uv run python demo.py [--duck open]
"""

import argparse
import trace

import common  # noqa: F401  (headless GL + ffmpeg setup; import before mujoco)
from common import cards, compose, paths, render, theme, video

import check_parity
import experiments
import explainer
import how_it_works
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import pandas as pd
import report
import stack_map
import viz
from duck import JOINTS, SIM_DT, Config, DuckSim, cols
from ducks import add_duck_arg, get_duck
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageDraw

FPS = 25  # 2 control steps per frame at 50 Hz
NN = paths.project_number(__file__)
MEDIA_ROOT = paths.media_dir(__file__)  # the contract files make demo checks
TITLE = "duck-brain"
QUESTION = "What happens between a walking robot's IMU and its motors, 50 times a second?"

DUCK_SIZE = (720, 720)
DIAG_SIZE = (720, 560)
LANE_SIZE = (212, 1280)
KNEE = JOINTS.index("left_knee")
WALK_CAM = dict(lookat=(0.45, 0.0, 0.19), distance=1.75, azimuth=84, elevation=-11)
LANE_CAM = dict(lookat=(0.42, 0.0, 0.17), distance=0.86, azimuth=90, elevation=-5)


# --- rendering -------------------------------------------------------------------------
def render_qpos(model, qpos: np.ndarray, size, cam: dict) -> list[np.ndarray]:
    data = mujoco.MjData(model)
    out = []
    with render.Renderer(model, size, camera=render.free_camera(**cam)) as r:
        for q in qpos:
            data.qpos[:] = q
            mujoco.mj_forward(model, data)
            out.append(r.render(data))
    return out


def lane_run(model, seconds: float, **cfg) -> tuple[np.ndarray, np.ndarray]:
    """qpos sampled at exactly FPS in sim time (independent of the control rate)."""
    every = round(1 / (FPS * SIM_DT))
    qpos: list[np.ndarray] = []
    sim = DuckSim(Config(command=experiments.command, **cfg), model=model)

    def grab(s):
        if s.counter % every == 0:
            qpos.append(s.data.qpos.copy())

    sim.run(seconds, on_physics=grab)
    q = np.array(qpos)
    return q, np.arange(len(q)) / FPS


# --- the live stack diagram ----------------------------------------------------------
LAYERS = ("IMU", "Observation", "Policy", "Targets", "Motors")
STAGE_OF = {"IMU": "sense", "Observation": "obs", "Policy": "policy", "Targets": "act",
            "Motors": "physics"}  # fmt: skip


FOOTER = "position PD in MuJoCo, kp 13.37 · µs = wall-clock on this PC"


def stack_frames(
    df: pd.DataFrame, steps: np.ndarray, lit: np.ndarray | None = None, footer: str = FOOTER,
    duck: str = "open",
) -> list[np.ndarray]:  # fmt: skip
    """One diagram per video frame; `steps` are the control-step rows to show and `lit`
    the layer to highlight per frame (default: a sweep, one layer per two frames).
    duck="micro" reads a Microduck trace: projected gravity instead of the accelerometer,
    the 61-D observation (command, no clock or feet), target = q0 + 1.0 x action unfiltered."""
    micro = duck == "micro"
    obs, act, tgt = cols(df, "obs_"), cols(df, "action."), cols(df, "target.")
    ctrl, qj = cols(df, "ctrl."), cols(df, "joint_pos.")
    gyro, acc = cols(df, "gyro_"), cols(df, "gravity_" if micro else "accel_raw_")
    scale = get_duck(duck).action_scale
    contacts, cmd = cols(df, "contacts_"), cols(df, "command_")
    us = {s: df[f"us_{s}"].to_numpy() for s in STAGE_OF.values()}
    W, H = DIAG_SIZE[1], DIAG_SIZE[0]
    mono = dict(family="JetBrains Mono")
    top, box_h, gap = 92, 112, 14

    def setup(fig, ax):
        ax.set_position((0, 0, 1, 1))
        fig.patch.set_facecolor(theme.BG)

    def draw(ax, i):
        k = steps[i]
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.axis("off")
        on_layer = lit[i] if lit is not None else (i // 2) % len(LAYERS)
        ax.text(24, 30, f"control step {k:4d}   t = {df.t.iloc[k]:5.2f} s", color=theme.FG,
                fontsize=13, va="center", **mono)  # fmt: skip
        ax.text(24, 58, f"cmd  vx {cmd[k, 0]:+.2f} m/s   yaw {cmd[k, 2]:+.2f} rad/s",
                color=theme.MUTED, fontsize=11.5, va="center", **mono)  # fmt: skip
        for j, name in enumerate(LAYERS):
            y = top + j * (box_h + gap)
            on = j == on_layer
            ax.add_patch(FancyBboxPatch((16, y), W - 32, box_h,
                         boxstyle="round,pad=0,rounding_size=10",
                         fc=theme.PANEL, ec=theme.ACCENT if on else theme.LINE,
                         lw=2.4 if on else 1.2))  # fmt: skip
            ax.text(32, y + 20, name, color=theme.ACCENT if on else theme.FG, fontsize=14,
                    weight="semibold", va="center")  # fmt: skip
            t_us = us[STAGE_OF[name]][k]
            if np.isfinite(t_us):
                ax.text(W - 32, y + 20, f"{t_us:6.1f} µs", color=theme.MUTED, fontsize=10.5,
                        ha="right", va="center", **mono)  # fmt: skip
            body = y + 48
            if name == "IMU":
                ax.text(32, body, "gyro  " + " ".join(f"{v:+6.2f}" for v in gyro[k]) + "  rad/s",
                        color=theme.FG, fontsize=11.5, va="center", **mono)  # fmt: skip
                line = (("grav  " + " ".join(f"{v:+6.2f}" for v in acc[k]) + "  unit vector")
                        if micro else
                        ("accel " + " ".join(f"{v:+6.2f}" for v in acc[k]) + "  m/s²"))  # fmt: skip
                ax.text(32, body + 30, line, color=theme.FG, fontsize=11.5, va="center",
                        **mono)  # fmt: skip
            elif name == "Observation":
                v = np.clip(np.abs(obs[k]) / 1.5, 0, 1)
                x0, cw = 32, (W - 64) / len(v)
                for n, a in enumerate(v):
                    ax.add_patch(plt.Rectangle((x0 + n * cw, body - 12), cw * 0.85, 24,
                                 color=theme.ACCENT, alpha=0.15 + 0.85 * a, lw=0))  # fmt: skip
                if micro:
                    line = (f"{obs.shape[1]} numbers   vx {cmd[k, 0]:+.2f}  yaw "
                            f"{cmd[k, 2]:+.2f}   no clock, no feet")  # fmt: skip
                else:
                    c, s = obs[k, -2:]
                    lf, rf = ("●" if contacts[k, m] else "○" for m in (0, 1))
                    line = f"101 numbers   phase cos {c:+.2f} sin {s:+.2f}   feet {lf}{rf}"
                ax.text(32, body + 34, line,
                        color=theme.FG, fontsize=11, va="center", **mono)  # fmt: skip
            elif name == "Policy":
                a = act[k]
                bw = (W - 64) / 14
                for n, val in enumerate(a):
                    hgt = np.clip(val, -2, 2) / 2 * 26
                    ax.add_patch(plt.Rectangle((32 + n * bw + 2, body + 6), bw - 4, -hgt,
                                 color=theme.ACCENT if n == KNEE else theme.FG,
                                 alpha=1.0 if n == KNEE else 0.55, lw=0))  # fmt: skip
                ax.plot([32, W - 32], [body + 6] * 2, color=theme.MUTED, lw=0.8)
                ax.text(32, body + 44, f"ONNX -> 14 actions   left_knee {a[KNEE]:+.3f}",
                        color=theme.FG, fontsize=11, va="center", **mono)  # fmt: skip
            elif name == "Targets":
                s = f"{scale:.1f}" if micro else "0.25"
                ax.text(32, body, f"q0 + {s} x {act[k, KNEE]:+.3f} = {tgt[k, KNEE]:.3f} rad",
                        color=theme.FG, fontsize=11.5, va="center", **mono)  # fmt: skip
                second = (f"no filter -> BAM target  {ctrl[k, KNEE]:.3f} rad" if micro
                          else f"speed clip -> ctrl  {ctrl[k, KNEE]:.3f} rad")  # fmt: skip
                ax.text(32, body + 30, second,
                        color=theme.FG, fontsize=11.5, va="center", **mono)  # fmt: skip
            else:  # Motors: the knee following its target over the last 2 s
                lo = max(0, k - 100)
                xs = np.linspace(32, W - 200, k - lo + 1)
                span = np.r_[ctrl[lo : k + 1, KNEE], qj[lo : k + 1, KNEE]]
                mid, rng = span.mean(), max(np.ptp(span), 0.2)

                def to_y(v, body=body, mid=mid, rng=rng):
                    return body + 14 - (v - mid) / rng * 40

                ax.plot(xs, to_y(ctrl[lo : k + 1, KNEE]), color=theme.ACCENT, lw=1.6)
                ax.plot(xs, to_y(qj[lo : k + 1, KNEE]), color=theme.FG, lw=1.2)
                ax.text(W - 32, body, f"target {ctrl[k, KNEE]:.3f}", color=theme.ACCENT,
                        fontsize=10.5, ha="right", va="center", **mono)  # fmt: skip
                ax.text(W - 32, body + 26, f"knee   {qj[k, KNEE]:.3f}", color=theme.FG,
                        fontsize=10.5, ha="right", va="center", **mono)  # fmt: skip
        ax.text(24, H - 22, footer, color=theme.MUTED, fontsize=9.5, va="center", **mono)

    return compose.chart_frames(len(steps), draw, DIAG_SIZE, setup_fn=setup)


# --- chart -----------------------------------------------------------------------------
def make_chart(exp: pd.DataFrame, df: pd.DataFrame, path) -> np.ndarray:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), dpi=100,
                             gridspec_kw={"width_ratios": [1.15, 1.0, 1.15]})  # fmt: skip
    ax = axes[0]
    e1 = exp[exp.exp.isin(["E1", "base"])]
    naive = e1[e1.phase_scale.isna()].groupby("control_hz").speed.mean()
    fixed = e1[e1.phase_scale.notna()].groupby("control_hz").speed.mean()
    fixed.loc[50.0] = naive.loc[50.0]
    fixed = fixed.sort_index()
    ax.plot(naive.index, naive.values, "o-", color=theme.MUTED, label="phase clock ticks per step")
    ax.plot(fixed.index, fixed.values, "o-", color=theme.ACCENT, label="phase clock in real time")
    ax.axvline(50, color=theme.FG, lw=0.8, ls=":")
    ax.set_xlabel("control rate (Hz)")
    ax.set_ylabel("forward speed (m/s), command 0.15")
    ax.set_title("Run the loop slower: the gait clock breaks", loc="left")
    ax.legend(loc="lower right", fontsize=10)

    ax = axes[1]
    names = ["baseline (vendor sim)", "accel offset 0", "robot phase order", "no speed clip",
             "robot loop (E2+E4+E5)", "no action history"]  # fmt: skip
    short = ["vendor\nsim", "accel +0\n(trained)", "robot\nphase", "no\nclip",
             "all robot\nsettings", "no action\nhistory"]  # fmt: skip
    g = exp.groupby("config").speed.mean()
    vals = [g[n] for n in names]
    colors = [theme.FG, theme.ACCENT, theme.MUTED, theme.MUTED, theme.ACCENT, theme.BAD]
    ax.bar(range(len(vals)), vals, color=colors, width=0.65)
    for x, v in enumerate(vals):
        ax.text(x, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=10,
                family="JetBrains Mono", color=theme.FG)  # fmt: skip
    ax.set_xticks(range(len(vals)), short, fontsize=9.5)
    ax.set_ylim(0, max(vals) * 1.15)
    ax.set_ylabel("forward speed (m/s), 50 Hz")
    ax.set_title("Sim settings vs robot settings", loc="left")

    ax = axes[2]
    w = (df.t >= 6.0) & (df.t < 7.5)
    t = df.t[w]
    ax.plot(t, df[f"target.{JOINTS[KNEE]}"][w], color=theme.MUTED, lw=1.2, label="q0 + 0.25·action")
    ax.plot(
        t, df[f"ctrl.{JOINTS[KNEE]}"][w], color=theme.ACCENT, lw=1.8, label="ctrl (speed-clipped)"
    )
    ax.plot(
        t, df[f"joint_pos.{JOINTS[KNEE]}"][w], color=theme.FG, lw=1.4, label="measured knee angle"
    )
    ax.set_xlabel("time (s)")
    ax.set_ylabel("left knee (rad)")
    ax.set_title("One joint, one second: action -> target -> motion", loc="left")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.35 * (hi - lo))
    ax.legend(loc="upper center", fontsize=9.5, ncol=3, handlelength=1.4, columnspacing=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    img = compose.figure_to_array(fig)
    plt.close(fig)
    return img


# --- the cut ---------------------------------------------------------------------------
def caption(text: str, sub: str, seconds: float = 2.5) -> list[np.ndarray]:
    """A section card: headline in FG, one measured sentence in MUTED, centred."""
    h, w = render.WIDE
    img = Image.new("RGB", (w, h), theme.rgb(theme.BG))
    draw = ImageDraw.Draw(img)
    draw.text((w // 2, h // 2 - 34), text, font=theme.font(50, weight="semibold"),
              fill=theme.rgb(theme.FG), anchor="mm")  # fmt: skip
    draw.text((w // 2, h // 2 + 34), sub, font=theme.font(26), fill=theme.rgb(theme.MUTED),
              anchor="mm")  # fmt: skip
    return video.fade(video.hold(np.asarray(img), seconds, FPS), n_in=6)


def fit(img: np.ndarray) -> np.ndarray:
    """Scale a still to fit inside WIDE, then letterbox."""
    h, w = img.shape[:2]
    k = min(render.WIDE[0] / h, render.WIDE[1] / w)
    return compose.letterbox(compose.resize(img, (round(h * k), round(w * k))), render.WIDE)


def race(model, specs: list[tuple[str, dict]], seconds: float) -> list[np.ndarray]:
    """Lanes stacked vertically, side view, each with a live distance readout."""
    lanes = []
    for name, cfg in specs:
        q, _ = lane_run(model, seconds, **cfg)
        frames = render_qpos(model, q, LANE_SIZE, LANE_CAM)
        x0 = q[0, 0]
        frames = [
            compose.label(f, f"x = {qq[0] - x0:5.2f} m", pos="br", mono=True, size=24,
                          color=theme.ACCENT)
            for f, qq in zip(frames, q, strict=True)
        ]  # fmt: skip
        lanes.append(compose.label_clip(frames, name, size=24))
    grid = compose.grid(lanes, cols=1, gap=8)
    return [compose.letterbox(f, render.WIDE) for f in grid]


HERO_CAM = dict(lookat=(0.78, 0.0, 0.14), distance=0.8, azimuth=200, elevation=-10)
SLOW = 0.1  # slow-motion playback speed
SLOW_WINDOW = (6.0, 6.8)  # s of sim time: about 1.5 strides


def slow_motion(run: viz.FineRun) -> list[np.ndarray]:
    """True slow motion from the 2 ms state: each 20 ms control step spans 5 frames, and
    the stack lights one stage per frame. The orange ghost is the duck at its targets."""
    step = round(viz.physics_steps_per_frame(FPS, SLOW))  # 2 physics steps per frame
    idx = np.arange(run.at(SLOW_WINDOW[0]), run.at(SLOW_WINDOW[1]), step)
    x = run.qpos[idx, 0].mean()
    cam = dict(lookat=(x, 0.0, 0.15), distance=0.8, azimuth=150, elevation=-12)
    r = viz.DuckRenderer(run, DUCK_SIZE, cam)
    duck = [r.frame(i, viz.Overlay(ghost=True, contacts=True)) for i in idx]
    r.close()
    duck = [compose.label(f, f"slow motion {SLOW:g}×  ·  orange ghost = motor targets",
                          pos="tl", size=20) for f in duck]  # fmt: skip
    k = np.maximum(run.k[idx], 0)
    counter = run.counter[idx]
    sub = counter - 10 * (k + 1)  # 1..10 physics steps into control step k
    lit = ((sub - 1) // 2) % len(LAYERS)
    note = f"{SLOW:g}× · 1 control step (20 ms) = 5 frames, one stage each"
    diag = stack_frames(run.df, k, lit=lit, footer=note)
    return [np.concatenate([a, b], axis=1) for a, b in zip(duck, diag, strict=True)]


def main(duck: str = "open") -> None:
    open_set(duck)  # returns before compare starts, so its frame lists are freed
    import compare  # lazily: compare imports demo's neighbours, and demo runs as __main__

    print("comparison ...", flush=True)
    compare.main()


def open_set(duck: str = "open") -> None:
    d = get_duck(duck)
    d.require("demo")
    MEDIA = d.media_dir
    print("parity gate ...", flush=True)
    check_parity.main(duck)  # the port must equal the vendor loop before anything is measured
    print("trace ...", flush=True)
    run = viz.fine_run()  # the trace walk, plus state at every 2 ms physics step
    df = run.df
    trace_file = trace.trace_path(duck)
    trace_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(trace_file)
    print("experiments ...", flush=True)
    experiments.main(duck)
    exp = pd.read_parquet(experiments.out_path(duck))
    stack_map.draw(MEDIA / "stack_map.png", d)
    chart = make_chart(exp, df, MEDIA / "chart.png")

    model = run.model
    qpos = cols(df, "qpos_")
    steps = np.arange(0, len(df), 2)  # 25 fps
    print(f"rendering walk ({len(steps)} frames) ...", flush=True)
    tag = "Open Duck Mini v2 · BEST_WALK_ONNX_2 · MuJoCo"
    duck = render_qpos(model, qpos[steps], DUCK_SIZE, WALK_CAM)
    duck = [compose.label(f, tag, pos="tl", size=20) for f in duck]
    diag = stack_frames(df, steps)
    walk = [np.concatenate([a, b], axis=1) for a, b in zip(duck, diag, strict=True)]

    print("rendering hero (front camera) ...", flush=True)
    lo = round(3.0 * FPS)  # 12 gait cycles of 0.54 s, walking towards the camera
    hero_steps = steps[lo : lo + round(12 * 0.54 * FPS)]
    front = render_qpos(model, qpos[hero_steps], DUCK_SIZE, HERO_CAM)
    front = [compose.label(f, tag, pos="tl", size=20) for f in front]
    hero = [np.concatenate([a, b], axis=1)
            for a, b in zip(front, diag[lo : lo + len(hero_steps)], strict=True)]  # fmt: skip
    video.write_gif(MEDIA / "hero.gif", video.fade(hero, n_in=5, n_out=5),
                    fps=FPS, gif_fps=20, width=840)  # fmt: skip

    print("rendering slow motion ...", flush=True)
    slow = slow_motion(run)

    print("rendering races ...", flush=True)
    rate_race = race(model, [
        ("50 Hz (as trained)", {}),
        ("41.7 Hz, phase clock ticks once per step", {"control_hz": 500 / 12}),
        ("41.7 Hz, phase clock kept in real time", {"control_hz": 500 / 12, "phase_scale": 1.2}),
    ], seconds=9.0)  # fmt: skip
    ablation_race = race(model, [
        ("vendor sim (accel x + 1.3)", {}),
        ("accel x + 0, as in training and on the robot", {"accel_offset": 0.0}),
        ("last three actions zeroed in the observation", {"zero_history": True}),
    ], seconds=9.0)  # fmt: skip

    g = exp.groupby("config").speed.mean()
    e1 = exp[exp.exp.isin(["E1"])]
    cut = video.concat(
        cards.title_card(NN, TITLE, QUESTION, size=render.WIDE, fps=FPS),
        walk,
        caption("Slow motion: one control step at a time",
                f"{SLOW:g}× speed. Sense, observe, decide, set targets, then the motors move."),
        slow,
        caption("What breaks first at 40 Hz?",
                f"Not balance ({int(e1.fell.sum())} falls in {len(e1)} runs, 31–62 Hz). "
                "The gait clock."),
        rate_race,
        caption("What the observation needs",
                "Without its last three actions the policy shuffles at "
                f"{g['no action history']:.3f} m/s."),
        ablation_race,
        video.fade(video.hold(fit(chart), 6.0, FPS), n_in=6),
        video.fade(video.hold(fit(np.asarray(Image.open(MEDIA / "stack_map.png").convert("RGB"))),
                              6.0, FPS), n_in=6),
        cards.end_card(NN, size=render.WIDE, fps=FPS),
    )  # fmt: skip
    video.write_mp4(MEDIA / "long.mp4", cut, fps=FPS)
    print(f"long.mp4: {len(cut) / FPS:.1f} s; hero frames {len(hero)}", flush=True)
    finale = walk[round(10 * FPS) : round(14 * FPS)]  # the full live stack, real time
    del cut, walk, slow, rate_race, ablation_race, hero, front, duck  # before the next renders

    print("rendering explainer ...", flush=True)
    lag, amp = report.knee_lag(df)
    n = explainer.make(run, MEDIA / "explainer.mp4", lag * 20, amp, stack_clip=finale)
    print(f"explainer.mp4: {n / FPS:.1f} s", flush=True)
    print("rendering how it works ...", flush=True)
    how_it_works.make(run, MEDIA / "how_it_works.mp4", stack_clip=finale,
                      poster=MEDIA / "sensor_map.png")  # fmt: skip
    print()
    report.main(d.name)


if __name__ == "__main__":
    main(add_duck_arg(argparse.ArgumentParser()).parse_args().duck)
