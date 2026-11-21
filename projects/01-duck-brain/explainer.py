"""explainer.mp4: the duck's control step, one stage per chapter.

Each chapter: the duck on the left (with an overlay for that stage), and on the right what
the stage does, its live numbers from the traced walk, and where it lives in the code.
The chapters below are Open Duck's; the Microduck's (--duck micro) are in micro_story.py and
use the same plumbing (chapter_clip, make).

Built by demo.py (make demo P=01-duck-brain). Every number shown is read from the run,
the model or the ONNX file at render time.

uv run python explainer.py [--duck open]   -> media/<duck>/explainer.mp4 (standalone, without
                                              demo.py's live-stack finale)
uv run python explainer.py --duck micro    -> media/micro/explainer.mp4, with its own finale
"""

import textwrap
from collections.abc import Callable
from dataclasses import dataclass, field

import common  # noqa: F401
from common import cards, compose, paths, render, theme, video

import matplotlib.pyplot as plt
import numpy as np
import onnx
import viz
from duck import ACTION_SCALE, JOINTS, OBS_SLICES, SIM_DT, _nb_steps_in_period, cols
from fetch_vendor import ONNX
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

FPS = 25
NN = paths.project_number(__file__)
DUCK = (720, 720)
PANEL = (720, 560)
W, H = PANEL[1], PANEL[0]
MONO = dict(family="JetBrains Mono")
BODY_TOP = 300
KNEE = JOINTS.index("left_knee")
SHORT = ["L hip yaw", "L hip roll", "L hip pitch", "L knee", "L ankle", "neck pitch",
         "head pitch", "head yaw", "head roll", "R hip yaw", "R hip roll", "R hip pitch",
         "R knee", "R ankle"]  # fmt: skip


@dataclass
class Chapter:
    title: str
    text: str
    refs: list[str]
    t0: float
    t1: float
    speed: float
    body: Callable  # body(ax, ctx) draws the stage-specific part of the panel
    overlay: viz.Overlay = field(default_factory=viz.Overlay)
    cam: dict = field(default_factory=lambda: dict(distance=0.85, azimuth=150, elevation=-12))
    look_z: float = 0.15  # camera target height, m
    track: bool = False  # camera target glides with the duck (else fixed at its mean x, y 0)


@dataclass
class Ctx:
    """What a chapter body needs for one frame."""

    i: int  # frame within chapter
    n: int  # frames in chapter
    p: int  # physics-step index into run
    k: int  # control-step row in run.df
    run: viz.FineRun
    a: dict  # per-run arrays (see _arrays)


def _arrays(run: viz.FineRun) -> dict:
    """Per-control-step arrays. acc = Open Duck's raw accelerometer; grav and torque = the
    Microduck's projected gravity and BAM motor torque (present when the trace has them)."""
    df = run.df
    a = {
        "gyro": cols(df, "gyro_"), "obs": cols(df, "obs_"),
        "act": cols(df, "action."), "tgt": cols(df, "target."), "ctrl": cols(df, "ctrl."),
        "q": cols(df, "joint_pos."), "qd": cols(df, "joint_vel."),
        "contacts": cols(df, "contacts_"), "t": df.t.to_numpy(), "cmd": cols(df, "command_"),
        "us": {s: df[f"us_{s}"].to_numpy() for s in ("sense", "obs", "policy", "act")},
    }  # fmt: skip
    for key, prefix in (("acc", "accel_raw_"), ("grav", "gravity_"), ("torque", "torque.")):
        if any(c.startswith(prefix) for c in df.columns):
            a[key] = cols(df, prefix)
    return a


def network_layers() -> list[int]:
    """Layer widths of the policy MLP, read from the ONNX weight shapes."""
    m = onnx.load(str(ONNX))
    mats = sorted((list(t.dims) for t in m.graph.initializer if len(t.dims) == 2),
                  key=lambda d: -d[0] if d[0] != 101 else -1e9)  # fmt: skip
    widths = [mats[0][0]]
    for a, b in mats:
        if a == widths[-1]:
            widths.append(b)
    return widths


# --- drawing helpers (pixel coordinates, y down) ----------------------------------------
def _txt(ax, x, y, s, size=12, color=theme.FG, mono=False, **kw):
    ax.text(x, y, s, fontsize=size, color=color, va="center", **(MONO if mono else {}), **kw)


def _box(ax, x, y, w, h, lit=False, fc=theme.PANEL):
    ec, lw = (theme.ACCENT, 2.2) if lit else (theme.LINE, 1.0)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=8", fc=fc,
                                ec=ec, lw=lw))  # fmt: skip


def _spark(ax, x, y, w, h, series, colors, lo, hi):
    ax.add_patch(plt.Rectangle((x, y), w, h, fc=theme.PANEL, ec=theme.LINE, lw=1))
    for s, c in zip(series, colors, strict=True):
        if len(s) < 2:
            continue
        xs = np.linspace(x + 4, x + w - 4, len(s))
        ys = y + h - 4 - (np.clip(s, lo, hi) - lo) / (hi - lo) * (h - 8)
        ax.plot(xs, ys, color=c, lw=1.6)


def _window(ctx: Ctx, key: str, seconds: float) -> np.ndarray:
    n = int(seconds / 0.02)
    return ctx.a[key][max(0, ctx.k - n) : ctx.k + 1]


# --- chapter bodies ----------------------------------------------------------------------
STAGES = [("Sense", "IMU · 14 joint encoders · 2 foot switches · gait clock"),
          ("Observe", "pack it all into 101 numbers"),
          ("Decide", "neural network: 101 -> 14 actions"),
          ("Target", "home pose + 0.25 x action, speed-clipped"),
          ("Act", "each servo's PD loop moves its joint")]  # fmt: skip


def body_loop(ax, c: Ctx, stages=STAGES):
    lit = (c.i // 6) % len(stages)
    for j, (name, desc) in enumerate(stages):
        y = BODY_TOP + j * 66
        _box(ax, 24, y, W - 48, 52, lit=j == lit)
        _txt(ax, 40, y + 17, name, 14, theme.ACCENT if j == lit else theme.FG, weight="semibold")
        _txt(ax, 40, y + 37, desc, 10.5, theme.MUTED)
        if j < len(stages) - 1:
            ax.add_patch(FancyArrowPatch((W / 2, y + 52), (W / 2, y + 66), arrowstyle="-|>",
                                         mutation_scale=10, color=theme.MUTED))  # fmt: skip
    ax.annotate("", xy=(W - 30, BODY_TOP + 10), xytext=(W - 30, BODY_TOP + 4 * 66 + 42),
                arrowprops=dict(arrowstyle="-|>", color=theme.ACCENT, lw=1.4,
                                connectionstyle="arc3,rad=-0.35"))  # fmt: skip
    _txt(ax, 24, BODY_TOP + 352, f"control step {c.k:4d}   t = {c.a['t'][c.k]:5.2f} s", 12,
         mono=True)  # fmt: skip


def body_imu(ax, c: Ctx):
    g, a = _window(c, "gyro", 1.5), _window(c, "acc", 1.5)
    cs = [theme.ACCENT, theme.ACCENT_2, theme.FG]
    _txt(ax, 24, BODY_TOP + 8, "gyro (rad/s)", 11, theme.MUTED)
    _spark(ax, 24, BODY_TOP + 20, W - 48, 110, [g[:, 0], g[:, 1], g[:, 2]], cs, -2, 2)
    _txt(ax, 24, BODY_TOP + 146, "  " + "   ".join(f"{v:+.2f}" for v in g[-1]) + "  (x y z)", 12,
         mono=True)  # fmt: skip
    _txt(ax, 24, BODY_TOP + 182, "accelerometer (m/s²)", 11, theme.MUTED)
    _spark(ax, 24, BODY_TOP + 194, W - 48, 110, [a[:, 0], a[:, 1], a[:, 2]], cs, -6, 16)
    _txt(ax, 24, BODY_TOP + 320, "  " + "   ".join(f"{v:+.2f}" for v in a[-1]), 12, mono=True)


def body_joints(ax, c: Ctx):
    q, qd = c.a["q"][c.k], c.a["qd"][c.k]
    q0 = c.run.model.keyframe("home").ctrl
    cx, scale = 300, 160 / 0.6
    _txt(ax, 24, BODY_TOP - 2, "angle - home (rad)", 10, theme.MUTED)
    _txt(ax, W - 24, BODY_TOP - 2, "rad/s", 10, theme.MUTED, ha="right")
    for j in range(14):
        y = BODY_TOP + 18 + j * 23
        _txt(ax, 24, y, SHORT[j], 10.5, mono=True)
        v = q[j] - q0[j]
        ax.add_patch(plt.Rectangle((cx, y - 7), np.clip(v, -0.6, 0.6) * scale, 14,
                     color=theme.ACCENT if j == KNEE else theme.FG,
                     alpha=1.0 if j == KNEE else 0.6, lw=0))  # fmt: skip
        ax.plot([cx, cx], [y - 9, y + 9], color=theme.MUTED, lw=0.8)
        _txt(ax, W - 24, y, f"{qd[j]:+6.2f}", 10, theme.MUTED, mono=True, ha="right")


def body_feet_clock(ax, c: Ctx):
    nb = _nb_steps_in_period()
    phase = c.a["obs"][c.k, -2:]
    cx, cy, r = 130, BODY_TOP + 130, 95
    ax.add_patch(Circle((cx, cy), r, fc="none", ec=theme.LINE, lw=2))
    for s in range(nb):
        ang = s / nb * 2 * np.pi
        ax.plot(cx + r * np.cos(ang), cy - r * np.sin(ang), "o", ms=2.5, color=theme.MUTED)
    ax.plot([cx, cx + r * phase[0]], [cy, cy - r * phase[1]], color=theme.ACCENT, lw=2)
    ax.plot(cx + r * phase[0], cy - r * phase[1], "o", ms=10, color=theme.ACCENT)
    _txt(ax, cx - r, cy + r + 26, f"cos {phase[0]:+.2f}  sin {phase[1]:+.2f}", 11, mono=True)
    _txt(ax, cx - r, cy + r + 48, f"{nb} ticks per stride", 10.5, theme.MUTED)
    x0, w = 270, W - 24 - 270
    cts = _window(c, "contacts", 1.0)
    for row, name in enumerate(("left foot", "right foot")):
        y = BODY_TOP + 40 + row * 70
        _txt(ax, x0, y - 18, name, 10.5, theme.MUTED)
        n = len(cts)
        for m, on in enumerate(cts[:, row]):
            if on:
                ax.add_patch(plt.Rectangle((x0 + m * w / 50, y - 10), w / 50 + 0.5, 22,
                                           color=theme.ACCENT_2, lw=0))  # fmt: skip
        ax.add_patch(plt.Rectangle((x0, y - 10), w, 22, fc="none", ec=theme.LINE, lw=1))
        _txt(ax, x0 + w * n / 50 + 6, y + 1, "●" if cts[-1, row] else "○", 13,
             theme.ACCENT_2)  # fmt: skip
    _txt(ax, x0, BODY_TOP + 185, "last 1 s · filled = touching", 10, theme.MUTED)


def body_obs(ax, c: Ctx):
    obs = c.a["obs"][c.k]
    i0 = 0
    for j, (name, n) in enumerate(OBS_SLICES):
        y = BODY_TOP + 4 + j * 29
        _txt(ax, 24, y, f"{name}", 10.5, mono=True)
        _txt(ax, 236, y, f"{n:2d}", 10.5, theme.MUTED, mono=True)
        cw = min(18.0, (W - 24 - 266) / n)
        for m in range(n):
            v = obs[i0 + m]
            col = theme.ACCENT if v >= 0 else theme.ACCENT_2
            alpha = 0.12 + 0.88 * min(1.0, abs(v) / 1.2)
            ax.add_patch(plt.Rectangle((266 + m * cw, y - 9), cw * 0.86, 18, color=col,
                                       alpha=alpha, lw=0))  # fmt: skip
        i0 += n
    _txt(ax, 24, BODY_TOP + 4 + 11 * 29 + 4, f"= {i0} numbers · orange +, blue -", 10.5,
         theme.MUTED)  # fmt: skip


def body_policy(ax, c: Ctx, layers: list[int]):
    xs = np.linspace(50, W - 50, len(layers))
    hmax = max(layers)
    for j, (x, n) in enumerate(zip(xs, layers, strict=True)):
        h = 30 + 120 * np.sqrt(n / hmax)
        _box(ax, x - 22, BODY_TOP + 85 - h / 2, 44, h, lit=(c.i // 4) % len(layers) == j)
        _txt(ax, x, BODY_TOP + 160, str(n), 11, mono=True, ha="center")
        if j < len(layers) - 1:
            y = BODY_TOP + 85
            ax.add_patch(FancyArrowPatch((x + 24, y), (xs[j + 1] - 24, y), arrowstyle="-|>",
                                         mutation_scale=9, color=theme.MUTED))  # fmt: skip
    _txt(ax, xs[0], BODY_TOP + 180, "obs", 10, theme.MUTED, ha="center")
    _txt(ax, xs[-1], BODY_TOP + 180, "14 + 14", 10, theme.MUTED, ha="center")
    act = c.a["act"][c.k]
    bw = (W - 48) / 14
    base = BODY_TOP + 240
    for j, v in enumerate(act):
        ax.add_patch(plt.Rectangle((24 + j * bw + 2, base), bw - 4, -v * 50,
                     color=theme.ACCENT if j == KNEE else theme.FG,
                     alpha=1.0 if j == KNEE else 0.6, lw=0))  # fmt: skip
    ax.plot([24, W - 24], [base, base], color=theme.MUTED, lw=0.8)
    _txt(ax, 24, base + 66, f"tanh(first 14) = actions in (-1, 1)   L knee {act[KNEE]:+.3f}", 10.5,
         mono=True)  # fmt: skip
    _txt(ax, 24, base + 88, f"forward pass {c.a['us']['policy'][c.k]:5.1f} µs on this PC", 10.5,
         theme.MUTED, mono=True)  # fmt: skip


LEG = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]


def body_target(ax, c: Ctx):
    q0 = c.run.model.keyframe("home").ctrl
    act, tgt, ctrl = c.a["act"][c.k], c.a["tgt"][c.k], c.a["ctrl"][c.k]
    xs = (24, 190, 280, 370, 460)  # joint, home, action, target, ctrl
    for x, h in zip(xs, ("joint", "home", "action", "target", "ctrl"), strict=True):
        _txt(ax, x, BODY_TOP, h, 10.5, theme.MUTED, mono=True)
    for r, j in enumerate(LEG):
        y = BODY_TOP + 28 + r * 26
        clipped = abs(tgt[j] - ctrl[j]) > 1e-12
        color = theme.ACCENT if j == KNEE else theme.FG
        for x, s in zip(xs[:4], (SHORT[j], f"{q0[j]:+.3f}", f"{act[j]:+.3f}", f"{tgt[j]:+.3f}"),
                        strict=True):  # fmt: skip
            _txt(ax, x, y, s, 10.5, color, mono=True)
        _txt(ax, xs[4], y, f"{ctrl[j]:+.3f}", 10.5, theme.BAD if clipped else color, mono=True)
    _txt(ax, 24, BODY_TOP + 300, f"target = home + {ACTION_SCALE} x action", 12, mono=True)
    _txt(ax, 24, BODY_TOP + 324, "ctrl = target, clipped to 5.24 rad/s (red when it bites)", 10.5,
         theme.MUTED)  # fmt: skip


def body_motors(ax, c: Ctx):
    run = c.run
    lo = max(0, c.p - int(0.5 / SIM_DT))
    qadr = run.model.joint(JOINTS[KNEE]).qposadr[0]
    tgt, q = run.ctrl[lo : c.p + 1, KNEE], run.qpos[lo : c.p + 1, qadr]
    _txt(ax, 24, BODY_TOP, "left knee, last 0.5 s at 2 ms resolution (rad)", 10.5, theme.MUTED)
    _spark(ax, 24, BODY_TOP + 14, W - 48, 190, [tgt, q], [theme.ACCENT, theme.FG], 1.15, 1.6)
    _txt(ax, 24, BODY_TOP + 230, f"target {tgt[-1]:.3f}", 12, theme.ACCENT, mono=True)
    _txt(ax, 220, BODY_TOP + 230, f"knee {q[-1]:.3f}", 12, mono=True)
    _txt(ax, 400, BODY_TOP + 230, f"gap {tgt[-1] - q[-1]:+.3f}", 12, theme.MUTED, mono=True)
    _txt(ax, 24, BODY_TOP + 262, "the target jumps every 20 ms; the joint chases it", 10.5,
         theme.MUTED)  # fmt: skip


# --- assembly ----------------------------------------------------------------------------
def chapters(run: viz.FineRun, lag_ms: int, amp: float) -> list[Chapter]:
    layers = network_layers()
    n_params = sum(a * b + b for a, b in zip(layers[:-1], layers[1:], strict=True))
    us = sum(run.df[f"us_{s}"].median() for s in ("sense", "obs", "policy", "act"))
    return [
        Chapter("The loop", "Every 20 ms the duck runs the same five steps: sense, observe, "
                f"decide, set targets, act. Here MuJoCo plays the robot. All four compute steps "
                f"take {us:.0f} µs on this PC, out of a 20,000 µs budget.",
                ["real  scripts/v2_rl_walk_mujoco.py  RLWalk.run", "sim   mujoco_infer.py  run"],
                3.0, 7.0, 1.0, body_loop, cam=dict(distance=1.0, azimuth=160, elevation=-12)),
        Chapter("Sense · IMU", "An IMU on the trunk measures rotation rate (gyro) and "
                "acceleration. The accelerometer feels gravity too, so its arrow mostly points "
                "up; tilting the body tilts the arrow.",
                ["sim   mujoco_infer_base.py:239 get_gyro / :242", "real  raw_imu.py:150 get_data"],
                7.0, 10.0, 0.5, body_imu, viz.Overlay(imu=True, xray=True),
                cam=dict(distance=0.95, azimuth=120, elevation=-8)),
        Chapter("Sense · joints", "Each of the 14 servos reports its angle and speed. The "
                "policy sees every angle as an offset from the standing pose, and every "
                "speed scaled by 0.05.",
                ["sim   mujoco_infer.py:76-77", "real  rustypot_position_hwi.py:146 / :148"],
                10.0, 12.0, 0.5, body_joints, viz.Overlay(joints=True, xray=True),
                cam=dict(distance=0.95, azimuth=145, elevation=-10)),
        Chapter("Sense · feet and clock", "Two foot switches say which foot is down. A clock "
                f"ticks {_nb_steps_in_period()} times per stride and the policy steps in time "
                "with it. It arrives as [cos, sin], so the last tick sits next to the first.",
                ["sim   mujoco_infer_base.py:259 / mujoco_infer.py:176",
                 "real  feet_contacts.py:18 / v2_rl_walk_mujoco.py:257"],
                5.0, 6.6, 0.25, body_feet_clock, viz.Overlay(contacts=True, forces=True),
                cam=dict(distance=0.8, azimuth=130, elevation=-14)),
        Chapter("Observe", "Everything is packed into one list of 101 numbers, in the same "
                "order on the robot and in sim. It includes the policy's own last three "
                "actions and the targets it set last step.",
                ["sim   mujoco_infer.py:67 get_obs", "real  v2_rl_walk_mujoco.py:123 get_obs"],
                6.0, 8.0, 0.25, body_obs, cam=dict(distance=0.9, azimuth=160, elevation=-12)),
        Chapter("Decide", f"A small neural network, {' → '.join(map(str, layers))}, "
                f"{n_params:,} parameters, maps the 101 numbers to 14 actions. It runs as an "
                "ONNX file through onnxruntime, on the Pi and here.",
                ["sim   mujoco_infer.py:203 policy.infer", "real  v2_rl_walk_mujoco.py:282"],
                8.0, 10.0, 0.25, lambda ax, c: body_policy(ax, c, layers),
                cam=dict(distance=0.9, azimuth=200, elevation=-10)),
        Chapter("Set targets", "Actions are offsets around the standing pose: target = home + "
                f"{ACTION_SCALE} x action. Small outputs mean small, safe moves. The orange "
                "ghost is the duck at its targets.",
                ["sim   mujoco_infer.py:212 / :217", "real  v2_rl_walk_mujoco.py:290"],
                6.0, 7.2, 0.15, body_target, viz.Overlay(ghost=True),
                cam=dict(distance=0.9, azimuth=150, elevation=-12)),
        Chapter("Act", "Each servo's PD loop pulls its joint toward the target. The knee "
                f"arrives about {lag_ms} ms late and covers {amp:.0%} of the swing, which is "
                "why the policy is shown its own recent actions.",
                ["sim   <position> actuators, xmls/open_duck_mini_v2.xml:49",
                 "real  rustypot_position_hwi.py:114 set_position_all"],
                6.0, 6.8, 0.1, body_motors, viz.Overlay(ghost=True, contacts=True),
                cam=dict(distance=0.85, azimuth=140, elevation=-12)),
    ]  # fmt: skip


def chapter_clip(run: viz.FineRun, ch: Chapter, num: int, total: int, arrays: dict):
    step = viz.physics_steps_per_frame(FPS, ch.speed, run.dt)
    idx = np.round(np.arange(run.at(ch.t0), run.at(ch.t1), step)).astype(int)
    x = run.qpos[idx, 0].mean()
    cam = dict(ch.cam, lookat=(x, 0.0, ch.look_z))
    track = viz.linear_track(run, idx, ch.look_z) if ch.track else None
    r = viz.DuckRenderer(run, DUCK, cam, track=track)
    duck = [r.frame(int(p), ch.overlay) for p in idx]
    r.close()
    speed = "real time" if ch.speed == 1 else f"slow motion {ch.speed:g}×"
    duck = [compose.label(f, speed, pos="bl", size=20, mono=True) for f in duck]
    ks = np.maximum(run.k[idx], 0)
    lines = textwrap.wrap(ch.text, 50)

    def setup(fig, ax):
        ax.set_position((0, 0, 1, 1))
        fig.patch.set_facecolor(theme.BG)

    def draw(ax, i):
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.axis("off")
        _txt(ax, 24, 34, f"{num} / {total}", 11, theme.MUTED, mono=True)
        _txt(ax, 24, 72, ch.title, 26, theme.ACCENT, weight="semibold")
        for j, line in enumerate(lines):
            _txt(ax, 24, 118 + j * 24, line, 13)
        ch.body(ax, Ctx(i, len(idx), int(idx[i]), int(ks[i]), run, arrays))
        for j, ref in enumerate(ch.refs):
            _txt(ax, 24, H - 46 + j * 22, ref, 9.5, theme.ACCENT_2, mono=True)

    panel = compose.chart_frames(len(idx), draw, PANEL, setup_fn=setup)
    clip = [np.concatenate([a, b], axis=1) for a, b in zip(duck, panel, strict=True)]
    return video.fade(clip, n_in=min(6, len(clip) // 4), n_out=min(4, len(clip) // 4))


def make(run: viz.FineRun, path, lag_ms: int, amp: float, stack_clip=None) -> int:
    """Render explainer.mp4 to `path`; returns the frame count. `stack_clip` (optional)
    is appended before the end card: the live stack at full speed. The chapters follow
    run.duck (Open Duck: this module's; Microduck: micro_story.explainer_chapters)."""
    arrays = _arrays(run)
    title = "duck-brain, step by step"
    sub = "One control step of a walking robot, from sensors to motors."
    if run.duck == "micro":
        import micro_story

        chs = micro_story.explainer_chapters(run, lag_ms, amp)
        title, sub = micro_story.EXPLAINER_TITLE
    else:
        chs = chapters(run, lag_ms, amp)
    parts = [cards.title_card(NN, title, sub, size=render.WIDE, fps=FPS)]
    for n, ch in enumerate(chs, 1):
        print(f"  chapter {n}/{len(chs)}: {ch.title}", flush=True)
        parts.append(chapter_clip(run, ch, n, len(chs), arrays))
    if stack_clip is not None:
        parts.append(video.fade(stack_clip, n_in=6))
    parts.append(cards.end_card(NN, size=render.WIDE, fps=FPS))
    cut = video.concat(*parts)
    video.write_mp4(path, cut, fps=FPS)
    return len(cut)


if __name__ == "__main__":
    import argparse

    import report
    from ducks import add_duck_arg, get_duck

    duck = get_duck(add_duck_arg(argparse.ArgumentParser()).parse_args().duck)
    duck.require("explainer")
    run = viz.fine_run(duck.name)
    lag, amp = report.knee_lag(run.df)
    finale = None
    if duck.name == "micro":  # demo.py builds Open Duck's finale; the Microduck builds its own
        import micro_story

        finale = micro_story.live_stack(run)
    n = make(run, duck.media_dir / "explainer.mp4", lag * 20, amp, stack_clip=finale)
    print(f"explainer.mp4: {n / FPS:.1f} s")
