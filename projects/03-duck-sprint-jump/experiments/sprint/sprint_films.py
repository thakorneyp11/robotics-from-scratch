"""03's explainer media: explainer.mp4, how_it_works.mp4, sensor_map.png, stack_map.png.

  explainer.mp4     one control step of the best 1.0 A any-pose sprint (main_run's best
                    checkpoint, CPU BAM sim "as trained", seed 0), stage by stage: sense ->
                    61-D observation -> MLP -> joint targets -> BAM servos at the current limit
                    -> physics and contacts
  how_it_works.mp4  the question and the walks we had -> the reward -> training -> the gait in
                    slow motion -> what caps it -> the two CPU sims disagree -> recap, next step
  sensor_map.png    what the sprint policy senses: the IMU and the 14 joint encoders on the duck,
                    the 61-D observation beside it (no ToF: the sprint does not read it)
  stack_map.png     the sprint stack from velstand to physics, and the training side

02's two-panel chapter film (story.py): the duck on the left, the stage and its live numbers on
the right, file:line refs looked up in the source at draw time. Every number is read when it is
drawn: from data/results.json / results.parquet (sprint_results.py), data/training/<run>/
metrics.jsonl, data/sprint.parquet, data/momentum.parquet, the ONNX file itself, constants in the
code, or the replay on screen (sprint_replay.run, full=True keeps each step's obs / action /
target).

  uv run --no-sync python -m experiments.sprint.sprint_films [--quick] \
      [--only explainer,how,sensor,stack]
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import common  # noqa: F401  (headless GL setup; import before mujoco)
from common import compose, render, theme, video

import matplotlib.pyplot as plt
import mujoco
import numpy as np
import onnx
import pandas as pd
from ducks import microduck as md
from matplotlib.patches import Rectangle
from onnx import numpy_helper

from ..core import limits
from ..core.kit02 import media as m02
from ..core.kit02 import story as st
from . import sprint_media as sm
from . import sprint_replay as sr
from . import sprint_results as rs

HERE = sm.HERE
EXP = HERE / "experiments"  # the moved sources, read by path
SPRINT = EXP / "sprint"
MEDIA = sm.MEDIA  # 03's media/ (story.MEDIA is 02's)
DATA = HERE / "data"
TASKS = HERE / "rfs_sprint_tasks" / "tasks"
ENV_CFG = TASKS / "sprint_env_cfg.py"
MDP = TASKS / "mdp_sprint.py"
MICRO = Path(md.__file__)
CTRL_DT = md.SIM_DT * md.DECIMATION
PITCH = 27  # px between key/value rows (the text itself is st.MIN_PT, 1/40 of the frame)
KICK = "MICRODUCK · SPRINT"
QUICK = {"on": False}


# --- small helpers --------------------------------------------------------------------------------
def fmt(x, spec: str = ".2f", unit: str = "") -> str:
    """A number, or 'n/a' when it is missing / nan (e.g. a source not run yet)."""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:{spec}}" + (f" {unit}" if unit else "")


def ref(path: Path, pattern: str, label: str | None = None) -> str:
    return st.ref(path, pattern, label)


def fn_ref(path: Path, name: str) -> str:
    return st.fn_ref(path, name)


def const(path: Path, name: str) -> float:
    return st.const(path, name)


def kwarg(path: Path, pattern: str) -> str:
    """The first regex group of `pattern` in a source file (a keyword value in a dict / call)."""
    m = re.search(pattern, path.read_text())
    if not m:
        raise SystemExit(f"kwarg: {pattern!r} not found in {path}")
    return m.group(1)


@lru_cache(maxsize=1)
def facts() -> dict:
    """Robot facts read from the sim model: mass, joint count, backlash play."""
    m = sr._model(True)
    bl = m.joint(f"passive_{md.JOINTS[0]}_backlash").id
    return dict(mass=float(m.body_subtreemass[m.body("trunk_base").id]), nj=len(md.JOINTS),
                play=math.degrees(float(m.jnt_range[bl][1])), ms=1000 * CTRL_DT)  # fmt: skip


def amps_s(a: float) -> str:
    """1.0 -> '1.0', 1.75 -> '1.75' (a current limit as the runs name it)."""
    return f"{a:.1f}" if abs(a * 10 - round(a * 10)) < 1e-9 else f"{a:.2f}"


def run_short(run: str) -> str:
    """A run's name in a few characters: 'pilot', 'any 1.0', 'upright 1.0', 'any 1.75'."""
    r = rs.RUNS[run]
    if r.get("history"):
        return "pilot"
    return f"{'upright' if r['upright'] else 'any'} {amps_s(r['amps'])}"


def short(joint: str) -> str:
    return joint.replace("left_", "L ").replace("right_", "R ").replace("_", " ")


def kv(ax, x, y, rows, kw=230):
    """Name (MUTED) / value (mono FG) rows; returns the y below them."""
    for name, v in rows:
        st.txt(ax, x, y, name, color=theme.MUTED)
        st.txt(ax, x + kw, y, v, color=theme.FG, mono=True)
        y += PITCH
    return y


def bars(ax, x, y, w, h, vals, scale, color=theme.FG):
    """Signed bars about a LINE midline (y down: positive up), one per value."""
    mid = y + h / 2
    ax.plot([x, x + w], [mid, mid], color=theme.LINE, lw=1)
    n = len(vals)
    bw = w / n
    for i, v in enumerate(np.asarray(vals, float)):
        hh = float(np.clip(v / max(scale, 1e-9), -1, 1)) * (h / 2 - 1)
        ax.add_patch(Rectangle((x + i * bw + 1, mid), max(bw - 2, 1), -hh, color=color, lw=0))


def repeat(make: Callable[[], st.Clip], seconds: float) -> st.Clip:
    first = make()
    clips, n = [first], first.n
    while n < seconds * st.FPS:
        c = make()
        clips.append(c)
        n += c.n
    return st.chain(*clips)


def chart_still(path: Path, seconds: float) -> st.Clip:
    return st.still_clip(st.load_png(path), seconds)


def metrics(run: str) -> list[dict]:
    p = DATA / "training" / run / "metrics.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def lim_i(out: dict) -> float:
    return out["spec"]["max_current"] or math.inf


def at_envelope(out: dict, k: int) -> np.ndarray:
    """limits.analyse's test at one control step: |tau| >= AT_ENVELOPE x the servo's envelope at
    its speed, per servo (the rule behind limits.png)."""
    s = out["steps"]
    env = limits.envelope(s["qd"][k], out["spec"]["max_current"])
    return np.abs(s["tau"][k]) >= limits.AT_ENVELOPE * np.maximum(env, 1e-9)


def k_of(out: dict, c: st.Ctx) -> int:
    """The replay's control step (index into steps, 0 = the trigger) shown at this frame."""
    return int(np.clip(c.k - out["n_pre"], 0, len(out["steps"]["progress"]) - 1))


class Marks:
    """World positions on one physics step of a film: the 14 joint axes (encoders), the IMU site,
    the whole-robot COM."""

    def __init__(self, film: sm.TrackFilm):
        self.film, m = film, film.model
        self.d = mujoco.MjData(m)
        self.jid = [m.joint(n).id for n in md.JOINTS]
        self.imu = m.site("imu").id
        self.trunk = m.body("trunk_base").id

    def at(self, i: int) -> dict:
        d = self.d
        d.qpos[:] = self.film.qpos[min(max(i, 0), len(self.film.qpos) - 1)]
        mujoco.mj_kinematics(self.film.model, d)
        mujoco.mj_comPos(self.film.model, d)
        return dict(joints=d.xanchor[self.jid].copy(), imu=d.site_xpos[self.imu].copy(),
                    com=d.subtree_com[self.trunk].copy())  # fmt: skip


# --- the policy, read from the ONNX file -------------------------------------------------------
@lru_cache(maxsize=4)
def net(path: str) -> dict:
    """Normaliser, layer weights and activation of an rsl_rl actor export (Sub, Div, Gemm, act,
    ..., Gemm), read from the graph."""
    g = onnx.load(path).graph
    w = {i.name: numpy_helper.to_array(i).astype(np.float64) for i in g.initializer}
    sub = next(n for n in g.node if n.op_type == "Sub")
    div = next(n for n in g.node if n.op_type == "Div")
    gemms = [n for n in g.node if n.op_type == "Gemm"]
    acts = {n.op_type for n in g.node if n.op_type not in ("Sub", "Div", "Gemm")}
    layers = [(w[n.input[1]], w[n.input[2]]) for n in gemms]
    dims = [layers[0][0].shape[1]] + [W.shape[0] for W, _ in layers]
    return dict(mean=w[sub.input[1]], std=w[div.input[1]], layers=layers, dims=dims,
                act="/".join(sorted(acts)))  # fmt: skip


def forward(nt: dict, obs: np.ndarray) -> list[np.ndarray]:
    """Every layer's output for one observation (ELU between the Gemms), numpy."""
    x = ((obs - nt["mean"]) / nt["std"]).ravel()
    out = [x]
    for j, (W, b) in enumerate(nt["layers"]):
        x = W @ x + b
        if j < len(nt["layers"]) - 1:
            x = np.where(x > 0, x, np.expm1(x))  # ELU, alpha 1
        out.append(x)
    return out


# --- the explainer's step ------------------------------------------------------------------------
@lru_cache(maxsize=1)
def step_data() -> dict:
    """The best 1.0 A sprint replay (main_run's best checkpoint, as trained, seed 0) and the step
    the explainer opens: in the fastest 1 s, the step with the most servos at the envelope,
    nearest the window's middle."""
    run = sm.main_run()
    it = sm.best(run)
    film, out = sm.replay(run, it, full=True)
    s, n, dt = out["steps"], out["n_ep"], out["dt"]
    w0 = sm.top_window(out)
    k0, k1 = round(w0 / dt), min(round((w0 + 1.0) / dt), n)
    nat = np.array([at_envelope(out, k).sum() for k in range(k0, k1)])
    cand = np.flatnonzero(nat == nat.max()) + k0
    k = int(cand[np.argmin(np.abs(cand - (k0 + k1) / 2))])
    nt = net(rs.onnx(run, it))
    acts = forward(nt, s["obs"][k])
    sl = md.obs_slices()
    return dict(run=run, it=it, film=film, out=out, k=k, w0=w0, w1=k1 * dt, nt=nt, acts=acts,
                diff=float(np.abs(acts[-1] - s["action"][k]).max()), sl=sl,
                amps=rs.RUNS[run]["amps"], marks=Marks(film),
                t_k=sm.t_trig(out) + k * dt,
                cfg=sr._config(sr.Spec(None, as_trained=True)))  # fmt: skip


SOURCES = {
    "gyro": "IMU gyro, rad/s",
    "projected_gravity": "IMU attitude: gravity, trunk frame",
    "dof_pos": "the encoders: q - home, rad",
    "dof_vel": "the encoders: speed, rad/s",
    "last_action": "the policy's own last output",
    "command": "the skill's constant command",
}
NAMES = {"gyro": "gyro", "projected_gravity": "gravity", "dof_pos": "joint pos",
         "dof_vel": "joint vel", "last_action": "last action", "command": "command"}  # fmt: skip


def obs_blocks(obs: np.ndarray) -> list[tuple[str, int, str, np.ndarray]]:
    sl = md.obs_slices()
    return [(NAMES[k], n, SOURCES[k], obs[sl[k]]) for k, n in md.OBS_SLICES]


def explainer_clip(d: dict, t0: float, t1: float, speed: float, overlay=None) -> st.Clip:
    return st.film_clip(d["film"], t0, t1, sm.CAM, speed=speed, overlay=overlay)


def ov_sense(d: dict):
    mk = d["marks"]

    def f(i):
        p = mk.at(i)
        prims = [("dot", j, 4, theme.FG) for j in p["joints"]]
        return prims + [("dot", p["imu"], 8, theme.ACCENT)]

    return f


def ov_servos(d: dict):
    mk, out = d["marks"], d["out"]
    n0 = out["n_pre"]

    def f(i):
        p = mk.at(i)
        k = int(np.clip(i // md.DECIMATION - n0, 0, len(out["steps"]["tau"]) - 1))
        at = at_envelope(out, k)
        return [("dot", j, 8 if a else 4, theme.ACCENT if a else theme.FG)
                for j, a in zip(p["joints"], at, strict=True)]  # fmt: skip

    return f


def ov_com(d: dict):
    mk = d["marks"]

    def f(i):
        p = mk.at(i)
        c = p["com"].copy()
        g = c.copy()
        g[2] = 0.0
        return [("line", c, g, 1, theme.MUTED), ("dot", c, 7, theme.ACCENT)]

    return f


# chapter bodies ----------------------------------------------------------------------------------
STAGES = (
    ("Sense", f"IMU + {len(md.JOINTS)} joint encoders"),
    ("Observe", f"{md.OBS_DIM} numbers"),
    ("Policy", f"MLP, {md.OBS_DIM} -> {len(md.JOINTS)}"),
    ("Targets", "home pose + action"),
    ("Servos", "BAM XL330 at the current limit"),
    ("Physics", "MuJoCo, contacts, the COM moves"),
)


def body_loop(d: dict):
    out, k, dt = d["out"], d["k"], d["out"]["dt"]
    run, it = d["run"], d["it"]
    nat = int(at_envelope(out, k).sum())

    def draw(ax, c: st.Ctx):
        y = c.data["top"]
        for name, desc in STAGES:
            st.box(ax, 24, y, st.PW - 48, 30)
            st.txt(ax, 24, y + 15, name, 14, theme.FG, weight="semibold")
            st.txt(ax, 140, y + 15, desc, color=theme.MUTED)
            y += 30
        st.box(ax, 24, y, st.PW - 48, 0)
        t = c.p * md.SIM_DT - sm.t_trig(out)
        v, p = sm.speed_now(out, max(t, 0.0))
        y = kv(ax, 24, y + 22, [
            ("since the trigger", f"{max(t, 0):4.2f} s" if t >= 0 else "standing"),
            ("speed, 1 s average", f"{v:4.2f} m/s   {p:4.2f} m"),
        ], kw=200)  # fmt: skip
        y = st.header(ax, 24, y - 6, st.PW - 48, f"the step this film opens: {k}", lit=True,
                      h=3 * 24 + 26)  # fmt: skip
        y = st.lines(ax, 24, y, f"{k * dt:.2f} s after the trigger, in the fastest 1 s "
                     f"({d['w0']:.2f}-{d['w1']:.2f} s): the step with the most servos at the "
                     f"envelope ({nat} of {len(md.JOINTS)}).", 50, step=24)  # fmt: skip
        st.lines(ax, 24, y + 6, f"Iteration {it}'s median top speed: "
                 f"{fmt(sm.value(run, it, 'as_trained'))} m/s in this CPU sim (training-like), "
                 f"{fmt(sm.value(run, it, 'reference'))} in the reference one.", 52,
                 color=theme.MUTED, step=24)  # fmt: skip

    return draw


def body_sense(d: dict):
    s, k, sl = d["out"]["steps"], d["k"], d["sl"]
    o = s["obs"][k]
    gy, gr = o[sl["gyro"]], o[sl["projected_gravity"]]
    lag = d["cfg"].get("joint_vel_lag")
    n = round(1.0 / d["out"]["dt"])
    hist = s["obs"][max(0, k - n) : k + 1, sl["gyro"]]

    def draw(ax, c: st.Ctx):
        y = st.header(ax, 24, c.data["top"], st.PW - 48, "IMU, in the trunk", lit=True, h=150)
        y = kv(ax, 24, y, [
            ("gyro x y z", " ".join(f"{v:+5.2f}" for v in gy) + " rad/s"),
            ("gravity x y z", " ".join(f"{v:+5.2f}" for v in gr)),
            ("trunk tilt (from it)", f"{math.degrees(math.acos(np.clip(-gr[2], -1, 1))):4.1f} deg"),
        ], kw=190)  # fmt: skip
        st.txt(ax, 24, y + 2, "gyro over the last 1 s: x white, y grey, z dark", color=theme.MUTED)
        lo, hi = float(hist.min()) - 0.05, float(hist.max()) + 0.05
        st.spark(ax, 24, y + 20, st.PW - 48, 70, [hist[:, 0], hist[:, 1], hist[:, 2]],
                 [theme.FG, theme.MUTED, theme.DIM], lo, hi)  # fmt: skip
        y = st.header(ax, 24, y + 104, st.PW - 48, f"{facts()['nj']} joint encoders")
        play = facts()["play"]
        st.lines(ax, 24, y, f"Position (through the +/-{play:.0f} deg gear play) and speed of "
                 f"every servo; in this sim the speed reaches the policy {lag} control step late, "
                 "as in training. The dots on the duck: orange the IMU, white the joints.",
                 50, step=24)  # fmt: skip

    return draw


def body_obs(d: dict):
    o = d["out"]["steps"]["obs"][d["k"]]
    blocks = obs_blocks(o)

    def draw(ax, c: st.Ctx):
        y = c.data["top"]
        st.txt(ax, 24, y, f"{len(o)} numbers at this step, in order:", color=theme.MUTED)
        y += 22
        for name, n, src, v in blocks:
            st.box(ax, 24, y, st.PW - 48, 52)
            st.txt(ax, 24, y + 15, f"{name} {n}", 14, theme.FG, weight="semibold")
            st.txt(ax, 24, y + 38, src, 11, theme.MUTED)
            sc = float(np.abs(v).max())
            bars(ax, 300, y + 6, 160, 40, v, sc if sc > 0 else 1.0)
            st.txt(ax, 470, y + 26, f"±{sc:.2f}", mono=True, color=theme.MUTED)
            y += 52
        st.box(ax, 24, y, st.PW - 48, 0)
        cmd = blocks[-1][3]
        st.lines(ax, 24, y + 20, f"command: twist vx {cmd[0]:.2f}, then "
                 f"{int((cmd[1:] == 0).sum())} zeros, for the whole {sr.EPISODE_S:g} s. "
                 "Bars: each row scaled to its largest value.", 50, color=theme.MUTED,
                 step=24)  # fmt: skip

    return draw


def body_policy(d: dict):
    nt, acts, a = d["nt"], d["acts"], d["out"]["steps"]["action"][d["k"]]
    cmap = theme.ramp()

    def draw(ax, c: st.Ctx):
        y = c.data["top"]
        dims = nt["dims"]
        xs = np.linspace(40, st.PW - 70, len(dims))
        H = 150
        for j, (x, v) in enumerate(zip(xs, acts, strict=True)):
            m = np.abs(v) / max(float(np.abs(v).max()), 1e-9)
            ax.imshow(cmap(m)[:, None, :3], extent=(x, x + 26, y + H, y), aspect="auto",
                      interpolation="nearest", zorder=2)  # fmt: skip
            st.txt(ax, x + 13, y + H + 18, f"{dims[j]}", mono=True, ha="center")
            if 0 < j < len(dims) - 1:
                st.txt(
                    ax, x + 13, y - 14, nt["act"].upper(), color=theme.MUTED, mono=True, ha="center"
                )
        st.txt(ax, xs[0] + 13, y - 14, "obs", color=theme.MUTED, mono=True, ha="center")
        st.txt(ax, xs[-1] + 13, y - 14, "act", color=theme.MUTED, mono=True, ha="center")
        y += H + 44
        st.txt(ax, 24, y, "|activation| per layer, this step (dark 0 -> orange max)",
               color=theme.MUTED)  # fmt: skip
        y = st.header(ax, 24, y + 14, st.PW - 48, f"the {len(md.JOINTS)} actions (rad)")
        for i, (nm, v) in enumerate(zip(md.JOINTS, a, strict=True)):
            col, row = divmod(i, 7)
            st.txt(ax, 24 + col * 260, y + row * 24, short(nm), color=theme.MUTED)
            st.txt(ax, 24 + col * 260 + 130, y + row * 24, f"{v:+.3f}", mono=True)
        st.txt(ax, 24, y + 7 * 24 + 8, f"numpy pass of the ONNX weights = onnxruntime "
               f"(max diff {d['diff']:.0e})", color=theme.MUTED)  # fmt: skip

    return draw


def body_targets(d: dict):
    s, k, sl = d["out"]["steps"], d["k"], d["sl"]
    a, tg = s["action"][k], s["target"][k]
    q = s["obs"][k][sl["dof_pos"]] + md.HOME
    cols = (0, 130, 225, 320, 415)

    def draw(ax, c: st.Ctx):
        y = c.data["top"]
        for x, h in zip(cols, ("joint", "home", "+action", "=target", "q now"), strict=True):
            st.txt(ax, 24 + x, y, h, color=theme.MUTED, mono=x > 0)
        y += 26
        for i, nm in enumerate(md.JOINTS):
            st.txt(ax, 24, y, short(nm), color=theme.MUTED)
            for x, v in zip(cols[1:], (md.HOME[i], a[i], tg[i], q[i]), strict=True):
                st.txt(ax, 24 + x, y, f"{v:+.3f}", mono=True)
            y += 24
        st.box(ax, 24, y - 6, st.PW - 48, 0)
        st.txt(ax, 24, y + 14, "rad; q now: the encoder, as the policy saw it", color=theme.MUTED)

    return draw


def body_servos(d: dict):
    out, k, amps = d["out"], d["k"], d["amps"]
    s = out["steps"]
    mt = limits.motor()
    at = at_envelope(out, k)
    qd, tau, cur = np.abs(s["qd"][k]), np.abs(s["tau"][k]), s["current"][k]
    n = out["n_ep"]
    share = float(np.mean([at_envelope(out, j).mean() for j in range(n)]))
    names = ", ".join(short(j) for j, a in zip(md.JOINTS, at, strict=True) if a) or "none"

    def draw(ax, c: st.Ctx):
        y = c.data["top"]
        a = c.panel.inset(84, y + 4, st.PW - 124, 130)
        w = np.linspace(0, mt["no_load"], 100)
        a.plot(w, limits.envelope(w, amps, mt), color=theme.FG, lw=1.5)
        a.scatter(qd[~at], tau[~at], s=22, color=theme.FG, zorder=3)
        a.scatter(qd[at], tau[at], s=40, color=theme.ACCENT, zorder=4)
        a.set_xlim(0, mt["no_load"] * 1.02)
        a.set_ylim(0, mt["kt"] * amps * 1.35)
        a.set_xlabel("|speed| rad/s")
        a.set_ylabel("N m")
        y = kv(ax, 24, y + 206, [
            (f"torque limit at {amps_s(amps)} A", f"{mt['kt'] * amps:.3f} N m"),
            ("to the corner speed", f"{limits.corner(amps, mt):.1f} rad/s"),
            ("peak current this step", f"{float(np.nanmax(cur)):.2f} A"),
            ("whole sprint, at envelope", f"{share:.0%} of servo-steps"),
        ], kw=250)  # fmt: skip
        head = f"at the envelope now: {int(at.sum())} of {len(md.JOINTS)}"
        y = st.header(ax, 24, y - 4, st.PW - 48, head, lit=True, h=60)
        st.lines(ax, 24, y, names, 50, step=24)

    return draw


def body_physics(d: dict):
    out = d["out"]
    s, n = out["steps"], out["n_ep"]
    p = s["progress"]

    def draw(ax, c: st.Ctx):
        k = min(k_of(out, c), n - 1)
        y = c.data["top"]
        feet = s["feet"][k]
        v, _ = sm.speed_now(out, k * out["dt"])
        y = kv(ax, 24, y, [
            ("control step", f"{k}  ({k * out['dt']:.2f} s)"),
            ("soles on the floor", f"{'L' if feet[0] else '-'} {'R' if feet[1] else '-'}"),
            ("airborne", "yes" if s["airborne"][k] else "no"),
            ("trunk tilt", f"{s['tilt'][k]:4.1f} deg"),
            ("COM forward", f"{p[k]:5.3f} m"),
            ("speed, 1 s average", f"{v:4.2f} m/s"),
        ], kw=230)  # fmt: skip
        st.txt(
            ax,
            24,
            y + 2,
            f"soles and air, {25 * out['dt']:.1f} s around now (cursor)",
            color=theme.MUTED,
        )
        k0 = max(0, k - 12)
        k1 = min(n, k0 + 25)
        rows = (("L", s["feet"][:, 0]), ("R", s["feet"][:, 1]), ("air", s["airborne"]))
        cw = (st.PW - 110) / 25
        for r, (nm, v) in enumerate(rows):
            yy = y + 22 + r * 26
            st.txt(ax, 24, yy + 10, nm, color=theme.MUTED, mono=True)
            for j in range(k0, k1):
                if v[j]:
                    c_ = theme.FG if r < 2 else theme.MUTED
                    ax.add_patch(Rectangle((80 + (j - k0) * cw, yy), cw - 1, 20, color=c_, lw=0))
        xc = 80 + (k - k0 + 0.5) * cw
        ax.plot([xc, xc], [y + 18, y + 22 + 3 * 26], color=theme.ACCENT, lw=2)
        st.lines(ax, 24, y + 22 + 3 * 26 + 20, f"MuJoCo runs {md.DECIMATION} physics steps of "
                 f"{1000 * md.SIM_DT:.0f} ms per control step. Orange dot: the whole-robot "
                 "COM, whose forward progress the reward pays.", 50, color=theme.MUTED,
                 step=24)  # fmt: skip

    return draw


def explainer_chapters(quick: bool) -> list[st.Chapter]:
    d = step_data()
    out = d["out"]
    tt, tk = sm.t_trig(out), d["t_k"]
    t_end = max(tt + sr.EPISODE_S - out["dt"], tk + 0.4)  # the skill window ends here
    q = 0.4 if quick else 1.0
    sec = 3.0 if quick else 9.0
    rp = SPRINT / "sprint_replay.py"

    def approach(overlay=None):
        return lambda: explainer_clip(d, tk - 0.1 * q, tk + 1e-3, 0.05, overlay)

    return [
        st.Chapter(
            "One control step",
            f"Every {facts()['ms']:.0f} ms the duck senses, the policy computes "
            f"{facts()['nj']} joint targets, the servos and physics carry them out. One such "
            "step at top speed, stage by stage:",
            [fn_ref(MICRO, "control"), fn_ref(rp, "run")],
            lambda: st.chain(
                explainer_clip(d, tt - 0.3, tk - 0.25 * q, 1.0),
                explainer_clip(d, tk - 0.25 * q, tk + 1e-3, 0.25),
            ),
            body_loop(d),
            seconds=sec,
            kicker=KICK,
        ),  # fmt: skip
        st.Chapter(
            "1 · Sense",
            "The IMU in the trunk gives angular speed (gyro) and which way is down (projected "
            "gravity); the servo encoders give each joint's angle and speed. No camera, "
            "no depth sensor.",
            [fn_ref(MICRO, "projected_gravity"), fn_ref(MICRO, "joint_vel")],
            approach(ov_sense(d)),
            body_sense(d),
            seconds=sec,
            key=lambda c: 0,
            kicker=KICK,
        ),  # fmt: skip
        st.Chapter(
            "2 · Observation",
            "Sensor values, the policy's own last output and the command are stacked into one "
            f"vector of {md.OBS_DIM} numbers, the same layout the policy was trained on.",
            [ref(MICRO, r"^OBS_SLICES", "OBS_SLICES"), ref(MICRO, r"obs = np.concatenate", "obs")],
            approach(),
            body_obs(d),
            seconds=sec,
            key=lambda c: 0,
            kicker=KICK,
        ),  # fmt: skip
        st.Chapter(
            "3 · Policy",
            f"A small neural network (the ONNX export of the PPO actor): normalise the "
            f"{d['nt']['dims'][0]} numbers, {len(d['nt']['dims']) - 2} hidden layers, "
            f"{d['nt']['dims'][-1]} outputs. The same weights at every step.",
            [
                "/".join(Path(rs.onnx(d["run"], d["it"])).parts[-2:]),
                fn_ref(ENV_CFG, "_rl_cfg"),
            ],
            approach(),
            body_policy(d),
            seconds=sec,
            key=lambda c: 0,
            kicker=KICK,
        ),  # fmt: skip
        st.Chapter(
            "4 · Joint targets",
            "Each action is an offset from the standing pose: target = home + action. The "
            f"targets go to the servos, which in this sim see them {d['cfg'].get('cmd_delay')[0]}"
            f"-{d['cfg'].get('cmd_delay')[1]} physics steps late, as in training.",
            [ref(MICRO, r"target = self.default_pose", "target"), ref(MICRO, r"^HOME", "HOME")],
            approach(),
            body_targets(d),
            seconds=sec,
            key=lambda c: 0,
            kicker=KICK,
        ),  # fmt: skip
        st.Chapter(
            f"5 · Servos at {amps_s(d['amps'])} A",
            "Each XL330 drives to its target, but its current (so its torque) is capped at the "
            "real robot's limit; at speed the motor's voltage caps it too. Orange: the servos "
            "on that envelope now.",
            [
                fn_ref(MICRO, "_physics_step"),
                fn_ref(EXP / "core/limits.py", "envelope"),
            ],
            approach(ov_servos(d)),
            body_servos(d),
            seconds=sec,
            key=lambda c: 0,
            kicker=KICK,
        ),  # fmt: skip
        st.Chapter(
            "6 · Physics and contacts",
            "The torques move the body; the floor pushes back only where it is touched. Then "
            "the next step senses the result. Slow motion from the step on.",
            [fn_ref(rp, "run") + " (contacts)", fn_ref(MDP, "progress")],
            lambda: st.chain(
                explainer_clip(d, tk, tk + 0.3 * q, 0.1, ov_com(d)),
                explainer_clip(d, tk + 0.3 * q, min(tk + 1.3 * q, t_end), 0.5, ov_com(d)),
            ),
            body_physics(d),
            seconds=sec,
            key=lambda c: c.k,
            kicker=KICK,
        ),  # fmt: skip
    ]


def explainer(quick: bool = False) -> Path:
    path = MEDIA / "explainer.mp4"
    d = step_data()
    sub = f"One control step of the {amps_s(d['amps'])} A sprint, stage by stage."
    st.film(path, explainer_chapters(quick), "duck-sprint-jump, one step", sub, {})
    return path


# --- how it works ------------------------------------------------------------------------------
def ch_question(sec: float) -> st.Chapter:
    f, o = sm.replay(None, amps=1.0)
    tt = sm.t_trig(o)
    ex = sm.res()["existing"]

    def body(ax, c):
        y = st.header(ax, 24, c.data["top"], st.PW - 48, "the walks we had, fastest without a fall")
        for key in sorted(ex):
            v = ex[key]
            lim = f"{amps_s(v['max_current'])} A" if v["max_current"] else "no current limit"
            st.txt(ax, 24, y, f"{v['policy']} · command {v['vx_cmd']:g} m/s")
            st.txt(ax, 24, y + 22, f"{sm.SIM_NAME[v['mode']]}, {lim}", color=theme.MUTED)
            st.txt(ax, st.PW - 24, y + 11, f"{v['top']:.2f} m/s", mono=True, ha="right")
            y += 52
        y = st.header(
            ax, 24, y, st.PW - 48, f"the warm start at {sr.CMD_VX:g} m/s, 1.0 A: the baseline"
        )
        y = kv(ax, 24, y, [(sm.SIM_NAME[s], f"{fmt(sm.base(1.0, s))} m/s")
                           for s in ("as_trained", "reference")], kw=300)  # fmt: skip
        st.lines(ax, 24, y + 4, "top speed: best 1 s average, median over seeds (sprint.py, "
                 "sprint_results.py). Left: the warm start from standing.", 52, color=theme.MUTED,
                 step=24)  # fmt: skip

    return st.Chapter(
        "The question",
        f"How fast can the {facts()['mass']:.2f} kg Microduck run on its real "
        f"{amps_s(rs.RUNS[sm.main_run()]['amps'])} A servos? Every walk policy we "
        "have was trained to track a gentle speed, not to go fast.",
        [fn_ref(SPRINT / "sprint.py", "main"),
         fn_ref(SPRINT / "sprint_results.py", "existing_summary")],
        lambda: repeat(lambda: st.film_clip(f, tt - 0.3, tt + 5.0, sm.CAM), sec),
        body, seconds=sec, key=lambda c: 0,
    )  # fmt: skip


def ch_reward(sec: float) -> st.Chapter:
    run = sm.main_run()
    it = sm.best(run)
    f, o = sm.replay(run, it)
    tt, dt = sm.t_trig(o), o["dt"]
    n = o["n_ep"]
    p = o["steps"]["progress"][:n]
    rec = np.maximum.accumulate(p)
    below = np.cumsum(p < rec - 1e-4) * dt
    w = const(ENV_CFG, "PROGRESS_W")
    wy = const(ENV_CFG, "YAW_RATE_W")

    def body(ax, c):
        k = min(k_of(o, c), n - 1)
        y = c.data["top"]
        st.txt(ax, 24, y, "the record, m (orange; white where the COM falls behind it)",
               color=theme.MUTED)  # fmt: skip
        lo, hi = min(0.0, float(p.min())), float(rec.max()) * 1.05 + 1e-3
        st.spark(ax, 24, y + 18, st.PW - 48, 110, [p[: k + 1], rec[: k + 1]],
                 [theme.FG, theme.ACCENT], lo, hi, n_max=n)  # fmt: skip
        y = kv(ax, 24, y + 150, [
            ("time since the trigger", f"{k * dt:4.2f} s"),
            ("record now", f"{rec[k]:5.3f} m"),
            (f"paid so far ({w:g} x m)", f"{w * rec[k]:5.2f}"),
            ("behind its record", f"{below[k]:4.2f} s, unpaid"),
            ("heading change", f"{o['steps']['yaw'][k]:+5.1f} deg"),
        ], kw=260)  # fmt: skip
        st.lines(ax, 24, y + 4, f"yaw_rate_l2 costs {wy:g} x (rad/s)^2: hold a line. Only NaN "
                 "ends an any-pose episode. Numbers: this CPU replay, seed 0.", 52,
                 color=theme.MUTED, step=24)  # fmt: skip

    return st.Chapter(
        "The reward",
        "Pay only new forward ground: the record of the whole-robot COM's progress along the "
        "heading it started with. Rocking back and forth, or curving away, earns nothing. "
        "Any pose is allowed.",
        [fn_ref(MDP, "sprint_progress"), ref(ENV_CFG, r"^PROGRESS_W", "PROGRESS_W")],
        lambda: repeat(lambda: st.film_clip(f, tt - 0.3, tt + 5.0, sm.CAM), sec),
        body, seconds=sec, key=lambda c: c.k, text_width=52,
    )  # fmt: skip


def ch_training(sec: float) -> st.Chapter:
    train = SPRINT / "train_sprint.py"
    envs, iters = kwarg(train, r"num_envs=(\d+)"), kwarg(train, r"iterations=(\d+)")
    warm = kwarg(train, r"model_(\d+)\.pt")
    ms = {k: metrics(k) for k in sm.runs()}
    key = "Episode_Reward/sprint_progress"

    def body(ax, c):
        y = c.data["top"]
        st.txt(ax, 24, y, f"{key.split('/')[1]} per episode, mean over envs", color=theme.MUTED)
        a = c.panel.inset(84, y + 22, st.PW - 220, 120)
        for k, m in ms.items():
            if not m:
                continue
            x = [r["iteration"] for r in m]
            v = [r.get(key, np.nan) for r in m]
            col = sm.RUN_COLOR.get(k, theme.FG) if k != sm.main_run() else theme.ACCENT
            a.plot(x, v, color=col, lw=1.5)
            theme.end_label(a, x[-1], v[-1], run_short(k), col, fontsize=st.MIN_PT)
        a.set_xlabel("PPO iteration")
        y = st.header(ax, 24, y + 216, st.PW - 48, "first -> last iteration: reward · noise std")
        for k, m in ms.items():
            if not m:
                continue
            m0, m1 = m[0], m[-1]
            st.txt(ax, 24, y, f"{run_short(k)}, it {m1['iteration']}", color=theme.MUTED)
            st.txt(ax, 210, y, f"{m0[key]:.2f}->{m1[key]:.2f} · {m0['Policy/mean_std']:.2f}->"
                   f"{m1['Policy/mean_std']:.2f}", mono=True)  # fmt: skip
            y += PITCH
        st.lines(ax, 24, y + 4, f"PPO in mjlab, {envs} envs, {iters} iterations planned, "
                 f"warm start: VelStand iteration {warm}. Left: media/training_chart.png.", 52,
                 color=theme.MUTED, step=24)  # fmt: skip

    return st.Chapter(
        "Training",
        "PPO on the GPU, starting from the walk-and-stand policy. The progress reward climbs as "
        "the gait turns into a run; every checkpoint is exported and replayed on the CPU.",
        [ref(train, r"^_SPRINT", "_SPRINT"), fn_ref(SPRINT / "sprint_results.py", "build")],
        lambda: chart_still(MEDIA / "training_chart.png", sec),
        body, seconds=sec, key=lambda c: 0,
    )  # fmt: skip


MIN_OFF = 2  # control steps a sole must be off the floor before a contact counts as a touchdown


def touchdowns(on: np.ndarray) -> np.ndarray:
    """Steps where a sole lands after at least MIN_OFF steps off the floor (contact flicker
    within a stance is not a new step)."""
    on = np.asarray(on, bool)
    return np.array([i for i in range(MIN_OFF, len(on))
                     if on[i] and not on[i - MIN_OFF : i].any()], int)  # fmt: skip


def gait_stats(o: dict, t0: float, t1: float) -> dict:
    """Over [t0, t1) after the trigger: airborne share, sole touchdowns per foot, the stride
    period (mean gap between touchdowns of one foot), and the stride length at that speed."""
    s, dt = o["steps"], o["dt"]
    k0, k1 = round(t0 / dt), round(t1 / dt)
    td = [touchdowns(s["feet"][max(k0 - MIN_OFF, 0) : k1, j]) for j in (0, 1)]
    gaps = np.concatenate([np.diff(t) for t in td if len(t) > 1]) * dt if any(
        len(t) > 1 for t in td) else np.zeros(0)  # fmt: skip
    p = s["progress"]
    v = (p[k1 - 1] - p[k0]) / ((k1 - 1 - k0) * dt)
    period = float(gaps.mean()) if gaps.size else math.nan
    return dict(air=float(s["airborne"][k0:k1].mean()), td=[len(t) for t in td], period=period,
                stride=v * period, v=v, k0=k0, k1=k1)  # fmt: skip


def ch_gait(sec: float, quick: bool) -> st.Chapter:
    run = sm.main_run()
    it = sm.best(run)
    f, o = sm.replay(run, it)
    tt, tw = sm.t_trig(o), sm.top_window(o)
    g = gait_stats(o, tw, tw + 1.0)
    s = o["steps"]
    slow = 0.25

    def body(ax, c):
        k = k_of(o, c)
        y = c.data["top"]
        st.txt(ax, 24, y, f"the fastest 1 s ({tw:.2f}-{tw + 1:.2f} s): soles and air",
               color=theme.MUTED)  # fmt: skip
        cw = (st.PW - 104) / (g["k1"] - g["k0"])
        rows = (("L", s["feet"][:, 0]), ("R", s["feet"][:, 1]), ("air", s["airborne"]))
        for r, (nm, v) in enumerate(rows):
            yy = y + 20 + r * 26
            st.txt(ax, 24, yy + 10, nm, color=theme.MUTED, mono=True)
            for j in range(g["k0"], g["k1"]):
                if v[j]:
                    c_ = theme.FG if r < 2 else theme.MUTED
                    xj = 80 + (j - g["k0"]) * cw
                    ax.add_patch(Rectangle((xj, yy), max(cw - 0.5, 1), 20, color=c_, lw=0))
        if g["k0"] <= k < g["k1"]:
            xc = 80 + (k - g["k0"] + 0.5) * cw
            ax.plot([xc, xc], [y + 16, y + 20 + 3 * 26], color=theme.ACCENT, lw=2)
        stride = ("no foot strikes in the window" if not math.isfinite(g["period"]) else
                  f"{g['period']:.2f} s, {g['stride']:.2f} m")  # fmt: skip
        y = kv(ax, 24, y + 20 + 3 * 26 + 24, [
            ("speed over the window", f"{g['v']:.2f} m/s"),
            ("touchdowns L / R", f"{g['td'][0]} / {g['td'][1]}"),
            ("stride (one foot)", stride),
            ("airborne", f"{g['air']:.0%} of the window"),
            (f"airborne, whole {sr.EPISODE_S:g} s", f"{o['summary']['airborne_frac']:.0%}"),
            ("tilt now", f"{s['tilt'][k]:4.1f} deg"),
        ], kw=240)  # fmt: skip
        st.lines(ax, 24, y + 4, "this CPU replay (seed 0, training-like sim); a touchdown: a "
                 f"sole lands after {1000 * MIN_OFF * o['dt']:.0f} ms or more off the floor", 52,
                 color=theme.MUTED, step=24)  # fmt: skip

    def clip():
        return st.film_clip(f, tt + tw, tt + tw + (0.4 if quick else 1.0), sm.CAM, speed=slow)

    return st.Chapter(
        "The gait at top speed",
        f"Slow motion, {slow:g}x real time, over the sprint's fastest second. "
        + ("What the policy chose when any pose was allowed:" if not rs.RUNS[run]["upright"]
           else "The upright gait:"),
        [fn_ref(SPRINT / "sprint_metrics.py", "summarise"), fn_ref(SPRINT / "sprint_media.py",
                                                                    "top_window")],
        lambda: repeat(clip, sec), body, seconds=sec, key=lambda c: c.k,
    )  # fmt: skip


def limit_rows(run: str, it: int, sim: str = "as_trained") -> tuple[list[dict], str]:
    """limits.analyse of the run's best checkpoint (seed 0): from results.json when
    sprint_results.py has it, else computed here on the same replay."""
    lim = sm.res().get("limits", {})
    if f"{run}/{sim}" in lim:
        return lim[f"{run}/{sim}"]["joints"], "sprint_results.py (results.json)"
    _, o = sm.replay(run, it, sim=sim)
    return limits.analyse(o, rs.RUNS[run]["amps"]), "limits.analyse on this replay"


def ch_limits(sec: float, quick: bool) -> st.Chapter:
    run = sm.main_run()
    it = sm.best(run)
    amps = rs.RUNS[run]["amps"]
    f, o = sm.replay(run, it, full=True)
    d = dict(film=f, out=o, marks=Marks(f))
    tt, tw = sm.t_trig(o), sm.top_window(o)
    rows, src = limit_rows(run, it)
    rows = sorted(rows, key=lambda r: -r["at_envelope"])[:8]
    walk = sm.res().get("limits", {}).get(f"velstand_{amps:g}A/as_trained", {}).get("joints", [])
    walk_max = max((r["at_envelope"] for r in walk), default=math.nan)
    mt = limits.motor()

    def body(ax, c):
        y = st.header(ax, 24, c.data["top"], st.PW - 48,
                      f"share of the sprint on the {amps_s(amps)} A envelope")  # fmt: skip
        for i, r in enumerate(rows):
            st.txt(ax, 24, y, short(r["joint"]), color=theme.FG if i == 0 else theme.MUTED)
            w = (st.PW - 260) * r["at_envelope"]
            ax.add_patch(Rectangle((170, y - 8), max(w, 1), 16,
                                   color=theme.ACCENT if i == 0 else theme.DIM, lw=0))  # fmt: skip
            st.txt(ax, st.PW - 24, y, f"{r['at_envelope']:.0%}", mono=True, ha="right")
            y += 26
        y = kv(ax, 24, y + 8, [
            ("the walk's busiest servo", f"{fmt(walk_max, '.0%')}"),
            (f"XL330 at {amps_s(amps)} A", f"{mt['kt'] * amps:.3f} N m max"),
            ("no-load speed", f"{mt['no_load']:.1f} rad/s"),
        ], kw=250)  # fmt: skip
        st.lines(ax, 24, y + 4, f"from {src}, CPU training-like sim, seed 0. Left: "
                 "media/limits.png, then the servos on the envelope (orange) in slow motion.", 52,
                 color=theme.MUTED, step=24)  # fmt: skip

    def clip():
        return st.chain(
            chart_still(MEDIA / "limits.png", sec * 0.4),
            repeat(lambda: st.film_clip(f, tt + tw, tt + tw + (0.3 if quick else 0.75), sm.CAM,
                                        speed=0.25, overlay=ov_servos(d)), sec * 0.6),
        )  # fmt: skip

    return st.Chapter(
        "What caps it",
        "Each servo's torque against the XL330's own limit at its speed: a current cap, then the "
        "motor's voltage line. A sprint spends much of its time on that envelope.",
        [fn_ref(EXP / "core/limits.py", "analyse"), fn_ref(EXP / "core/limits.py", "envelope")],
        clip, body, seconds=sec, key=lambda c: 0,
    )  # fmt: skip


def race_clip(cells, seconds: float) -> st.Clip:
    """Tiles stacked (one column), each tracking its own duck from its trigger, real time."""
    size = st.DUCK
    cols, n = 1, len(cells)
    ch = (size[0] - (n - 1)) // n
    ch -= ch % 2
    cw = size[1]

    def gen():
        gens = [f.frames(sm.t_trig(o) - 0.3, sm.t_trig(o) + seconds, (ch, cw), sm.CAM,
                         attrib=False, text=sm.speed_text(o), text_pos="tr")
                for _, f, o in cells]  # fmt: skip
        for frames in zip(*gens, strict=True):
            yield m02.tile_frame(size, list(frames), [t for t, _, _ in cells], None, cols)

    return st.Clip(gen(), max(1, round((seconds + 0.3) * st.FPS)), tag="real time")


def ch_sims(sec: float) -> st.Chapter:
    run = sm.main_run()
    it = sm.best(run)
    cells = [(sm.SIM_NAME[s], *sm.replay(run, it, sim=s)) for s in ("reference", "as_trained")]
    cr = sr._config(sr.Spec(None, as_trained=False))
    ca = sr._config(sr.Spec(None, as_trained=True))

    def body(ax, c):
        y = st.header(
            ax, 24, c.data["top"], st.PW - 48, f"iteration {it}, median of {len(rs.SEEDS)} replays"
        )
        st.txt(ax, 24, y, f"{'':<12}{'top':>6}{'t90':>7}{'upright':>9}{'air':>6}",
               color=theme.MUTED, mono=True)  # fmt: skip
        y += 24
        for s, nm in (("reference", "CPU ref"), ("as_trained", "CPU train"), ("gpu", "GPU")):
            st.txt(ax, 24, y, f"{nm:<12}{fmt(sm.value(run, it, s), '.2f'):>6}"
                   f"{fmt(sm.value(run, it, s, 't_top90'), '.1f'):>7}"
                   f"{fmt(sm.value(run, it, s, 'upright_frac'), '.0%'):>9}"
                   f"{fmt(sm.value(run, it, s, 'airborne_frac'), '.0%'):>6}",
                   mono=True)  # fmt: skip
            y += 24
        y = st.header(ax, 24, y + 8, st.PW - 48, "what differs (reference vs training-like)")
        y = kv(ax, 24, y, [
            ("integrator", f"{cr.get('integrator')} vs {ca.get('integrator')}"),
            ("solver iterations", f"{cr.get('solver_iterations') or 'default'} vs "
                                  f"{ca.get('solver_iterations')}"),
            ("command delay, steps", f"{cr.get('cmd_delay')} vs {ca.get('cmd_delay')}"),
            ("joint speed lag", f"{cr.get('joint_vel_lag')} vs {ca.get('joint_vel_lag')} step"),
        ], kw=210)  # fmt: skip
        st.lines(ax, 24, y + 4, "Best checkpoint rule: the fastest in the training-like CPU "
                 "sim, which tracks the GPU; the reference sim falls. top m/s, t90 s.", 52,
                 color=theme.MUTED, step=24)  # fmt: skip

    v = {s: sm.value(run, it, s) for s in ("reference", "as_trained", "gpu")}
    near = min(("reference", "as_trained"), key=lambda s: abs(v[s] - v["gpu"]))
    pace = "slower" if v["reference"] < v["as_trained"] else "faster"
    text = "The same checkpoint, the same seed, two CPU physics settings. "
    if math.isfinite(v["gpu"]):
        text += f"The {SIM_SHORT[near]} one is closer to the GPU training sim. "
    text += (f"The reference one runs the gait {pace} than the training-like one; which is "
             "closer to the real robot is not measured yet.")  # fmt: skip
    return st.Chapter(
        "Two CPU sims disagree",
        text,
        [fn_ref(SPRINT / "sprint_replay.py", "_config"),
         fn_ref(SPRINT / "sprint_results.py", "build")],
        lambda: repeat(lambda: race_clip(cells, 4.0), sec),
        body, seconds=sec, key=lambda c: 0, text_width=52,
    )  # fmt: skip


SIM_SHORT = {"reference": "reference", "as_trained": "training-like"}


def leap_numbers() -> dict:
    """momentum.py: 02's 1.0 A leap on flat ground, COM reach over its window, from standing vs
    after a velstand run-up (median over seeds, per sim)."""
    t = pd.read_parquet(DATA / "momentum.parquet")
    t = t[t.trick == "leap"]
    out = {}
    for (runup, mode), g in t.groupby(["runup", "mode"]):
        out[(runup, mode)] = dict(reach=float(g.reach.median()), v_in=float(g.v_in.median()),
                                  upright=float(g.upright.mean()), n=len(g))  # fmt: skip
    return out


def ch_recap(sec: float) -> st.Chapter:
    lp = leap_numbers()

    def body(ax, c):
        y = st.header(ax, 24, c.data["top"], st.PW - 48, "best checkpoints (median top, m/s)")
        for k in sm.runs():
            b = sm.best(k)
            lit = k == sm.main_run()
            amps = rs.RUNS[k]["amps"]
            y0 = y - 12
            x = sm.value(k, b, "as_trained") / sm.base(amps, "as_trained")
            st.txt(ax, 24, y, f"{sm.label(k)} · it {b}", weight="semibold")
            st.txt(ax, st.PW - 24, y, f"{fmt(x, '.1f')}x walk", color=theme.MUTED, ha="right")
            st.txt(ax, 24, y + 24, f"train-like {fmt(sm.value(k, b, 'as_trained'))} · ref "
                   f"{fmt(sm.value(k, b, 'reference'))} · GPU {fmt(sm.value(k, b, 'gpu'))}",
                   mono=True)  # fmt: skip
            if lit:
                ax.add_patch(Rectangle((12, y0), 4, 48, color=theme.ACCENT, lw=0))
            y += 58
        y = st.header(ax, 24, y - 4, st.PW - 48, "next: the sprint into 02's leap")
        a, b = lp.get(("standing", "as_trained")), lp.get((f"velstand {sr.CMD_VX:g}", "as_trained"))
        if a and b:
            y = kv(ax, 24, y, [("leap from standing", f"reach {a['reach']:.2f} m"),
                               (f"after velstand at {sr.CMD_VX:g} m/s",
                                f"reach {b['reach']:.2f} m")], kw=250)  # fmt: skip
            verdict = "did not lengthen" if b["reach"] <= a["reach"] else "lengthened"
            st.lines(ax, 24, y + 4, f"momentum.py, CPU training-like sim: the walk's run-up "
                     f"{verdict} 02's leap. Next: train the leap from the sprint's speed.", 52,
                     color=theme.MUTED, step=24)  # fmt: skip

    return st.Chapter(
        "Recap and next step",
        "Pay only for new forward ground, keep the real current limit, pick the fastest "
        "checkpoint in the training-like CPU sim. Left: media/chart.png.",
        [fn_ref(SPRINT / "sprint_media.py", "chart"), fn_ref(SPRINT / "momentum.py", "main")],
        lambda: chart_still(MEDIA / "chart.png", sec),
        body, seconds=sec, key=lambda c: 0,
    )  # fmt: skip


def how_it_works(quick: bool = False) -> Path:
    path = MEDIA / "how_it_works.mp4"
    sec = 3.0 if quick else 12.0
    chs = [ch_question(sec), ch_reward(sec), ch_training(sec), ch_gait(sec, quick),
           ch_limits(sec, quick), ch_sims(sec), ch_recap(sec)]  # fmt: skip
    st.film(path, chs, "duck-sprint-jump: how it works",
            "The reward, the training, the gait, the limit, and two sims.", {})  # fmt: skip
    return path


# --- sensor map ---------------------------------------------------------------------------------
def sensor_map(path: Path = MEDIA / "sensor_map.png") -> Path:
    d = step_data()
    out, k, film = d["out"], d["k"], d["film"]
    obs = out["steps"]["obs"][k]
    W, H = 1920, 1080
    U = H / 40
    PT = 72 / 100
    i_phys = (out["n_pre"] + k) * md.DECIMATION
    rsize = (640, 960)
    m = film.model
    dd = mujoco.MjData(m)
    dd.qpos[:] = film.qpos[i_phys]
    mujoco.mj_forward(m, dd)
    q = dd.qpos[3:7]
    yaw = math.degrees(math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)))
    trunk = dd.xpos[m.body("trunk_base").id]
    cam = render.free_camera(lookat=(trunk[0], trunk[1], 0.1), distance=0.62,
                             azimuth=yaw + 180 + 40, elevation=-12.0)  # fmt: skip
    mk = Marks(film).at(i_phys)
    with render.Renderer(m, rsize, camera=cam) as r:
        r.update(dd)
        img = r._r.render().copy()
        px = m02.project(r.scene, rsize, np.vstack([mk["joints"], mk["imu"][None]]))

    theme.apply_mpl()
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    fig.patch.set_facecolor(theme.BG)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    ax.imshow(img, extent=(0, rsize[1], rsize[0], 0), zorder=0)
    ax.plot([0, rsize[1]], [rsize[0], rsize[0]], color=theme.LINE, lw=1)
    ax.plot([rsize[1], rsize[1]], [0, H], color=theme.LINE, lw=1)

    def tx(x, y, s, size=1.0, color=theme.FG, mono=False, **kw):
        ax.text(x, y, s, fontsize=size * U * PT, color=color, va=kw.pop("va", "top"),
                **(dict(family=theme.MONO_FAMILY) if mono else {}), **kw)  # fmt: skip

    # markers + leader-line labels in two columns at the image edges
    nj = len(md.JOINTS)
    jp, ip = px[:nj], px[nj]
    for p in jp:
        ax.scatter([p[0]], [p[1]], s=40, color=theme.FG, zorder=3, edgecolors="none")
    ax.scatter([ip[0]], [ip[1]], s=140, marker="s", color=theme.ACCENT, zorder=4)
    mid = float(np.median(jp[:, 0]))
    for side, xl in ((jp[:, 0] < mid, 40.0), (jp[:, 0] >= mid, rsize[1] - 40.0)):
        idx = np.flatnonzero(side)
        idx = idx[np.argsort(jp[idx, 1])]
        ys = np.clip(jp[idx, 1], 1.0 * U, rsize[0] - 3.0 * U)
        for a in range(1, len(ys)):
            ys[a] = max(ys[a], ys[a - 1] + 1.15 * U)
        if len(ys) and ys[-1] > rsize[0] - 2.2 * U:
            ys -= ys[-1] - (rsize[0] - 2.2 * U)
        for j, yl in zip(idx, ys, strict=True):
            left = xl < mid
            ax.plot([xl + (30 if left else -30), jp[j, 0]], [yl, jp[j, 1]], color=theme.MUTED,
                    lw=0.8, zorder=2)  # fmt: skip
            tx(xl if left else xl, yl, f"{j + 1}", 1.0, theme.FG, mono=True, va="center",
               ha="left" if left else "right")  # fmt: skip
    ax.plot([ip[0], ip[0] + 60], [ip[1], ip[1] - 60], color=theme.ACCENT, lw=1)
    tx(ip[0] + 66, ip[1] - 60, "IMU", 1.0, theme.FG, mono=True, va="center")
    head = f"{sm.label(d['run'])} · it {d['it']} · step {k} · {k * out['dt']:.2f} s".upper()
    tx(24, rsize[0] - 1.6 * U, head, 1.0, theme.FG, mono=True)

    # the 14 encoders (below the duck)
    sl = d["sl"]
    qv = obs[sl["dof_pos"]] + md.HOME
    vv = obs[sl["dof_vel"]]
    y0 = rsize[0] + 0.7 * U
    tx(
        24,
        y0,
        f"THE {len(md.JOINTS)} JOINT ENCODERS · ANGLE RAD · SPEED RAD/S",
        1.0,
        theme.MUTED,
        mono=True,
    )
    for j, nm in enumerate(md.JOINTS):
        col, row = divmod(j, 7)
        x, y = 24 + col * 470, y0 + 1.5 * U + row * 1.25 * U
        tx(x, y, f"{j + 1:>2}", 1.0, theme.MUTED, mono=True)
        tx(x + 1.9 * U, y, short(nm), 1.0)
        tx(x + 8.6 * U, y, f"{qv[j]:+.2f} {vv[j]:+6.2f}", 1.0, mono=True)

    # the observation (right)
    rx = rsize[1] + 50
    tx(rx, 16, "What the sprint policy senses", 1.5, weight="semibold")
    tx(rx, 16 + 1.9 * U, f"its {len(obs)} inputs at this step, in order; bars scaled per row",
       1.0, theme.MUTED)  # fmt: skip
    y = 16 + 4.0 * U
    rh = 2.75 * U
    for name, n, src, v in obs_blocks(obs):
        ax.plot([rx, W - 40], [y, y], color=theme.LINE, lw=1)
        tx(rx, y + 0.3 * U, f"{name} · {n}", 1.15, weight="semibold")
        tx(rx, y + 1.5 * U, src, 1.0, theme.MUTED)
        sc = float(np.abs(v).max())
        bars(ax, rx + 520, y + 0.35 * U, 250, rh - 0.7 * U, v, sc if sc > 0 else 1.0)
        tx(W - 40, y + 0.9 * U, f"±{sc:.2f}", 1.0, theme.MUTED, mono=True, ha="right")
        y += rh
    ax.plot([rx, W - 40], [y, y], color=theme.LINE, lw=1)
    gr = obs[sl["projected_gravity"]]
    cmd = obs[sl["command"]]
    notes = [
        f"gyro {' '.join(f'{x:+.2f}' for x in obs[sl['gyro']])} rad/s",
        f"gravity {' '.join(f'{x:+.2f}' for x in gr)}",
        f"command: vx {cmd[0]:.2f}, {int((cmd[1:] == 0).sum())} zeros",
    ]
    y += 0.6 * U
    for ln in notes:
        tx(rx, y, ln, 1.0, mono=True)
        y += 1.3 * U
    y += 0.5 * U
    lag = d["cfg"].get("joint_vel_lag")
    for ln in ("No ToF: the head's ToF depth sensor is not an input of", "the sprint; it runs "
               "blind, on the IMU and the encoders.", f"Joint speed reaches it {lag} control "
               "step late here, as in training.", "On the duck: white dots the joint axes "
               "(encoders),", "orange the IMU, in the trunk."):  # fmt: skip
        tx(rx, y, ln, 1.0, theme.MUTED)
        y += 1.3 * U
    tx(24, H - 1.6 * U, f"CPU BAM sim, training-like, {amps_s(d['amps'])} A, seed 0", 1.0,
       theme.MUTED, mono=True)  # fmt: skip
    arr = compose.figure_to_array(fig)
    plt.close(fig)
    arr = compose.label(arr, m02.ATTRIBUTION, pos="br", size=theme.min_text(H), color=theme.FG,
                        weight="regular", margin=10)  # fmt: skip
    video.write_png(path, arr)
    return path


# --- stack map ----------------------------------------------------------------------------------
def stack_map(path: Path = MEDIA / "stack_map.png") -> Path:
    run = sm.main_run()
    it = sm.best(run)
    amps = rs.RUNS[run]["amps"]
    nt = net(rs.onnx(run, it))
    mt = limits.motor()
    rp, res_ = (
        SPRINT / "sprint_replay.py",
        SPRINT / "sprint_results.py",
    )
    train = SPRINT / "train_sprint.py"
    obs = " · ".join(f"{NAMES[k]} {n}" for k, n in md.OBS_SLICES)
    hz = 1 / CTRL_DT
    onnx_rel = Path(rs.onnx(run, it)).relative_to(HERE).as_posix()
    pipeline = [
        ("VelStand stands", f"Pollen's velstand.onnx at a zero command for {sr.PRE_S:g} s",
         f"{fn_ref(MICRO, 'Skills')} · {ref(rp, r'^PRE_S', 'PRE_S')}", False),
        ("Sprint skill triggered", f"Skills.trigger_behavior: constant twist vx {sr.CMD_VX:g} "
         f"for {sr.EPISODE_S:g} s, the training command", f"{fn_ref(MICRO, 'trigger_behavior')} · "
         f"{ref(rp, r'trigger_behavior\(SKILL\)', 'trigger')}", False),
        (f"{md.OBS_DIM}-D observation", obs,
         f"{fn_ref(MICRO, 'control')} · {ref(MICRO, r'^OBS_SLICES', 'OBS_SLICES')}", False),
        ("MLP policy (ONNX)", f"{run} it {it}: " + "-".join(map(str, nt["dims"])) +
         f" {nt['act'].upper()}, observation normaliser inside", onnx_rel, True),
        (f"{nt['dims'][-1]} joint targets", "target = home pose + action, every "
         f"{1000 * CTRL_DT:.0f} ms ({hz:.0f} Hz)",
         ref(MICRO, r"target = self.default_pose", "target"), False),
        (f"BAM XL330 servos at {amps_s(amps)} A", f"kt {mt['kt']:.3f} N m/A, R {mt['R']:.2f} ohm, "
         f"{mt['V']:g} V: at most {mt['kt'] * amps:.3f} N m, no load {mt['no_load']:.1f} rad/s",
         f"{fn_ref(MICRO, '_physics_step')} · {fn_ref(EXP / 'core/limits.py', 'envelope')}", False),
        ("Physics", f"MuJoCo, {1000 * md.SIM_DT:.0f} ms steps x {md.DECIMATION} per control "
         f"step, +/-{facts()['play']:.0f} deg backlash, floor contacts",
         fn_ref(MICRO, "MicroduckSim"), False),
    ]  # fmt: skip
    envs = kwarg(train, r"num_envs=(\d+)")
    iters = kwarg(train, r"iterations=(\d+)")
    every = kwarg(train, r"every=(\d+)")
    warm = kwarg(train, r"model_(\d+)\.pt")
    genvs = kwarg(res_, r'"--envs", "(\d+)"')
    tilt = const(ENV_CFG, "FALL_TILT_DEG")
    best = " · ".join(f"{sm.label(k)}: it {sm.best(k)}" for k in sm.runs())
    training = [
        ("Reward (rfs_sprint_tasks)", f"+{const(ENV_CFG, 'PROGRESS_W'):g} per m of new COM "
         f"record; yaw rate^2 x {const(ENV_CFG, 'YAW_RATE_W'):g}",
         fn_ref(MDP, "sprint_progress")),
        ("Terminations", f"any pose: NaN only; upright: tilt > {tilt:g} deg, fall "
         f"{const(ENV_CFG, 'FALL_W'):g}", fn_ref(ENV_CFG, "make_sprint_env_cfg")),
        ("train_sprint.py", f"PPO, {envs} envs, {iters} iterations, export every {every}; "
         f"from VelStand it {warm}", ref(train, r"^_SPRINT", "_SPRINT")),
        ("eval_sprint.py", f"GPU eval per checkpoint: {genvs} envs x one "
         f"{const(ENV_CFG, 'EPISODE_LENGTH_S'):g} s episode", fn_ref(SPRINT / "eval_sprint.py",
                                                                  "rollout")),
        ("sprint_replay.py", f"CPU BAM replay as a triggered skill, 2 sims x {len(rs.SEEDS)} "
         "seeds", fn_ref(rp, "run")),
        ("sprint_results.py", f"best = fastest in the training-like CPU sim: {best}",
         fn_ref(res_, "build")),
    ]  # fmt: skip

    W, H = 2000, 1000
    U = H / 40
    PT = 72 / 100
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    fig.patch.set_facecolor(theme.BG)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    def t(x, y, s, size=1.0, color=theme.FG, mono=False, **kw):
        ax.text(x, y, s, fontsize=size * U * PT, color=color, va=kw.pop("va", "top"),
                **(dict(family=theme.MONO_FAMILY) if mono else {}), **kw)  # fmt: skip

    def hair(x0, x1, y):
        ax.plot([x0, x1], [y, y], color=theme.LINE, lw=1, solid_capstyle="butt")

    x0, xr = 60, 1180
    t(x0, 1.0 * U, f"#ROBOTICSFROMSCRATCH {sm.NN}", 1.0, theme.MUTED, mono=True)
    t(x0, 2.4 * U, "Microduck sprint: from standing to physics", 2.2, weight="semibold")
    t(x0, 5.2 * U, f"At run time one loop, {hz:.0f} times a second, on the CPU (sprint_replay.py "
      "in 01's MicroduckSim); trained on the GPU in mjlab.", 1.0, theme.MUTED)  # fmt: skip
    top = 7.6 * U
    t(x0, top, f"THE SPRINT · {hz:.0f} HZ", 1.0, theme.MUTED, mono=True)
    row_h = 3.75 * U
    y = top + 1.7 * U
    for i, (name, what, where, lit) in enumerate(pipeline, 1):
        hair(x0, xr - 60, y)
        if lit:
            ax.add_patch(plt.Rectangle((x0 - 24, y), 6, row_h, color=theme.ACCENT, lw=0))
        t(x0, y + 0.4 * U, f"{i:02d}", 1.0, theme.MUTED, mono=True)
        t(x0 + 70, y + 0.25 * U, name, 1.2, weight="semibold")
        t(x0 + 70, y + 1.55 * U, what, 1.0)
        t(x0 + 70, y + 2.6 * U, where, 1.0, theme.MUTED, mono=True)
        y += row_h
    hair(x0, xr - 60, y)

    t(xr, top, "TRAINING AND MEASURING", 1.0, theme.MUTED, mono=True)
    y = top + 1.7 * U
    for name, what, where in training:
        hair(xr, W - 60, y)
        t(xr, y + 0.25 * U, name, 1.2, weight="semibold")
        wl = _wrap(what, 56)
        for j, ln in enumerate(wl):
            t(xr, y + (1.55 + 1.05 * j) * U, ln, 1.0)
        t(xr, y + (1.6 + 1.05 * len(wl)) * U, where, 1.0, theme.MUTED, mono=True)
        y += (2.75 + 1.05 * len(wl)) * U
    hair(xr, W - 60, y)
    t(x0, 36.6 * U, f"The command is constant (twist vx {sr.CMD_VX:g}), so the sprint can run as a "
      "triggered skill like 02's jumps. Sim only so far.", 1.0)  # fmt: skip
    t(x0, 38.0 * U, "Every number on this page is read from the code, the ONNX file or "
      "data/results.json when it is drawn (sprint_films.py).", 1.0, theme.MUTED)  # fmt: skip
    video.write_png(path, compose.figure_to_array(fig))
    plt.close(fig)
    return path


def _wrap(s: str, n: int) -> list[str]:
    import textwrap

    return textwrap.wrap(s, n)


# --- main ---------------------------------------------------------------------------------------
def main(quick: bool = False, only: str | None = None) -> None:
    want = set(only.split(",")) if only else {"explainer", "how", "sensor", "stack"}
    QUICK["on"] = quick
    if "stack" in want:
        print(stack_map(), flush=True)
    if "sensor" in want:
        print(sensor_map(), flush=True)
    if "explainer" in want:
        p = explainer(quick)
        print(p, f"{st.seconds(p):.1f} s", flush=True)
    if "how" in want:
        p = how_it_works(quick)
        print(p, f"{st.seconds(p):.1f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", help="comma list of explainer,how,sensor,stack")
    a = ap.parse_args()
    main(a.quick, a.only)
