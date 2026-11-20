"""how_it_works.mp4 + sensor_map.png: how the duck really works, slowly.

A slower, deeper companion to explainer.mp4. This module holds the shared plumbing (frame
streaming, panels, callouts, split layouts, the chapter loop) and Open Duck's content; the
Microduck's nine chapters (--duck micro) are in micro_story.py. Open Duck's nine chapters:

  1 anatomy      where every sensor and motor sits (callouts anchored at real 3D points)
  2 IMU          gyro + accelerometer: what, where, units, its observation slots
  3 joints       14 servo encoders: angle and speed
  4 feet         the two foot switches
  5 command      the two inputs that are not sensors: the command and the gait clock
  6 observation  the 101 numbers, filled slice by slice from their sources
  7 policy       the network layer by layer, re-implemented in numpy and checked against
                 onnxruntime on every traced observation
  8 actuators    action -> target -> speed clip -> position actuator -> torque
  9 recap        the whole loop at real time

Built by demo.py from the same traced walk (viz.fine_run). Every number on screen is read
from the run, the compiled model, the ONNX file or the vendor sources (`vendor_facts`), and
every formula shown is asserted against the data before it is drawn.

uv run python how_it_works.py [--duck open]   -> media/<duck>/how_it_works.mp4, sensor_map.png
uv run python how_it_works.py [chapter ...]   render only some chapters (e.g. `policy`) to
                                              media/<duck>/how_it_works_<names>.mp4, for checking
"""

import re
import textwrap
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import common  # noqa: F401  (headless GL setup; import before mujoco)
from common import cards, compose, paths, render, theme, video

import imageio_ffmpeg
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import onnx
import onnxruntime as ort
import report
import viz
from duck import (
    ACTION_SCALE,
    DOF_VEL_SCALE,
    JOINTS,
    MAX_MOTOR_VELOCITY,
    OBS_DIM,
    OBS_SLICES,
    SIM_DT,  # fmt: skip
    Config,
    _nb_steps_in_period,
    cols,
    obs_slices,
)
from explainer import SHORT, _arrays, _box, _spark, _txt
from fetch_vendor import ONNX, PLAYGROUND, RUNTIME
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch
from onnx import numpy_helper
from PIL import Image, ImageDraw

FPS = 25
NN = paths.project_number(__file__)
H, W = render.WIDE
KNEE = JOINTS.index("left_knee")
HEAD = [JOINTS.index(j) for j in ("neck_pitch", "head_pitch", "head_yaw", "head_roll")]
LEGS = [j for j in range(len(JOINTS)) if j not in HEAD]
T_FREEZE = 6.0  # s: the control step that chapters 6 and 7 freeze on
WPS = 3.3  # reading speed for holds, words per second (slow)
CMAP = LinearSegmentedColormap.from_list("rfs", [theme.ACCENT_2, theme.PANEL, theme.ACCENT])
LINE = "#2A3340"  # panel rule colour, as in explainer.py
CHAPTERS = ("anatomy", "imu", "joints", "feet", "command", "observation", "policy",
            "actuators", "recap")  # fmt: skip
TOTAL = len(CHAPTERS)
SOLES = ("left_foot_bottom_tpu", "right_foot_bottom_tpu")
CMD_NAMES = ["vx", "vy", "yaw rate", "neck pitch", "head pitch", "head yaw", "head roll"]
CMD_UNITS = ["m/s", "m/s", "rad/s", "rad", "rad", "rad", "rad"]


def read_s(text: str, lo: float = 4.0) -> float:
    """Seconds to hold a text on screen."""
    return max(lo, len(text.split()) / WPS + 1.0)


# --- facts read from the vendor sources ---------------------------------------------------
def _grep(path: Path, pattern: str) -> tuple[re.Match, str]:
    """First match of `pattern` in a vendor file, and its "file.py:line" reference."""
    text = path.read_text()
    m = re.search(pattern, text, re.M)
    if m is None:
        raise RuntimeError(f"{path.name}: no match for {pattern!r}; did the vendor pin change?")
    return m, f"{path.name}:{text.count(chr(10), 0, m.start()) + 1}"


def vendor_facts() -> dict:
    """Hardware facts shown on screen, each parsed out of the pinned vendor code."""
    rt = RUNTIME / "mini_bdx_runtime" / "mini_bdx_runtime"
    walk = RUNTIME / "scripts" / "v2_rl_walk_mujoco.py"
    sim = PLAYGROUND / "playground" / "open_duck_mini_v2"
    hwi = rt / "rustypot_position_hwi.py"
    f: dict = {}
    _, f["imu_ctor"] = _grep(rt / "raw_imu.py", r"adafruit_bno055\.BNO055_I2C\(i2c\)")
    _grep(rt / "raw_imu.py", r"^\s+self\.imu\.mode = adafruit_bno055\.NDOF_MODE")
    _grep(rt / "raw_imu.py", r"self\.imu\.axis_remap = \(")
    _, f["imu_ref"] = _grep(rt / "raw_imu.py", r"def get_data")
    m, f["feet_ref"] = _grep(rt / "feet_contacts.py", r"LEFT_FOOT_PIN = board\.(D\d+)\s+"
                             r"RIGHT_FOOT_PIN = board\.(D\d+)")  # fmt: skip
    f["pins"] = (m[1], m[2])
    m, f["pos_ref"] = _grep(hwi, r"return np\.array\(np\.around\(present_positions, (\d)\)\)")
    f["round"] = 10.0 ** -int(m[1])
    m, f["vel_ref"] = _grep(hwi, r"return np\.array\(np\.around\(present_velocities, (\d)\)\)")
    assert 10.0 ** -int(m[1]) == f["round"]
    m, _ = _grep(hwi, r"rustypot\.feetech\(usb_port, (\d+)\)")
    f["baud"] = int(m[1])
    block, _ = _grep(hwi, r"self\.joints = \{([^}]*)\}")
    ids = {k: int(v) for k, v in re.findall(r'^\s+"(\w+)": (\d+),', block[1], re.M)}
    assert list(ids) == JOINTS, "servo order on the bus != policy joint order"
    f["ids"] = ids
    m, _ = _grep(RUNTIME / "scripts" / "check_voltage.py", r"Feetech(STS\d+)IO")
    f["servo"] = f"Feetech {m[1]}"
    f["kp"] = int(_grep(walk, r'add_argument\("-p", type=int, default=(\d+)\)')[0][1])
    f["kd"] = int(_grep(walk, r'add_argument\("-d", type=int, default=(\d+)\)')[0][1])
    m, f["kp_ref"] = _grep(walk, r"kps\[5:9\] = \[(\d+), \1, \1, \1\]")
    f["kp_head"] = int(m[1])
    _, f["gamepad_ref"] = _grep(walk, r"self\.xbox_controller\.get_last_command\(\)")
    _, f["obs_ref"] = _grep(walk, r"def get_obs")
    _, f["target_ref"] = _grep(walk, r"self\.motor_targets = self\.init_pos \+ action")
    _, f["phase_ref"] = _grep(walk, r"self\.imitation_i \+= 1")
    _, f["antenna_ref"] = _grep(walk, r'ignore=\[\s+"left_antenna",')
    _, f["split_ref"] = _grep(PLAYGROUND / "playground" / "common" / "export_onnx.py",
                              r"loc, _ = tf\.split\(logits, 2")  # fmt: skip
    _, f["sim_gyro"] = _grep(sim / "mujoco_infer_base.py", r"def get_gyro")
    _, f["sim_feet"] = _grep(sim / "mujoco_infer_base.py", r"def get_feet_contacts")
    _, f["sim_obs"] = _grep(sim / "mujoco_infer.py", r"def get_obs")
    _, f["sim_phase"] = _grep(sim / "mujoco_infer.py", r"self\.imitation_i \+= 1\.0")
    _, f["sim_target"] = _grep(
        sim / "mujoco_infer.py",
        r"self\.motor_targets = \(?\s*"
        r"self\.default_actuator \+ action \* self\.action_scale",
    )
    _, f["sim_act"] = _grep(sim / "xmls" / "open_duck_mini_v2.xml", r"<position ")
    _, f["sim_sensors"] = _grep(sim / "xmls" / "sensors.xml", r'<gyro site="imu"')
    return f


# --- the policy, re-implemented -------------------------------------------------------
GRAPH_OPS = ["Sub", "Mul", "Gemm", "Sigmoid", "Mul", "Gemm", "Sigmoid", "Mul", "Gemm",
             "Sigmoid", "Mul", "Gemm", "Split", "Tanh"]  # fmt: skip
HIDDEN = "mlp_13_1/MLP_0_1/hidden_{}_1/"


class Policy:
    """BEST_WALK_ONNX_2.onnx as plain numpy, from the graph's own initializers."""

    def __init__(self, path: Path = ONNX):
        g = onnx.load(str(path)).graph
        ops = [n.op_type for n in g.node]
        if ops != GRAPH_OPS:
            raise RuntimeError(f"unexpected ONNX graph: {ops}")
        for n in g.node:
            if n.op_type == "Gemm":
                attrs = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
                assert attrs.get("transA", 0) == 0 and attrs.get("transB", 0) == 0
                assert attrs.get("alpha", 1.0) == 1.0 and attrs.get("beta", 1.0) == 1.0
        split = next(n for n in g.node if n.op_type == "Split")
        tanh = next(n for n in g.node if n.op_type == "Tanh")
        used = {i for n in g.node for i in n.input} | {o.name for o in g.output}
        assert tanh.input[0] == split.output[0] and split.output[1] not in used
        init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
        self.mean = init["mlp_13_1/sub/ReadVariableOp:0"]
        self.inv_std = init["ConstantFolding/mlp_13_1/truediv_recip:0"]
        self.W = [init[HIDDEN.format(i) + "Cast/ReadVariableOp:0"] for i in range(4)]
        self.b = [init[HIDDEN.format(i) + "BiasAdd/ReadVariableOp:0"] for i in range(4)]
        self.widths = [self.W[0].shape[0]] + [w.shape[1] for w in self.W]
        self.layer_params = [w.size + b.size for w, b in zip(self.W, self.b, strict=True)]
        self.n_params = sum(self.layer_params) + self.mean.size + self.inv_std.size
        self.n_act = self.widths[-1] // 2

    def forward(self, obs: np.ndarray) -> dict:
        x = np.atleast_2d(obs).astype(np.float32)
        out = {"raw": x, "norm": (x - self.mean) * self.inv_std}
        h = out["norm"]
        for i in range(3):
            z = h @ self.W[i] + self.b[i]
            h = z * (np.float32(0.5) * (np.float32(1) + np.tanh(z / np.float32(2))))  # SiLU
            out[f"h{i + 1}"] = h
        out["out"] = h @ self.W[3] + self.b[3]
        out["act"] = np.tanh(out["out"][:, : self.n_act])
        return out


def check_policy(pol: Policy, obs: np.ndarray, recorded: np.ndarray) -> float:
    """numpy forward == onnxruntime on every observation; fails loudly otherwise."""
    sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    ref = np.stack([sess.run(None, {"obs": o[None].astype(np.float32)})[0][0] for o in obs])
    mine = pol.forward(obs)["act"]
    diff = float(np.abs(mine - ref).max())
    diff_rec = float(np.abs(mine - recorded).max())
    print(f"  numpy forward vs onnxruntime: max |diff| {diff:.2e} over {len(obs)} observations"
          f" (vs the recorded actions {diff_rec:.2e})", flush=True)  # fmt: skip
    if not (diff < 1e-4 and diff_rec < 1e-4):
        raise AssertionError(f"numpy policy != onnxruntime (max diff {diff}, {diff_rec})")
    return diff


# --- the data, checked -------------------------------------------------------------------
class Data:
    """Everything the chapters read, computed once from the traced walk."""

    def __init__(self, run: viz.FineRun):
        self.run, self.m, df = run, run.model, run.df
        self.a = _arrays(run)
        self.a["cmd"] = cols(df, "command_")
        self.a["phase_i"] = df.phase_i.to_numpy()
        self.facts = vendor_facts()
        self.home = self.m.keyframe("home").ctrl.copy()
        self.sl = obs_slices()
        self.accel_offset = Config().accel_offset
        self.nb = _nb_steps_in_period()
        self.kstar = int(np.searchsorted(self.a["t"], T_FREEZE))
        self.pstar = self.sense_index(self.kstar)
        self._check_obs()
        self.pol = Policy()
        self.fw = self.pol.forward(self.a["obs"])
        self.onnx_diff = check_policy(self.pol, self.a["obs"], self.a["act"])
        self.scale = {k: float(np.quantile(np.abs(self.fw[k]), 0.99))
                      for k in ("raw", "norm", "h1", "h2", "h3", "out")}  # fmt: skip
        self.contrib = self.fw["h3"] * self.pol.W[3][:, KNEE]  # (steps, 128) exact shares
        pre = self.contrib.sum(1) + self.pol.b[3][KNEE]
        assert np.allclose(pre, self.fw["out"][:, KNEE], atol=1e-4), "knee shares don't sum"
        self._actuators()
        still = self.a["t"] < 2.0
        self.acc_still = self.a["acc"][still].mean(0)
        self.us = {s: float(np.median(v)) for s, v in self.a["us"].items()}
        self.lag_steps, self.amp = report.knee_lag(df)

    def sense_index(self, k: int) -> int:
        """Physics-step index of the state control step k senses."""
        return int(np.flatnonzero(self.run.counter == 10 * (k + 1))[0])

    def _check_obs(self) -> None:
        """Every observation slice equals its source, as the chapters claim."""
        a, sl, obs = self.a, self.sl, self.a["obs"]

        def prev(x, n):  # the value n control steps earlier; zeros before the first step
            return np.vstack([np.zeros((n, x.shape[1])), x[:-n]])

        expect = {
            "gyro": a["gyro"],
            "accel": a["acc"] + np.array([self.accel_offset, 0, 0]),
            "command": a["cmd"],
            "dof_pos": a["q"] - self.home,
            "dof_vel": a["qd"] * DOF_VEL_SCALE,
            "last_action": prev(a["act"], 1),
            "last_last_action": prev(a["act"], 2),
            "last_last_last_action": prev(a["act"], 3),
            "motor_targets": np.vstack([self.home[None], a["ctrl"][:-1]]),
            "contacts": a["contacts"],
        }
        for name, val in expect.items():
            err = np.abs(obs[:, sl[name]] - val).max()
            assert err < 1e-9, f"obs slice {name} != its source (max err {err})"
        ang = 2 * np.pi * a["phase_i"] / self.nb
        assert np.abs(obs[:, sl["phase"]] - np.c_[np.cos(ang), np.sin(ang)]).max() < 1e-9
        assert obs.shape[1] == OBS_DIM

    def _actuators(self) -> None:
        """Torque at every physics step from the actuator law, checked against MuJoCo."""
        m, run = self.m, self.run
        self.qadr = np.array([m.joint(j).qposadr[0] for j in JOINTS])
        self.vadr = np.array([m.joint(j).dofadr[0] for j in JOINTS])
        self.kp = m.actuator_gainprm[:, 0].copy()
        assert np.allclose(m.actuator_biasprm[:, 1], -self.kp)
        assert np.allclose(m.actuator_biasprm[:, [0, 2]], 0) and np.all(m.actuator_forcelimited)
        self.flim = m.actuator_forcerange.copy()
        q = run.qpos[:, self.qadr]
        self.tau = np.clip(self.kp * (run.ctrl - q), self.flim[:, 0], self.flim[:, 1])
        d = mujoco.MjData(m)
        for i in range(0, len(run.t), 97):
            d.qpos[:], d.qvel[:], d.ctrl[:] = run.qpos[i], run.qvel[i], run.ctrl[i]
            mujoco.mj_forward(m, d)
            err = np.abs(d.actuator_force - self.tau[i]).max()
            assert err < 1e-9, f"actuator_force != clip(kp*(ctrl-q)) at step {i} ({err})"
        walk = (run.t >= 4) & (run.t < 12)
        self.sat = float((np.abs(self.tau[walk, KNEE]) >= self.flim[KNEE, 1] - 1e-9).mean())
        self.peak = float(np.abs(self.tau[walk, KNEE]).max())
        self.damping = float(m.dof_damping[self.vadr[KNEE]])
        self.armature = float(m.dof_armature[self.vadr[KNEE]])
        self.friction = float(m.dof_frictionloss[self.vadr[KNEE]])
        for arr in (m.actuator_gainprm[:, 0], m.dof_damping[self.vadr]):
            assert np.allclose(arr, arr[0]), "chapters assume all 14 joints share these"

    def k_at(self, p: int) -> int:
        return int(max(self.run.k[p], 0))


# --- frame plumbing ----------------------------------------------------------------------
class Mp4:
    """Streams frames to ffmpeg, so a 4-minute cut never sits in memory."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.gen = imageio_ffmpeg.write_frames(
            str(path), (W, H), fps=FPS, codec="libx264", pix_fmt_out="yuv420p", quality=None,
            output_params=["-crf", "18"], macro_block_size=1, ffmpeg_log_level="error",
        )  # fmt: skip
        self.gen.send(None)
        self.n = 0

    def add(self, frames) -> None:
        for f in frames:
            assert f.shape == (H, W, 3), f.shape
            self.gen.send(np.ascontiguousarray(f))
            self.n += 1

    def close(self) -> None:
        self.gen.close()


class Painter:
    """Matplotlib panels in pixel coordinates (y down); one render per distinct key."""

    def __init__(self, size: tuple[int, int]):
        self.h, self.w = size
        self.fig, self.ax = plt.subplots(figsize=(self.w / 100, self.h / 100), dpi=100)
        self.ax.set_position((0, 0, 1, 1))
        self.fig.patch.set_facecolor(theme.BG)
        self.cache: dict = {}

    def get(self, key, draw: Callable) -> np.ndarray:
        if key not in self.cache:
            ax = self.ax
            ax.clear()
            ax.set_xlim(0, self.w)
            ax.set_ylim(self.h, 0)
            ax.axis("off")
            draw(ax)
            img = compose.figure_to_array(self.fig)
            if img.shape[:2] != (self.h, self.w):
                img = compose.resize(img, (self.h, self.w))
            self.cache[key] = img
        return self.cache[key]

    def close(self) -> None:
        plt.close(self.fig)


def memo(cache: dict, key, fn: Callable):
    if key not in cache:
        cache[key] = fn()
    return cache[key]


def hstack_keys(keys, left: Callable, right: Callable) -> list[np.ndarray]:
    """Frames for `keys`; left(key)/right(key) return images; equal keys share one array."""
    out, cache = [], {}
    for key in keys:
        out.append(memo(cache, key, lambda key=key: np.concatenate([left(key), right(key)], 1)))
    return out


def play_idx(run: viz.FineRun, t0: float, t1: float, speed: float) -> np.ndarray:
    step = viz.physics_steps_per_frame(FPS, speed, run.dt)
    return np.round(np.arange(run.at(t0), run.at(t1), step)).astype(int)


def fade(clip: list, n: int = 8) -> list:
    return video.fade(clip, n_in=n, n_out=n)


# --- 2D drawing on rendered frames (PIL) -----------------------------------------------
def _spread(ys: list[float], hs: list[float], top: float, bottom: float, gap: float = 6):
    """Label tops near the desired centres `ys`, no overlaps, inside [top, bottom]."""
    out, cur = [], top
    for y, h in zip(ys, hs, strict=True):
        cur = max(cur, y - h / 2)
        out.append(cur)
        cur += h + gap
    over = out[-1] + hs[-1] - bottom if out else 0
    if over > 0:
        lim = bottom
        for j in range(len(out) - 1, -1, -1):
            out[j] = min(out[j], lim - hs[j])
            lim = out[j] - gap
    return out


def callouts(frame: np.ndarray, items: list[dict], cx: float, cols_x: tuple[float, float],
             top: float = 24, bottom: float = 600, size: int = 17) -> np.ndarray:  # fmt: skip
    """Labels in a left and a right column, each with a leader line to its pixel anchor.

    items: dicts with px (u, v), title, sub (optional), color. A label goes on the side of
    the duck its anchor is on; each column is sorted by anchor height so leaders don't cross.
    """
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    f1, f2 = theme.font(size, weight="semibold"), theme.font(size - 3)
    for side in ("l", "r"):
        group = sorted([it for it in items if (it["px"][0] > cx) == (side == "r")],
                       key=lambda it: it["px"][1])  # fmt: skip
        hs = [size + 6 + (size + 2 if it.get("sub") else 0) for it in group]
        tops = _spread([it["px"][1] for it in group], hs, top, bottom)
        for it, y in zip(group, tops, strict=True):
            col = theme.rgb(it.get("color", theme.ACCENT))
            tw = max(draw.textlength(it["title"], font=f1),
                     draw.textlength(it.get("sub", ""), font=f2))  # fmt: skip
            x = cols_x[1] if side == "r" else cols_x[0] - tw
            edge = x - 10 if side == "r" else x + tw + 10
            u, v = it["px"]
            draw.line([(u, v), (edge, y + size / 2 + 2)], fill=col, width=2)
            draw.ellipse([u - 4, v - 4, u + 4, v + 4], fill=col)
            draw.text((x, y), it["title"], font=f1, fill=theme.rgb(theme.FG))
            if it.get("sub"):
                draw.text((x, y + size + 4), it["sub"], font=f2, fill=theme.rgb(theme.MUTED))
    return np.asarray(img)


def tags(frame: np.ndarray, items: list[tuple], size: int = 16) -> np.ndarray:
    """Small text tags at pixel positions: (u, v, text, color)."""
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    fnt = theme.font(size, weight="semibold")
    for u, v, text, color in items:
        draw.text((u + 6, v - size / 2 - 2), text, font=fnt, fill=theme.rgb(color))
    return np.asarray(img)


def caption_bar(frame: np.ndarray, head: str, title: str, text: str) -> np.ndarray:
    """Bottom strip with a chapter tag, a title and up to two lines of text."""
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    y0 = H - 104
    draw.rectangle((0, y0, W, H), fill=theme.rgb(theme.PANEL))
    draw.text((40, y0 + 14), head, font=theme.font(15, mono=True), fill=theme.rgb(theme.MUTED))
    tf = theme.font(24, weight="semibold")
    draw.text((40 + draw.textlength(head, font=theme.font(15, mono=True)) + 16, y0 + 8), title,
              font=tf, fill=theme.rgb(theme.ACCENT))  # fmt: skip
    for j, line in enumerate(textwrap.wrap(text, 128)[:2]):
        draw.text((40, y0 + 44 + j * 26), line, font=theme.font(18), fill=theme.rgb(theme.FG))
    return np.asarray(img)


def speed_tag(frame: np.ndarray, speed: float | None) -> np.ndarray:
    text = "paused" if speed is None else (
        "real time" if speed == 1 else f"slow motion {speed:g}×")  # fmt: skip
    return compose.label(frame, text, pos="bl", size=20, mono=True)


# --- 3D extras ---------------------------------------------------------------------------
def joint_axes(scn, d, m, joints: list[int], length=0.045, color=theme.FG) -> None:
    for j in joints:
        jid = m.joint(JOINTS[j]).id
        a = d.xanchor[jid]
        viz._arrow(scn, a, a + length * d.xaxis[jid], 0.007, theme.rgba01(color, 1.0))


def imu_axes(scn, d, site: int, length=0.07) -> list[np.ndarray]:
    """The IMU frame's x, y, z as arrows; returns the three tip points."""
    p, R = d.site_xpos[site], d.site_xmat[site].reshape(3, 3)
    tips = [p + length * R[:, c] for c in range(3)]
    for tip in tips:
        viz._arrow(scn, p, tip, 0.006, theme.rgba01(theme.FG, 1.0))
    return tips


def tint_geoms(scn, ids: set[int], color: str, alpha: float = 1.0) -> None:
    for j in range(scn.ngeom):
        g = scn.geoms[j]
        if g.objtype == mujoco.mjtObj.mjOBJ_GEOM and g.objid in ids:
            g.rgba[:] = theme.rgba01(color, alpha)
            g.matid = -1


# --- panel helpers -------------------------------------------------------------------------
def header(ax, num: int, title: str, text: str, chars: int, x: float = 24,
           total: int = TOTAL) -> float:  # fmt: skip
    """Chapter number, title and wrapped text; returns the y below the text."""
    _txt(ax, x, 28, f"{num} / {total}", 11, theme.MUTED, mono=True)
    _txt(ax, x, 62, title, 24, theme.ACCENT, weight="semibold")
    lines = textwrap.wrap(text, chars)
    for j, line in enumerate(lines):
        _txt(ax, x, 100 + j * 21, line, 12.5)
    return 100 + len(lines) * 21


def footer(ax, lines: list[str], h: float = H, x: float = 24) -> None:
    for j, s in enumerate(reversed(lines)):
        _txt(ax, x, h - 20 - j * 19, s, 9.5, theme.ACCENT_2, mono=True)


def note(ax, x, y, text, chars, size=11, color=theme.MUTED, dy=18) -> float:
    lines = textwrap.wrap(text, chars)
    for j, line in enumerate(lines):
        _txt(ax, x, y + j * dy, line, size, color)
    return y + len(lines) * dy


def slots(sl: slice) -> str:
    return f"obs[{sl.start}:{sl.stop}]"


# ============================================================================== chapters
ANAT_CAM = dict(distance=0.72, azimuth=215, elevation=-12)


def anatomy_frames(D: Data) -> tuple[dict, dict]:
    """Stills of the standing duck, one per stage, with callouts. Returns (stills, info)."""
    run, m, f = D.run, D.m, D.facts
    p = run.at(1.5)
    x, y = run.qpos[p, :2]
    r = viz.DuckRenderer(run, render.WIDE, dict(ANAT_CAM, lookat=(x, y, 0.165)))
    imu = m.site("imu").id
    soles = {m.geom(n).id for n in SOLES}
    stages = ("duck", "imu", "legs", "head", "feet", "all")
    out = {}
    for st in stages:
        hot = {"imu": st in ("imu", "all"), "legs": st in ("legs", "all"),
               "head": st in ("head", "all"), "feet": st in ("feet", "all")}  # fmt: skip
        tips: list = []

        def extra(scn, d, hot=hot, tips=tips):
            if hot["imu"]:
                viz._sphere(scn, d.site_xpos[imu], 0.012, theme.rgba01(theme.ACCENT, 1.0))
                tips.extend(imu_axes(scn, d, imu))
            js = (LEGS if hot["legs"] else []) + (HEAD if hot["head"] else [])
            for j in js:
                viz._sphere(scn, d.xanchor[m.joint(JOINTS[j]).id], 0.009,
                            theme.rgba01(theme.ACCENT, 1.0))  # fmt: skip
            joint_axes(scn, d, m, js)
            if hot["feet"]:
                tint_geoms(scn, soles, theme.ACCENT_2)

        img = r.frame(p, viz.Overlay(xray=st != "duck"), extra=extra)
        d = r.d
        cx = float(r.project(d.xpos[m.body("base").id])[0, 0])
        items = []
        if hot["imu"]:
            off = m.site_pos[imu]
            items.append(dict(px=r.project(d.site_xpos[imu])[0], title="IMU: gyro + accelerometer",
                              sub=f"on the trunk, {abs(off[0]) * 100:.0f} cm behind and "
                                  f"{off[2] * 100:.0f} cm above the base origin"))  # fmt: skip
            uv = r.project(np.array(tips))
            img = tags(img, [(u, v, n, theme.FG) for (u, v), n in zip(uv, "xyz", strict=True)])
        for grp, js in (("legs", LEGS), ("head", HEAD)):
            if hot[grp]:
                for j in js:
                    a = d.xanchor[m.joint(JOINTS[j]).id]
                    items.append(dict(px=r.project(a)[0], title=SHORT[j],
                                      sub=f"servo ID {f['ids'][JOINTS[j]]}"))  # fmt: skip
        if hot["feet"]:
            for gid in sorted(soles):
                side = "left" if "left" in m.geom(gid).name else "right"
                items.append(
                    dict(
                        px=r.project(d.geom_xpos[gid])[0],
                        title=f"{side} foot switch",
                        sub="sole touching the floor?",
                        color=theme.ACCENT_2,
                    )
                )
        if st == "all":
            for it in items:
                it.pop("sub", None)
        out[st] = callouts(img, items, cx, (cx - 270, cx + 270), size=17 if st != "all" else 16,
                           bottom=H - 116)  # fmt: skip
    r.close()
    return out, {"n_servo": len(JOINTS), "n_feet": len(soles)}


def table_card(D: Data, num: int | None = None) -> np.ndarray:
    """Sim vs real, one row per input and for the actuators."""
    f, sl = D.facts, D.sl
    kp, flim = D.kp[0], D.flim[0, 1]
    rows = [
        ("IMU", "rotation rate, rad/s (gyro); acceleration incl. gravity, m/s² (accel)",
         "site `imu` on the trunk; MuJoCo gyro + accelerometer sensors",
         "BNO055 over I2C, NDOF mode, axes remapped; a background thread samples it",
         f"{sl['gyro'].start}–{sl['gyro'].stop - 1} gyro, "
         f"{sl['accel'].start}–{sl['accel'].stop - 1} accel"),
        (f"{len(JOINTS)} joint encoders", "angle, rad; speed, rad/s",
         f"qpos / qvel of the {len(JOINTS)} hinge joints, exact",
         f"each {f['servo']} servo reports both over one serial bus "
         f"({f['baud']:,} baud), rounded to {f['round']:g}",
         f"{sl['dof_pos'].start}–{sl['dof_pos'].stop - 1} angle − home, "
         f"{sl['dof_vel'].start}–{sl['dof_vel'].stop - 1} {DOF_VEL_SCALE:g} × speed"),
        ("2 foot contacts", "touching or not: 1 or 0",
         "any contact between a foot body and the floor",
         f"a switch under each foot, GPIO pins {f['pins'][0]} and {f['pins'][1]}",
         f"{sl['contacts'].start}–{sl['contacts'].stop - 1}"),
        ("command (not a sensor)", "vx, vy (m/s), yaw rate (rad/s), 4 head angles (rad)",
         "a script: stand 2 s, then walk at 0.15 m/s", "a gamepad",
         f"{sl['command'].start}–{sl['command'].stop - 1}"),
        ("gait clock (not a sensor)", "where in the stride, as [cos, sin]",
         f"a counter: {D.nb} ticks per {D.nb * 0.02:.2f} s stride", "the same counter",
         f"{sl['phase'].start}–{sl['phase'].stop - 1}"),
        ("its own memory", "last 3 actions; last motor targets", "kept by the loop",
         "kept by the loop",
         f"{sl['last_action'].start}–{sl['last_last_last_action'].stop - 1}, "
         f"{sl['motor_targets'].start}–{sl['motor_targets'].stop - 1}"),
        (f"{len(JOINTS)} actuators", "out: a target angle per joint",
         f"<position> actuator, kp {kp:.2f} N·m/rad, torque ≤ {flim:.2f} N·m",
         f"the same servos run their own PD loop: kp register {f['kp']} "
         f"(head {f['kp_head']}), kd {f['kd']}", "none: these are the outputs"),
    ]  # fmt: skip
    p = Painter(render.WIDE)
    xs, wc = (32, 250, 480, 770, 1066), (21, 28, 34, 36, 24)

    def draw(ax):
        if num is not None:
            _txt(ax, 32, 30, f"{num} / {TOTAL}", 11, theme.MUTED, mono=True)
        _txt(ax, 32, 64, "Every input, in the sim and on the real duck", 22, theme.ACCENT,
             weight="semibold")  # fmt: skip
        for x, h in zip(xs, ("input", "measures", "in the sim (MuJoCo)", "on the real duck",
                             "obs slots"), strict=True):  # fmt: skip
            _txt(ax, x, 108, h, 11, theme.MUTED, mono=True)
        ax.plot([24, W - 24], [122, 122], color=LINE, lw=1)
        y = 140
        for row in rows:
            cells = [textwrap.wrap(c, n) for c, n in zip(row, wc, strict=True)]
            nl = max(len(c) for c in cells)
            for j, (x, c) in enumerate(zip(xs, cells, strict=True)):
                for li, line in enumerate(c):
                    _txt(ax, x, y + li * 20, line, 11.5 if j else 12.5,
                         theme.FG if j else theme.ACCENT, weight="semibold" if j == 0 else None,
                         mono=j == 4)  # fmt: skip
            y += nl * 20 + 18
            ax.plot([24, W - 24], [y - 10, y - 10], color=LINE, lw=0.6)
        footer(ax, [f"real  {f['imu_ctor']} · {f['pos_ref']} · {f['feet_ref']} · "
                    f"{f['gamepad_ref']} · {f['kp_ref']}",
                    f"sim   {f['sim_sensors']} · {f['sim_feet']} · {f['sim_act']}"],
               x=32)  # fmt: skip

    img = p.get(0, draw)
    p.close()
    return img


def ch_anatomy(D: Data, num: int) -> tuple[list, np.ndarray]:
    stills, info = anatomy_frames(D)
    f, head = D.facts, f"{num} / {TOTAL}"
    steps = [
        ("duck", "Meet the duck",
         "Open Duck Mini v2, a small 3D-printed biped, simulated in MuJoCo. First: where are "
         "its sensors and motors?"),
        ("imu", "1 IMU",
         "On the trunk: a gyro (how fast the body turns) and an accelerometer (how it "
         "accelerates, gravity included). Arrows: the IMU's x, y, z axes."),
        ("legs", f"{len(LEGS)} leg servos",
         "One servo per joint. It measures its own angle and speed, and it is also the motor "
         "that turns the joint. White arrows: each rotation axis."),
        ("head", f"{len(HEAD)} head servos",
         "Four more move the neck and head. The real duck can also carry two antenna servos; "
         f"the policy never sees them ({f['antenna_ref']})."),
        ("feet", f"{info['n_feet']} foot switches",
         "Under each foot, a switch: touching the floor or not. The soles are the only parts "
         "of this model that can touch anything."),
        ("all", "Everything it can feel",
         f"1 IMU, {info['n_servo']} servos, {info['n_feet']} foot switches: all the hardware "
         "between the world and the network."),
    ]  # fmt: skip
    frames = []
    for key, title, text in steps:
        img = caption_bar(stills[key], head, title, text)
        frames += video.fade(video.hold(img, read_s(text, 5), FPS), n_in=6, n_out=4)
    table = table_card(D, num)
    frames += fade(video.hold(table, 12, FPS), 8)
    poster = np.concatenate([caption_bar(stills["all"], "sensor map", steps[-1][1],
                                         steps[-1][2]), table_card(D)], 0)  # fmt: skip
    return frames, poster


# --- split-layout chapters (duck 720 left, panel 560 right) ---------------------------------
DUCK = (720, 720)
PANEL = (720, 560)
PW = PANEL[1]


def split_chapter(D, idx: np.ndarray, hold_s: float, speed: float, cam: dict,
                  duck_fn: Callable, draw_fn: Callable, panel_key: Callable,
                  look_z: float | None = None) -> list:  # fmt: skip
    """Hold the first frame for reading, then play idx at `speed`.

    duck_fn(r, p) -> image; draw_fn(ax, p) draws the panel; panel_key(p) is what the panel
    depends on (frames with the same key share one render). The camera looks at the duck's
    mean x over idx, y 0, z 0.15; or, with look_z, glides with the duck at that height."""
    x = D.run.qpos[idx, 0].mean()
    track = viz.linear_track(D.run, idx, look_z) if look_z is not None else None
    r = viz.DuckRenderer(D.run, DUCK, dict(cam, lookat=(x, 0.0, 0.15)), track=track)
    painter = Painter(PANEL)
    ducks: dict = {}
    keys = [(int(idx[0]), True)] * round(hold_s * FPS) + [(int(p), False) for p in idx]

    def left(key):
        p, held = key
        img = memo(ducks, p, lambda: duck_fn(r, p))
        return speed_tag(img, None if held else speed)

    def right(key):
        p = key[0]
        return painter.get(panel_key(p), lambda ax: draw_fn(ax, p))

    frames = hstack_keys(keys, left, right)
    r.close()
    painter.close()
    return fade(frames)


def ch_imu(D: Data, num: int) -> list:
    m, f, a = D.m, D.facts, D.a
    site = m.site("imu").id
    text = (f"What: how fast the trunk rotates (gyro, rad/s) and how it accelerates "
            f"(accelerometer, m/s²), each on 3 axes. Where: site `imu` on the trunk. Gravity "
            f"counts as acceleration: standing still, the accelerometer reads "
            f"{D.acc_still[2]:+.1f} m/s² on z, pointing up.")  # fmt: skip
    gyro_scale, acc_scale = 0.15, 0.03

    def duck(r, p):
        pts = {}

        def extra(scn, d):
            pos, R = d.site_xpos[site], d.site_xmat[site].reshape(3, 3)
            g = d.sensordata[m.sensor_adr[m.sensor("gyro").id] :][:3]
            w = R @ g  # world frame
            tip = pos + gyro_scale * w * min(1.0, 1.2 / max(np.linalg.norm(w), 1e-9))
            viz._arrow(scn, pos, tip, 0.01, theme.rgba01(theme.ACCENT_2, 1.0))
            acc = d.sensordata[r.acc_adr : r.acc_adr + 3]
            pts["gyro"], pts["accel"] = tip, pos + acc_scale * (R @ acc)
            pts["axes"] = imu_axes(scn, d, site, 0.09)

        img = r.frame(p, viz.Overlay(imu=True, xray=True), extra=extra)
        uv = r.project(np.array([pts["accel"], pts["gyro"], *pts["axes"]]))
        items = [
            (*uv[0], "accel", theme.ACCENT),
            (uv[1, 0] - 70, uv[1, 1] - 24, "gyro", theme.ACCENT_2),
        ]  # fmt: skip  (the gyro arrow is short: keep its tag clear)
        items += [(*uv[2 + c], n, theme.FG) for c, n in enumerate("xyz")]
        return tags(img, items)

    cs = [theme.ACCENT, theme.ACCENT_2, theme.FG]

    def draw(ax, p):
        k = D.k_at(p)
        y = header(ax, num, "Sensor 1: the IMU", text, 54) + 14
        lo = max(0, k - 75)
        for key, name, unit, sl, rng in (
            ("gyro", "gyro", "rad/s", D.sl["gyro"], (-2, 2)),
            ("acc", "accelerometer", "m/s²", D.sl["accel"], (-6, 16)),
        ):
            _txt(ax, 24, y, f"{name} · {unit} · {slots(sl)}", 11, theme.MUTED)
            s = a[key][lo : k + 1]
            _spark(ax, 24, y + 12, PW - 48, 86, [s[:, 0], s[:, 1], s[:, 2]], cs, *rng)
            for c, (n, col) in enumerate(zip("xyz", cs, strict=True)):
                _txt(ax, 24 + c * 150, y + 116, f"{n} {s[-1, c]:+6.2f}", 12.5, col, mono=True)
            y += 146
        y = note(ax, 24, y - 4, f"The sim script adds {D.accel_offset:+.1f} to accel x before "
                 "the policy sees it; training and the robot add 0.", 56)  # fmt: skip
        note(ax, 24, y + 10, "Real duck: a BNO055 IMU over I2C, NDOF mode, axes remapped. A "
             "background thread samples it; the loop takes the newest sample.", 56, 11,
             theme.FG)  # fmt: skip
        footer(ax, [f"sim   {f['sim_sensors']} · {f['sim_gyro']}",
                    f"real  {f['imu_ctor']} · {f['imu_ref']}"])  # fmt: skip

    idx = play_idx(D.run, 6.0, 9.0, 0.25)
    return split_chapter(D, idx, 4.0, 0.25, dict(distance=0.95, azimuth=120,
                         elevation=-8), duck, draw, D.k_at)  # fmt: skip


def ch_joints(D: Data, num: int) -> list:
    m, f, a = D.m, D.facts, D.a
    text = (f"What: each servo's angle (rad) and speed (rad/s). Where: one servo in every "
            f"joint, {len(LEGS) // 2} per leg and {len(HEAD)} in the neck and head. The policy "
            f"sees each angle as an offset from the standing pose, and each speed × "
            f"{DOF_VEL_SCALE:g}.")  # fmt: skip
    kid = m.joint(JOINTS[KNEE]).id

    def duck(r, p):
        def extra(scn, d):
            joint_axes(scn, d, m, list(range(len(JOINTS))))
            viz._sphere(scn, d.xanchor[kid], 0.016, theme.rgba01(theme.ACCENT, 1.0))

        img = r.frame(p, viz.Overlay(joints=True, xray=True), extra=extra)
        u, v = r.project(r.d.xanchor[kid])[0]
        q = r.d.qpos[D.qadr[KNEE]]
        return callouts(img, [dict(px=(u, v), title="left knee", sub=f"angle {q:.3f} rad")],
                        360, (130, 560), bottom=650)  # fmt: skip

    def draw(ax, p):
        k = D.k_at(p)
        y = header(ax, num, "Sensor 2: joint encoders", text, 54) + 16
        q, qd = a["q"][k], a["qd"][k]
        cx, sc = 262, 120 / 0.6
        for x, h in ((24, "joint"), (150, "ID"), (190, "angle − home (rad)"), (PW - 24, "rad/s")):
            _txt(ax, x, y, h, 10, theme.MUTED, ha="right" if x > 400 else "left")
        for j in range(len(JOINTS)):
            yy = y + 20 + j * 20
            hot = j == KNEE
            col = theme.ACCENT if hot else theme.FG
            _txt(ax, 24, yy, SHORT[j], 10.5, col, mono=True)
            _txt(ax, 150, yy, f"{f['ids'][JOINTS[j]]}", 10.5, theme.MUTED, mono=True)
            v = q[j] - D.home[j]
            ax.add_patch(plt.Rectangle((cx, yy - 6), np.clip(v, -0.6, 0.6) * sc, 12, color=col,
                                       alpha=1.0 if hot else 0.55, lw=0))  # fmt: skip
            ax.plot([cx, cx], [yy - 8, yy + 8], color=theme.MUTED, lw=0.8)
            _txt(ax, 400, yy, f"{v:+.3f}", 10.5, col, mono=True)
            _txt(ax, PW - 24, yy, f"{qd[j]:+6.2f}", 10.5, theme.MUTED, mono=True, ha="right")
        y += 20 + len(JOINTS) * 20 + 6
        _txt(ax, 24, y, f"{slots(D.sl['dof_pos'])} = angle − home   "
             f"{slots(D.sl['dof_vel'])} = {DOF_VEL_SCALE:g} × speed", 10.5, mono=True)  # fmt: skip
        note(ax, 24, y + 24, f"Real duck: each {f['servo']} reports its position (minus a "
             f"calibration offset) and speed over a {f['baud']:,}-baud serial bus, rounded to "
             f"{f['round']:g}.", 56, 11, theme.FG)  # fmt: skip
        footer(ax, [f"sim   {f['sim_obs']} get_obs (qpos, qvel)",
                    f"real  {f['pos_ref']} · {f['vel_ref']}"])  # fmt: skip

    idx = play_idx(D.run, 6.0, 8.4, 0.2)
    return split_chapter(D, idx, 4.0, 0.2, dict(distance=0.95, azimuth=145,
                         elevation=-10), duck, draw, D.k_at)  # fmt: skip


def ch_feet(D: Data, num: int) -> list:
    m, f, a, run = D.m, D.facts, D.a, D.run
    soles = [m.geom(n).id for n in SOLES]
    feet = [m.body("foot_assembly").id, m.body("foot_assembly_2").id]
    text = ("What: whether each foot touches the ground, 1 or 0. Where: under each foot sole. "
            "Only the two soles can touch anything in this model, so these are the duck's only "
            "points of contact with the world.")  # fmt: skip
    idx = play_idx(run, 5.0, 7.4, 0.2)
    force = {}
    d = mujoco.MjData(m)
    f6 = np.zeros(6)
    for p in idx:
        d.qpos[:], d.qvel[:], d.ctrl[:] = run.qpos[p], run.qvel[p], run.ctrl[p]
        mujoco.mj_forward(m, d)
        tot = [0.0, 0.0]
        for c in range(d.ncon):
            b = {m.geom_bodyid[d.contact[c].geom1], m.geom_bodyid[d.contact[c].geom2]}
            for side, fb in enumerate(feet):
                if fb in b:
                    mujoco.mj_contactForce(m, d, c, f6)
                    tot[side] += f6[0]
        force[int(p)] = tot

    def duck(r, p):
        k = D.k_at(p)
        down = {g for g, on in zip(soles, a["contacts"][k], strict=True) if on}

        def extra(scn, d):
            tint_geoms(scn, down, theme.ACCENT_2)

        return r.frame(p, viz.Overlay(contacts=True, forces=True), extra=extra)

    def draw(ax, p):
        k = D.k_at(p)
        y = header(ax, num, "Sensor 3: foot contacts", text, 54) + 20
        cts = a["contacts"][max(0, k - 99) : k + 1]
        w = PW - 48 - 40
        for row, name in enumerate(("left foot", "right foot")):
            yy = y + 14 + row * 66
            _txt(ax, 24, yy - 18, f"{name}   now {int(cts[-1, row])}", 11, theme.FG, mono=True)
            for j, on in enumerate(cts[:, row]):
                if on:
                    ax.add_patch(plt.Rectangle((24 + j * w / 100, yy - 6), w / 100 + 0.5, 22,
                                               color=theme.ACCENT_2, lw=0))  # fmt: skip
            ax.add_patch(plt.Rectangle((24, yy - 6), w, 22, fc="none", ec=LINE, lw=1))
            ax.add_patch(Circle((PW - 36, yy + 5), 10, fc=theme.ACCENT_2 if cts[-1, row]
                                else "none", ec=theme.ACCENT_2, lw=1.5))  # fmt: skip
        y += 150
        _txt(ax, 24, y, "last 2 s · filled = touching", 10, theme.MUTED)
        _txt(ax, 24, y + 30, f"{slots(D.sl['contacts'])} = [left, right]", 11, mono=True)
        fl, fr = force[p]
        _txt(ax, 24, y + 62, f"contact force   left {fl:5.1f} N   right {fr:5.1f} N", 11,
             theme.ACCENT, mono=True)  # fmt: skip
        y = note(ax, 24, y + 86, "That is MuJoCo's force (orange arrows). The policy never sees "
                 "it, only 1 or 0.", 56, 11, theme.MUTED)  # fmt: skip
        note(ax, 24, y + 14, f"Real duck: a switch under each foot, read on GPIO pins "
             f"{f['pins'][0]} and {f['pins'][1]} with pull-ups. Sim: any MuJoCo contact between "
             "a foot body and the floor body.", 56, 11, theme.FG)  # fmt: skip
        footer(ax, [f"sim   {f['sim_feet']}",
                    f"real  {f['feet_ref']}"])  # fmt: skip

    return split_chapter(D, idx, 4.0, 0.2, dict(distance=0.8, azimuth=130,
                         elevation=-14), duck, draw, lambda p: p)  # fmt: skip


def ch_command(D: Data, num: int) -> list:
    f, a = D.facts, D.a
    text = ("Two inputs are not sensors. The command says what to do: speed forward and "
            "sideways, turn rate, and 4 head angles. The gait clock says where in the stride "
            "the duck should be; the policy steps in time with it.")  # fmt: skip

    def duck(r, p):
        return r.frame(p)

    def draw(ax, p):
        k = D.k_at(p)
        y = header(ax, num, "Two inputs that aren't sensors", text, 54) + 14
        cmd = a["cmd"][k]
        _txt(ax, 24, y, f"command · {slots(D.sl['command'])}", 11, theme.MUTED)
        for j, (n, u) in enumerate(zip(CMD_NAMES, CMD_UNITS, strict=True)):
            yy = y + 22 + j * 19
            hot = abs(cmd[j]) > 0
            _txt(ax, 24, yy, f"{n:10s} {cmd[j]:+.2f} {u}", 10.5,
                 theme.ACCENT if hot else theme.FG, mono=True)  # fmt: skip
        _txt(ax, 24, y + 22 + 7 * 19 + 4, f"t = {a['t'][k]:5.2f} s", 11, theme.MUTED, mono=True)
        note(ax, 270, y + 22, "Here a script: stand for 2 s, then walk forward at 0.15 m/s. On "
             "the real duck: a gamepad.", 30, 10.5, theme.FG)  # fmt: skip
        y += 22 + 8 * 19 + 24
        _txt(ax, 24, y, f"gait clock · {slots(D.sl['phase'])}", 11, theme.MUTED)
        cx, cy, rr = 120, y + 100, 80
        ax.add_patch(Circle((cx, cy), rr, fc="none", ec=LINE, lw=2))
        for s in range(D.nb):
            ang = s / D.nb * 2 * np.pi
            ax.plot(cx + rr * np.cos(ang), cy - rr * np.sin(ang), "o", ms=2.5, color=theme.MUTED)
        c, s = a["obs"][k, D.sl["phase"]]
        ax.plot([cx, cx + rr * c], [cy, cy - rr * s], color=theme.ACCENT, lw=2)
        ax.plot(cx + rr * c, cy - rr * s, "o", ms=10, color=theme.ACCENT)
        x0 = 230
        _txt(ax, x0, cy - 54, f"tick {int(a['phase_i'][k]):2d} of {D.nb}", 12.5, mono=True)
        _txt(ax, x0, cy - 28, f"cos {c:+.2f}  sin {s:+.2f}", 12.5, mono=True)
        note(ax, x0, cy + 4, f"{D.nb} ticks of 20 ms = one {D.nb * 0.02:.2f} s stride. As "
             f"[cos, sin], tick {D.nb - 1} sits next to tick 0. The clock ticks from the very "
             "first step, standing or not.", 34, 10.5, theme.MUTED)  # fmt: skip
        footer(ax, [f"sim   {f['sim_phase']} (clock)",
                    f"real  {f['gamepad_ref']} (gamepad) · {f['phase_ref']} (clock)"])  # fmt: skip

    idx = play_idx(D.run, 1.0, 4.2, 0.25)
    return split_chapter(D, idx, 4.0, 0.25, dict(distance=1.0, azimuth=160,
                         elevation=-12), duck, draw, D.k_at)  # fmt: skip


SOURCES = {
    "gyro": "the IMU's gyro, rad/s",
    "accel": "the IMU's accelerometer, m/s², +{off:.1f} on x (sim script)",
    "command": "the command: vx, vy, yaw rate, 4 head angles",
    "dof_pos": "the 14 servo angles minus the standing pose, rad",
    "dof_vel": "the 14 servo speeds × {vs:g}",
    "last_action": "the policy's own output, 1 step (20 ms) ago",
    "last_last_action": "its output 2 steps (40 ms) ago",
    "last_last_last_action": "its output 3 steps (60 ms) ago",
    "motor_targets": "the targets it sent to the servos last step, rad",
    "contacts": "the foot switches, [left, right]",
    "phase": "the gait clock, [cos, sin]",
}
SLICE_OVERLAY = {"gyro": "imu", "accel": "imu", "dof_pos": "joints", "dof_vel": "joints",
                 "motor_targets": "ghost", "contacts": "contacts"}  # fmt: skip


def ch_observation(D: Data, num: int) -> list:
    f, k, p = D.facts, D.kstar, D.pstar
    obs = D.a["obs"][k]
    text = ("Every 20 ms, all of it is packed into one list of 101 numbers, always in the same "
            "order, on the robot and in the sim. This list is the network's only view of the "
            "world. Here is one real step, slot by slot.")  # fmt: skip
    names = [n for n, _ in OBS_SLICES]
    painter = Painter(PANEL)
    r = viz.DuckRenderer(D.run, DUCK, dict(distance=0.95, azimuth=150, elevation=-10,
                                           lookat=(D.run.qpos[p, 0], 0.0, 0.15)))  # fmt: skip
    ovs = {None: viz.Overlay(), "imu": viz.Overlay(imu=True, xray=True),
           "joints": viz.Overlay(joints=True, xray=True), "ghost": viz.Overlay(ghost=True),
           "contacts": viz.Overlay(contacts=True, forces=True)}  # fmt: skip
    ducks = {key: speed_tag(r.frame(p, ov), None) for key, ov in ovs.items()}
    r.close()

    def draw(ax, cur):
        y = header(ax, num, "Packing the observation", text, 54) + 12
        _txt(ax, 24, y, f"control step {k}, t = {D.a['t'][k]:.2f} s", 11, theme.MUTED, mono=True)
        y += 24
        i0 = 0
        for j, (name, n) in enumerate(OBS_SLICES):
            yy = y + j * 24
            hot, done = j == cur, j <= cur
            col = theme.ACCENT if hot else (theme.FG if done else theme.MUTED)
            _txt(ax, 24, yy, name, 10, col, mono=True)
            _txt(ax, 214, yy, f"{i0:3d}–{i0 + n - 1:<3d}", 9.5, theme.MUTED, mono=True)
            cw = min(16.0, (PW - 24 - 290) / n)
            for c in range(n):
                v = obs[i0 + c]
                if done:
                    ax.add_patch(plt.Rectangle((290 + c * cw, yy - 8), cw * 0.85, 16,
                                 color=theme.ACCENT if v >= 0 else theme.ACCENT_2,
                                 alpha=0.15 + 0.85 * min(1.0, abs(v) / 1.2), lw=0))  # fmt: skip
                else:
                    ax.add_patch(plt.Rectangle((290 + c * cw, yy - 8), cw * 0.85, 16, fc="none",
                                               ec=LINE, lw=0.8))  # fmt: skip
            i0 += n
        y += len(OBS_SLICES) * 24 + 6
        if cur < len(OBS_SLICES):
            name, n = OBS_SLICES[cur]
            sl = D.sl[name]
            _box(ax, 16, y, PW - 32, 150, lit=True)
            _txt(ax, 32, y + 20, f"{slots(sl)}  {name}", 12, theme.ACCENT, mono=True)
            _txt(ax, 32, y + 44, "from " + SOURCES[name].format(off=D.accel_offset,
                 vs=DOF_VEL_SCALE), 11, theme.FG)  # fmt: skip
            vals = [f"{v:+.3f}" for v in obs[sl]]
            for li in range(0, len(vals), 7):
                _txt(ax, 32, y + 72 + li // 7 * 22, " ".join(vals[li : li + 7]), 10.5, mono=True)
        else:
            _txt(ax, 24, y + 20, f"= {OBS_DIM} numbers. Orange +, blue −, brighter = larger.",
                 11.5)  # fmt: skip
            note(ax, 24, y + 48, "Every slice was checked against its source in code "
                 "(sensors, the previous actions and targets, the clock) on all "
                 f"{len(D.a['obs'])} steps of the walk.", 56, 11)  # fmt: skip
        footer(ax, [f"sim   {f['sim_obs']} get_obs",
                    f"real  {f['obs_ref']} get_obs"])  # fmt: skip

    frames = []
    for cur in range(len(names) + 1):
        key = SLICE_OVERLAY.get(names[cur]) if cur < len(names) else None
        img = np.concatenate([ducks[key], painter.get(cur, lambda ax, c=cur: draw(ax, c))], 1)
        secs = 5.0 if cur == 0 else (2.0 if cur < len(names) else 4.0)
        frames += video.hold(img, secs, FPS)
    painter.close()
    return fade(frames)


# --- the policy chapter (duck 400 left, panel 880 right) -----------------------------------
PDUCK = (720, 400)
PPANEL = (720, 880)
POLICY_STAGES = ["input", "normalise", "h1", "h2", "h3", "out", "act", "knee"]


def policy_texts(D: Data) -> dict:
    pol, f, k = D.pol, D.facts, D.kstar
    w, lp = pol.widths, pol.layer_params
    return {
        "input": ("The input", f"The {w[0]} numbers from the last chapter, as one column. "
                  f"Their scales differ: accel z reads {D.a['obs'][k, 5]:.1f} while most slots "
                  "stay below 1."),
        "normalise": ("Normalise", "Subtract a mean, divide by a spread (both stored in the "
                      "ONNX file): (x − mean) / std. Now every input sits on a similar scale."),
        "h1": (f"Layer 1: {w[1]} neurons", f"Each neuron: a weighted sum of all {w[0]} inputs, "
               f"plus a bias, through SiLU(z) = z·sigmoid(z), drawn on the right. "
               f"{lp[0]:,} weights and biases."),
        "h2": (f"Layer 2: {w[2]} neurons", f"The same recipe on layer 1's {w[1]} outputs. "
               f"{lp[1]:,} weights and biases, the biggest layer."),
        "h3": (f"Layer 3: {w[3]} neurons", f"Once more, on layer 2's {w[2]} outputs. "
               f"{lp[2]:,} weights and biases."),
        "out": (f"Output: {w[4]} numbers", f"A last weighted sum, no SiLU. The first "
                f"{pol.n_act} are the actions' centres. The other {pol.n_act} set how widely "
                f"training explored around them; the export drops them ({f['split_ref']})."),
        "act": (f"tanh: {pol.n_act} actions", f"tanh squashes each centre into (−1, 1): the "
                f"{pol.n_act} actions. {pol.n_params:,} parameters in all, "
                f"{D.us['policy']:.0f} µs per step on this PC."),
        "knee": ("Who moves the left knee?", "Layer 3 to output is a plain weighted sum, so "
                 "each unit's share of the knee is exactly weight × activation. Bars: the 8 "
                 "largest, outlined in layer 3."),
        "live": ("Running", "Now at 0.1×: every 20 ms, new inputs, new activations, new "
                 "actions, from the same weights."),
    }  # fmt: skip


def ch_policy(D: Data, num: int) -> list:
    pol, fw, f = D.pol, D.fw, D.facts
    texts = policy_texts(D)
    PWW = PPANEL[1]
    painter = Painter(PPANEL)
    cols_x = {"raw": 24, "norm": 84, "h1": 150, "h2": 300, "h3": 452, "out": 548, "act": 616}
    top = 186

    def heat(ax, x, y, vals, shape, cell, key, lit):
        img = vals.reshape(shape)
        ax.imshow(img, cmap=CMAP, vmin=-D.scale[key], vmax=D.scale[key], interpolation="nearest",
                  extent=(x, x + shape[1] * cell[0], y + shape[0] * cell[1], y),
                  alpha=1.0 if lit else 0.3)  # fmt: skip
        ax.add_patch(plt.Rectangle((x - 2, y - 2), shape[1] * cell[0] + 4, shape[0] * cell[1] + 4,
                     fc="none", ec=theme.ACCENT if lit else LINE, lw=2 if lit else 1))  # fmt: skip
        return x + shape[1] * cell[0]

    def draw(ax, stage, k):
        title, body = texts[stage]
        live = stage == "live"
        on = (lambda c: True) if live else (lambda c: c == stage or (stage == "knee" and c in
                                            ("h3", "out", "act")))  # fmt: skip
        _txt(ax, 24, 28, f"{num} / {TOTAL}", 11, theme.MUTED, mono=True)
        _txt(ax, 24, 62, "The policy, layer by layer", 24, theme.ACCENT, weight="semibold")
        _txt(ax, 24, 100, f"{' → '.join(map(str, pol.widths))}, SiLU between layers. "
             f"Step {k}, t = {D.a['t'][k]:.2f} s.", 12.5)  # fmt: skip
        _txt(ax, 24, 124, "Colour: orange +, blue −, each column on a fixed scale.", 11,
             theme.MUTED)  # fmt: skip
        lab = {"raw": f"obs\n{pol.widths[0]}", "norm": f"scaled\n{pol.widths[0]}",
               "h1": f"layer 1\n{pol.widths[1]}", "h2": f"layer 2\n{pol.widths[2]}",
               "h3": f"layer 3\n{pol.widths[3]}", "out": f"out\n{pol.widths[4]}",
               "act": f"tanh → {pol.n_act} actions"}  # fmt: skip
        for c, x in cols_x.items():
            ax.text(
                x,
                top - 30,
                lab[c],
                fontsize=10,
                va="center",
                linespacing=1.1,
                color=theme.ACCENT if on(c) else theme.MUTED,
                family="JetBrains Mono",
            )
        hgt = 252
        heat(ax, cols_x["raw"], top, fw["raw"][k], (101, 1), (22, hgt / 101), "raw", on("raw"))
        heat(ax, cols_x["norm"], top, fw["norm"][k], (101, 1), (22, hgt / 101), "norm",
             on("norm"))  # fmt: skip
        heat(ax, cols_x["h1"], top, fw["h1"][k], (32, 16), (7.8, hgt / 32), "h1", on("h1"))
        heat(ax, cols_x["h2"], top, fw["h2"][k], (16, 16), (7.8, 7.8), "h2", on("h2"))
        x3 = cols_x["h3"]
        heat(ax, x3, top, fw["h3"][k], (16, 8), (7.8, 7.8), "h3", on("h3"))
        share = D.contrib[k]
        best = np.argsort(-np.abs(share))[:8]
        if stage in ("knee", "live"):
            for u in best:
                rr, cc = divmod(int(u), 8)
                ax.add_patch(plt.Rectangle((x3 + cc * 7.8, top + rr * 7.8), 7.8, 7.8, fc="none",
                                           ec=theme.FG, lw=1.2))  # fmt: skip
        # outputs: 14 centres (lit) and 14 dropped spreads (muted)
        xo, cell = cols_x["out"], 12
        out = fw["out"][k]
        for j in range(pol.n_act):
            for side in (0, 1):
                v = out[j + side * pol.n_act]
                col = CMAP(0.5 + 0.5 * np.clip(v / D.scale["out"], -1, 1))
                ax.add_patch(
                    plt.Rectangle(
                        (xo + side * (cell + 3), top + j * 18),
                        cell,
                        15,
                        color=col,
                        alpha=(1.0 if on("out") else 0.3) * (1 if side == 0 else 0.35),
                        lw=0,
                    )
                )
        if on("out"):
            ax.plot([xo + cell + 1.5] * 2, [top - 4, top + 18 * pol.n_act],
                    color=theme.MUTED, lw=0.8)  # fmt: skip
            _txt(ax, xo - 4, top + 18 * pol.n_act + 14, "used | dropped", 8.5, theme.MUTED)
        # actions
        xa = cols_x["act"]
        act = fw["act"][k]
        for j in range(pol.n_act):
            yy = top + j * 18 + 7
            hot = j == KNEE
            col = theme.ACCENT if hot else theme.FG
            alpha = 1.0 if on("act") else 0.3
            _txt(ax, xa, yy, SHORT[j], 9, col if on("act") else theme.MUTED, mono=True)
            x0 = xa + 150
            ax.add_patch(plt.Rectangle((x0, yy - 6), act[j] * 50, 12, color=col, alpha=alpha,
                                       lw=0))  # fmt: skip
            ax.plot([x0, x0], [yy - 8, yy + 8], color=theme.MUTED, lw=0.8)
            _txt(ax, PWW - 20, yy, f"{act[j]:+.2f}", 9, col if on("act") else theme.MUTED,
                 mono=True, ha="right")  # fmt: skip
        # bottom: the stage's explanation and its picture
        yb = 470
        ax.plot([24, PWW - 24], [yb - 14, yb - 14], color=LINE, lw=1)
        _txt(ax, 24, yb + 10, title, 16, theme.ACCENT, weight="semibold")
        note(ax, 24, yb + 40, body, 66 if stage in ("h1", "h2", "h3", "knee", "live") else 98,
             12, theme.FG, dy=20)  # fmt: skip
        if stage in ("h1", "h2", "h3"):
            z = np.linspace(-5, 5, 200)
            xs, ys = 640 + (z + 5) / 10 * 210, yb + 130 - z / (1 + np.exp(-z)) * 18
            ax.plot([640, 850], [yb + 130] * 2, color=theme.MUTED, lw=0.8)
            ax.plot([745, 745], [yb + 40, yb + 150], color=theme.MUTED, lw=0.8)
            ax.plot(xs, ys, color=theme.ACCENT, lw=2)
            _txt(ax, 640, yb + 26, "SiLU(z), z from −5 to 5", 9.5, theme.MUTED)
        if stage in ("knee", "live"):
            xk, bc, bh = 590, 735, 70  # labels, bar centre, max half-length
            vmax = np.abs(share[best]).max()
            _txt(ax, xk - 10, yb + 10, "share of left-knee centre", 9.5, theme.MUTED)
            for r_, u in enumerate(best):
                yy = yb + 32 + r_ * 15
                v = share[u]
                ax.add_patch(plt.Rectangle((bc, yy - 5), v / vmax * bh, 10,
                             color=theme.ACCENT if v > 0 else theme.ACCENT_2, lw=0))  # fmt: skip
                _txt(ax, xk - 10, yy, f"#{u:3d}", 8.5, theme.MUTED, mono=True)
                _txt(ax, PWW - 20, yy, f"{v:+.2f}", 8.5, theme.FG, mono=True, ha="right")
            ax.plot([bc, bc], [yb + 24, yb + 32 + 8 * 15 - 6], color=theme.MUTED, lw=0.8)
            z = fw["out"][k, KNEE]
            _txt(ax, xk - 10, yb + 32 + 8 * 15 + 8, f"all {pol.widths[3]} + bias = {z:+.2f}",
                 9, theme.FG, mono=True)  # fmt: skip
            _txt(ax, xk - 10, yb + 32 + 8 * 15 + 26, f"tanh → action {act[KNEE]:+.3f}", 9,
                 theme.ACCENT, mono=True)  # fmt: skip
        footer(
            ax,
            [
                f"numpy re-implementation = onnxruntime: max |diff| {D.onnx_diff:.1e} over "
                f"{len(D.a['obs'])} traced steps",
                f"weights: BEST_WALK_ONNX_2.onnx initializers · split {f['split_ref']}",
            ],
        )

    p0 = D.pstar
    x = D.run.qpos[p0, 0]
    r = viz.DuckRenderer(D.run, PDUCK, dict(distance=0.95, azimuth=150, elevation=-10,
                                            lookat=(x, 0.0, 0.17)))  # fmt: skip
    still = speed_tag(r.frame(p0), None)
    frames = []
    for st in POLICY_STAGES:
        img = np.concatenate([still, painter.get((st, D.kstar), lambda ax, s=st: draw(
            ax, s, D.kstar))], 1)  # fmt: skip
        frames += video.hold(img, read_s(texts[st][1], 6), FPS)
    idx = play_idx(D.run, D.a["t"][D.kstar], D.a["t"][D.kstar] + 0.6, 0.1)
    ducks: dict = {}

    def left(p):
        return memo(ducks, p, lambda: speed_tag(r.frame(p, viz.Overlay(ghost=True)), 0.1))

    def right(p):
        k = D.k_at(p)
        return painter.get(("live", k), lambda ax: draw(ax, "live", k))

    frames += hstack_keys([int(p) for p in idx], left, right)
    r.close()
    painter.close()
    return fade(frames)


def ch_actuators(D: Data, num: int) -> list:
    m, f, a, run = D.m, D.facts, D.a, D.run
    kid = m.joint(JOINTS[KNEE]).id
    kp, lim = D.kp[KNEE], D.flim[KNEE, 1]
    dv = MAX_MOTOR_VELOCITY * SIM_DT * 10
    text = ("Each action becomes a target angle, and each joint's actuator pushes toward it. "
            "Follow the left knee: action, target, speed clip, torque. The orange ghost is the "
            "duck posed at its targets.")  # fmt: skip

    def duck(r, p):
        def extra(scn, d):
            viz._sphere(scn, d.xanchor[kid], 0.016, theme.rgba01(theme.ACCENT_2, 1.0))

        img = r.frame(p, viz.Overlay(ghost=True), extra=extra)
        u, v = r.project(r.d.xanchor[kid])[0]
        return callouts(img, [dict(px=(u, v), title="left knee",
                                   sub=f"torque {D.tau[p, KNEE]:+.2f} N·m", color=theme.ACCENT_2)],
                        360, (120, 540), bottom=650)  # fmt: skip

    def draw(ax, p):
        k = D.k_at(p)
        y = header(ax, num, "Actuators: action to torque", text, 54) + 14
        act, tgt, ctrl = a["act"][k, KNEE], a["tgt"][k, KNEE], a["ctrl"][k, KNEE]
        q = run.qpos[p, D.qadr[KNEE]]
        lines = [
            ("action", f"a = {act:+.3f}", theme.FG),
            ("target", f"home + {ACTION_SCALE:g}·a = {D.home[KNEE]:.3f} {ACTION_SCALE * act:+.3f}"
                       f" = {tgt:.3f} rad", theme.FG),
            ("speed clip", f"±{dv:.3f} rad per step → ctrl {run.ctrl[p, KNEE]:.3f}",
             theme.BAD if abs(tgt - ctrl) > 1e-12 else theme.FG),
            ("torque", f"kp·(ctrl − q) = {kp:.2f} × {run.ctrl[p, KNEE] - q:+.3f} = "
                       f"{D.tau[p, KNEE]:+.2f} N·m", theme.ACCENT),
        ]  # fmt: skip
        for j, (n, s, col) in enumerate(lines):
            _txt(ax, 24, y + j * 22, n, 10.5, theme.MUTED, mono=True)
            _txt(ax, 128, y + j * 22, s, 10.5, col, mono=True)
        y += 4 * 22 + 6
        bx, bw = 128, PW - 128 - 60
        cx = bx + bw / 2
        ax.add_patch(plt.Rectangle((bx, y - 6), bw, 14, fc="none", ec=LINE, lw=1))
        ax.add_patch(plt.Rectangle((cx, y - 6), D.tau[p, KNEE] / lim * bw / 2, 14,
                                   color=theme.ACCENT, lw=0))  # fmt: skip
        _txt(ax, bx - 8, y + 1, f"−{lim:.2f}", 9, theme.MUTED, mono=True, ha="right")
        _txt(ax, bx + bw + 6, y + 1, f"+{lim:.2f}", 9, theme.MUTED, mono=True)
        y += 30
        lo = max(0, p - int(0.5 / SIM_DT))
        _txt(ax, 24, y, "last 0.5 s, every 2 ms: ctrl (orange) vs knee angle (white), rad",
             10, theme.MUTED)  # fmt: skip
        _spark(
            ax,
            24,
            y + 10,
            PW - 48,
            96,
            [run.ctrl[lo : p + 1, KNEE], run.qpos[lo : p + 1, D.qadr[KNEE]]],
            [theme.ACCENT, theme.FG],
            1.15,
            1.6,
        )
        y += 116
        _txt(ax, 24, y, "torque, N·m (dashed: the limit)", 10, theme.MUTED)
        _spark(ax, 24, y + 10, PW - 48, 56, [D.tau[lo : p + 1, KNEE]], [theme.ACCENT],
               -lim * 1.1, lim * 1.1)  # fmt: skip
        for s in (-1, 1):
            yy = y + 10 + 56 - 4 - (s * lim + lim * 1.1) / (2.2 * lim) * 48
            ax.plot([28, PW - 28], [yy, yy], color=theme.MUTED, lw=0.8, ls="--")
        y += 78
        limit = (f"at its ±{lim:.2f} N·m limit {D.sat:.1%} of the time" if D.sat > 0 else
                 f"peaks at {D.peak:.2f} of ±{lim:.2f} N·m")  # fmt: skip
        y = note(ax, 24, y, f"In 4–12 s of the walk the knee arrives {D.lag_steps * 20} ms "
                 f"late, covers {D.amp:.0%} of the swing, and its torque {limit}. Joint damping "
                 f"{D.damping:.2f}, armature {D.armature:.3f} and friction loss "
                 f"{D.friction:.3f} act on top.", 62, 10.5, theme.MUTED, dy=17)  # fmt: skip
        note(ax, 24, y + 6, f"Real duck: the same {f['servo']} servos run their own PD loop, "
             f"kp register {f['kp']} (head {f['kp_head']}), kd {f['kd']}: servo units, not "
             "N·m/rad.", 62, 10.5, theme.FG, dy=17)  # fmt: skip
        footer(ax, [f"sim   {f['sim_target']} · {f['sim_act']}",
                    f"real  {f['target_ref']} · {f['kp_ref']}"])  # fmt: skip

    idx = play_idx(run, 6.0, 7.6, 0.1)
    return split_chapter(D, idx, 5.0, 0.1, dict(distance=0.85, azimuth=140,
                         elevation=-12), duck, draw, lambda p: p)  # fmt: skip


def recap_card(D: Data, num: int) -> np.ndarray:
    pol, sl = D.pol, D.sl
    n = lambda name: sl[name].stop - sl[name].start  # noqa: E731
    sense = n("gyro") + n("accel") + n("dof_pos") + n("dof_vel") + n("contacts")
    boxes = [
        ("Sense", [f"IMU: {n('gyro') + n('accel')} numbers",
                   f"{len(JOINTS)} servos: {n('dof_pos') + n('dof_vel')}",
                   f"2 foot switches: {n('contacts')}"]),
        ("Observe", [f"+ command {n('command')}", f"+ clock {n('phase')}",
                     f"+ memory {n('last_action') * 3 + n('motor_targets')}",
                     f"= {OBS_DIM} numbers"]),
        ("Decide", ["(x − mean) / std", " → ".join(map(str, pol.widths[1:4])),
                    f"→ {pol.widths[4]} → tanh", f"= {pol.n_act} actions"]),
        ("Target", [f"home + {ACTION_SCALE:g}·a", "speed clip (sim):",
                    f"{MAX_MOTOR_VELOCITY:g} rad/s"]),
        ("Act", [f"{len(JOINTS)} position servos", "τ = kp·(target − q)",
                 f"|τ| ≤ {D.flim[0, 1]:.2f} N·m"]),
    ]  # fmt: skip
    p = Painter(render.WIDE)
    compute = sum(D.us[s] for s in ("sense", "obs", "policy", "act"))

    def draw(ax):
        _txt(ax, 40, 34, f"{num} / {TOTAL}", 11, theme.MUTED, mono=True)
        _txt(ax, 40, 76, "The whole loop, every 20 ms", 28, theme.ACCENT, weight="semibold")
        _txt(
            ax,
            40,
            118,
            f"{sense} sensor readings in, {pol.n_act} targets out, 50 times a "
            f"second. All of it takes {compute:.0f} µs of the 20,000 µs step on this PC.",
            14,
        )
        bw, gap, y0 = 214, 30, 210
        for j, (name, lines) in enumerate(boxes):
            x = 40 + j * (bw + gap)
            _box(ax, x, y0, bw, 230, lit=True)
            _txt(ax, x + 18, y0 + 30, name, 18, theme.ACCENT, weight="semibold")
            for li, s in enumerate(lines):
                _txt(ax, x + 18, y0 + 76 + li * 34, s, 11.5, mono=True)
            if j < len(boxes) - 1:
                ax.add_patch(FancyArrowPatch((x + bw + 2, y0 + 115), (x + bw + gap - 2, y0 + 115),
                             arrowstyle="-|>", mutation_scale=14, color=theme.MUTED))  # fmt: skip
        ax.annotate("", xy=(40 + bw / 2, y0 + 236), xytext=(40 + 4 * (bw + gap) + bw / 2,
                    y0 + 236), arrowprops=dict(arrowstyle="-|>", color=theme.ACCENT, lw=1.6,
                    connectionstyle="arc3,rad=-0.25"))  # fmt: skip
        _txt(ax, W / 2, y0 + 400, "the joints move, so next step the sensors read something new",
             13, theme.MUTED, ha="center")  # fmt: skip
        _txt(ax, 40, H - 40, "Next: the same loop at real time, with the live stack.", 13)

    img = p.get(0, draw)
    p.close()
    return img


# ============================================================================== assembly
@dataclass
class Story:
    """One duck's how_it_works content. Open Duck's is this module's (`OPEN`); the
    Microduck's is micro_story.HOW. The plumbing above is shared."""

    title: str
    subtitle: str
    chapters: tuple[str, ...]
    data: Callable  # (run) -> the chapters' data, checked
    builders: dict  # name -> (D, num) -> frames ("anatomy": -> (frames, poster image))
    recap_card: Callable  # (D, num) -> image
    summary: Callable  # (D) -> one line printed before rendering


def _open_summary(D: Data) -> str:
    return (f"  standing accel z {D.acc_still[2]:+.2f} m/s²; left knee 4-12 s: lag "
            f"{D.lag_steps * 20} ms, torque peak {D.peak:.2f} of ±{D.flim[KNEE, 1]:.2f} N·m "
            f"({D.sat:.1%} at the limit)")  # fmt: skip


OPEN = Story(
    "How the duck really works",
    "From its sensors, through a neural network, to its motors. Slowly.",
    CHAPTERS, Data,
    {"anatomy": ch_anatomy, "imu": ch_imu, "joints": ch_joints, "feet": ch_feet,
     "command": ch_command, "observation": ch_observation, "policy": ch_policy,
     "actuators": ch_actuators},
    recap_card, _open_summary,
)  # fmt: skip


def story_for(duck: str) -> Story:
    if duck == "micro":
        import micro_story

        return micro_story.HOW
    return OPEN


def make(run: viz.FineRun, path: Path, stack_clip=None, only: list[str] | None = None,
         poster: Path | None = None) -> list[tuple[str, int, int]]:  # fmt: skip
    """Write how_it_works.mp4 (and sensor_map.png); returns (chapter, first frame, frames)."""
    story = story_for(run.duck)
    D = story.data(run)
    print(story.summary(D), flush=True)
    out = Mp4(path)
    marks = []

    def add(name, frames):
        marks.append((name, out.n, len(frames)))
        out.add(frames)

    want = lambda name: only is None or name in only  # noqa: E731
    if only is None:
        add("title", cards.title_card(NN, story.title, story.subtitle, size=render.WIDE,
                                      fps=FPS, seconds=4))  # fmt: skip
    total = len(story.chapters)
    for num, name in enumerate(story.chapters, 1):
        if not want(name):
            continue
        t0 = time.perf_counter()
        if name == "anatomy":
            frames, sheet = story.builders[name](D, num)
            if poster is not None:
                video.write_png(poster, sheet)
        elif name == "recap":
            frames = fade(video.hold(story.recap_card(D, num), 9, FPS))
            if stack_clip is not None:
                frames += video.fade(list(stack_clip), n_in=6, n_out=6)
        else:
            frames = story.builders[name](D, num)
        add(name, frames)
        print(f"  {num}/{total} {name:12s} {len(frames) / FPS:5.1f} s  "
              f"(built in {time.perf_counter() - t0:4.1f} s)", flush=True)  # fmt: skip
        del frames
    if only is None:
        add("end", cards.end_card(NN, size=render.WIDE, fps=FPS, seconds=2))
    out.close()
    print(f"  {path.name}: {out.n / FPS:.1f} s, {out.n} frames", flush=True)
    return marks


if __name__ == "__main__":
    import argparse

    from ducks import add_duck_arg, get_duck

    ap = argparse.ArgumentParser()
    ap.add_argument("chapters", nargs="*", help="render only these chapters (default: all)")
    args = add_duck_arg(ap).parse_args()
    duck = get_duck(args.duck)
    duck.require("how_it_works")
    MEDIA = duck.media_dir
    names = args.chapters or None
    tag = "_".join(names) if names else ""
    target = MEDIA / (f"how_it_works_{tag}.mp4" if tag else "how_it_works.mp4")
    run = viz.fine_run(duck.name)
    finale = None
    if duck.name == "micro" and (not names or "recap" in names):  # its own live-stack finale
        import micro_story

        finale = micro_story.live_stack(run)
    marks = make(
        run,
        target,
        stack_clip=finale,
        only=names,
        poster=MEDIA / "sensor_map.png" if not names or "anatomy" in names else None,
    )
    for name, start, n in marks:
        print(f"{name:12s} frames {start}-{start + n - 1}")
