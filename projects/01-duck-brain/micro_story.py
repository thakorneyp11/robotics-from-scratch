"""The Microduck's chapters for explainer.mp4 and how_it_works.mp4 (--duck micro).

The plumbing is shared with Open Duck's videos (explainer.chapter_clip / make, how_it_works'
Mp4, Painter, callouts, split_chapter and chapter loop); only the content is here, because the
robot differs: an IMU on the servo bus that fuses its own orientation (the policy reads the
direction of gravity, not the accelerometer), no foot switches, no gait clock, a 13-number
command, a 61-number observation, a network without tanh, and servos simulated by a BAM model
of the XL330 (firmware P loop -> PWM -> DC motor with back-EMF, friction rewritten every step).

The walk is viz.fine_run("micro"): MicroduckSim in "reference" mode (= infer_policy.py,
check_parity.py), stand 2 s, walk at 0.3 m/s for 10 s, turn at 0.6 rad/s for 4 s. Every number
on screen is read from that run, the compiled model, velstand.onnx, data/micro/experiments.parquet
or the pinned vendor sources (vendor_facts: each fact parsed from its file, with file:line).
Before anything is drawn, Data asserts:
  - the numpy forward pass of velstand.onnx == onnxruntime on every traced observation
  - every observation slice == its source (sensors, the previous action, the command)
  - BAM's torque law, recomputed in numpy == the torque BAM wrote, at every 5 ms step
  - BAM's friction budget, recomputed from its parameters == what it wrote into the joint
  - the 128 layer-3 shares + bias == the knee action (there is no tanh: they ARE the action)

uv run python explainer.py --duck micro        -> media/micro/explainer.mp4
uv run python how_it_works.py --duck micro     -> media/micro/how_it_works.mp4, sensor_map.png
"""

import json
import re
import textwrap
from pathlib import Path

import common  # noqa: F401  (headless GL setup; import before mujoco)
from common import compose, render, theme, video

import experiments
import explainer as ex
import how_it_works as hw
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import report
import viz
from ducks import microduck as md
from ducks import open_duck as od
from explainer import _box, _spark, _txt
from fetch_vendor import MICRO_HW, MICRO_POLICIES, MICRO_RL, MICRO_WALK_ONNX
from how_it_works import (
    CMAP,
    DUCK,
    LINE,
    PANEL,
    PW,
    Painter,
    callouts,
    caption_bar,
    fade,
    hstack_keys,
    memo,
    note,
    play_idx,
    read_s,
    slots,
    speed_tag,
    split_chapter,
    tags,
    tint_geoms,
)
from matplotlib.patches import FancyArrowPatch
from onnx import numpy_helper

FPS = hw.FPS
H, W = hw.H, hw.W
JOINTS = md.JOINTS
SHORT = ex.SHORT
KNEE = JOINTS.index("left_knee")
HEAD = [JOINTS.index(j) for j in ("neck_pitch", "head_pitch", "head_yaw", "head_roll")]
LEGS = [j for j in range(len(JOINTS)) if j not in HEAD]
T_FREEZE = 6.0  # s: the control step the observation and policy chapters freeze on
SLOW = 0.25  # 2 physics steps (10 ms) per frame
SLOWER = 0.125  # 1 physics step (5 ms) per frame: the finest the 5 ms physics allows
LOOK_Z = 0.11  # camera target height, m (the trunk sits at 0.12)
CHAPTERS = ("anatomy", "imu", "joints", "feet", "command", "observation", "policy",
            "actuators", "recap")  # fmt: skip
TOTAL = len(CHAPTERS)
SOLES = md.FOOT_GEOMS
CMD = [("vx", "m/s"), ("vy", "m/s"), ("yaw rate", "rad/s"), ("neck pitch", "rad"),
       ("head pitch", "rad"), ("head yaw", "rad"), ("head roll", "rad"), ("body x", "m"),
       ("body y", "m"), ("body z", "m"), ("body roll", "rad"), ("body pitch", "rad"),
       ("body yaw", "rad")]  # fmt: skip
EXPLAINER_TITLE = (
    "duck-brain · Microduck, step by step",
    "One control step of Pollen Robotics' Microduck, from sensors to motors.",
)
NOT_POLICY = "not used by the walking policy"


FOOT_CHARS = 64  # mono 9.5 pt characters that fit the 560 px panel after the 24 px margin


def footer(ax, lines: list[str], h: float = H, x: float = 24, chars: int = FOOT_CHARS) -> None:
    """hw.footer, with lines longer than `chars` broken at their " · " separators; the
    continuation is indented under the first reference."""
    out = []
    for s in lines:
        head = re.match(r"\S+ +", s)
        pad = " " * len(head[0]) if head and len(head[0]) <= 10 else ""
        parts = s.split(" · ")
        cur = parts[0]
        for part in parts[1:]:
            if len(cur) + 3 + len(part) <= chars:
                cur += " · " + part
            else:
                out.append(cur + " ·")
                cur = pad + part
        out.append(cur)
    hw.footer(ax, out, h, x)


# --- facts read from the pinned vendor sources -----------------------------------------------
def _grep(path: Path, pattern: str):
    return hw._grep(path, pattern)


def _ref(path: Path, pattern: str) -> str:
    return _grep(path, pattern)[1]


def vendor_facts() -> dict:
    """Hardware and pipeline facts shown on screen, each parsed out of the pinned sources."""
    hwr, rl = MICRO_HW, MICRO_RL
    proto = hwr / "duck-ipc-proto" / "src" / "lib.rs"
    model = hwr / "duck-control" / "src" / "model.rs"
    imu = hwr / "duck-control" / "src" / "imu.rs"
    obs = hwr / "duck-control" / "src" / "obs.rs"
    control = hwr / "robotd" / "src" / "control.rs"
    toml = hwr / "deploy" / "robotd.toml"
    ip = rl / "scripts" / "infer_policy.py"
    tasks = rl / "src" / "mjlab_microduck" / "tasks"
    f: dict = {}
    m, f["names_ref"] = _grep(proto, r"pub const JOINT_NAMES: \[&str; (\d+)\] = \[([^\]]*)\]")
    names = re.findall(r'"(\w+)"', m[2])
    m, f["ids_ref"] = _grep(proto, r"pub const JOINT_IDS: \[u8; (\d+)\] = \[([^\]]*)\]")
    ids = [int(v) for v in re.findall(r"\b(\d+)\b", re.sub(r"//[^\n]*", "", m[2]))]
    assert len(names) == len(ids) == int(m[1]) == 15, (names, ids)
    f["ids"] = dict(zip(names, ids, strict=True))
    m, f["mouth_ref"] = _grep(model, r"pub const MOUTH_INDEX: usize = (\d+);")
    f["mouth_index"] = int(m[1])
    assert names[f["mouth_index"]] == "mouth"
    assert [n for n in names if n != "mouth"] == JOINTS, "bus order != policy joint order"
    m, f["imu_id_ref"] = _grep(model, r"pub const IMU_DXL_ID: u8 = (\d+);")
    f["imu_id"] = int(m[1])
    m, f["baud_ref"] = _grep(model, r"pub const BAUD_RATE: u32 = ([\d_]+);")
    f["baud"] = int(m[1].replace("_", ""))
    m, f["imu_ref"] = _grep(imu, r"The `(\w+)` v2 board \((\w+)\), decoded")
    f["imu_board"], f["imu_chip"] = m[1], m[2]
    _, f["sflp_ref"] = _grep(imu, r"SFLP block ships a game-rotation")
    m, _ = _grep(imu, r"±(\d+) dps at")
    f["gyro_dps"] = int(m[1])
    _, f["grav_ref"] = _grep(imu, r"let gravity = normalise\(rotate_inverse\(self\.last_quat")
    _, f["median_ref"] = _grep(imu, r"gyro: median3_each\(")
    m, f["head_imu_ref"] = _grep(hwr / "robotd-params" / "src" / "registry.rs",
                                 r"head IMU at all — default off on zero3 \((\w+),.*on on beta "
                                 r"\((\w+),")  # fmt: skip
    f["head_imu"] = (m[1], m[2])
    _, f["tof_ref"] = _grep(hwr / "CONTRIBUTING.md", r"tofd: the head's 8×8 depth sensor")
    _, f["camera_ref"] = _grep(hwr / "README.md", r"`mediad` streams the camera")
    _, f["odom_ref"] = _grep(hwr / "odometry" / "src" / "lib.rs", r"contact-based odometry")
    m, f["obs_len_ref"] = _grep(obs, r"pub const OBS_LEN: usize = (\d+);")
    assert int(m[1]) == md.OBS_DIM
    _, f["obs_ref"] = _grep(obs, r"pub fn build\(")
    _, f["cmd_doc_ref"] = _grep(obs, r"^//! 48\.\.51 +3  vx, vy, vyaw")
    _, f["robot_infer_ref"] = _grep(control, r"let action = self\.policy\.infer\(")
    _, f["body_zero_ref"] = _grep(obs, r"Body x, y and yaw are hardcoded zero")
    m, f["tuning_ref"] = _grep(control, r"action_scale: ([\d.]+),\s+standing_action_scale: [\d.]+,"
                               r"\s+standing_gain_ratio: [\d.]+,\s+gain: (\d+),\s+head_lowpass: "
                               r"Some\(([\d.]+)\),\s+legs_lowpass: Some\(([\d.]+)\)")  # fmt: skip
    f["robot_scale"], f["gain"] = float(m[1]), int(m[2])
    f["lowpass"] = (float(m[3]), float(m[4]))
    _, f["robot_target_ref"] = _grep(control, r"targets\[joint\] = DEFAULT_POSITION\[joint\] \+ "
                                     r"scale \* offsets\[joint\]")  # fmt: skip
    _, f["robot_lp_ref"] = _grep(control, r"targets\[joint\] = alpha \* targets\[joint\] \+ "
                                 r"\(1\.0 - alpha\) \* previous\[joint\]")  # fmt: skip
    _, f["trained_claim_ref"] = _grep(toml, r"alpha policies are TRAINED with \(mjlab "
                                      r"ACTION_LOW_PASS")  # fmt: skip
    m, f["volt_ref"] = _grep(hwr / "robotd" / "src" / "main.rs",
                             r"policy_cfg\.nominal_voltage / battery_v\.clamp\(([\d.]+), "
                             r"([\d.]+)\)")  # fmt: skip
    f["volt_clamp"] = (float(m[1]), float(m[2]))
    m, _ = _grep(toml, r"^# nominal_voltage = ([\d.]+)")
    f["nominal_v"] = float(m[1])
    m, f["train_scale_ref"] = _grep(tasks / "microduck_velocity_env_cfg.py",
                                    r"joint_pos_action\.scale = ([\d.]+)")  # fmt: skip
    f["train_scale"] = float(m[1])
    hits = [p.name for p in (rl / "src").rglob("*.py")
            if re.search(r"(?i)low_?pass", p.read_text())]  # fmt: skip
    f["train_lowpass_files"] = hits  # [] at the pinned commit: no action filter in training
    _, f["critic_ref"] = _grep(tasks / "microduck_velstand_env_cfg.py", r"76D critic")
    _, f["critic_contact_ref"] = _grep(tasks / "microduck_velocity_env_cfg.py",
                                       r'\("foot_contact_forces", ')  # fmt: skip
    m, f["backlash_ref"] = _grep(tasks / "backlash.py", r"joints, ±(\d+)° play\)")
    f["backlash_deg"] = int(m[1])
    for key, pat in (("kp_fw", r"^BAM_KP_FW = ([\d.]+)"), ("vin_min", r"^BAM_VIN_MIN = ([\d.]+)")):
        m, f[key + "_ref"] = _grep(ip, pat)
        f[key] = float(m[1])
    m, f["vin_range_ref"] = _grep(ip, r"^BAM_VIN_RANGE = \(([\d.]+), ([\d.]+)\)")
    f["vin_range"] = (float(m[1]), float(m[2]))
    m, _ = _grep(ip, r"^BAM_VIN_DROP_GAIN_RANGE = \(([\d.]+), ([\d.]+)\)")
    f["drop_range"] = (float(m[1]), float(m[2]))
    _, f["sim_target_ref"] = _grep(ip, r"target_positions = self\.default_pose \+ action \* "
                                   r"self\.action_scale")  # fmt: skip
    _, f["sim_grav_ref"] = _grep(ip, r"def get_projected_gravity")
    _, f["sim_gyro_ref"] = _grep(ip, r"def get_base_ang_vel")
    _, f["sim_obs_ref"] = _grep(ip, r"def get_observations")
    _, f["sim_joint_ref"] = _grep(ip, r"def get_joint_pos_relative")
    _, f["sim_bam_ref"] = _grep(ip, r"def load_mujoco_with_bam")
    _, f["raw_acc_ref"] = _grep(ip, r'"--raw-accelerometer"')
    _, f["sim_cmd_ref"] = _grep(ip, r"cmd\[7:13\] = self\.body_cmd")
    man = json.loads((MICRO_POLICIES / "manifest.json").read_text())
    vel = next(p for p in man["policies"] if p["file"] == MICRO_WALK_ONNX.name)
    f["task"], f["trained_at"] = vel["training"]["task_id"], vel["training"]["commit"]
    meta = {p.key: p.value for p in onnx.load(str(MICRO_WALK_ONNX)).metadata_props}
    f["onnx_scale"] = float(meta["action_scale"])
    sensors = (md.XML_DIR / "sensors.xml").read_text()
    _, f["sim_sensors_ref"] = _grep(md.XML_DIR / "sensors.xml", r'<gyro name="imu_ang_vel"')
    assert 'name="imu_accel"' in sensors
    return f


# --- velstand.onnx, re-implemented ------------------------------------------------------------
GRAPH_OPS = ["Sub", "Div", "Gemm", "Elu", "Gemm", "Elu", "Gemm", "Elu", "Gemm"]


class Policy:
    """velstand.onnx as plain numpy, from the graph's own initializers and attributes."""

    def __init__(self, path: Path = MICRO_WALK_ONNX):
        g = onnx.load(str(path)).graph
        ops = [n.op_type for n in g.node]
        if ops != GRAPH_OPS:
            raise RuntimeError(f"unexpected ONNX graph: {ops}")
        init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
        attrs = lambda n: {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}  # noqa: E731
        sub, div = g.node[0], g.node[1]
        assert sub.input[0] == g.input[0].name and div.input[0] == sub.output[0]
        self.mean, self.div = init[sub.input[1]], init[div.input[1]]
        self.W, self.b, self.elu = [], [], []
        for n in g.node[2:]:
            a = attrs(n)
            if n.op_type == "Gemm":
                assert a.get("transA", 0) == 0 and a.get("transB", 0) == 1
                assert a.get("alpha", 1.0) == 1.0 and a.get("beta", 1.0) == 1.0
                self.W.append(init[n.input[1]])  # (out, in): y = x @ W.T + b
                self.b.append(init[n.input[2]])
            else:
                self.elu.append(np.float32(a.get("alpha", 1.0)))
        assert g.node[-1].output[0] == g.output[0].name and len(self.W) == 4
        self.widths = [self.W[0].shape[1]] + [w.shape[0] for w in self.W]
        self.layer_params = [w.size + b.size for w, b in zip(self.W, self.b, strict=True)]
        self.n_params = sum(self.layer_params) + self.mean.size + self.div.size

    def forward(self, obs: np.ndarray) -> dict:
        x = np.atleast_2d(obs).astype(np.float32)
        out = {"raw": x, "norm": (x - self.mean) / self.div}
        h = out["norm"]
        for i in range(3):
            z = h @ self.W[i].T + self.b[i]
            h = np.where(z > 0, z, self.elu[i] * np.expm1(np.minimum(z, 0)))  # ELU
            out[f"h{i + 1}"] = h
        out["out"] = h @ self.W[3].T + self.b[3]
        out["act"] = out["out"]  # no tanh, no clip: the actions are the raw outputs
        return out


def check_policy(pol: Policy, obs: np.ndarray, recorded: np.ndarray) -> float:
    """numpy forward == onnxruntime on every observation; fails loudly otherwise."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(MICRO_WALK_ONNX), sess_options=opts,
                                providers=["CPUExecutionProvider"])  # fmt: skip
    name = sess.get_inputs()[0].name
    ref = np.stack([sess.run(None, {name: o[None].astype(np.float32)})[0][0] for o in obs])
    mine = pol.forward(obs)["act"]
    diff = float(np.abs(mine - ref).max())
    diff_rec = float(np.abs(mine - recorded).max())
    print(f"  numpy forward vs onnxruntime: max |diff| {diff:.2e} over {len(obs)} observations"
          f" (vs the recorded actions {diff_rec:.2e})", flush=True)  # fmt: skip
    if not (diff < 1e-4 and diff_rec < 1e-4):
        raise AssertionError(f"numpy policy != onnxruntime (max diff {diff}, {diff_rec})")
    return diff


# --- the data, checked ---------------------------------------------------------------------
class Data:
    """Everything the chapters read, computed once from the walk and checked."""

    def __init__(self, run: viz.FineRun):
        assert run.duck == "micro" and run.extra["mode"] == "reference"
        self.run, self.m, df = run, run.model, run.df
        self.a = ex._arrays(run)
        self.a["cmd"] = md.cols(df, "command_")
        self.facts = vendor_facts()
        self.home = md.HOME.astype(np.float64)
        self.sl = md.obs_slices()
        self.dec = md.DECIMATION
        self.kstar = int(np.searchsorted(self.a["t"], T_FREEZE))
        self.pstar = self.sense_index(self.kstar)
        self._check_obs()
        self.pol = Policy()
        self.fw = self.pol.forward(self.a["obs"])
        self.onnx_diff = check_policy(self.pol, self.a["obs"], self.a["act"])
        self.scale = {k: float(np.quantile(np.abs(self.fw[k]), 0.99))
                      for k in ("raw", "norm", "h1", "h2", "h3", "out")}  # fmt: skip
        self.contrib = self.fw["h3"] * self.pol.W[3][KNEE]  # (steps, 128) exact shares
        pre = self.contrib.sum(1) + self.pol.b[3][KNEE]
        assert np.allclose(pre, self.fw["act"][:, KNEE], atol=1e-5), "knee shares don't sum"
        self.robot = self._robot_targets()
        self._actuators()
        self._accel()
        self._experiment()
        self.us = {s: float(np.median(v)) for s, v in self.a["us"].items()}
        self.walk = (self.a["t"] >= 4) & (self.a["t"] < 12)
        w = df[(df.t >= 4) & (df.t < 12)]
        self.speed = float((w.qpos_00.iloc[-1] - w.qpos_00.iloc[0]) / (w.t.iloc[-1] - w.t.iloc[0]))
        self.grav_still = self.a["grav"][self.a["t"] < 2.0].mean(0)

    def sense_index(self, k: int) -> int:
        """Physics-step index of the state control step k senses: the loop runs the policy
        first, then 4 physics steps, so step k reads the state after physics step 4k."""
        return max(self.dec * k - 1, 0)

    def k_at(self, p: int) -> int:
        return int(max(self.run.k[p], 0))

    def _check_obs(self) -> None:
        """Every observation slice equals its source, as the chapters claim."""
        a, sl, obs = self.a, self.sl, self.a["obs"]
        f32 = lambda x: np.asarray(x).astype(np.float32)  # noqa: E731
        prev = np.vstack([np.zeros((1, 14)), a["act"][:-1]])
        expect = {
            "gyro": f32(a["gyro"]),
            "projected_gravity": f32(a["grav"]),
            "dof_pos": f32(a["q"]) - md.HOME,
            "dof_vel": f32(a["qd"]),
            "last_action": f32(prev),
            "command": f32(a["cmd"]),
        }
        for name, val in expect.items():
            err = np.abs(obs[:, sl[name]] - val).max()
            assert err == 0.0, f"obs slice {name} != its source (max err {err})"
        assert obs.shape[1] == md.OBS_DIM == sum(n for _, n in md.OBS_SLICES)

    def _robot_targets(self) -> np.ndarray:
        """What robotd would send for these same actions: 0.9 x action, then its low-pass
        (head 0.5, legs 0.7) from the second tick on (control.rs). Computed, not simulated."""
        f = self.facts
        alpha = np.full(14, f["lowpass"][1])
        alpha[HEAD] = f["lowpass"][0]
        out, prev = [], None
        for a in self.a["act"]:
            t = self.home + f["robot_scale"] * a
            if prev is not None:
                t = alpha * t + (1 - alpha) * prev
            out.append(t)
            prev = t
        return np.array(out)

    def _actuators(self) -> None:
        """BAM's torque law and friction budget, recomputed in numpy and checked against what
        it wrote at every 5 ms physics step."""
        run, m = self.run, self.m
        bam = run.extra["bam"]
        act = bam.actuator
        cfg = md.Config()
        self.kt, self.R = float(bam.kt.value), float(bam.R.value)
        self.kp_fw, self.gain_e = float(act.kp), float(act.error_gain)
        self.vin, self.max_pwm = float(act.vin), float(act.max_pwm)
        self.drop, self.vmin = cfg.vin_drop_gain, md.BAM_VIN_MIN
        assert act.max_current is None and self.kp_fw == md.BAM_KP_FW == self.facts["kp_fw"]
        sm = run.extra["sim_model"]
        self.qadr = np.array([m.joint(j).qposadr[0] for j in JOINTS])
        self.vadr = np.array([m.joint(j).dofadr[0] for j in JOINTS])
        q, dq, tau, tgt = run.qpos[:, self.qadr], run.qvel[:, self.vadr], run.torque, run.ctrl
        prev_tau = np.vstack([np.zeros((1, 14)), tau[:-1]])
        self.vin_eff = np.maximum(self.vin - self.drop * np.abs(prev_tau).sum(1), self.vmin)
        q0 = np.vstack([q[:1] * np.nan, q[:-1]])  # the state each update read (pre-step)
        dq0 = np.vstack([dq[:1] * np.nan, dq[:-1]])
        self.duty = np.clip(self.kp_fw * self.gain_e * (tgt - q0), -self.max_pwm, self.max_pwm)
        self.volts = self.vin_eff[:, None] * self.duty
        self.back_emf = self.kt**2 / self.R * dq0
        mine = self.kt / self.R * self.volts - self.back_emf
        err = np.nanmax(np.abs(mine[1:] - tau[1:]))
        assert err < 1e-9, f"BAM torque law != recorded torque (max err {err})"
        self.torque_err = float(err)
        self.flim = float(sm.actuator_forcerange[0, 1])
        assert np.allclose(sm.actuator_forcerange[:, 1], self.flim)
        assert abs(self.flim - self.vin * self.kt / self.R) < 1e-9
        walk = (run.t >= 4) & (run.t < 12)
        self.sat = float((np.abs(tau[walk, KNEE]) >= self.flim).mean())
        self.peak = float(np.abs(tau[walk, KNEE]).max())
        self.peak_all = float(np.abs(tau[walk]).max())
        self.sag = float(self.vin - self.vin_eff[walk].min())
        self.lag_steps, self.amp = report.knee_lag(self.run.df)
        # the friction budget (bam.model.Model.compute_frictions, M6: directional, Stribeck,
        # quadratic), term by term
        P = {
            k: float(getattr(bam, k).value)
            for k in (
                "friction_base",
                "friction_stribeck",
                "load_friction_motor",
                "load_friction_external",
                "load_friction_motor_stribeck",
                "load_friction_external_stribeck",
                "load_friction_motor_quad",
                "load_friction_external_quad",
                "dtheta_stribeck",
                "alpha",
                "friction_viscous",
            )
        }
        self.P = P
        mt, et, v = (run.extra[k] for k in ("fric_motor", "fric_external", "fric_dq"))
        s = np.exp(-(np.abs(v / P["dtheta_stribeck"]) ** P["alpha"]))
        load = np.abs(et * P["load_friction_external"] - mt * P["load_friction_motor"])
        load_s = np.abs(et * P["load_friction_external_stribeck"]
                        - mt * P["load_friction_motor_stribeck"]) * s  # fmt: skip
        quad_on = np.sign(et) != np.sign(mt)
        quad = s * ((np.abs(et) < np.abs(mt)) * P["load_friction_external_quad"] * et**2
                    + (np.abs(et) > np.abs(mt)) * P["load_friction_motor_quad"] * mt**2
                    ) * quad_on  # fmt: skip
        self.fric = {
            "Coulomb": np.full_like(s, P["friction_base"]),
            "Stribeck": P["friction_stribeck"] * s,
            "load": load + load_s + quad,
        }
        total = sum(self.fric.values())
        err = np.abs(total - run.extra["frictionloss"]).max()
        assert err < 1e-12, f"friction budget != BAM's frictionloss ({err})"
        assert np.allclose(run.extra["damping"], P["friction_viscous"])
        self.fric_total = total
        # Open Duck, for one line of contrast: its plain <position> actuator
        from ducks import open_duck

        om = open_duck.load_model()
        self.open_kp = float(om.actuator_gainprm[KNEE, 0])
        self.open_flim = float(om.actuator_forcerange[KNEE, 1])

    def _accel(self) -> None:
        """What the accelerometer would have said instead of gravity: the model's imu_accel
        (evaluated at the pre-step state) against gravity from the same state."""
        run = self.run
        acc = run.extra["accel"][1:]
        quat = run.qpos[:-1, 3:7]
        g = np.stack([md._quat_rotate_inverse(q.astype(np.float32),
                                              np.array([0, 0, -1.0], np.float32))
                      for q in quat]).astype(float)  # fmt: skip
        u = -acc / np.linalg.norm(acc, axis=1, keepdims=True)
        ang = np.degrees(np.arccos(np.clip((u * g).sum(1), -1, 1)))
        self.acc_dev = np.r_[0.0, ang]  # per physics step, degrees
        walk = (run.t >= 4) & (run.t < 12)
        self.acc_dev_walk = (float(np.median(self.acc_dev[walk])),
                             float(np.quantile(self.acc_dev[walk], 0.99)),
                             float(self.acc_dev[walk].max()))  # fmt: skip

    def _experiment(self) -> None:
        """Phase 2's E3 (experiments.py --duck micro): the raw accelerometer, normalised, fed
        in place of projected gravity (infer_policy --raw-accelerometer). 5 seeds each."""
        exp = pd.read_parquet(experiments.out_path("micro"))
        g = exp.groupby(["vx", "config"])
        ref, raw = "reference (infer_policy.py)", "raw accelerometer"
        vx = viz.MICRO_VX
        # as report.py prints them: means over seeds, max_tilt the max over seeds
        row = lambda c: {"speed": float(g.speed.mean()[(vx, c)]),  # noqa: E731
                         "yaw_deg": float(g.yaw_deg.mean()[(vx, c)]),
                         "max_tilt": float(g.max_tilt.max()[(vx, c)])}  # fmt: skip
        self.e3 = {"ref": row(ref), "raw": row(raw), "vx": vx, "n": int(g.size()[(vx, raw)]),
                   "falls": int(exp[exp.config == raw].fell.sum()),
                   "runs": int((exp.config == raw).sum()),
                   "max_tilt_any": float(exp[exp.config == raw].max_tilt.max())}  # fmt: skip
        vx0 = min(experiments.MICRO_SPEEDS)
        self.slow = (vx0, float(g.speed.mean()[(vx0, ref)]))


# ============================================================================== explainer
def _cam(**kw) -> dict:
    return dict(distance=0.55, azimuth=150, elevation=-12) | kw


STAGES = [("Sense", "IMU (gyro + gravity direction) · 14 joint encoders"),
          ("Observe", "+ the 13-number command: 61 numbers, no clock, no feet"),
          ("Decide", "neural network: 61 -> 14 actions, no tanh"),
          ("Target", "home pose + 1.0 x action (robot: 0.9 x, then a low-pass)"),
          ("Act", "each servo's firmware P loop drives its motor (BAM model)")]  # fmt: skip


def _window(c: ex.Ctx, key: str, seconds: float) -> np.ndarray:
    n = int(seconds / 0.02)
    return c.a[key][max(0, c.k - n) : c.k + 1]


def e_imu(ax, c: ex.Ctx):
    g, gr = _window(c, "gyro", 1.5), _window(c, "grav", 1.5)
    cs = [theme.ACCENT, theme.ACCENT_2, theme.FG]
    y0 = ex.BODY_TOP
    _txt(ax, 24, y0 + 8, "gyro (rad/s)", 11, theme.MUTED)
    _spark(ax, 24, y0 + 20, W_P - 48, 100, [g[:, 0], g[:, 1], g[:, 2]], cs, -2, 2)
    _txt(ax, 24, y0 + 136, "  " + "   ".join(f"{v:+.2f}" for v in g[-1]) + "  (x y z)", 12,
         mono=True)  # fmt: skip
    _txt(ax, 24, y0 + 172, "gravity direction in the trunk frame (unit vector)", 11, theme.MUTED)
    _spark(ax, 24, y0 + 184, W_P - 48, 100, [gr[:, 0], gr[:, 1], gr[:, 2]], cs, -1.1, 0.3)
    _txt(ax, 24, y0 + 300, "  " + "   ".join(f"{v:+.3f}" for v in gr[-1]), 12, mono=True)


def e_joints(ax, c: ex.Ctx):
    q, qd = c.a["q"][c.k], c.a["qd"][c.k]
    cx, scale = 300, 160 / 0.6
    _txt(ax, 24, ex.BODY_TOP - 2, "angle - home (rad)", 10, theme.MUTED)
    _txt(ax, W_P - 24, ex.BODY_TOP - 2, "rad/s", 10, theme.MUTED, ha="right")
    for j in range(14):
        y = ex.BODY_TOP + 18 + j * 23
        _txt(ax, 24, y, SHORT[j], 10.5, mono=True)
        v = q[j] - md.HOME[j]
        ax.add_patch(plt.Rectangle((cx, y - 7), np.clip(v, -0.6, 0.6) * scale, 14,
                     color=theme.ACCENT if j == KNEE else theme.FG,
                     alpha=1.0 if j == KNEE else 0.6, lw=0))  # fmt: skip
        ax.plot([cx, cx], [y - 9, y + 9], color=theme.MUTED, lw=0.8)
        _txt(ax, W_P - 24, y, f"{qd[j]:+6.2f}", 10, theme.MUTED, mono=True, ha="right")


def e_command(ax, c: ex.Ctx):
    cmd = c.a["cmd"][c.k]
    y0 = ex.BODY_TOP
    for j, (n, u) in enumerate(CMD):
        y = y0 + j * 21
        hot = abs(cmd[j]) > 0
        grp = "twist" if j < 3 else ("head" if j < 7 else "body")
        _txt(ax, 24, y, f"{48 + j:2d}", 10, theme.MUTED, mono=True)
        _txt(ax, 60, y, f"{grp:5s} {n:10s} {cmd[j]:+.2f} {u}", 10.5,
             theme.ACCENT if hot else theme.FG, mono=True)  # fmt: skip
    _txt(ax, 24, y0 + 13 * 21 + 8, f"t = {c.a['t'][c.k]:5.2f} s   obs[48:61]", 11, theme.MUTED,
         mono=True)  # fmt: skip


def e_obs(ax, c: ex.Ctx):
    obs = c.a["obs"][c.k]
    i0 = 0
    for j, (name, n) in enumerate(md.OBS_SLICES):
        y = ex.BODY_TOP + 6 + j * 44
        _txt(ax, 24, y, name, 10.5, mono=True)
        _txt(ax, 24, y + 17, f"{i0}–{i0 + n - 1}", 9.5, theme.MUTED, mono=True)
        cw = min(18.0, (W_P - 24 - 210) / n)
        for m in range(n):
            v = obs[i0 + m]
            ax.add_patch(
                plt.Rectangle(
                    (210 + m * cw, y - 9),
                    cw * 0.86,
                    18,
                    color=theme.ACCENT if v >= 0 else theme.ACCENT_2,
                    alpha=0.12 + 0.88 * min(1.0, abs(v) / 1.2),
                    lw=0,
                )
            )
        i0 += n
    _txt(ax, 24, ex.BODY_TOP + 6 + 6 * 44 + 4, f"= {i0} numbers · orange +, blue −", 10.5,
         theme.MUTED)  # fmt: skip


def e_policy(ax, c: ex.Ctx, layers: list[int]):
    xs = np.linspace(50, W_P - 50, len(layers))
    hmax = max(layers)
    for j, (x, n) in enumerate(zip(xs, layers, strict=True)):
        h = 30 + 120 * np.sqrt(n / hmax)
        _box(ax, x - 22, ex.BODY_TOP + 85 - h / 2, 44, h, lit=(c.i // 4) % len(layers) == j)
        _txt(ax, x, ex.BODY_TOP + 160, str(n), 11, mono=True, ha="center")
        if j < len(layers) - 1:
            y = ex.BODY_TOP + 85
            ax.add_patch(FancyArrowPatch((x + 24, y), (xs[j + 1] - 24, y), arrowstyle="-|>",
                                         mutation_scale=9, color=theme.MUTED))  # fmt: skip
    _txt(ax, xs[0], ex.BODY_TOP + 180, "obs", 10, theme.MUTED, ha="center")
    _txt(ax, xs[-1], ex.BODY_TOP + 180, "actions", 10, theme.MUTED, ha="center")
    act = c.a["act"][c.k]
    bw = (W_P - 48) / 14
    base = ex.BODY_TOP + 240
    for j, v in enumerate(act):
        ax.add_patch(plt.Rectangle((24 + j * bw + 2, base), bw - 4, -np.clip(v, -1, 1) * 50,
                     color=theme.ACCENT if j == KNEE else theme.FG,
                     alpha=1.0 if j == KNEE else 0.6, lw=0))  # fmt: skip
    ax.plot([24, W_P - 24], [base, base], color=theme.MUTED, lw=0.8)
    _txt(ax, 24, base + 66, f"no tanh: the outputs are the actions   L knee {act[KNEE]:+.3f}",
         10.5, mono=True)  # fmt: skip
    _txt(ax, 24, base + 88, f"forward pass {c.a['us']['policy'][c.k]:5.1f} µs on this PC", 10.5,
         theme.MUTED, mono=True)  # fmt: skip


def e_target(ax, c: ex.Ctx, robot: np.ndarray, f: dict):
    act, tgt = c.a["act"][c.k], c.a["tgt"][c.k]
    xs = (24, 170, 262, 354, 446)
    for x, h in zip(xs, ("joint", "home", "action", "sim", "robot"), strict=True):
        _txt(ax, x, ex.BODY_TOP, h, 10.5, theme.MUTED, mono=True)
    for r, j in enumerate(LEGS):
        y = ex.BODY_TOP + 28 + r * 25
        color = theme.ACCENT if j == KNEE else theme.FG
        for x, s in zip(xs, (SHORT[j], f"{md.HOME[j]:+.3f}", f"{act[j]:+.3f}", f"{tgt[j]:+.3f}",
                             f"{robot[c.k, j]:+.3f}"), strict=True):  # fmt: skip
            _txt(ax, x, y, s, 10.5, color if x != xs[4] else theme.MUTED, mono=True)
    _txt(ax, 24, ex.BODY_TOP + 290, f"sim    target = home + {f['onnx_scale']:.1f} x action", 11.5,
         mono=True)  # fmt: skip
    _txt(ax, 24, ex.BODY_TOP + 312, f"robot  home + {f['robot_scale']:g} x action, low-pass "
         f"{f['lowpass'][1]:g}", 11.5, theme.MUTED, mono=True)  # fmt: skip


def e_motors(ax, c: ex.Ctx, D_tau: np.ndarray, flim: float, span: tuple):
    run = c.run
    lo = max(0, c.p - int(0.5 / run.dt))
    qadr = run.model.joint(JOINTS[KNEE]).qposadr[0]
    tgt, q = run.ctrl[lo : c.p + 1, KNEE], run.qpos[lo : c.p + 1, qadr]
    tau = D_tau[lo : c.p + 1, KNEE]
    y0 = ex.BODY_TOP
    _txt(ax, 24, y0, "left knee, last 0.5 s at 5 ms resolution (rad)", 10.5, theme.MUTED)
    lo_v, hi_v = span
    _spark(ax, 24, y0 + 14, W_P - 48, 140, [tgt, q], [theme.ACCENT, theme.FG], lo_v, hi_v)
    _txt(ax, 24, y0 + 172, f"target {tgt[-1]:+.3f}", 12, theme.ACCENT, mono=True)
    _txt(ax, 210, y0 + 172, f"knee {q[-1]:+.3f}", 12, mono=True)
    _txt(ax, 380, y0 + 172, f"gap {tgt[-1] - q[-1]:+.3f}", 12, theme.MUTED, mono=True)
    _txt(ax, 24, y0 + 204, f"motor torque (N·m), limit ±{flim:.3f}", 10.5, theme.MUTED)
    _spark(ax, 24, y0 + 216, W_P - 48, 60, [tau], [theme.ACCENT_2], -flim, flim)
    _txt(ax, 24, y0 + 292, f"τ {tau[-1]:+.3f} N·m", 12, theme.ACCENT_2, mono=True)


W_P = ex.W


def knee_span(run: viz.FineRun, qadr: int) -> tuple[float, float]:
    """The left knee's target and angle range over the walk, padded 5 %: a fixed plot scale."""
    span = np.r_[run.ctrl[:, KNEE], run.qpos[:, qadr]]
    pad = 0.05 * np.ptp(span)
    return float(span.min() - pad), float(span.max() + pad)


def explainer_chapters(run: viz.FineRun, lag_ms: int, amp: float) -> list[ex.Chapter]:
    D = Data(run)
    f = D.facts
    pol = D.pol
    lay = pol.widths
    span = knee_span(run, D.qadr[KNEE])
    us = sum(D.us[s] for s in ("sense", "obs", "policy", "act"))
    look = dict(look_z=LOOK_Z, track=True)
    return [
        ex.Chapter("The loop", "Every 20 ms the Microduck runs the same five steps: sense, "
                   f"observe, decide, set targets, act. Here MuJoCo plays the robot, walking at a "
                   f"{viz.MICRO_VX:g} m/s command. The four compute steps take {us:.0f} µs on "
                   "this PC, of a 20,000 µs budget.",
                   [f"sim   infer_policy.py  main loop · {f['sim_obs_ref']}",
                    f"real  robotd/src/control.rs · {f['obs_ref']}"],
                   3.0, 7.0, 1.0, lambda ax, c: ex.body_loop(ax, c, STAGES),
                   cam=_cam(distance=0.62, azimuth=160), **look),
        ex.Chapter("Sense · IMU", f"An {f['imu_chip']} IMU on the trunk measures rotation rate "
                   "(gyro). It fuses its own orientation on the chip, so the policy gets the "
                   "direction of gravity in the trunk frame, not raw acceleration. The arrow: "
                   "straight down, as the trunk sees it.",
                   [f"sim   {f['sim_gyro_ref']} · {f['sim_grav_ref']}",
                    f"real  {f['sflp_ref']} SFLP · {f['grav_ref']}"],
                   7.0, 10.0, SLOW, e_imu, viz.Overlay(imu=True, xray=True),
                   cam=_cam(distance=0.55, azimuth=120, elevation=-8), **look),
        ex.Chapter("Sense · joints", "Each of the 14 XL330 servos reports its angle and speed. "
                   "The policy sees every angle as an offset from the standing pose, and every "
                   "speed as is. A 15th servo, the mouth, is skipped.",
                   [f"sim   {f['sim_joint_ref']}", f"real  {f['mouth_ref']} · {f['obs_ref']}"],
                   10.0, 12.0, SLOW, e_joints, viz.Overlay(joints=True, xray=True),
                   cam=_cam(distance=0.55, azimuth=145, elevation=-10), **look),
        ex.Chapter("Sense · the command", "No foot switches and no gait clock. Besides the "
                   "sensors, the policy gets 13 numbers of command: the walking twist, a head "
                   "pose and a body pose. It finds its own stepping rhythm.",
                   [f"sim   {f['sim_cmd_ref']}",
                    f"real  {f['cmd_doc_ref']} · {f['body_zero_ref']}"],
                   1.5, 3.5, SLOW, e_command,
                   cam=_cam(distance=0.6, azimuth=160), **look),
        ex.Chapter("Observe", f"Everything is packed into one list of {md.OBS_DIM} numbers, in "
                   "the same order on the robot and in sim. It includes the policy's own last "
                   "action, its only memory.",
                   [f"sim   {f['sim_obs_ref']}", f"real  {f['obs_ref']} · {f['obs_len_ref']}"],
                   6.0, 8.0, SLOW, e_obs, cam=_cam(distance=0.58, azimuth=160), **look),
        ex.Chapter("Decide", f"A small neural network, {' → '.join(map(str, lay))}, ELU between "
                   f"layers, {pol.n_params:,} parameters, maps the {lay[0]} numbers to "
                   f"{lay[-1]} actions. velstand.onnx, through onnxruntime, here and on the "
                   "robot.",
                   [f"sim   infer_policy.py infer · {f['sim_obs_ref']}",
                    f"real  {f['robot_infer_ref']} policy.infer"],
                   8.0, 10.0, SLOW, lambda ax, c: e_policy(ax, c, lay),
                   cam=_cam(distance=0.58, azimuth=200, elevation=-10), **look),
        ex.Chapter("Set targets", f"Actions are offsets around the standing pose. In sim and "
                   f"in training: home + {f['onnx_scale']:.1f} x action. The robot scales by "
                   f"{f['robot_scale']:g} and smooths. The orange ghost: the duck at its sim "
                   "targets.",
                   [f"sim   {f['sim_target_ref']}",
                    f"real  {f['robot_target_ref']} · {f['robot_lp_ref']}"],
                   6.0, 7.2, SLOWER, lambda ax, c: e_target(ax, c, D.robot, f),
                   viz.Overlay(ghost=True), cam=_cam(distance=0.55), **look),
        ex.Chapter("Act", f"Each servo's firmware P loop turns the angle error into motor "
                   f"voltage; back-EMF and friction push back. The knee arrives about {lag_ms} "
                   f"ms late and covers {amp:.0%} of the swing its targets ask for.",
                   [f"sim   BAM M6 XL330 · {f['sim_bam_ref']}",
                    f"real  XL330 position mode, gain {f['gain']} · robotd/src/control.rs"],
                   6.0, 6.8, SLOWER, lambda ax, c: e_motors(ax, c, run.torque, D.flim, span),
                   viz.Overlay(ghost=True, contacts=True), cam=_cam(distance=0.52), **look),
    ]  # fmt: skip


# ============================================================================== how it works
ANAT_CAM = dict(distance=0.5, azimuth=215, elevation=-12)


def _sites(m) -> dict:
    return {n: m.site(n).id for n in ("imu", "head_imu", "tof", "head_camera", "mouth_tip")}


def anatomy_frames(D: Data) -> dict:
    """Stills of the standing duck, one per stage, with callouts anchored at real 3D points."""
    run, m, f = D.run, D.m, D.facts
    p = run.at(1.5)
    x, y = run.qpos[p, :2]
    r = viz.DuckRenderer(run, render.WIDE, dict(ANAT_CAM, lookat=(x, y, 0.135)))
    S = _sites(m)
    soles = {m.geom(n).id for n in SOLES}
    out = {}
    for st in ("duck", "imu", "legs", "head", "feet", "all"):
        hot = {k: st in (k, "all") for k in ("imu", "legs", "head", "feet")}
        tips: list = []

        def extra(scn, d, hot=hot, tips=tips):
            if hot["imu"]:
                viz._sphere(scn, d.site_xpos[S["imu"]], 0.007, theme.rgba01(theme.ACCENT, 1.0))
                tips.extend(hw.imu_axes(scn, d, S["imu"], 0.05))
            js = (LEGS if hot["legs"] else []) + (HEAD if hot["head"] else [])
            for j in js:
                viz._sphere(scn, d.xanchor[m.joint(JOINTS[j]).id], 0.0055,
                            theme.rgba01(theme.ACCENT, 1.0))  # fmt: skip
            hw.joint_axes(scn, d, m, js, length=0.03)
            if hot["head"]:
                for n in ("head_imu", "tof", "head_camera", "mouth_tip"):
                    viz._sphere(scn, d.site_xpos[S[n]], 0.005, theme.rgba01(theme.MUTED, 1.0))
            if hot["feet"]:
                tint_geoms(scn, soles, theme.MUTED)

        img = r.frame(p, viz.Overlay(xray=st != "duck"), extra=extra)
        d = r.d
        cx = float(r.project(d.xpos[m.body("trunk_base").id])[0, 0])
        px = lambda pt: r.project(pt)[0]  # noqa: E731
        items = []
        if hot["imu"]:
            items.append(
                dict(
                    px=px(d.site_xpos[S["imu"]]),
                    title=f"IMU: {f['imu_chip']}",
                    sub=f"{f['imu_board']} board on the servo bus, ID {f['imu_id']}",
                )
            )
            uv = r.project(np.array(tips))
            img = tags(img, [(u, v, n, theme.FG) for (u, v), n in zip(uv, "xyz", strict=True)])
        for grp, js in (("legs", LEGS), ("head", HEAD)):
            if hot[grp]:
                for j in js:
                    a = d.xanchor[m.joint(JOINTS[j]).id]
                    items.append(dict(px=px(a), title=SHORT[j],
                                      sub=f"XL330, ID {f['ids'][JOINTS[j]]}"))  # fmt: skip
        if hot["head"]:
            mouth_id = f["ids"]["mouth"]
            for n, title, sub in (
                ("mouth_tip", "mouth servo", f"ID {mouth_id} · {NOT_POLICY}"),
                ("head_imu", "head IMU", f"{f['head_imu'][0]} or {f['head_imu'][1]} · "
                                         f"{NOT_POLICY}"),
                ("tof", "ToF, 8×8 depth", NOT_POLICY),
                ("head_camera", "camera", NOT_POLICY),
            ):  # fmt: skip
                items.append(dict(px=px(d.site_xpos[S[n]]), title=title, sub=sub,
                                  color=theme.MUTED))  # fmt: skip
        if hot["feet"]:
            for gid in sorted(soles):
                side = "left" if "left" in m.geom(gid).name else "right"
                items.append(
                    dict(
                        px=px(d.geom_xpos[gid]),
                        title=f"{side} sole: no switch",
                        sub="touching or not is never measured",
                        color=theme.MUTED,
                    )
                )
        if st == "all":
            for it in items:
                it.pop("sub", None)
        out[st] = callouts(img, items, cx, (cx - 230, cx + 230), top=48,
                           size=17 if st != "all" else 14, bottom=H - 116)  # fmt: skip
    r.close()
    return out


def table_card(D: Data, num: int | None = None) -> np.ndarray:
    """Sim vs real, one row per input, the actuators, and the hardware the policy ignores."""
    f, sl = D.facts, D.sl
    rng = lambda n: f"{sl[n].start}–{sl[n].stop - 1}"  # noqa: E731
    rows = [
        ("IMU", "rotation rate, rad/s; gravity direction, unit vector",
         "site `imu` on the trunk: gyro sensor; gravity from the trunk orientation, exact",
         f"{f['imu_chip']} on the {f['imu_board']} board (ID {f['imu_id']}); on-chip SFLP "
         "quaternion; median of 3",
         f"{rng('gyro')} gyro, {rng('projected_gravity')} gravity"),
        ("14 joint encoders", "angle, rad; speed, rad/s",
         "qpos / qvel of the 14 servo joints, exact",
         f"XL330 servos, one Dynamixel bus at {f['baud']:,} baud, read with the IMU in one "
         "sync read; the mouth (15th) skipped",
         f"{rng('dof_pos')} angle − home, {rng('dof_vel')} speed"),
        ("feet", "nothing", "MuJoCo has the contacts; the actor never sees them",
         "no foot sensor; odometry infers the stance foot from kinematics", "none"),
        ("command (not a sensor)", "twist 3, head pose 4, body pose 6",
         f"a script: stand 2 s, then {viz.MICRO_VX:g} m/s", "app or gamepad; body x, y, yaw "
         "always 0", rng("command")),
        ("its own memory", "last action", "kept by the loop", "kept by the loop",
         rng("last_action")),
        ("14 actuators", "out: a target angle per joint",
         f"BAM M6 model of the XL330: firmware P (kp {D.kp_fw:g}) → PWM → DC motor, "
         f"|τ| ≤ {D.flim:.3f} N·m", f"the XL330s, position mode, gain {f['gain']}",
         "none: outputs"),
        ("not in the policy", "mouth servo, head IMU, ToF depth, camera", "head sites only",
         f"mouth ID {f['ids']['mouth']}; head IMU {f['head_imu'][0]}/{f['head_imu'][1]}; "
         "8×8 ToF; camera", "none"),
    ]  # fmt: skip
    p = Painter(render.WIDE)
    xs, wc = (32, 232, 470, 770, 1066), (19, 30, 37, 37, 20)

    def draw(ax):
        if num is not None:
            _txt(ax, 32, 30, f"{num} / {TOTAL}", 11, theme.MUTED, mono=True)
        _txt(ax, 32, 64, "Every input, in the sim and on the real Microduck", 22, theme.ACCENT,
             weight="semibold")  # fmt: skip
        for x, h in zip(xs, ("input", "measures", "in the sim (MuJoCo)", "on the real duck",
                             "obs slots"), strict=True):  # fmt: skip
            _txt(ax, x, 106, h, 11, theme.MUTED, mono=True)
        ax.plot([24, W - 24], [118, 118], color=LINE, lw=1)
        y = 134
        for row in rows:
            cells = [textwrap.wrap(c, n) for c, n in zip(row, wc, strict=True)]
            nl = max(len(c) for c in cells)
            for j, (x, c) in enumerate(zip(xs, cells, strict=True)):
                for li, line in enumerate(c):
                    _txt(ax, x, y + li * 18, line, 10.5 if j else 11.5,
                         theme.FG if j else theme.ACCENT, weight="semibold" if j == 0 else None,
                         mono=j == 4)  # fmt: skip
            y += nl * 18 + 14
            ax.plot([24, W - 24], [y - 8, y - 8], color=LINE, lw=0.6)
        hw.footer(ax, [f"real  {f['imu_ref']} · {f['ids_ref']} · {f['obs_ref']} · "
                       f"{f['head_imu_ref']} · {f['odom_ref']}",
                       f"sim   {f['sim_sensors_ref']} · {f['sim_obs_ref']} · "
                       f"{f['critic_ref']} (critic)"], x=32)  # fmt: skip

    img = p.get(0, draw)
    p.close()
    return img


def ch_anatomy(D: Data, num: int) -> tuple[list, np.ndarray]:
    stills = anatomy_frames(D)
    f, head = D.facts, f"{num} / {TOTAL}"
    steps = [
        ("duck", "Meet the Microduck",
         "Pollen Robotics' Microduck: a small biped, simulated here in MuJoCo with the BAM "
         "servo model it was trained on. First: where are its sensors and motors?"),
        ("imu", "1 IMU",
         f"An {f['imu_chip']} on the {f['imu_board']} board, riding the servo bus as device "
         f"{f['imu_id']}. It fuses gyro and accelerometer on the chip into an orientation. "
         "Arrows: its x, y, z axes."),
        ("legs", f"{len(LEGS)} leg servos",
         "Five XL330 servos per leg. Each measures its own angle and speed, and is also the "
         "motor that turns the joint. White arrows: rotation axes. IDs from the robot's bus "
         "table."),
        ("head", f"{len(HEAD)} neck and head servos, and what the policy ignores",
         f"Four servos move the neck and head. A 15th opens the mouth (ID {f['ids']['mouth']}). "
         f"The head also carries a second IMU, an 8×8 ToF depth sensor and a camera: none of "
         "them reach the walking policy."),
        ("feet", "No foot switches",
         "Nothing under the soles: the walking policy never learns whether a foot is down. In "
         "training, only the critic (which scores the policy) sees foot contacts."),
        ("all", "Everything it can feel",
         f"1 IMU and {len(JOINTS)} servo encoders: all the sensing between the world and the "
         "network. Grey: on the robot, not in the policy."),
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


def ch_imu(D: Data, num: int) -> list:
    m, f, a = D.m, D.facts, D.a
    site = m.site("imu").id
    e3 = D.e3
    text = (f"What: how fast the trunk rotates (gyro, rad/s, 3 axes) and which way is down, "
            f"as a unit vector in the trunk frame. Where: the {f['imu_chip']} under the "
            f"trunk. Standing, gravity reads ({D.grav_still[0]:+.2f}, {D.grav_still[1]:+.2f}, "
            f"{D.grav_still[2]:+.2f}).")  # fmt: skip
    gyro_scale = 0.12

    def duck(r, p):
        pts = {}

        def extra(scn, d):
            pos, R = d.site_xpos[site], d.site_xmat[site].reshape(3, 3)
            g = d.sensordata[m.sensor_adr[m.sensor("imu_ang_vel").id] :][:3]
            w = R @ g
            tip = pos + gyro_scale * w * min(1.0, 1.2 / max(np.linalg.norm(w), 1e-9))
            viz._arrow(scn, pos, tip, 0.006, theme.rgba01(theme.ACCENT_2, 1.0))
            pts["gyro"], pts["grav"] = tip, pos + viz.GRAVITY_ARROW
            pts["axes"] = hw.imu_axes(scn, d, site, 0.06)

        img = r.frame(p, viz.Overlay(imu=True, xray=True), extra=extra)
        uv = r.project(np.array([pts["grav"], pts["gyro"], *pts["axes"]]))
        items = [(uv[0, 0] - 95, uv[0, 1] - 14, "gravity", theme.ACCENT),
                 (uv[1, 0] - 70, uv[1, 1] - 24, "gyro",
                                                     theme.ACCENT_2)]  # fmt: skip
        items += [(*uv[2 + c], n, theme.FG) for c, n in enumerate("xyz")]
        return tags(img, items)

    cs = [theme.ACCENT, theme.ACCENT_2, theme.FG]

    def draw(ax, p):
        k = D.k_at(p)
        y = hw.header(ax, num, "Sensor 1: the IMU", text, 54, total=TOTAL) + 12
        lo = max(0, k - 75)
        for key, name, unit, sl, rng_, fmt in (
            ("gyro", "gyro", "rad/s", D.sl["gyro"], (-2, 2), "+6.2f"),
            ("grav", "gravity direction", "unit vector", D.sl["projected_gravity"], (-1.1, 0.3),
             "+6.3f"),
        ):  # fmt: skip
            _txt(ax, 24, y, f"{name} · {unit} · {slots(sl)}", 11, theme.MUTED)
            s = a[key][lo : k + 1]
            _spark(ax, 24, y + 10, PW - 48, 64, [s[:, 0], s[:, 1], s[:, 2]], cs, *rng_)
            for c, (n, col) in enumerate(zip("xyz", cs, strict=True)):
                _txt(ax, 24 + c * 150, y + 90, f"{n} {s[-1, c]:{fmt}}", 12, col, mono=True)
            y += 112
        dev = D.acc_dev[p]
        _txt(ax, 24, y, f"raw accelerometer direction vs gravity now: {dev:5.1f}°", 11,
             theme.FG, mono=True)  # fmt: skip
        md_, p99, mx = D.acc_dev_walk
        y = note(ax, 24, y + 22, f"Why not the raw accelerometer? It feels every push of the "
                 f"walk too: at 4–12 s its direction is off by {md_:.0f}° (median), "
                 f"{p99:.0f}° (99th pct). Fed to the policy instead (experiment E3, "
                 f"{e3['n']} seeds at {e3['vx']:g} m/s), the duck veered "
                 f"{e3['raw']['yaw_deg']:+.0f}° and tilted to {e3['raw']['max_tilt']:.0f}° "
                 f"(gravity: {e3['ref']['yaw_deg']:+.0f}°, {e3['ref']['max_tilt']:.0f}°).",
                 60, 10.5, theme.MUTED, dy=17)  # fmt: skip
        note(ax, 24, y + 8, f"Real duck: the chip's SFLP block outputs a quaternion; the "
             f"runtime rotates (0, 0, −1) into the trunk frame and takes a median of 3. Gyro "
             f"±{f['gyro_dps']} dps.", 60, 10.5, theme.FG, dy=17)  # fmt: skip
        footer(ax, [f"sim   {f['sim_grav_ref']} · {f['sim_gyro_ref']} · {f['raw_acc_ref']}",
                    f"real  {f['sflp_ref']} · {f['grav_ref']} · {f['median_ref']} · "
                    "report.py --duck micro (E3)"])  # fmt: skip

    idx = play_idx(D.run, 6.0, 9.0, SLOW)
    return split_chapter(D, idx, 5.0, SLOW, dict(distance=0.55, azimuth=120, elevation=-8),
                         duck, draw, lambda p: (D.k_at(p), round(float(D.acc_dev[p]), 1)),
                         look_z=LOOK_Z)  # fmt: skip


def ch_joints(D: Data, num: int) -> list:
    m, f, a = D.m, D.facts, D.a
    text = ("What: each servo's angle (rad) and speed (rad/s). Where: one XL330 in every joint, "
            f"{len(LEGS) // 2} per leg and {len(HEAD)} in the neck and head. The policy sees "
            "each angle as an offset from the standing pose, and each speed as is.")  # fmt: skip
    kid = m.joint(JOINTS[KNEE]).id

    def duck(r, p):
        def extra(scn, d):
            hw.joint_axes(scn, d, m, list(range(len(JOINTS))), length=0.03)
            viz._sphere(scn, d.xanchor[kid], 0.01, theme.rgba01(theme.ACCENT, 1.0))

        img = r.frame(p, viz.Overlay(joints=True, xray=True), extra=extra)
        u, v = r.project(r.d.xanchor[kid])[0]
        q = r.d.qpos[D.qadr[KNEE]]
        return callouts(img, [dict(px=(u, v), title="left knee", sub=f"angle {q:+.3f} rad")],
                        0, (130, 560), top=48, bottom=650)  # fmt: skip

    def draw(ax, p):
        k = D.k_at(p)
        y = hw.header(ax, num, "Sensor 2: joint encoders", text, 54, total=TOTAL) + 16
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
             f"{slots(D.sl['dof_vel'])} = speed", 10.5, mono=True)  # fmt: skip
        note(ax, 24, y + 24, f"Real duck: the 14 XL330s and the IMU share one Dynamixel bus at "
             f"{f['baud']:,} baud, read in one transaction. The mouth servo (ID "
             f"{f['ids']['mouth']}) is on the bus but left out of the observation.", 58, 10.5,
             theme.FG, dy=17)  # fmt: skip
        footer(ax, [f"sim   {f['sim_joint_ref']} · {f['sim_obs_ref']}",
                    f"real  {f['ids_ref']} · {f['mouth_ref']} · {f['baud_ref']}"])  # fmt: skip

    idx = play_idx(D.run, 6.0, 8.4, SLOW)
    return split_chapter(D, idx, 4.0, SLOW, dict(distance=0.55, azimuth=145, elevation=-10),
                         duck, draw, D.k_at, look_z=LOOK_Z)  # fmt: skip


def ch_feet(D: Data, num: int) -> list:
    m, f, run = D.m, D.facts, D.run
    soles = [m.geom(n).id for n in SOLES]
    force = run.extra["foot_force"]
    text = ("What the Microduck does NOT sense: its feet. There is no switch or force sensor "
            "under the soles. MuJoCo knows every contact (blue dots, orange forces), but the "
            "walking policy never gets it: it has to feel steps through the IMU and the "
            "joints.")  # fmt: skip
    idx = play_idx(run, 5.0, 7.4, SLOW)

    def duck(r, p):
        down = {g for g, fz in zip(soles, force[p], strict=True) if fz > 0}

        def extra(scn, d):
            tint_geoms(scn, down, theme.ACCENT_2)

        # x-ray: the contact points and force arrows sit under and inside the opaque feet
        return r.frame(p, viz.Overlay(contacts=True, forces=True, xray=True), extra=extra)

    def draw(ax, p):
        y = hw.header(ax, num, "Not a sensor: the feet", text, 54, total=TOTAL) + 18
        lo = max(0, p - int(2.0 / run.dt))
        fz = force[lo : p + 1]
        w = PW - 48 - 40
        n = int(2.0 / run.dt)
        for row, name in enumerate(("left sole", "right sole")):
            yy = y + 14 + row * 66
            _txt(ax, 24, yy - 18, f"{name}   MuJoCo force {fz[-1, row]:5.2f} N", 11, theme.FG,
                 mono=True)  # fmt: skip
            on = fz[:, row] > 0
            for j in np.flatnonzero(on):
                ax.add_patch(plt.Rectangle((24 + (n - len(on) + j) * w / n, yy - 6), w / n + 0.5,
                                           22, color=theme.ACCENT_2, lw=0))  # fmt: skip
            ax.add_patch(plt.Rectangle((24, yy - 6), w, 22, fc="none", ec=LINE, lw=1))
        y += 150
        _txt(ax, 24, y, "last 2 s, every 5 ms · filled = touching (in MuJoCo)", 10, theme.MUTED)
        _txt(ax, 24, y + 30, "in the observation: nothing (no slot)", 11, theme.ACCENT, mono=True)
        y = note(ax, 24, y + 58, "Training gave only the critic (the network that scores the "
                 "policy during training, then thrown away) foot contacts, forces, air time and "
                 "height: the actor that ships sees the 61 numbers only.", 58, 10.5, theme.MUTED,
                 dy=17)  # fmt: skip
        note(ax, 24, y + 10, "Real duck: no foot sensor. Its odometry guesses the stance foot "
             "from the leg kinematics: the lowest sole corner is the one on the ground.", 58,
             10.5, theme.FG, dy=17)  # fmt: skip
        footer(ax, [f"training  {f['critic_ref']} · {f['critic_contact_ref']}",
                    f"real      {f['obs_ref']} (no contact slot) · {f['odom_ref']}"])  # fmt: skip

    return split_chapter(D, idx, 5.0, SLOW, dict(distance=0.5, azimuth=130, elevation=-14),
                         duck, draw, lambda p: p, look_z=LOOK_Z)  # fmt: skip


def ch_command(D: Data, num: int) -> list:
    f, a = D.facts, D.a
    text = ("The only input that is not a sensor: 13 numbers of command. A twist (speed "
            "forward, sideways, turn rate), a head pose and a body pose. There is no gait "
            "clock: unlike Open Duck, the policy keeps its own rhythm.")  # fmt: skip

    def duck(r, p):
        return r.frame(p)

    def draw(ax, p):
        k = D.k_at(p)
        y = hw.header(ax, num, "The input that isn't a sensor", text, 54, total=TOTAL) + 14
        cmd = a["cmd"][k]
        _txt(ax, 24, y, f"command · {slots(D.sl['command'])}", 11, theme.MUTED)
        for j, (n, u) in enumerate(CMD):
            yy = y + 22 + j * 19
            hot = abs(cmd[j]) > 0
            grp = "twist" if j < 3 else ("head" if j < 7 else "body")
            _txt(ax, 24, yy, f"{grp:5s} {n:10s} {cmd[j]:+.2f} {u}", 10.5,
                 theme.ACCENT if hot else theme.FG, mono=True)  # fmt: skip
        _txt(ax, 24, y + 22 + 13 * 19 + 4, f"t = {a['t'][k]:5.2f} s", 11, theme.MUTED, mono=True)
        note(ax, 300, y + 22, f"Here a script: stand for 2 s, then walk at {viz.MICRO_VX:g} m/s. "
             "On the robot: the app or a gamepad.", 30, 10.5, theme.FG)  # fmt: skip
        note(ax, 300, y + 110, "Body x, y and yaw are always 0 on the robot (unbound in "
             "training).", 30, 10.5, theme.MUTED)  # fmt: skip
        vx0, v0 = D.slow
        note(ax, 300, y + 190, f"Why {viz.MICRO_VX:g}? At a {vx0:g} m/s command from standing, "
             f"velstand moves {v0:.4f} m/s: it does not step (experiments.py, {D.e3['n']} "
             "seeds).", 30,
             10.5, theme.MUTED)  # fmt: skip
        footer(ax, [f"sim   {f['sim_cmd_ref']}",
                    f"real  {f['cmd_doc_ref']} · {f['body_zero_ref']}"])  # fmt: skip

    idx = play_idx(D.run, 1.0, 4.2, SLOW)
    return split_chapter(D, idx, 4.0, SLOW, dict(distance=0.6, azimuth=160, elevation=-12),
                         duck, draw, D.k_at, look_z=LOOK_Z)  # fmt: skip


SOURCES = {
    "gyro": "the IMU's gyro, rad/s",
    "projected_gravity": "the IMU's orientation: down, in the trunk frame",
    "dof_pos": "the 14 servo angles minus the standing pose, rad",
    "dof_vel": "the 14 servo speeds, rad/s",
    "last_action": "the policy's own output, 1 step (20 ms) ago",
    "command": "twist 3, head pose 4, body pose 6",
}
SLICE_OVERLAY = {"gyro": "imu", "projected_gravity": "imu", "dof_pos": "joints",
                 "dof_vel": "joints", "last_action": "ghost"}  # fmt: skip


def ch_observation(D: Data, num: int) -> list:
    f, k, p = D.facts, D.kstar, D.pstar
    obs = D.a["obs"][k]
    text = (f"Every 20 ms, all of it is packed into one list of {md.OBS_DIM} numbers, always in "
            "the same order, on the robot and in the sim. This list is the network's only view "
            "of the world. Here is one real step, slot by slot.")  # fmt: skip
    names = [n for n, _ in md.OBS_SLICES]
    painter = Painter(PANEL)
    r = viz.DuckRenderer(D.run, DUCK, dict(distance=0.55, azimuth=150, elevation=-10,
                                           lookat=(*D.run.qpos[p, :2], LOOK_Z)))  # fmt: skip
    ovs = {
        None: viz.Overlay(),
        "imu": viz.Overlay(imu=True, xray=True),
        "joints": viz.Overlay(joints=True, xray=True),
        "ghost": viz.Overlay(ghost=True),
    }
    ducks = {key: speed_tag(r.frame(p, ov), None) for key, ov in ovs.items()}
    r.close()

    def draw(ax, cur):
        y = hw.header(ax, num, "Packing the observation", text, 54, total=TOTAL) + 12
        _txt(ax, 24, y, f"control step {k}, t = {D.a['t'][k]:.2f} s", 11, theme.MUTED, mono=True)
        y += 26
        i0 = 0
        for j, (name, n) in enumerate(md.OBS_SLICES):
            yy = y + j * 30
            hot, done = j == cur, j <= cur
            col = theme.ACCENT if hot else (theme.FG if done else theme.MUTED)
            _txt(ax, 24, yy, name, 10, col, mono=True)
            _txt(ax, 186, yy, f"{i0:2d}–{i0 + n - 1:<2d}", 9.5, theme.MUTED, mono=True)
            cw = min(18.0, (PW - 24 - 250) / n)
            for c in range(n):
                v = obs[i0 + c]
                if done:
                    ax.add_patch(plt.Rectangle((250 + c * cw, yy - 9), cw * 0.85, 18,
                                 color=theme.ACCENT if v >= 0 else theme.ACCENT_2,
                                 alpha=0.15 + 0.85 * min(1.0, abs(v) / 1.2), lw=0))  # fmt: skip
                else:
                    ax.add_patch(plt.Rectangle((250 + c * cw, yy - 9), cw * 0.85, 18, fc="none",
                                               ec=LINE, lw=0.8))  # fmt: skip
            i0 += n
        y += len(md.OBS_SLICES) * 30 + 6
        if cur < len(md.OBS_SLICES):
            name, n = md.OBS_SLICES[cur]
            sl = D.sl[name]
            _box(ax, 16, y, PW - 32, 150, lit=True)
            _txt(ax, 32, y + 20, f"{slots(sl)}  {name}", 12, theme.ACCENT, mono=True)
            _txt(ax, 32, y + 44, "from " + SOURCES[name], 11, theme.FG)
            vals = [f"{v:+.3f}" for v in obs[sl]]
            for li in range(0, len(vals), 7):
                _txt(ax, 32, y + 72 + li // 7 * 22, " ".join(vals[li : li + 7]), 10.5, mono=True)
        else:
            _txt(ax, 24, y + 20, f"= {md.OBS_DIM} numbers. Orange +, blue −, brighter = larger.",
                 11.5)  # fmt: skip
            note(ax, 24, y + 48, "Every slice was checked against its source in code (sensors, "
                 f"the previous action, the command) on all {len(D.a['obs'])} steps of the walk: "
                 f"equal to the last bit. Open Duck's has {od.OBS_DIM} numbers: 2 foot switches, "
                 "a gait clock, 3 past actions and the last targets.", 58, 11)  # fmt: skip
        footer(ax, [f"sim   {f['sim_obs_ref']} get_observations",
                    f"real  {f['obs_ref']} Observation::build · {f['obs_len_ref']}"])  # fmt: skip

    frames = []
    for cur in range(len(names) + 1):
        key = SLICE_OVERLAY.get(names[cur]) if cur < len(names) else None
        img = np.concatenate([ducks[key], painter.get(cur, lambda ax, c=cur: draw(ax, c))], 1)
        secs = 5.0 if cur == 0 else (3.0 if cur < len(names) else 5.0)
        frames += video.hold(img, secs, FPS)
    painter.close()
    return fade(frames)


# --- the policy chapter (duck 400 left, panel 880 right) -----------------------------------
PDUCK = (720, 400)
PPANEL = (720, 880)
POLICY_STAGES = ["input", "normalise", "h1", "h2", "h3", "out", "knee", "target"]


def policy_texts(D: Data) -> dict:
    pol, f = D.pol, D.facts
    w, lp = pol.widths, pol.layer_params
    norm = D.fw["norm"][D.kstar]
    return {
        "input": ("The input", f"The {w[0]} numbers from the last chapter, as one column. Their "
                  "scales differ: gravity z sits near −1, joint speeds swing by several rad/s."),
        "normalise": ("Normalise", "Subtract a mean, divide by a spread, both learned in "
                      "training and stored in the ONNX file: (x − mean) / std. Now most inputs "
                      f"sit near ±1 (here {np.mean(np.abs(norm) < 2):.0%} within ±2)."),
        "h1": (f"Layer 1: {w[1]} neurons", f"Each neuron: a weighted sum of all {w[0]} inputs, "
               f"plus a bias, through ELU(z) = z if z > 0, else e^z − 1, drawn on the right. "
               f"{lp[0]:,} weights and biases."),
        "h2": (f"Layer 2: {w[2]} neurons", f"The same recipe on layer 1's {w[1]} outputs. "
               f"{lp[1]:,} weights and biases, the biggest layer."),
        "h3": (f"Layer 3: {w[3]} neurons", f"Once more, on layer 2's {w[2]} outputs. "
               f"{lp[2]:,} weights and biases."),
        "out": (f"Output: {w[4]} actions", f"A last weighted sum, and that is it: no tanh, no "
                f"clip. Unlike Open Duck's network, nothing bounds the actions to (−1, 1). "
                f"{pol.n_params:,} parameters in all, {D.us['policy']:.0f} µs per step here."),
        "knee": ("Who moves the left knee?", "Layer 3 to output is a plain weighted sum, so "
                 "each unit's share of the knee action is exactly weight × activation. Bars: "
                 "the 8 largest, outlined in layer 3."),
        "target": ("Action to target: two answers", f"Sim and training: target = home + "
                   f"{f['onnx_scale']:.1f}·a (cfg and ONNX metadata). The robot: home + "
                   f"{f['robot_scale']:g}·a, then a low-pass (head {f['lowpass'][0]:g}, legs "
                   f"{f['lowpass'][1]:g}). Its config says training used that filter; the "
                   "training code at the pinned commit has none."),
        "live": ("Running", "Now at 0.125×: every 20 ms, new inputs, new activations, new "
                 "actions, from the same weights."),
    }  # fmt: skip


def ch_policy(D: Data, num: int) -> list:
    pol, fw, f = D.pol, D.fw, D.facts
    texts = policy_texts(D)
    PWW = PPANEL[1]
    painter = Painter(PPANEL)
    cols_x = {"raw": 24, "norm": 84, "h1": 150, "h2": 300, "h3": 452, "out": 560, "act": 616}
    top = 186
    n_in = pol.widths[0]

    def heat(ax, x, y, vals, shape, cell, key, lit):
        img = vals.reshape(shape)
        ax.imshow(img, cmap=CMAP, vmin=-D.scale[key], vmax=D.scale[key], interpolation="nearest",
                  extent=(x, x + shape[1] * cell[0], y + shape[0] * cell[1], y),
                  alpha=1.0 if lit else 0.3)  # fmt: skip
        ax.add_patch(plt.Rectangle((x - 2, y - 2), shape[1] * cell[0] + 4, shape[0] * cell[1] + 4,
                     fc="none", ec=theme.ACCENT if lit else LINE, lw=2 if lit else 1))  # fmt: skip

    def draw(ax, stage, k):
        title, body = texts[stage]
        live = stage == "live"
        on = (
            (lambda c: True)
            if live
            else (
                lambda c: (
                    c == stage
                    or (stage == "knee" and c in ("h3", "out", "act"))
                    or (stage == "out" and c == "act")
                    or (stage == "target" and c == "act")
                )
            )
        )
        _txt(ax, 24, 28, f"{num} / {TOTAL}", 11, theme.MUTED, mono=True)
        _txt(ax, 24, 62, "The policy, layer by layer", 24, theme.ACCENT, weight="semibold")
        _txt(ax, 24, 100, f"velstand.onnx: {' → '.join(map(str, pol.widths))}, ELU between "
             f"layers. Step {k}, t = {D.a['t'][k]:.2f} s.", 12.5)  # fmt: skip
        _txt(ax, 24, 124, "Colour: orange +, blue −, each column on a fixed scale.", 11,
             theme.MUTED)  # fmt: skip
        lab = {"raw": f"obs\n{n_in}", "norm": f"scaled\n{n_in}", "h1": f"layer 1\n{pol.widths[1]}",
               "h2": f"layer 2\n{pol.widths[2]}", "h3": f"layer 3\n{pol.widths[3]}",
               "out": f"out\n{pol.widths[4]}", "act": "= actions"}  # fmt: skip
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
        heat(ax, cols_x["raw"], top, fw["raw"][k], (n_in, 1), (22, hgt / n_in), "raw", on("raw"))
        heat(ax, cols_x["norm"], top, fw["norm"][k], (n_in, 1), (22, hgt / n_in), "norm",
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
        xo, cell = cols_x["out"], 14
        out = fw["out"][k]
        for j in range(pol.widths[-1]):
            col = CMAP(0.5 + 0.5 * np.clip(out[j] / D.scale["out"], -1, 1))
            ax.add_patch(plt.Rectangle((xo, top + j * 18), cell, 15, color=col,
                                       alpha=1.0 if on("out") else 0.3, lw=0))  # fmt: skip
        xa = cols_x["act"]
        act = fw["act"][k]
        for j in range(pol.widths[-1]):
            yy = top + j * 18 + 7
            hot = j == KNEE
            col = theme.ACCENT if hot else theme.FG
            alpha = 1.0 if on("act") else 0.3
            _txt(ax, xa, yy, SHORT[j], 9, col if on("act") else theme.MUTED, mono=True)
            x0 = xa + 150
            ax.add_patch(plt.Rectangle((x0, yy - 6), np.clip(act[j], -1.2, 1.2) * 50, 12,
                                       color=col, alpha=alpha, lw=0))  # fmt: skip
            ax.plot([x0, x0], [yy - 8, yy + 8], color=theme.MUTED, lw=0.8)
            _txt(ax, PWW - 20, yy, f"{act[j]:+.2f}", 9, col if on("act") else theme.MUTED,
                 mono=True, ha="right")  # fmt: skip
        yb = 470
        ax.plot([24, PWW - 24], [yb - 14, yb - 14], color=LINE, lw=1)
        _txt(ax, 24, yb + 10, title, 16, theme.ACCENT, weight="semibold")
        narrow = stage in ("h1", "h2", "h3", "knee", "live", "target")
        note(ax, 24, yb + 40, body, 66 if narrow else 98, 12, theme.FG, dy=20)
        if stage in ("h1", "h2", "h3"):
            z = np.linspace(-5, 5, 200)
            e = np.where(z > 0, z, np.expm1(np.minimum(z, 0)))
            xs, ys = 640 + (z + 5) / 10 * 210, yb + 110 - e * 10
            ax.plot([640, 850], [yb + 110] * 2, color=theme.MUTED, lw=0.8)
            ax.plot([745, 745], [yb + 40, yb + 150], color=theme.MUTED, lw=0.8)
            ax.plot(xs, ys, color=theme.ACCENT, lw=2)
            _txt(ax, 640, yb + 26, "ELU(z), z from −5 to 5", 9.5, theme.MUTED)
        if stage in ("knee", "live"):
            xk, bc, bh = 590, 735, 70
            vmax = np.abs(share[best]).max()
            _txt(ax, xk - 10, yb + 10, "share of the left-knee action", 9.5, theme.MUTED)
            for r_, u in enumerate(best):
                yy = yb + 32 + r_ * 15
                v = share[u]
                ax.add_patch(plt.Rectangle((bc, yy - 5), v / vmax * bh, 10,
                             color=theme.ACCENT if v > 0 else theme.ACCENT_2, lw=0))  # fmt: skip
                _txt(ax, xk - 10, yy, f"#{u:3d}", 8.5, theme.MUTED, mono=True)
                _txt(ax, PWW - 20, yy, f"{v:+.2f}", 8.5, theme.FG, mono=True, ha="right")
            ax.plot([bc, bc], [yb + 24, yb + 32 + 8 * 15 - 6], color=theme.MUTED, lw=0.8)
            _txt(ax, xk - 10, yb + 32 + 8 * 15 + 8, f"all {pol.widths[3]} + bias = action "
                 f"{act[KNEE]:+.3f}", 9, theme.ACCENT, mono=True)  # fmt: skip
        if stage == "target":
            a = act[KNEE]
            xk = 590
            rows = [("left knee action", f"{a:+.3f}", theme.FG),
                    ("sim target", f"{D.home[KNEE]:+.3f} + {f['onnx_scale']:.1f}·a = "
                     f"{D.a['tgt'][k, KNEE]:+.3f}", theme.ACCENT),
                    ("robot target", f"{D.robot[k, KNEE]:+.3f}", theme.MUTED)]  # fmt: skip
            for j, (n, s, col) in enumerate(rows):
                _txt(ax, xk, yb + 40 + j * 40, n, 9.5, theme.MUTED)
                _txt(ax, xk, yb + 58 + j * 40, s, 10, col, mono=True)
        refs = [f"numpy re-implementation = onnxruntime: max |diff| {D.onnx_diff:.1e} over "
                f"{len(D.a['obs'])} traced steps",
                f"weights: velstand.onnx initializers ({f['task']}, trained at "
                f"{f['trained_at']})"]  # fmt: skip
        if stage == "target":
            refs = [
                f"sim {f['sim_target_ref']} · train {f['train_scale_ref']} · ONNX "
                f"action_scale {f['onnx_scale']:g}",
                f"robot {f['tuning_ref']} · {f['robot_lp_ref']} · claim {f['trained_claim_ref']}",
            ]
        footer(ax, refs, chars=84)  # the policy panel is 720 px wide

    p0 = D.pstar
    r = viz.DuckRenderer(D.run, PDUCK, dict(distance=0.6, azimuth=150, elevation=-10,
                                            lookat=(*D.run.qpos[p0, :2], LOOK_Z)))  # fmt: skip
    still = speed_tag(r.frame(p0), None)
    frames = []
    for st in POLICY_STAGES:
        img = np.concatenate([still, painter.get((st, D.kstar), lambda ax, s=st: draw(
            ax, s, D.kstar))], 1)  # fmt: skip
        frames += video.hold(img, read_s(texts[st][1], 6), FPS)
    idx = play_idx(D.run, D.a["t"][D.kstar], D.a["t"][D.kstar] + 0.6, SLOWER)
    ducks: dict = {}

    def left(p):
        return memo(ducks, p, lambda: speed_tag(r.frame(p, viz.Overlay(ghost=True)), SLOWER))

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
    lim = D.flim
    text = ("Each action becomes a target angle. Inside each XL330, firmware turns the angle "
            "error into a PWM duty; the DC motor turns voltage into torque, minus back-EMF; the "
            "gears add friction. Follow the left knee, every 5 ms.")  # fmt: skip
    span = np.r_[run.ctrl[:, KNEE], run.qpos[:, D.qadr[KNEE]]]
    pad = 0.05 * np.ptp(span)
    lo_v, hi_v = span.min() - pad, span.max() + pad

    def duck(r, p):
        def extra(scn, d):
            viz._sphere(scn, d.xanchor[kid], 0.01, theme.rgba01(theme.ACCENT_2, 1.0))

        img = r.frame(p, viz.Overlay(ghost=True), extra=extra)
        u, v = r.project(r.d.xanchor[kid])[0]
        return callouts(img, [dict(px=(u, v), title="left knee",
                                   sub=f"torque {run.torque[p, KNEE]:+.3f} N·m",
                                   color=theme.ACCENT_2)], 0, (120, 540), top=48,
                        bottom=650)  # fmt: skip

    def draw(ax, p):
        k = D.k_at(p)
        y = hw.header(ax, num, "Actuators: action to torque", text, 56, total=TOTAL) + 10
        q0 = run.qpos[max(p - 1, 0), D.qadr[KNEE]]
        err = run.ctrl[p, KNEE] - q0
        lines = [
            ("target", f"home + {f['onnx_scale']:.1f}·a = {D.home[KNEE]:+.3f} "
                       f"{a['act'][k, KNEE]:+.3f} = {run.ctrl[p, KNEE]:+.3f} rad", theme.FG),
            ("duty", f"clip({D.kp_fw:g} × {D.gain_e:.5f} × {err:+.3f}) = {D.duty[p, KNEE]:+.3f}",
             theme.FG),
            ("volts", f"duty × {D.vin_eff[p]:.2f} V (pack {D.vin:g} V − sag) = "
                      f"{D.volts[p, KNEE]:+.2f} V", theme.FG),
            ("torque", f"{D.kt / D.R:.3f}·V − {D.kt ** 2 / D.R:.4f}·q̇ = "
                       f"{run.torque[p, KNEE]:+.3f} N·m", theme.ACCENT),
            ("friction", f"Coulomb {D.fric['Coulomb'][p, KNEE]:.4f} + Stribeck "
                         f"{D.fric['Stribeck'][p, KNEE]:.4f} + load {D.fric['load'][p, KNEE]:.4f}"
                         f" N·m", theme.MUTED),
        ]  # fmt: skip
        for j, (n, s, col) in enumerate(lines):
            _txt(ax, 24, y + j * 20, n, 10, theme.MUTED, mono=True)
            _txt(ax, 100, y + j * 20, s, 9.5, col, mono=True)
        y += 5 * 20 + 4
        bx, bw = 100, PW - 100 - 70
        cx = bx + bw / 2
        ax.add_patch(plt.Rectangle((bx, y - 6), bw, 12, fc="none", ec=LINE, lw=1))
        ax.add_patch(plt.Rectangle((cx, y - 6), np.clip(run.torque[p, KNEE] / lim, -1, 1) * bw / 2,
                                   12, color=theme.ACCENT, lw=0))  # fmt: skip
        _txt(ax, bx - 8, y, f"−{lim:.3f}", 9, theme.MUTED, mono=True, ha="right")
        _txt(ax, bx + bw + 6, y, f"+{lim:.3f}", 9, theme.MUTED, mono=True)
        y += 22
        lo = max(0, p - int(0.5 / run.dt))
        _txt(ax, 24, y, "last 0.5 s, every 5 ms: target (orange) vs knee angle (white), rad",
             9.5, theme.MUTED)  # fmt: skip
        _spark(
            ax,
            24,
            y + 8,
            PW - 48,
            74,
            [run.ctrl[lo : p + 1, KNEE], run.qpos[lo : p + 1, D.qadr[KNEE]]],
            [theme.ACCENT, theme.FG],
            lo_v,
            hi_v,
        )
        y += 92
        _txt(ax, 24, y, "torque, N·m (dashed: the ±limit at 7.4 V)", 9.5, theme.MUTED)
        _spark(ax, 24, y + 8, PW - 48, 48, [run.torque[lo : p + 1, KNEE]], [theme.ACCENT],
               -lim * 1.1, lim * 1.1)  # fmt: skip
        for s in (-1, 1):
            yy = y + 8 + 48 - 4 - (s * lim + lim * 1.1) / (2.2 * lim) * 40
            ax.plot([28, PW - 28], [yy, yy], color=theme.MUTED, lw=0.8, ls="--")
        y += 66
        sat = (f"at its limit {D.sat:.1%} of the time" if D.sat > 0 else
               f"peaks at {D.peak:.3f} of ±{lim:.3f} N·m")  # fmt: skip
        y = note(ax, 24, y, f"In 4–12 s the knee arrives {D.lag_steps * 20} ms late and covers "
                 f"{D.amp:.0%} of its targets' swing; its torque {sat}. Load sags the pack by "
                 f"up to {D.sag:.2f} V. Training randomised the pack over "
                 f"{f['vin_range'][0]:g}–{f['vin_range'][1]:g} V.", 64, 10, theme.MUTED,
                 dy=16)  # fmt: skip
        note(ax, 24, y + 4, f"Open Duck, for contrast: a plain MuJoCo <position> actuator, "
             f"τ = clip({D.open_kp:.2f}·(target − q), ±{D.open_flim:.2f} N·m). No voltage, no "
             "back-EMF, no friction model.", 64, 10, theme.FG, dy=16)  # fmt: skip
        footer(ax, [f"sim   {f['sim_bam_ref']} · {f['kp_fw_ref']} · bam/actuator.py "
                    "compute_control, compute_torque · bam/model.py compute_frictions",
                    f"real  {f['tuning_ref']} (gain {f['gain']}) · {f['volt_ref']}"])  # fmt: skip

    idx = play_idx(run, 6.0, 7.2, SLOWER)
    frames = split_chapter(D, idx, 6.0, SLOWER, dict(distance=0.5, azimuth=140, elevation=-12),
                           duck, draw, lambda p: p, look_z=LOOK_Z)  # fmt: skip
    return frames + backlash_part(D, num)


def backlash_part(D: Data, num: int) -> list:
    """The as_trained mode: a free ±1° hinge between each servo and its link, the encoder
    reading through it, as velstand was trained."""
    f = D.facts
    run = viz.fine_run("micro", mode="as_trained")
    bl = run.extra["backlash"][:, KNEE]
    lim = float(run.extra["backlash_range"][1])
    assert abs(np.degrees(lim) - f["backlash_deg"]) < 1e-6, (np.degrees(lim), f["backlash_deg"])
    walk = (run.t >= 4) & (run.t < 12)
    pinned = float((np.abs(bl[walk]) > 0.99 * lim).mean())
    m = run.model
    kid = m.joint(JOINTS[KNEE]).id
    w = run.df[(run.df.t >= 4) & (run.df.t < 12)]
    v = float((w.qpos_00.iloc[-1] - w.qpos_00.iloc[0]) / (w.t.iloc[-1] - w.t.iloc[0]))
    text = (f"velstand was trained ({f['task']}) with ±{f['backlash_deg']}° of gear play per "
            "servo: a free hinge between the servo and its link, the encoder reading through "
            "it. MicroduckSim's as_trained mode puts it back. Same walk, left knee:")  # fmt: skip
    idx = play_idx(run, 6.0, 7.2, SLOWER)
    r = viz.DuckRenderer(run, DUCK, dict(distance=0.5, azimuth=140, elevation=-12),
                         track=viz.linear_track(run, idx, LOOK_Z))  # fmt: skip
    painter = Painter(PANEL)

    def duck(p):
        def extra(scn, d):
            viz._sphere(scn, d.xanchor[kid], 0.01, theme.rgba01(theme.ACCENT_2, 1.0))

        img = r.frame(p, extra=extra)
        u, v_ = r.project(r.d.xanchor[kid])[0]
        return callouts(img, [dict(px=(u, v_), title="left knee play",
                                   sub=f"{np.degrees(bl[p]):+.2f}°", color=theme.ACCENT_2)],
                        0, (120, 540), top=48, bottom=650)  # fmt: skip

    def draw(ax, p):
        y = hw.header(ax, num, "Backlash: ±1° of play", text, 56, total=TOTAL) + 14
        lo = max(0, p - int(1.0 / run.dt))
        s = np.degrees(bl[lo : p + 1])
        deg = np.degrees(lim)
        _txt(ax, 24, y, "left knee play angle, last 1 s, every 5 ms (degrees)", 10, theme.MUTED)
        _spark(ax, 24, y + 10, PW - 48, 120, [s], [theme.ACCENT_2], -deg * 1.2, deg * 1.2)
        for sg in (-1, 1):
            yy = y + 10 + 120 - 4 - (sg * deg + deg * 1.2) / (2.4 * deg) * 112
            ax.plot([28, PW - 28], [yy, yy], color=theme.MUTED, lw=0.8, ls="--")
        y += 150
        _txt(ax, 24, y, f"play now {s[-1]:+.2f}°  (limits ±{deg:.0f}°, dashed)", 11.5,
             theme.ACCENT_2, mono=True)  # fmt: skip
        y = note(ax, 24, y + 30, f"In 4–12 s the knee's play sits within 1% of a limit "
                 f"{pinned:.0%} of the time, and crosses over whenever the load reverses. The "
                 f"duck still walks: {v:.3f} m/s here vs {D.speed:.3f} m/s without play.", 58,
                 10.5, theme.MUTED, dy=17)  # fmt: skip
        note(ax, 24, y + 8, "The reference mode (infer_policy.py, the rest of this video) has "
             "no backlash, and the robot's real play is whatever its gears have.", 58, 10.5,
             theme.FG, dy=17)  # fmt: skip
        footer(ax, [f"train {f['backlash_ref']} · manifest.json task_id",
                    "sim   ducks/microduck.py mode as_trained · "
                    "robot_allcollisions_backlash.xml, 70 colliding geoms (velstand)"])  # fmt: skip

    keys = [(int(idx[0]), True)] * round(5.0 * FPS) + [(int(p), False) for p in idx]
    cache: dict = {}
    frames = hstack_keys(
        keys,
        lambda key: speed_tag(memo(cache, key[0], lambda: duck(key[0])),
                              None if key[1] else SLOWER),
        lambda key: painter.get(key[0], lambda ax: draw(ax, key[0])),
    )  # fmt: skip
    r.close()
    painter.close()
    return fade(frames)


def recap_card(D: Data, num: int) -> np.ndarray:
    pol, sl, f = D.pol, D.sl, D.facts
    n = lambda name: sl[name].stop - sl[name].start  # noqa: E731
    sense = n("gyro") + n("projected_gravity") + n("dof_pos") + n("dof_vel")
    boxes = [
        ("Sense", [f"IMU: {n('gyro') + n('projected_gravity')} numbers",
                   f"{len(JOINTS)} servos: {n('dof_pos') + n('dof_vel')}", "no feet"]),
        ("Observe", [f"+ command {n('command')}", f"+ last action {n('last_action')}",
                     "no clock", f"= {md.OBS_DIM} numbers"]),
        ("Decide", ["(x − mean) / std", " → ".join(map(str, pol.widths[1:4])),
                    f"→ {pol.widths[4]}, ELU, no tanh", f"= {pol.widths[4]} actions"]),
        ("Target", [f"home + {f['onnx_scale']:.1f}·a", f"(robot: {f['robot_scale']:g}·a,",
                    "then low-pass)"]),
        ("Act", [f"{len(JOINTS)} XL330 (BAM)", f"P {D.kp_fw:g} → PWM → V", "τ = kt·V/R − EMF",
                 f"|τ| ≤ {D.flim:.3f} N·m"]),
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
            f"{sense} sensor readings in, {pol.widths[-1]} targets out, 50 times a "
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
        _txt(ax, 40, H - 40, f"Next: the same loop at real time, with the live stack. Walking at "
             f"{D.speed:.3f} m/s for a {viz.MICRO_VX:g} m/s command.", 13)  # fmt: skip

    img = p.get(0, draw)
    p.close()
    return img


def _summary(D: Data) -> str:
    return (
        f"  standing gravity {np.round(D.grav_still, 3)}; speed 4-12 s {D.speed:.4f} m/s; "
        f"left knee: lag {D.lag_steps * 20} ms, amplitude {D.amp:.2f}, torque peak "
        f"{D.peak:.3f} of ±{D.flim:.3f} N·m ({D.sat:.1%} at the limit); BAM torque law max "
        f"err {D.torque_err:.1e}; raw accel off gravity median {D.acc_dev_walk[0]:.1f} deg"
    )


HOW = hw.Story(
    "How the Microduck really works",
    "Pollen Robotics' Microduck: from its sensors, through a neural network, to its motors. "
    "Slowly.",
    CHAPTERS, Data,
    {"anatomy": ch_anatomy, "imu": ch_imu, "joints": ch_joints, "feet": ch_feet,
     "command": ch_command, "observation": ch_observation, "policy": ch_policy,
     "actuators": ch_actuators},
    recap_card, _summary,
)  # fmt: skip


# --- the live stack, real time (the recap's and the explainer's finale) ----------------------
def live_stack(run: viz.FineRun, t0: float = 8.0, t1: float = 12.0) -> list[np.ndarray]:
    """The walk at real time, the live stack diagram beside it (demo.stack_frames)."""
    import demo

    steps = np.arange(round(t0 / 0.02), round(t1 / 0.02), 2)  # 25 fps = every 2nd step
    idx = [min(4 * (k + 1) - 1, len(run.t) - 1) for k in steps]
    r = viz.DuckRenderer(run, DUCK, dict(distance=0.65, azimuth=150, elevation=-12),
                         track=viz.linear_track(run, idx, LOOK_Z))  # fmt: skip
    duck = [compose.label(r.frame(p), "Microduck · velstand.onnx · MuJoCo + BAM · real time",
                          pos="bl", size=16) for p in idx]  # fmt: skip
    r.close()
    note = (
        f"BAM {md.BAM_MODEL.upper()} {md.BAM_MOTOR.upper()}, firmware kp {md.BAM_KP_FW:g}, "
        f"{md.Config().vin:g} V · µs = this PC"
    )
    diag = demo.stack_frames(run.df, steps, duck="micro", footer=note)
    return [np.concatenate([a, b], axis=1) for a, b in zip(duck, diag, strict=True)]
