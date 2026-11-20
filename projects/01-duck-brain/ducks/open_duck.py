"""Open Duck Mini v2: headless, instrumented port of Open Duck Playground's sim inference loop.

`DUCK` (bottom) is this robot's entry in the `ducks` registry (--duck open).

Source (pinned in fetch_vendor.py, Open_Duck_Playground @ b9be205):
  playground/open_duck_mini_v2/mujoco_infer_base.py   MJInferBase  (model, sensors, addresses)
  playground/open_duck_mini_v2/mujoco_infer.py        MjInfer      (get_obs, run loop)

With the default Config, DuckSim reproduces MjInfer.run() step for step (check_parity.py
asserts identical observations, actions and qpos against the vendor class itself). The
extra knobs exist for the experiments:

  control_hz     50 by default; other rates change `decimation` (sim_dt stays 0.002)
  phase_scale    phase-clock increment per control step (1.0 = vendor; decimation/10 keeps
                 the gait clock in real time at other rates)
  accel_offset   +1.3 on accelerometer x, as mujoco_infer.py adds (training and robot: 0)
  phase_order    "sim": advance the phase, then build obs (mujoco_infer.py)
                 "real": build obs, then advance the phase (v2_rl_walk_mujoco.py)
  speed_clip     clip targets to 5.24 rad/s (sim) or not (robot: commented out)
  zero_history   zero the three last-action slices in the observation (ablation)
"""

import pickle
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial

import common  # noqa: F401  (headless GL setup; import before mujoco)
from common import scene, theme

import mujoco
import numpy as np
import onnxruntime as ort
from fetch_vendor import ONNX, POLY_PKL, REPOS, SCENE_XML, fetch

from ducks.base import Duck, StackMap, Stage

SIM_DT = 0.002
BASE_HZ = 50
DOF_VEL_SCALE = 0.05
ACTION_SCALE = 0.25
MAX_MOTOR_VELOCITY = 5.24  # rad/s

JOINTS = [
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
]  # fmt: skip

# Observation layout, in the order get_obs concatenates it (both sim and robot).
OBS_SLICES: list[tuple[str, int]] = [
    ("gyro", 3),
    ("accel", 3),
    ("command", 7),
    ("dof_pos", 14),  # q - q_default
    ("dof_vel", 14),  # qdot * 0.05
    ("last_action", 14),
    ("last_last_action", 14),
    ("last_last_last_action", 14),
    ("motor_targets", 14),
    ("contacts", 2),
    ("phase", 2),  # [cos, sin]
]
OBS_DIM = sum(n for _, n in OBS_SLICES)
STAGES = ("sense", "obs", "policy", "act", "physics")


def obs_slices() -> dict[str, slice]:
    out, i = {}, 0
    for name, n in OBS_SLICES:
        out[name] = slice(i, i + n)
        i += n
    return out


Command = Callable[[float], np.ndarray]


def const_command(vx=0.0, vy=0.0, wz=0.0) -> Command:
    c = np.array([vx, vy, wz, 0, 0, 0, 0], dtype=float)
    return lambda t: c


@dataclass
class Config:
    control_hz: float = BASE_HZ
    phase_scale: float = 1.0
    accel_offset: float = 1.3
    phase_order: str = "sim"
    speed_clip: bool = True
    zero_history: bool = False
    seed: int | None = None  # None: vendor-identical start; int: +/-0.05 base qvel jitter
    onnx: str | None = None  # another checkpoint with the same 101 -> 14 interface
    command: Command = field(default_factory=const_command)

    @property
    def decimation(self) -> int:
        d = round(1 / (self.control_hz * SIM_DT))
        if abs(d * SIM_DT * self.control_hz - 1) > 1e-9:
            raise ValueError(f"control_hz={self.control_hz} is not 500/integer")
        return d


def load_model(themed: bool = False) -> mujoco.MjModel:
    """The vendor flat-terrain scene. themed=True only recolours (no physics change)."""
    fetch(verbose=False)
    if not themed:
        return mujoco.MjModel.from_xml_path(str(SCENE_XML))
    spec = mujoco.MjSpec.from_file(str(SCENE_XML))
    to01 = lambda h: np.array(theme.rgb(h)) / 255  # noqa: E731
    for tex in spec.textures:
        if tex.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            tex.rgb1, tex.rgb2 = to01("#1B2230"), to01(theme.BG)
        else:  # the checker floor
            tex.rgb1, tex.rgb2, tex.mark = to01("#1A2029"), to01("#141920"), 1
            tex.markrgb = to01("#2A3340")
    for mat in spec.materials:
        if mat.name == "groundplane":
            mat.reflectance = 0.06
    spec.visual.headlight.ambient = [0.35] * 3
    spec.visual.headlight.diffuse = [0.45] * 3
    spec.visual.rgba.haze = [*to01(theme.BG), 1]
    spec.visual.quality.shadowsize = 4096
    spec.worldbody.add_light(
        pos=[0.6, -0.8, 1.6], dir=[-0.35, 0.45, -0.82], castshadow=True,
        diffuse=[0.55] * 3, specular=[0.1] * 3,
    )  # fmt: skip
    model = spec.compile()
    scene.apply_to_model(model)
    return model


class DuckSim:
    """MjInfer without the viewer: same init, same step order, plus a per-step record."""

    def __init__(self, cfg: Config | None = None, model: mujoco.MjModel | None = None):
        self.cfg = cfg = cfg or Config()
        self.model = model if model is not None else load_model()
        self.decimation = cfg.decimation
        self.model.opt.timestep = SIM_DT
        self.data = mujoco.MjData(self.model)
        mujoco.mj_step(self.model, self.data)  # MJInferBase does one step before reset

        m = self.model
        self.qpos_adr = np.array([m.joint(n).qposadr[0] for n in JOINTS])
        self.qvel_adr = np.array([m.joint(n).dofadr[0] for n in JOINTS])
        self.gyro_adr = m.sensor_adr[m.sensor("gyro").id]
        self.acc_adr = m.sensor_adr[m.sensor("accelerometer").id]
        self.up_adr = m.sensor_adr[m.sensor("upvector").id]
        self.foot_ids = [m.body("foot_assembly").id, m.body("foot_assembly_2").id]
        self.floor_id = m.body("floor").id

        home = m.keyframe("home")
        self.default_actuator = home.ctrl.copy()
        self.data.qpos[:] = home.qpos
        self.data.ctrl[:] = self.default_actuator
        if cfg.seed is not None:
            rng = np.random.default_rng(cfg.seed)
            self.data.qvel[:6] = rng.uniform(-0.05, 0.05, 6)

        onnx_path = str(cfg.onnx or ONNX)
        self.policy = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        self.nb_steps_in_period = _nb_steps_in_period()

        self.last_action = np.zeros(14)
        self.last_last_action = np.zeros(14)
        self.last_last_last_action = np.zeros(14)
        self.motor_targets = self.default_actuator.copy()
        self.prev_motor_targets = self.default_actuator.copy()
        self.imitation_i = 0.0
        self.imitation_phase = np.array([0.0, 0.0])
        self.counter = 0  # physics steps (vendor's `counter`)
        self.k = 0  # control steps

    # --- sensing -------------------------------------------------------------------
    def feet_contacts(self) -> np.ndarray:
        d, m = self.data, self.model
        out = []
        for foot in self.foot_ids:
            hit = False
            for i in range(d.ncon):
                b1, b2 = m.geom_bodyid[d.contact[i].geom1], m.geom_bodyid[d.contact[i].geom2]
                if {b1, b2} == {foot, self.floor_id}:
                    hit = True
                    break
            out.append(hit)
        return np.array(out, dtype=float)

    def _advance_phase(self) -> None:
        self.imitation_i += 1.0 * self.cfg.phase_scale
        self.imitation_i = self.imitation_i % self.nb_steps_in_period
        a = self.imitation_i / self.nb_steps_in_period * 2 * np.pi
        self.imitation_phase = np.array([np.cos(a), np.sin(a)])

    # --- one control step ------------------------------------------------------------
    def control(self) -> dict:
        """Phase, sense, observe, infer, act. Mirrors the `counter % decimation == 0` block."""
        cfg, d = self.cfg, self.data
        t = self.counter * SIM_DT
        command = np.asarray(cfg.command(t), dtype=float)
        tick = time.perf_counter

        if cfg.phase_order == "sim":
            self._advance_phase()
        t0 = tick()
        gyro = d.sensordata[self.gyro_adr : self.gyro_adr + 3].copy()
        accel_raw = d.sensordata[self.acc_adr : self.acc_adr + 3].copy()
        joint_pos = d.qpos[self.qpos_adr].copy()
        joint_vel = d.qvel[self.qvel_adr].copy()
        contacts = self.feet_contacts()
        t1 = tick()
        accel = accel_raw.copy()
        accel[0] += cfg.accel_offset
        hist = [self.last_action, self.last_last_action, self.last_last_last_action]
        if cfg.zero_history:
            hist = [np.zeros(14)] * 3
        obs = np.concatenate(
            [
                gyro,
                accel,
                command,
                joint_pos - self.default_actuator,
                joint_vel * DOF_VEL_SCALE,
                *hist,
                self.motor_targets,
                contacts,
                self.imitation_phase,
            ]
        )
        t2 = tick()
        action = self.policy.run(None, {"obs": obs[None].astype(np.float32)})[0][0]
        action = action.astype(np.float64)
        t3 = tick()
        self.last_last_last_action = self.last_last_action.copy()
        self.last_last_action = self.last_action.copy()
        self.last_action = action.copy()
        target = self.default_actuator + action * ACTION_SCALE
        ctrl = target
        if cfg.speed_clip:
            dv = MAX_MOTOR_VELOCITY * (SIM_DT * self.decimation)  # vendor's association
            ctrl = np.clip(target, self.prev_motor_targets - dv, self.prev_motor_targets + dv)
            self.prev_motor_targets = ctrl.copy()
        self.motor_targets = ctrl
        d.ctrl[:] = ctrl
        t4 = tick()
        if cfg.phase_order == "real":
            self._advance_phase()

        self.k += 1
        return {
            "k": self.k - 1,
            "t": t,
            "command": command,
            "gyro": gyro,
            "accel_raw": accel_raw,
            "joint_pos": joint_pos,
            "joint_vel": joint_vel,
            "contacts": contacts,
            "obs": obs,
            "action": action,
            "target": target,
            "ctrl": ctrl.copy(),
            "phase_i": self.imitation_i,
            "us": {"sense": t1 - t0, "obs": t2 - t1, "policy": t3 - t2, "act": t4 - t3},
        }

    def fallen(self) -> bool:
        """Vendor termination: IMU up-vector z < 0 (joystick._get_termination)."""
        return self.data.sensordata[self.up_adr + 2] < 0.0

    def run(
        self, seconds: float, on_physics: Callable | None = None, stop_on_fall: bool = True
    ) -> list[dict]:
        """MjInfer.run(): mj_step, counter += 1, control every `decimation` steps.

        Each record also gets the state right after its control update (qpos/qvel and the
        time spent in the following `decimation` physics steps). Stops early on a fall.
        """
        records: list[dict] = []
        n = round(seconds / SIM_DT)
        t_phys = time.perf_counter()
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)
            self.counter += 1
            if on_physics is not None:
                on_physics(self)
            if self.counter % self.decimation == 0:
                if records:
                    records[-1]["us"]["physics"] = time.perf_counter() - t_phys
                rec = self.control()
                rec["qpos"] = self.data.qpos.copy()
                rec["qvel"] = self.data.qvel.copy()
                rec["fallen"] = self.fallen()
                records.append(rec)
                t_phys = time.perf_counter()
                if rec["fallen"] and stop_on_fall:
                    break
        if records and "physics" not in records[-1]["us"]:
            records[-1]["us"]["physics"] = np.nan
        return records


def _nb_steps_in_period() -> int:
    """PolyReferenceMotion.nb_steps_in_period = int(period * fps) from the first entry."""
    with open(POLY_PKL, "rb") as f:
        data = pickle.load(f)
    first = data[next(iter(data))]
    return int(first["period"] * first["fps"])


def to_frame(records: list[dict]):
    """One row per control step, every array flattened into named columns."""
    import pandas as pd

    rows = []
    for r in records:
        row = {"k": r["k"], "t": r["t"], "phase_i": r["phase_i"], "fallen": r["fallen"]}
        for key in ("command", "gyro", "accel_raw", "contacts"):
            row.update({f"{key}_{i}": v for i, v in enumerate(r[key])})
        for key in ("joint_pos", "joint_vel", "action", "target", "ctrl"):
            row.update({f"{key}.{j}": v for j, v in zip(JOINTS, r[key], strict=True)})
        row.update({f"obs_{i:03d}": v for i, v in enumerate(r["obs"])})
        row.update({f"qpos_{i:02d}": v for i, v in enumerate(r["qpos"])})
        row.update({f"qvel_{i:02d}": v for i, v in enumerate(r["qvel"])})
        row.update({f"us_{s}": r["us"].get(s, np.nan) * 1e6 for s in STAGES})
        rows.append(row)
    return pd.DataFrame(rows)


def cols(df, prefix: str) -> np.ndarray:
    """All columns starting with prefix, as an (n_steps, n) array, in column order."""
    return df[[c for c in df.columns if c.startswith(prefix)]].to_numpy()


def home_pose() -> np.ndarray:
    """Actuator targets at action 0: the MJCF keyframe `home` (DuckSim reads the same)."""
    return load_model().keyframe("home").ctrl.copy()


# Citations are file:line at the SHAs pinned in fetch_vendor.py.
#   sim  = Open_Duck_Playground/playground/open_duck_mini_v2/
#   real = Open_Duck_Mini_Runtime/ (scripts/v2_rl_walk_mujoco.py = RLWalk, the loop on the Pi)
STAGES_MAP = (
    Stage("IMU",
          "MuJoCo gyro + accelerometer on site imu, read at the control instant",
          "mujoco_infer_base.py:239 get_gyro / :242 get_accelerometer",
          "BNO055 over I2C (NDOF, axis remap); own thread, latest sample from a queue",
          "raw_imu.py:123 imu_worker / :150 get_data", True),
    Stage("Accel offset",
          "accel x += 1.3   (training: .at[0].set() result discarded -> +0)",
          "mujoco_infer.py:74   (joystick.py:502)",
          "accel x -= x_offset, and x_offset = 0 (tare_x is commented out)",
          "raw_imu.py:139", True),
    Stage("Joints",
          "qpos / qvel of the 14 actuated joints, exact",
          "mujoco_infer.py:76-77",
          "Feetech STS3215 present pos / vel over serial, rounded to 0.001",
          "rustypot_position_hwi.py:146 / :148", True),
    Stage("Foot contacts",
          "any MuJoCo contact between foot body and floor body",
          "mujoco_infer_base.py:259 check_contact",
          "two GPIO switches (D22, D27) with pull-ups",
          "feet_contacts.py:18 get", True),
    Stage("Phase clock",
          "imitation_i += 1, then build obs; 27 steps = 0.54 s per gait cycle",
          "mujoco_infer.py:176",
          "build obs, then imitation_i += 1 + offset (duck_config)",
          "v2_rl_walk_mujoco.py:257", True),
    Stage("Observation",
          "101-D: gyro, accel, cmd, q-q0, qdot, 3 last actions, targets, contacts, phase",
          "mujoco_infer.py:67 get_obs",
          "same 101-D layout and order",
          "v2_rl_walk_mujoco.py:123 get_obs", False),
    Stage("Policy",
          "BEST_WALK_ONNX_2.onnx, onnxruntime CPU: obs[1,101] -> action[1,14]",
          "mujoco_infer.py:203 policy.infer",
          "same ONNX file on the Raspberry Pi",
          "v2_rl_walk_mujoco.py:282 policy.infer", False),
    Stage("Action -> target",
          "target = q0 + 0.25 * action  (q0 = keyframe 'home')",
          "mujoco_infer.py:212",
          "target = init_pos + 0.25 * action  (init_pos == 'home', checked)",
          "v2_rl_walk_mujoco.py:290", False),
    Stage("Clip / filter",
          "clip to +/-5.24 rad/s x 20 ms; low-pass commented out",
          "mujoco_infer.py:217",
          "clip commented out; optional low-pass on targets after 1 s; head += gamepad",
          "v2_rl_walk_mujoco.py:301 / :310", True),
    Stage("Actuate",
          "data.ctrl -> <position> actuator, kp 13.37, |tau| <= 3.23 N m",
          "mujoco_infer.py:231 (xmls/open_duck_mini_v2.xml:49)",
          "set_position_all -> servo's own PD: kp register 30 (head 8), kd 0",
          "rustypot_position_hwi.py:114 (v2_rl_walk_mujoco.py:179)", True),
    Stage("Loop timing",
          "10 x mj_step(2 ms) per control step: exactly 50 Hz in sim time",
          "mujoco_infer_base.py:15-16",
          "sleep(1/50 - took); prints a warning when a step overruns",
          "v2_rl_walk_mujoco.py:325-328", True),
)  # fmt: skip

STACK = StackMap(
    subtitle="Every arrow of the walking stack, in simulation (Open_Duck_Playground) and on the "
    "robot (Open_Duck_Mini_Runtime). Orange = the two sides differ.",
    sim_head="SIM   playground/open_duck_mini_v2/",
    real_head="REAL   Open_Duck_Mini_Runtime/",
    stages=STAGES_MAP,
    pins="Pinned: Open_Duck_Playground b9be205 · Open_Duck_Mini_Runtime 376de65 · "
    "Open_Duck_Mini b23317a (BEST_WALK_ONNX_2.onnx)",
)

DUCK = Duck(
    name="open",
    title="Open Duck Mini v2",
    joints=tuple(JOINTS),
    obs_slices=tuple(OBS_SLICES),
    control_hz=BASE_HZ,
    sim_dt=SIM_DT,
    action_scale=ACTION_SCALE,
    sensors=("gyro", "accelerometer", "14 joint encoders", "2 foot contact switches"),
    actuator="Feetech STS3215 serial-bus servos (sim: MuJoCo <position> actuators)",
    policies={"walk": ONNX},
    home_pose=home_pose,
    fetch=partial(fetch, duck="open"),
    load_model=load_model,
    make_sim=DuckSim,
    config=Config,
    stack_map=STACK,
    pins=dict(REPOS),
    to_frame=to_frame,
    stages=STAGES,
)
