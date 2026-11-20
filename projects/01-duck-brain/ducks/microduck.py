"""Pollen Robotics Microduck: headless, instrumented port of microduck_rl's CPU rehearsal loop.

`DUCK` (bottom) is this robot's entry in the `ducks` registry (--duck micro).

Source (pinned in fetch_vendor.py, microduck_rl @ 0daab16):
  scripts/infer_policy.py   load_mujoco_with_bam (BAM actuators), PolicyInference (obs, skill
                            state machine), main() (init and the 50 Hz loop)

With the default Config (mode "reference"), MicroduckSim reproduces `infer_policy.py
--new-cmd-obs` step for step: check_parity.py runs the real script (viewer, terminal and
wall clock stubbed) and asserts identical observations, actions, motor targets and qpos.

Physics: 5 ms MuJoCo steps, 4 per control step (50 Hz). Every servo is a BAM M6 model of the
XL330 (bam.mujoco.MujocoController): the firmware P loop (kp 200) sets a PWM duty, the DC motor
equation turns it into a torque, and BAM rewrites joint friction every step. `Config.max_current`
turns on BAM's firmware current limiter (off by default, as in infer_policy.py); `sim.current`
is each motor's current in the latest physics step.

Modes are presets over independent flags (any flag set explicitly in Config wins):

  reference    infer_policy.py: scene.xml (robot_groundcontact.xml, no backlash), MuJoCo's
               default Euler integrator, no command delay, target = q0 + 1.0 * action
  as_trained   the robot the policy trained on: its collision model picked per policy file
               (trained_robot: velstand.onnx and our VelStand run -> "velstand", mjlab's 70
               colliding geoms; alpha_walking.onnx and our walk run -> "walk", the Velocity
               task's 5; see scene_spec), a +/-1 deg passive backlash hinge per servo, the
               encoder (obs and firmware P loop) reading through it, implicitfast with 30/50 solver
               iterations, a BAM command delay of 3-6 physics steps resampled every step, and
               joint_vel observed one control step late. Not matched: rough terrain (flat here),
               domain randomization (vin 6.5-8.2 V, friction, masses, IMU tilt, encoder bias),
               observation noise, the 0-1 step IMU delay, and episode resets.
  as_deployed  what robotd does around the same network: action scale 0.9, first-order
               low-pass on the targets (head 0.5, legs 0.7: target = a*new + (1-a)*prev), and
               the voltage factor nominal 7.4 V / clamp(V, 6, 9.5). At the default 7.4 V pack
               the factor is exactly 1.0; set `vin` to see it work.

Skill scheduler (the PolicyInference state machine, minus printing): `events` are key presses
at a time (sit = Y, ground_pick = G, kick_left = K, kick_right = L, roulade = R); timers advance
by the control period, accumulated the way the script's wall clock would be with exact pacing.
`command(t)` is the joystick: whenever its value changes it is applied as set_vel_cmd and the
head/body sliders. Like the script, a skill ending zeroes the twist until the joystick moves.

Scenes (`Config.scene`, as infer_policy.py picks them): "default" = scene.xml, "ball" =
scene_ball.xml (kicks: the 70 mm / 15 g ball is teleported in front of the kicking foot when the
kick starts, :765-781), "rollers" = scene_rollers.xml (--roller: trunk starts 13.5 mm higher and
the passive wheel joints get frictionloss 0.003, :1348-1356 and :1380). Defaults reproduce
the script; `sit_rise_s` opts into robotd's sit cycle (rise for that long, then the gait).
"""

import copy
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import common  # noqa: F401  (headless GL setup; import before mujoco)
from common import scene as kit_scene
from common import theme

import mujoco
import numpy as np
import onnxruntime as ort
from fetch_vendor import (
    MICRO_HF_FILES,
    MICRO_HF_REPO,
    MICRO_HF_REV,
    MICRO_POLICIES,
    MICRO_REPOS,
    MICRO_RL,
    MICRO_WALK_ONNX,
    fetch,
)

from ducks.base import Duck, StackMap, Stage

SIM_DT = 0.005
DECIMATION = 4
BASE_HZ = 50
ACTION_SCALE = 1.0

XML_DIR = MICRO_RL / "src" / "mjlab_microduck" / "robot" / "microduck"

JOINTS = [
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
]  # fmt: skip
HEAD = slice(5, 9)

# infer_policy.py DEFAULT_POSE, float32 as there: obs and targets are computed in float32.
HOME = np.array([
    0.0, -0.0873, -0.4579, -0.0049, 0.4530,
    0.3491, 0.3491, 0.0, 0.0,
    0.0, 0.0873, 0.4579, 0.0049, -0.4530,
], dtype=np.float32)  # fmt: skip

OBS_SLICES: list[tuple[str, int]] = [
    ("gyro", 3),
    ("projected_gravity", 3),
    ("dof_pos", 14),  # q - HOME
    ("dof_vel", 14),
    ("last_action", 14),
    ("command", 13),  # twist (vx, vy, wz) 3 + head pose 4 + body pose (x, y, z, r, p, y) 6
]
OBS_DIM = sum(n for _, n in OBS_SLICES)
COMMAND_DIM = 13
STAGES = ("sense", "obs", "policy", "act", "physics")

# BAM M6 constants, as infer_policy.py:34-46 (which mirrors microduck_constants.py).
BAM_MOTOR, BAM_MODEL, BAM_KP_FW = "xl330", "m6", 200.0
BAM_VIN_MIN = 6.0
STIFF_SOLREF_FRICTION = (-5.0e4, -2.0e2)
STIFF_SOLIMP_FRICTION = (0.99, 0.9999, 0.001, 0.5, 2.0)
NOMINAL_V = 7.4  # robotd policy.nominal_voltage
TRUNK_Z0 = 0.125  # infer_policy.py:1380
TRUNK_Z0_ROLLER = 0.1385  # infer_policy.py:1380, "rollers add 13.5mm height"
WHEEL_FRICTIONLOSS = 0.003  # infer_policy.py:1350-1356, set on every passive_* joint
# infer_policy.py:116-118 (= microduck_ball_kick_env_cfg reset_ball_in_front_of_foot)
BALL_OFFSET_X, BALL_OFFSET_ABS_Y, BALL_RADIUS = 0.09, 0.042, 0.035
SCENES = {"default": "scene.xml", "ball": "scene_ball.xml", "rollers": "scene_rollers.xml"}
CHAINING = ("roulade",)  # manifest "chain": true

# Training's FULL_COLLISION (microduck_constants.py), applied to the all-collisions robot.
FOOT_GEOMS = ("left_foot_collision", "right_foot_collision")

# as_trained's robot, by policy: the task each was trained on (velstand: manifest.json task_id;
# alpha_walking: Pollen's walk run; ours: train_progress.MICRO_TASKS) -> the collision preset
# mjlab builds for that task (scene_spec).
TRAINED_ON = {"velstand.onnx": "velstand", "alpha_walking.onnx": "walk"}
TRAINED_RUNS = {"velstand": "velstand", "walk": "walk"}  # data/micro/training/<run>/*.onnx
TRAINED = "trained"  # MODES marker: resolved per policy by trained_robot()

assert len(JOINTS) == len(HOME) == 14
assert OBS_DIM == 61, OBS_DIM
assert abs(BASE_HZ * SIM_DT * DECIMATION - 1) < 1e-12

MODES = {
    "reference": dict(
        action_scale=1.0, lowpass=None, voltage_adapt=False, backlash=False,
        collisions="groundcontact", integrator="euler", solver_iterations=None,
        cmd_delay=(0, 0), joint_vel_lag=0,
    ),
    "as_trained": dict(
        action_scale=1.0, lowpass=None, voltage_adapt=False, backlash=True,
        collisions=TRAINED, integrator="implicitfast", solver_iterations=(30, 50),
        cmd_delay=(3, 6), joint_vel_lag=1,
    ),
    "as_deployed": dict(
        action_scale=0.9, lowpass=(0.5, 0.7), voltage_adapt=True, backlash=False,
        collisions="groundcontact", integrator="euler", solver_iterations=None,
        cmd_delay=(0, 0), joint_vel_lag=0,
    ),
}  # fmt: skip

Command = Callable[[float], np.ndarray]


def const_command(vx=0.0, vy=0.0, wz=0.0) -> Command:
    c = np.zeros(COMMAND_DIM)
    c[:3] = vx, vy, wz
    return lambda t: c


def trained_robot(onnx: str | None) -> str:
    """The collision preset (scene_spec) of the robot `onnx` was trained on: Pollen's shipped
    walk policies by file name, our retrains by their run folder. Unknown policies raise, so
    as_trained never silently runs a policy on another task's robot (set Config.collisions)."""
    p = Path(onnx) if onnx else MICRO_WALK_ONNX
    if p.name in TRAINED_ON:
        return TRAINED_ON[p.name]
    if p.parent.parent.name == "training" and p.parent.name in TRAINED_RUNS:
        return TRAINED_RUNS[p.parent.name]
    raise ValueError(f"as_trained: which robot was {p.name} trained on? set Config.collisions")


def obs_slices() -> dict[str, slice]:
    out, i = {}, 0
    for name, n in OBS_SLICES:
        out[name] = slice(i, i + n)
        i += n
    return out


@dataclass
class Config:
    mode: str = "reference"
    control_hz: float = BASE_HZ
    seed: int | None = None  # None: script-identical start; int: +/-0.05 base qvel jitter
    onnx: str | None = None  # the walking policy (default velstand.onnx)
    command: Command = field(default_factory=const_command)  # t -> 13-D joystick
    events: tuple[tuple[float, str], ...] = ()  # (t, key name), see module docstring
    skill_onnx: dict[str, str] = field(default_factory=dict)  # standing/sitstand/ground_pick/...
    ground_pick_period: float = 4.0  # manifest period_s
    behavior_s: dict[str, float] = field(
        default_factory=lambda: {"kick_left": 0.5, "kick_right": 0.5, "roulade": 1.0}
    )  # manifest durations (infer_policy.py defaults: kicks 3.0, roulade 2.0)
    switch_threshold: float = 0.05
    scene: str = "default"  # "default" | "ball" | "rollers" (see module docstring)
    # None: infer_policy (un-sitting stays on the sitstand session); seconds: robotd's
    # Sit::Rising window (control.rs:466-468), after which the gait takes over
    sit_rise_s: float | None = None
    chain: int = 0  # robotd: extra windows a chaining skill (roulade) runs, button held
    ort_threads: int | None = None  # onnxruntime intra/inter-op threads (None = its default)
    # ablations
    zero_last_action: bool = False
    raw_accelerometer: bool = False  # infer_policy --raw-accelerometer
    bam: bool = True  # False: the XML position actuators (infer_policy --no-bam)
    vin: float = 7.4  # BAM supply voltage, and the pack voltage robotd's adapt reads
    vin_drop_gain: float = 0.1
    # BAM's firmware current limiter, A per motor (VoltageControlledActuator.compute_control:
    # the PWM duty is clamped so |(V - kt*dq) / R| <= max_current, then to +/-max_pwm, so
    # past the no-load speed it can't hold). None = off, as infer_policy.py sets it.
    max_current: float | None = None
    # mode presets (None = the mode's value)
    action_scale: float | None = None
    lowpass: tuple[float, float] | None | str = "mode"  # (head, legs) alpha, None = off
    voltage_adapt: bool | None = None
    backlash: bool | None = None
    collisions: str | None = None
    integrator: str | None = None
    solver_iterations: tuple[int, int] | None | str = "mode"
    cmd_delay: tuple[int, int] | None = None  # BAM command lag range, physics steps
    joint_vel_lag: int | None = None  # control steps

    def get(self, name: str):
        """The flag's value: set explicitly, or the mode's. (lowpass / solver_iterations use
        the string "mode" as their unset marker, since None is a meaningful value there.)"""
        v = getattr(self, name)
        unset = isinstance(v, str) if name in ("lowpass", "solver_iterations") else v is None
        if not unset:
            return v
        v = MODES[self.mode][name]
        return trained_robot(self.onnx) if v == TRAINED else v

    @property
    def decimation(self) -> int:
        d = round(1 / (self.control_hz * SIM_DT))
        if abs(d * SIM_DT * self.control_hz - 1) > 1e-9:
            raise ValueError(f"control_hz={self.control_hz} is not 200/integer")
        return d


# --- model ----------------------------------------------------------------------------------
def _add_floor(spec: mujoco.MjSpec) -> None:
    """scene.xml's floor, skybox and light, for a robot file loaded on its own."""
    spec.add_texture(
        name="skybox",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.3, 0.5, 0.7],
        rgb2=[0, 0, 0],
        width=512,
        height=3072,
    )
    spec.add_texture(
        name="groundplane",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        mark=mujoco.mjtMark.mjMARK_EDGE,
        rgb1=[0.2, 0.3, 0.4],
        rgb2=[0.1, 0.2, 0.3],
        markrgb=[0.8, 0.8, 0.8],
        width=300,
        height=300,
    )
    mat = spec.add_material(name="groundplane", texuniform=True, texrepeat=[5, 5], reflectance=0.2)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "groundplane"
    spec.worldbody.add_light(
        pos=[0, 0, 3.5], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    )
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                            size=[0, 0, 0.05], material="groundplane")  # fmt: skip


def _full_collision(spec: mujoco.MjSpec) -> None:
    """microduck_constants.FULL_COLLISION as mjlab's CollisionCfg.edit_spec applies it to the
    robot entity: every *_collision geom collides (feet condim 3, priority 1, mu 1.0; the rest
    condim 1), every other robot geom is disabled. The floor is not part of the robot."""
    world = {g.name for g in spec.worldbody.geoms}
    for g in spec.geoms:
        if g.name in world:
            continue
        if g.name.endswith("_collision"):
            foot = g.name in FOOT_GEOMS
            g.contype, g.conaffinity = 1, 1
            g.condim = 3 if foot else 1
            g.priority = 1 if foot else 0
            if foot:
                g.friction[0] = 1.0
        else:
            g.contype, g.conaffinity = 0, 0


def _mjlab_collision(spec: mujoco.MjSpec) -> None:
    """FULL_COLLISION as mjlab 1.3.0's CollisionCfg.edit_spec really applies it to the walk
    robot (spec_config.py:263-300): the *_collision geoms get the settings, but of the others
    only NAMED geoms are disabled (edit_spec looks each one up by name), so the unnamed
    class="collision" meshes keep colliding. For robot_walk_backlash.xml that is the two
    soles plus the trunk's power_support and both "leg" meshes, checked against mjlab's own
    Entity build (5 robot geoms; _full_collision would leave only the soles)."""
    world = {g.name for g in spec.worldbody.geoms}
    for g in spec.geoms:
        if g.name in world:
            continue
        if g.name.endswith("_collision"):
            foot = g.name in FOOT_GEOMS
            g.contype, g.conaffinity = 1, 1
            g.condim = 3 if foot else 1
            g.priority = 1 if foot else 0
            if foot:
                g.friction[0] = 1.0
        elif g.name:
            g.contype, g.conaffinity = 0, 0


SERVO_MESH = "xl330"  # microduck_constants.SERVO_MESH_NAME


def _name_servo_geoms(spec: mujoco.MjSpec) -> None:
    """microduck_constants.name_servo_collision_geoms (the VelStand robots' spec_fn): every
    colliding XL330 housing mesh is named <body>_<k>_servo_collision, which puts it under
    FULL_COLLISION's ".*_collision" (condim 1)."""
    counts: dict[str, int] = {}
    for g in spec.geoms:
        if g.meshname != SERVO_MESH or (g.contype == 0 and g.conaffinity == 0):
            continue
        body = g.parent.name
        k = counts.get(body, 0)
        counts[body] = k + 1
        g.name = f"{body}_{k}_servo_collision"


def scene_spec(
    collisions: str = "groundcontact", backlash: bool = False, scene: str = "default"
) -> mujoco.MjSpec:
    """The vendor scene: scene.xml / scene_backlash.xml (what infer_policy.py loads), or a
    training robot with scene.xml's floor added:
      "walk"           robot_walk[_backlash].xml, collision geoms as mjlab sets them for the
                       Velocity walk task (_mjlab_collision: 5 robot geoms)
      "velstand"       robot_allcollisions[_backlash].xml as mjlab builds the VelStand robot:
                       servo housings named (_name_servo_geoms), then _mjlab_collision; 70
                       robot geoms collide (checked against mjlab's own Entity build)
      "allcollisions"  the same file with _full_collision: only the *_collision geoms (the
                       soles) collide. No task trains on it (as_trained used it before
                       trained_robot existed); kept for comparison.
    scene "ball" / "rollers" loads scene_ball.xml / scene_rollers.xml (no variants)."""
    fetch(duck="micro", verbose=False)
    if scene != "default":
        if collisions != "groundcontact" or backlash:
            raise ValueError(f"scene {scene!r} exists only as groundcontact, no backlash")
        return mujoco.MjSpec.from_file(str(XML_DIR / SCENES[scene]))
    if collisions == "groundcontact":
        return mujoco.MjSpec.from_file(str(XML_DIR / ("scene_backlash.xml" if backlash else
                                                      "scene.xml")))  # fmt: skip
    if collisions not in ("allcollisions", "walk", "velstand"):
        raise ValueError(collisions)
    robot = "allcollisions" if collisions == "velstand" else collisions
    name = f"robot_{robot}_backlash.xml" if backlash else f"robot_{robot}.xml"
    spec = mujoco.MjSpec.from_file(str(XML_DIR / name))
    if collisions == "velstand":
        _name_servo_geoms(spec)
    (_full_collision if collisions == "allcollisions" else _mjlab_collision)(spec)
    _add_floor(spec)
    return spec


def bam_convert(spec: mujoco.MjSpec, vin: float) -> list[str]:
    """infer_policy.load_mujoco_with_bam's spec edits, verbatim: every non-passive actuator
    becomes a torque motor bounded by vin * kt / R; its joint's damping and frictionloss are
    zeroed (BAM writes them every step) and its friction constraint stiffened."""
    from bam.model import load_model as bam_load

    m = bam_load(motor_name=BAM_MOTOR, model=BAM_MODEL)
    force_limit = vin * m.kt.value / m.R.value
    names = []
    for act in spec.actuators:
        tgt = act.target
        tgt_name = tgt.name if hasattr(tgt, "name") else str(tgt)
        if tgt_name.startswith("passive_"):
            continue
        act.set_to_motor()
        act.forcelimited = True
        act.forcerange = (-force_limit, force_limit)
        act.ctrllimited = False
        act.gear = [1.0, 0, 0, 0, 0, 0]
        names.append(act.name)
        for joint in spec.joints:
            if joint.name == tgt_name:
                joint.damping = np.zeros((3, 1))
                joint.frictionloss = 0.0
                joint.solref_friction = STIFF_SOLREF_FRICTION
                joint.solimp_friction = STIFF_SOLIMP_FRICTION
                break
    return names


def _theme(spec: mujoco.MjSpec) -> None:
    """Colour-only edits (the floor and sky in the series palette, one shadow light)."""
    to01 = lambda h: np.array(theme.rgb(h)) / 255  # noqa: E731
    for tex in spec.textures:
        if tex.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            tex.rgb1, tex.rgb2 = to01("#1B2230"), to01(theme.BG)
        elif tex.name == "groundplane":
            tex.rgb1, tex.rgb2, tex.mark = to01("#1A2029"), to01("#141920"), 1
            tex.markrgb = to01("#2A3340")
    for mat in spec.materials:
        if mat.name == "groundplane":
            mat.reflectance = 0.06
    for g in spec.geoms:
        if g.name == "ball_geom":
            g.rgba = theme.rgba01(theme.ACCENT)
    spec.visual.headlight.ambient = [0.35] * 3
    spec.visual.headlight.diffuse = [0.45] * 3
    spec.visual.rgba.haze = [*to01(theme.BG), 1]
    spec.visual.quality.shadowsize = 4096
    spec.worldbody.add_light(
        pos=[0.3, -0.4, 0.8], dir=[-0.35, 0.45, -0.82], castshadow=True,
        diffuse=[0.55] * 3, specular=[0.1] * 3,
    )  # fmt: skip


def load_model(
    themed: bool = False,
    *,
    collisions: str = "groundcontact",
    backlash: bool = False,
    bam: bool = True,
    vin: float = 7.4,
    scene: str = "default",
) -> mujoco.MjModel:
    """The vendor scene, BAM-converted as infer_policy.py does, timestep 5 ms.

    themed=True only recolours (check_parity.py asserts identical physics). The model is a
    template: MicroduckSim copies it, because BAM rewrites joint friction in place."""
    spec = scene_spec(collisions, backlash, scene)
    if themed:
        _theme(spec)
    if bam:
        bam_convert(spec, vin)
    model = spec.compile()
    model.opt.timestep = SIM_DT
    if themed:
        kit_scene.apply_to_model(model)
    return model


# --- the BAM controller with the encoder through backlash --------------------------------------
def _controller_class():
    from bam.mujoco import MujocoController

    class EncoderController(MujocoController):
        """MujocoController whose firmware P loop reads the encoder THROUGH the backlash hinge
        (microduck_rl BacklashEncoderBamActuator: pos = qpos[servo] + qpos[backlash]; velocity
        stays motor-side). BAM's control law only sees (q_target - q), so shifting the target
        by -qpos[backlash] is the same feedback (up to float rounding). Without backlash
        joints this is the stock controller, untouched."""

        backlash_qpos: np.ndarray | None = None

        def update(self):
            if self.backlash_qpos is None:
                return super().update()
            q_target = self.q_target
            self.q_target = q_target - self.mujoco_data.qpos[self.backlash_qpos]
            try:
                super().update()
            finally:
                self.q_target = q_target

    return EncoderController


# --- the sim ---------------------------------------------------------------------------------
def _quat_rotate_inverse(quat, vec):
    """infer_policy.PolicyInference.quat_rotate_inverse (float32 in, float32 out)."""
    w = quat[0]
    xyz = quat[1:4]
    t = np.cross(xyz, vec) * 2
    return vec - w * t + np.cross(xyz, t)


class MicroduckSim:
    """infer_policy.py without the viewer: same init, same step order, plus a per-step record."""

    def __init__(self, cfg: Config | None = None, model: mujoco.MjModel | None = None):
        self.cfg = cfg = cfg or Config()
        g = cfg.get
        self.decimation = cfg.decimation
        self.control_dt = self.decimation * SIM_DT
        backlash = g("backlash")
        if model is None:
            model = load_model(collisions=g("collisions"), backlash=backlash, bam=cfg.bam,
                               vin=cfg.vin, scene=cfg.scene)  # fmt: skip
        is_bam = model.actuator_biastype[0] == mujoco.mjtBias.mjBIAS_NONE
        if is_bam != cfg.bam:
            raise ValueError(f"model built with bam={is_bam}, Config.bam={cfg.bam}")
        # A private copy: BAM rewrites dof_frictionloss / dof_damping every step.
        self.model = m = copy.deepcopy(model)
        m.opt.timestep = SIM_DT
        if g("integrator") == "implicitfast":
            m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        if g("solver_iterations") is not None:
            m.opt.iterations, m.opt.ls_iterations = g("solver_iterations")
        self.roller = cfg.scene == "rollers"
        self.wheel_qvel = np.array([m.jnt_dofadr[j] for j in range(m.njnt)
                                    if m.joint(j).name.endswith("_wheel")], dtype=int)  # fmt: skip
        if self.roller:  # infer_policy.py:1350-1356 (after BAM's load, on the model)
            for j in range(m.njnt):
                if m.joint(j).name.startswith("passive_"):
                    m.dof_frictionloss[m.jnt_dofadr[j]] = WHEEL_FRICTIONLOSS
        self.data = d = mujoco.MjData(m)

        self.bam_ctrl = None
        self.current: np.ndarray | None = None  # A per motor, latest physics step (BAM)
        if cfg.bam:
            from bam.model import load_model as bam_load

            bam_model = bam_load(motor_name=BAM_MOTOR, model=BAM_MODEL)  # fresh per sim
            bam_model.actuator.kp = BAM_KP_FW
            bam_model.actuator.vin = cfg.vin
            bam_model.actuator.max_current = cfg.max_current
            names = [m.actuator(i).name for i in range(m.nu)]
            self.bam_ctrl = _controller_class()(
                bam_model, names, m, d, vin_drop_gain=cfg.vin_drop_gain or None,
                vin_min=BAM_VIN_MIN,
            )  # fmt: skip

        trnid = m.actuator_trnid[:, 0]
        self.qpos_idx = [int(m.jnt_qposadr[j]) for j in trnid]
        self.qvel_idx = [int(m.jnt_dofadr[j]) for j in trnid]
        assert [m.joint(j).name for j in trnid] == JOINTS
        self.bl_qpos = self.bl_qvel = None
        if backlash:
            bl = [m.joint(f"passive_{n}_backlash").id for n in JOINTS]
            self.bl_qpos = np.array([m.jnt_qposadr[j] for j in bl])
            self.bl_qvel = np.array([m.jnt_dofadr[j] for j in bl])
            if self.bam_ctrl is not None:
                self.bam_ctrl.backlash_qpos = self.bl_qpos
        self.gyro_adr = m.sensor_adr[m.sensor("imu_ang_vel").id]
        self.acc_adr = m.sensor_adr[m.sensor("imu_accel").id]
        self.trunk_id = m.body("trunk_base").id
        fj = m.joint("trunk_base_freejoint")
        self.base_q, self.base_v = int(fj.qposadr[0]), int(fj.dofadr[0])
        names = {m.geom(i).name for i in range(m.ngeom)}
        self.foot_geoms = [m.geom(n).id for n in FOOT_GEOMS if n in names]  # none on rollers
        self.floor_geom = m.geom("floor").id
        self.ball_q = self.ball_v = None
        if "ball_geom" in names:
            bj = m.joint("ball_free")
            self.ball_q, self.ball_v = int(bj.qposadr[0]), int(bj.dofadr[0])

        # policies (the vendor uses default providers; on this CPU-only build that is CPU)
        opts = None
        if cfg.ort_threads is not None:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = opts.inter_op_num_threads = cfg.ort_threads
        sess = lambda p: ort.InferenceSession(str(p), sess_options=opts)  # noqa: E731
        self.sessions = {"walking": sess(cfg.onnx or MICRO_WALK_ONNX)}
        for name, path in cfg.skill_onnx.items():
            self.sessions[name] = sess(path)
        self.skills = Skills(self, cfg)

        self.default_pose = HOME[: m.nu]
        self.last_action = np.zeros(m.nu, dtype=np.float32)
        self.prev_targets: np.ndarray | None = None  # robotd low-pass memory
        self.prev_joint_vel: np.ndarray | None = None
        self.rng = np.random.default_rng(0 if cfg.seed is None else cfg.seed)  # cmd delay
        lo, hi = g("cmd_delay")
        self.delay = (lo, hi) if hi > 0 else None
        self.delay_hist: list[np.ndarray] = []
        self.q_cmd = None  # the undelayed firmware target

        # init, infer_policy.py:1346 and :1376-1387
        self.skills.joystick(0.0)
        q = d.qpos
        q[self.base_q : self.base_q + 3] = 0.0, 0.0, TRUNK_Z0_ROLLER if self.roller else TRUNK_Z0
        q[self.base_q + 3 : self.base_q + 7] = [1, 0, 0, 0]
        for i, idx in enumerate(self.qpos_idx):
            q[idx] = self.default_pose[i]
        if cfg.seed is not None:
            d.qvel[self.base_v : self.base_v + 6] = self.rng.uniform(-0.05, 0.05, 6)
        if self.bam_ctrl is not None:
            self.bam_ctrl.reset(d.qpos)
        self._set_targets(self.default_pose)
        mujoco.mj_forward(m, d)

        self.counter = 0  # physics steps
        self.k = 0  # control steps
        self.clock = 0.0  # the script's wall clock under exact pacing
        self.events = sorted((round(t / self.control_dt), key) for t, key in cfg.events)

    # --- sensing -------------------------------------------------------------------------------
    def joint_pos(self) -> np.ndarray:
        q = self.data.qpos[self.qpos_idx].copy()
        if self.bl_qpos is not None:
            q = q + self.data.qpos[self.bl_qpos]  # the encoder sits past the gear play
        return q

    def joint_vel(self) -> np.ndarray:
        v = self.data.qvel[self.qvel_idx].copy()
        if self.bl_qvel is not None:
            v = v + self.data.qvel[self.bl_qvel]
        return v

    def projected_gravity(self) -> np.ndarray:
        quat = self.data.xquat[self.trunk_id].copy().astype(np.float32)
        return _quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0], dtype=np.float32))

    def raw_accelerometer(self) -> np.ndarray:
        a = self.data.sensordata[self.acc_adr : self.acc_adr + 3].copy().astype(np.float32)
        neg = -a
        mag = np.linalg.norm(neg)
        return neg / mag if mag > 0.1 else self.projected_gravity()

    def tilt(self) -> float:
        """Angle between the trunk's up axis and world up, degrees (float64)."""
        z = self.data.xmat[self.trunk_id][8]
        return float(np.degrees(np.arccos(np.clip(z, -1, 1))))

    def fallen(self) -> bool:
        """Projected gravity z > 0: the trunk tipped past horizontal (Open Duck's test,
        up-vector z < 0, in the Microduck's terms). mjlab's fell_over is tilt > 70 deg; the
        record keeps `tilt` so either can be read off."""
        return self.data.xmat[self.trunk_id][8] < 0.0

    def place_ball(self, foot: str) -> None:
        """PolicyInference._place_ball: the ball, at rest, BALL_OFFSET_X ahead of the trunk
        and BALL_OFFSET_ABS_Y towards the kicking foot, in the trunk's yaw frame."""
        if self.ball_q is None:
            return
        q = self.data.qpos
        x, y = float(q[self.base_q]), float(q[self.base_q + 1])
        qw, qx, qy, qz = q[self.base_q + 3 : self.base_q + 7]
        yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        off_y = -BALL_OFFSET_ABS_Y if foot == "right" else BALL_OFFSET_ABS_Y
        bx = x + np.cos(yaw) * BALL_OFFSET_X - np.sin(yaw) * off_y
        by = y + np.sin(yaw) * BALL_OFFSET_X + np.cos(yaw) * off_y
        q[self.ball_q : self.ball_q + 7] = [bx, by, BALL_RADIUS, 1, 0, 0, 0]
        self.data.qvel[self.ball_v : self.ball_v + 6] = 0.0

    def feet_contacts(self) -> np.ndarray:
        d = self.data
        out = np.zeros(2)
        for i in range(d.ncon):
            pair = {d.contact[i].geom1, d.contact[i].geom2}
            for j, foot in enumerate(self.foot_geoms):
                if pair == {foot, self.floor_geom}:
                    out[j] = 1.0
        return out

    # --- acting --------------------------------------------------------------------------------
    def _set_targets(self, targets: np.ndarray) -> None:
        """PolicyInference.set_position_targets."""
        if self.bam_ctrl is not None:
            if self.delay is None:
                self.bam_ctrl.q_target[:] = targets
            else:
                self.q_cmd = np.asarray(targets, dtype=np.float64).copy()
        else:
            self.data.ctrl[:] = targets

    def _physics_step(self, on_physics) -> None:
        if self.bam_ctrl is not None:
            if self.delay is not None:  # mjlab DelayBuffer: append, resample lag, read
                self.delay_hist.append(self.q_cmd.copy())
                lag = int(self.rng.integers(self.delay[0], self.delay[1] + 1))
                lag = min(lag, len(self.delay_hist) - 1)
                self.bam_ctrl.q_target[:] = self.delay_hist[-1 - lag]
                del self.delay_hist[: -(self.delay[1] + 1)]
            self.bam_ctrl.update()
            # the DC motor's current: BAM's torque is kt * (V - kt*dq) / R (compute_torque)
            self.current = self.data.ctrl / self.bam_ctrl.model.kt.value
        mujoco.mj_step(self.model, self.data)
        self.counter += 1
        if on_physics is not None:
            on_physics(self)

    def control(self) -> dict:
        """One loop iteration of infer_policy.main, up to (not including) the physics steps."""
        cfg, d = self.cfg, self.data
        t = self.k * self.control_dt
        tick = time.perf_counter
        # keys and joystick (infer_policy.py:1665), then the skill timers (:1676-1680)
        if self.k > 0:
            prev, self.clock = self.clock, self.clock + self.control_dt
            dt = self.clock - prev
        else:
            dt = 0.0
        while self.events and self.events[0][0] <= self.k:
            self.skills.key(self.events.pop(0)[1])
        self.skills.joystick(t)
        self.skills.tick(dt)
        # the state the observation is built from (after a kick's ball placement)
        state = {
            "qpos": d.qpos.copy(),
            "qvel": d.qvel.copy(),
            "fallen": self.fallen(),
            "tilt": self.tilt(),
            "contacts": self.feet_contacts(),
            "wheel_vel": d.qvel[self.wheel_qvel].copy(),
        }

        t0 = tick()
        gyro = d.sensordata[self.gyro_adr : self.gyro_adr + 3].copy().astype(np.float32)
        grav = self.raw_accelerometer() if cfg.raw_accelerometer else self.projected_gravity()
        q = self.joint_pos()
        jpos = q.astype(np.float32) - self.default_pose
        jvel = self.joint_vel().astype(np.float32)
        if self.cfg.get("joint_vel_lag"):
            jvel, self.prev_joint_vel = (
                (self.prev_joint_vel if self.prev_joint_vel is not None else jvel),
                jvel,
            )
        t1 = tick()
        last = np.zeros_like(self.last_action) if cfg.zero_last_action else self.last_action
        command = self.skills.command.copy()
        obs = np.concatenate([gyro, grav, jpos, jvel, last, command]).astype(np.float32)
        t2 = tick()
        sess = self.skills.session
        out = sess.run([sess.get_outputs()[0].name], {sess.get_inputs()[0].name: obs[None]})
        action = out[0].squeeze(0).astype(np.float32)
        self.last_action = action.copy()
        t3 = tick()
        scale = cfg.get("action_scale")
        if cfg.get("voltage_adapt"):
            scale = scale * (NOMINAL_V / min(max(cfg.vin, 6.0), 9.5))
        target = self.default_pose + action * scale
        ctrl = target
        lp = cfg.get("lowpass")
        if lp is not None:  # robotd control.rs:724-739, from the second tick on
            ctrl = target.astype(np.float64)
            if self.prev_targets is not None:
                a = np.full(len(ctrl), lp[1])
                a[HEAD] = lp[0]
                ctrl = a * ctrl + (1 - a) * self.prev_targets
            self.prev_targets = ctrl.copy()
        self._set_targets(ctrl)
        t4 = tick()

        self.k += 1
        return {
            "k": self.k - 1,
            "t": t,
            "policy": self.skills.current_policy,
            "command": command.astype(np.float64),
            "gyro": gyro.astype(np.float64),
            "gravity": grav.astype(np.float64),
            "joint_pos": q,
            "joint_vel": self.joint_vel(),
            "obs": obs,
            "action": action,
            "target": np.asarray(target, dtype=np.float64),
            "ctrl": np.asarray(ctrl, dtype=np.float64).copy(),
            "us": {"sense": t1 - t0, "obs": t2 - t1, "policy": t3 - t2, "act": t4 - t3},
            **state,
        }

    def run(
        self, seconds: float, on_physics: Callable | None = None, stop_on_fall: bool = True
    ) -> list[dict]:
        """The control loop: control step, then `decimation` x (BAM update, mj_step).

        Each record holds the state the observation was built from (qpos/qvel, fallen, tilt,
        foot contacts), what the policy did with it, and the time spent in the physics steps
        that followed. Stops early on a fall."""
        records: list[dict] = []
        n = round(seconds / self.control_dt)
        for _ in range(n):
            rec = self.control()
            t_phys = time.perf_counter()
            peak = np.zeros(self.model.nu)
            for _ in range(self.decimation):
                self._physics_step(on_physics)
                if self.current is not None:
                    peak = np.maximum(peak, np.abs(self.current))
            rec["us"]["physics"] = time.perf_counter() - t_phys
            rec["torque"] = self.data.ctrl.copy() if self.bam_ctrl is not None else np.nan
            # max |motor current| over this control step's physics steps, A (not in to_frame)
            rec["current_peak"] = peak if self.bam_ctrl is not None else np.nan
            records.append(rec)
            if rec["fallen"] and stop_on_fall:
                break
        return records


class Skills:
    """PolicyInference's session/command state machine (new_cmd_obs only, no slope mode),
    ported line for line so that skill switches land on the same tick. Two robotd options on
    top, off by default: Config.sit_rise_s (the gait takes over after the rise) and
    Config.chain (a roulade's window repeats while the button is held)."""

    def __init__(self, sim: MicroduckSim, cfg: Config):
        self.sim, self.cfg = sim, cfg
        s = sim.sessions
        self.walking, self.standing = s.get("walking"), s.get("standing")
        self.sit_session = s.get("sitstand")
        self.ground_pick_session = s.get("ground_pick")
        self.behavior_sessions = {k: s[k] for k in ("kick_left", "kick_right", "roulade")
                                  if k in s}  # fmt: skip
        self.current_policy, self.session = "walking", self.walking
        self.vel_cmd = np.zeros(3, dtype=np.float32)
        self.head_offset = np.zeros(4, dtype=np.float32)
        self.body_cmd = np.zeros(6, dtype=np.float32)
        self.command = np.zeros(13, dtype=np.float32)
        self.sit_mode = False
        self.sit_rise_left: float | None = None  # robotd Sit::Rising countdown
        self.ground_pick_mode, self.ground_pick_phase = False, 0.0
        self.behavior_mode, self.behavior_time_left = None, 0.0
        self.chains_left = 0
        self._last_joystick: np.ndarray | None = None

    # joystick = cfg.command; applied when it changes, like a key press
    def joystick(self, t: float) -> None:
        c = np.asarray(self.cfg.command(t), dtype=np.float64)
        if self._last_joystick is not None and np.array_equal(c, self._last_joystick):
            return
        first = self._last_joystick is None
        self._last_joystick = c.copy()
        self.head_offset = c[3:7].astype(np.float32)
        self.body_cmd = c[7:13].astype(np.float32)
        if first or not np.array_equal(c[:3], self._prev_twist):
            self.set_vel_cmd(*c[:3])
        else:
            self._update_command()
        self._prev_twist = c[:3].copy()

    def key(self, name: str) -> None:
        if name == "sit":
            self.toggle_sit()
        elif name == "ground_pick":
            self.trigger_ground_pick()
        elif name in ("kick_left", "kick_right", "roulade"):
            self.trigger_behavior(name)
        else:
            raise ValueError(f"unknown key {name!r}")

    def tick(self, dt: float) -> None:
        self.update_ground_pick_phase(dt)
        self.update_behavior(dt)
        self.update_sit_rise(dt)

    # --- PolicyInference, infer_policy.py:461-846 ---------------------------------------------
    def _update_command(self):
        if self.behavior_mode is not None:
            self.command = np.zeros(13, dtype=np.float32)
            return
        cmd = np.zeros(13, dtype=np.float32)
        if self.current_policy == "walking":
            cmd[0:3] = self.vel_cmd
        elif self.current_policy == "sit":
            cmd[0] = 1.0 if self.sit_mode else 0.0
        cmd[3:7] = self.head_offset
        cmd[7:13] = self.body_cmd
        self.command = cmd

    def _update_policy_session(self):
        if not (self.walking and self.standing):
            return
        if self.ground_pick_mode or self.sit_mode or self.behavior_mode is not None:
            return
        magnitude = float(np.linalg.norm(self.vel_cmd))
        new = "standing" if magnitude <= self.cfg.switch_threshold else "walking"
        if new != self.current_policy:
            self.current_policy = new
            self.session = self.standing if new == "standing" else self.walking
            self._update_command()

    def set_vel_cmd(self, vx=0.0, vy=0.0, wz=0.0):
        self.vel_cmd = np.array([vx, vy, wz], dtype=np.float32)
        self._update_policy_session()
        self._update_command()

    def _back_to_gait(self):
        self.vel_cmd = np.zeros(3, dtype=np.float32)
        if self.walking:
            self.current_policy, self.session = "walking", self.walking
        elif self.standing:
            self.current_policy, self.session = "standing", self.standing
        else:
            self.current_policy, self.session = "sit", self.sit_session
        self._update_command()

    def trigger_ground_pick(self):
        if (self.ground_pick_session is None or self.ground_pick_mode or self.sit_mode
                or self.behavior_mode is not None):  # fmt: skip
            return
        self.ground_pick_mode, self.ground_pick_phase = True, 0.0
        self.session, self.current_policy = self.ground_pick_session, "ground_pick"

    def update_ground_pick_phase(self, dt: float):
        if not self.ground_pick_mode:
            return
        new_phase = self.ground_pick_phase + dt / self.cfg.ground_pick_period
        if new_phase >= 0.7:  # manifest end_phase
            self.ground_pick_mode = False
            self._back_to_gait()
            return
        self.ground_pick_phase = new_phase
        self.command[0] = np.cos(2 * np.pi * self.ground_pick_phase)
        self.command[1] = np.sin(2 * np.pi * self.ground_pick_phase)
        self.command[2] = 0.0

    def trigger_behavior(self, name):
        session = self.behavior_sessions.get(name)
        if (session is None or self.behavior_mode is not None or self.ground_pick_mode
                or self.sit_mode):  # fmt: skip
            return
        if name in ("kick_left", "kick_right"):
            self.sim.place_ball(name.split("_")[1])
        self.behavior_mode, self.behavior_time_left = name, self.cfg.behavior_s[name]
        self.chains_left = self.cfg.chain
        self.vel_cmd = np.zeros(3, dtype=np.float32)
        self.current_policy, self.session = name, session
        self._update_command()

    def update_behavior(self, dt: float):
        if self.behavior_mode is None:
            return
        self.behavior_time_left -= dt
        if self.behavior_time_left <= 0.0:
            if self.behavior_mode in CHAINING and self.chains_left > 0:
                # robotd control.rs:562-576: the button still held at the window's end starts
                # another window of the same network (its recurrent state reset: none here)
                self.chains_left -= 1
                self.behavior_time_left = self.cfg.behavior_s[self.behavior_mode]
                return
            self.behavior_mode = None
            self._back_to_gait()

    def toggle_sit(self):
        if self.sit_session is None or self.ground_pick_mode or self.behavior_mode is not None:
            return
        if self.sit_rise_left is not None:
            return  # robotd refuses mid-rise ("already standing up")
        self.sit_mode = not self.sit_mode
        if self.sit_mode:
            self.vel_cmd = np.zeros(3, dtype=np.float32)
            self.current_policy, self.session = "sit", self.sit_session
        elif self.cfg.sit_rise_s is not None:
            self.sit_rise_left = self.cfg.sit_rise_s
        # sitstand: un-sitting keeps the sitstand session, posture flag 0 (it stands up itself)
        self._update_command()

    def update_sit_rise(self, dt: float):
        """robotd only: after `sit_rise_s` of posture flag 0, hand back to the gait."""
        if self.sit_rise_left is None:
            return
        self.sit_rise_left -= dt
        if self.sit_rise_left <= 0.0:
            self.sit_rise_left = None
            self._back_to_gait()


# --- records -> DataFrame ---------------------------------------------------------------------
def to_frame(records: list[dict]):
    """One row per control step, every array flattened into named columns."""
    import pandas as pd

    rows = []
    for r in records:
        row = {"k": r["k"], "t": r["t"], "policy": r["policy"], "fallen": r["fallen"],
               "tilt": r["tilt"]}  # fmt: skip
        for key in ("command", "gyro", "gravity", "contacts"):
            row.update({f"{key}_{i}": v for i, v in enumerate(r[key])})
        for key in ("joint_pos", "joint_vel", "action", "target", "ctrl", "torque"):
            row.update({f"{key}.{j}": v for j, v in zip(JOINTS, np.broadcast_to(r[key], 14),
                                                         strict=True)})  # fmt: skip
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
    return HOME.astype(np.float64)


# --- the stack map --------------------------------------------------------------------------
# Citations are file:line at the SHAs pinned in fetch_vendor.py.
#   sim  = microduck_rl/ (scripts/infer_policy.py = the CPU rehearsal; src/ = training)
#   real = microduck/ (Rust: duck-control = sensors/obs/safety, robotd = the 50 Hz daemon)
STAGES_MAP = (
    Stage("IMU",
          "gyro on site imu; gravity = (0,0,-1) rotated into the trunk frame, exact",
          "infer_policy.py:642 / :636",
          "LSM6DSV16X on the servo bus: on-chip SFLP quaternion; median of 3 samples",
          "duck-control/src/imu.rs:151 / :154-155", True),
    Stage("Joints",
          "qpos / qvel of the 14 servo joints, exact",
          "infer_policy.py:647-654",
          "14 of 15 XL330 encoders (the mouth is skipped); no foot switches",
          "duck-control/src/obs.rs:199-202", True),
    Stage("Backlash",
          "none here; training: +/-1 deg hinge per servo, encoder reads through it",
          "scene.xml:2 (tasks/backlash.py:1-23)",
          "the real gear play; the encoder sits on its output side",
          "(physical)", True),
    Stage("Command",
          "13-D: twist 3, head 4, body x y z roll pitch yaw 6; keyboard",
          "infer_policy.py:474-494",
          "same 13 slots; body x, y, yaw always 0",
          "duck-control/src/obs.rs:210-227", False),
    Stage("Observation",
          "61-D float32: gyro, gravity, q-q0, qdot, last action, command",
          "infer_policy.py:656 get_observations",
          "same 61-D layout and order",
          "duck-control/src/obs.rs:174 build", False),
    Stage("Policy",
          "velstand.onnx, onnxruntime CPU: obs[1,61] -> action[1,14]",
          "infer_policy.py:857 infer",
          "same ONNX file, ONNX Runtime on the board",
          "robotd/src/control.rs:664", False),
    Stage("Action -> target",
          "target = q0 + 1.0 * action",
          "infer_policy.py:875",
          "q0 + 0.9 * action, x 7.4 V / battery (voltage_adapt on)",
          "robotd/src/control.rs:721, main.rs:4285", True),
    Stage("Filter",
          "none (no action filter in the training cfgs either)",
          "infer_policy.py:883",
          "low-pass: head 0.5, legs 0.7 (its comment says training uses them)",
          "robotd/src/control.rs:724-737", True),
    Stage("Actuate",
          "BAM M6 XL330: firmware P (kp 200) -> PWM -> DC motor torque + friction",
          "infer_policy.py:1776 (:59-105)",
          "XL330 position mode, gain 200, over the Dynamixel bus",
          "robotd/src/control.rs:76", True),
    Stage("Fall",
          "no test here; training: tilt > 70 deg ends the episode (velstand: early only)",
          "microduck_velstand_env_cfg.py:880-891",
          "gravity z > -0.5 for 200 ms -> limp",
          "duck-control/src/safety.rs:72-73 / :310", True),
    Stage("Loop timing",
          "4 x mj_step(5 ms) per step; skill timers run on wall-clock dt",
          "infer_policy.py:1770-1777 / :1676-1680",
          "tokio interval 20 ms, late ticks skipped",
          "robotd/src/main.rs:2520-2535", True),
)  # fmt: skip

STACK = StackMap(
    subtitle="Every arrow of the walking stack, in simulation (microduck_rl) and on the robot "
    "(microduck, Rust). Orange = the two sides differ.",
    sim_head="SIM   microduck_rl/scripts/",
    real_head="REAL   microduck/",
    stages=STAGES_MAP,
    pins="Pinned: microduck_rl 0daab16 · microduck 56424ef · microduck-policies 236d183 "
    "(velstand.onnx, trained at microduck_rl 53fb7d1)",
)

# script stem -> phase of the plan that implements it for the Microduck
TODO = {
    "demo": 4,
}

DUCK = Duck(
    name="micro",
    title="Pollen Microduck",
    joints=tuple(JOINTS),
    obs_slices=tuple(OBS_SLICES),
    control_hz=BASE_HZ,
    sim_dt=SIM_DT,
    action_scale=ACTION_SCALE,
    sensors=(
        "gyro (LSM6DSV16X)",
        "projected gravity (the IMU's on-chip SFLP fusion)",
        "14 XL330 joint encoders",
    ),
    actuator="Dynamixel XL330 servos, position mode, gain 200 (sim: BAM M6 model, 7.4 V)",
    policies={"walk": MICRO_WALK_ONNX, **{f: MICRO_POLICIES / f for f in MICRO_HF_FILES}},
    home_pose=home_pose,
    fetch=partial(fetch, duck="micro"),
    load_model=load_model,
    make_sim=MicroduckSim,
    config=Config,
    stack_map=STACK,
    pins={**MICRO_REPOS, MICRO_HF_REPO: (f"https://huggingface.co/{MICRO_HF_REPO}", MICRO_HF_REV)},
    todo=TODO,
    to_frame=to_frame,
    stages=STAGES,
)
