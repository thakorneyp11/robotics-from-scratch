"""Vectorised dance-tracking environment whose reward is built on the evaluator's own score terms."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
import torch

from . import kit
from .model import (
    DomainRanges,
    build_ladder,
    build_pool,
    com_index,
    feet_gap,
    feet_place,
    guide_support,
    sensor_index,
    sole_forward,
    sole_heights,
    sole_index,
    sole_points,
    support_offset,
)
from .reference import Motion
from .sim import make_sim

LOOKAHEAD = (0, 4, 10)
TURN = (8, 120)  # ticks; the reference stands still until about tick 124
STEP = 28  # ticks per left-right stepping cycle while turning
SWING = 0.19  # half of the share of a cycle that each foot spends in the air
BIN = 16  # ticks per bin when counting where falls happen


@dataclass(frozen=True)
class EnvConfig:
    envs: int = 1024
    device: str = "cpu"
    threads: int = 8
    pool: int = 128
    seed: int = 1
    official_start_fraction: float = 0.35
    start_zero: float = (
        0.0  # share of official starts at tick 0 (the standing start); 0 keeps the default shares
    )
    start_only: int = -1  # every official start is the one at this tick (0, 332, 680 or 1028); -1 keeps the shares. For a policy used from one start only
    cut_at: int = 0  # >0: every episode stops at this tick, bootstrapped (not scored as an end): only the first part of the run is practised
    off_balance_fraction: float = 0.4  # of the starts that are not official ones
    turn: bool = (
        False  # turn from the evaluator's heading to the dance heading during the opening stand
    )
    fall_penalty: float = 10.0
    bias_fraction: float = 0.0  # share of episodes with a constant sensor bias
    bias_top: float = 0.03  # top of the bias scale on gravity and joint positions; twice this on gyro and joint speeds
    delay_fraction: float = (
        0.0  # share of episodes whose motors get an action 1 to delay_max control ticks old
    )
    delay_max: int = 2
    delay_fresh: float = 0.5  # of the delayed episodes, share whose inputs 57-79 hold the latest output, not the applied one
    start_jitter_fraction: float = (
        0.0  # share of mid-dance official starts replaced by a disturbed copy
    )
    start_jitter: tuple[float, float, float] = (
        0.10,
        0.4,
        6.0,
    )  # tops: joint offset scale (rad), base speed (m/s), tilt (deg)
    # Temple (Round 2) conditions, mirroring the R2 runner: all off by default.
    bank: str = ""  # npz of states another policy's kit runs ended in (bank.py)
    bank_cut: int = 0  # >0: those episodes stop at this tick, bootstrapped as ladder_short's are: the hand-over and landing get most of the practice
    bank_starts: float = (
        0.0  # with bank: share of episodes starting in one of them, previous action included
    )
    start_late: bool = False  # every official start is the one at tick 680 or 1028, half each (start_zero: the standing start's share beside them): for a policy used only late in the dance
    push_scale: float = 1.0  # every push times this
    noise_level: float = 0.0  # >0: sensor noise (rad, the kit's noise_rad) of noise_share of the episodes; the others draw evenly from 0 to half of it. 0 leaves each world its own
    noise_share: float = 0.7
    push_level: float = 0.0  # >0: push speed (m/s, the kit's push) of push_share of the episodes; the others draw evenly from 0 to it. 0 leaves each world its own
    push_share: float = 0.5
    upright_bonus: float = 0.0  # >0: at most this per tick for the body leaning as the guide does (fore-aft and sideways, heading left out) on ticks upright_window: hard landings start as a lean in the lift
    upright_window: tuple[int, int] = (260, 430)
    touch_ticks: int = 0  # with hold_drill: >0: the raised foot may come down for this many ticks in a row (the robot may catch itself and lift again); place, soft and turn bonuses pay only while it is up. 0 ends the episode at the first touch
    ramp_all: bool = False  # the shares of episodes with a bias, an action delay or a sensor lag grow with the push and noise ramp
    lag_fraction: float = (
        0.0  # share of episodes whose measured sensors (inputs 0-5, 11-56) arrive one tick late
    )
    entry_fraction: float = (
        0.0  # share of official starts given the entry-stance joint offset, scale up to entry_top
    )
    entry_top: float = 1.3
    kick_fraction: float = 0.0  # share of official starts kicked sideways (qvel y) at tick 152, or 12 ticks into a pose start
    kick_top: float = 0.08  # m/s
    support_fraction: float = 0.0  # share of official starts with an upward force on the base fading out over 200 physics steps
    support_top: float = 0.08  # of body weight
    smooth_max: float = 0.0  # extra cost on the largest single-joint output change per tick (squared), outside the clamp
    plant_band: bool = (
        False  # with plant_height: also charge height above the reference (two-sided)
    )
    label_cost: float = 0.0  # with plant_cost: cost for a foot in contact the reference labels off while its sole is under 3 cm and the other foot is labelled down (second stance 480-523)
    label_low: bool = False  # with label_cost: only where the reference sole is under 3 cm
    down_cost: float = 0.0  # with plant_cost: cost per tick for a foot up (> 2 cm) where the reference has it down (< 1.5 cm)
    smooth: float = (
        0.0  # extra cost on the policy's output change per tick, outside the 0.6 clamp; 0 is off
    )
    plant_quiet: bool = (
        False  # with plant_cost: no charge for 40 ticks after a push or after an episode start
    )
    plant_height: bool = False  # with plant_cost: the cost is the share of the reference sole height not reached, not contact
    tip_quiet: float = 0.0  # with plant_cost: no plant charge while the base tips sideways more than this (projected gravity y, against the guide); 0 is off
    stand_cost: float = 0.0  # one-foot ticks: the standing leg's ankle pitch and roll, mean distance from the guide beyond 3 deg (this much at 9.5 deg), outside the clamp
    pose_cost: float = 0.0  # one-foot ticks: cost, outside the clamp, on the leg joints' mean distance from the guide beyond 5 deg (this much at 9.5 deg)
    cross_bonus: float = 0.0  # one-foot ticks: bonus outside the clamp, W * (1.0 near(raised hip yaw) + 0.4 near(raised hip roll)), near = clamp(1 - |error from the guide| / 30 deg, 0, 1)
    place_bonus: float = 0.0  # ticks 215-434: W * clamp(1 - d / place_width, 0, 1), d = the raised foot's distance from its place beside the standing one in the guide (feet_place)
    place_width: float = 0.50
    place_height: bool = False  # d counts the raised foot's height above the standing one too
    place_end: int = 434  # last tick it pays on
    place_from: int = 215  # with place_bonus: the first tick it pays
    window_starts: float = 0.0  # share of episodes starting in the guide's pose at a tick drawn evenly from the place_bonus ticks; the rest start as without it
    calm_starts: float = (
        0.0  # with window_starts: share of those episodes with no pushes, noise, bias, delay or lag
    )
    leave_end: float = 0.0  # >0: those calm episodes end once the right sole is this far (m) from its place beside the left one, ticks LAND_HOLD to place_end
    land_starts: float = 0.0  # with window_starts: share of episodes starting at ticks LAND_STARTS in the crossed landing guide (lean.land, the one-leg stand's own end), scored on this run's guide
    soft_bonus: float = 0.0  # ticks soft_window: up to this much for gentle motion, W * (0.5 / (1 + (c / 0.7)^2) + 0.5 * mean of 1 / (1 + (v / 6)^2)); c = largest change of a joint target (rad) between two ticks,
    # from the policy's mean output after the joint-limit clip; v = speed (rad/s) of the fastest joint, of the right knee and of the right ankle pitch. 0.7 rad and 6 rad/s are our own limits, twice r2900's
    soft_window: tuple = (440, 520)
    ease_bonus: float = 0.0  # ticks soft_window: up to this much for lowering the right foot gently, W / (1 + (max(v - 0.3, 0) / 0.3)^2), v = its downward speed (m/s); full pay once it stands
    lead: str = ""  # npz of per-tick joint command offsets (rad) built into the policy's output
    turn_bonus: float = 0.0  # ticks turn_window: up to this much for turning as the dance does, W * the turn_weights mean of near(left foot), near(pelvis), near(torso), near = exp(-|error| / 0.35 rad); both headings are
    # counted from the episode's own start, because the policy cannot see where it faces
    turn_window: tuple = (430, 1207)
    turn_weights: tuple = (
        0.7,
        0.3,
        0.0,
    )  # a fourth weight, without turn_joints: the angle between the feet
    turn_joints: bool = False  # pelvis and torso by the joints that turn them over a planted left foot, which the policy can feel: errors of left hip yaw and waist yaw against the guide; with five weights also right hip pitch and right knee, the raised leg
    foot_bonus: float = 0.0  # ticks 202-523: bonus outside the clamp, W * clamp(1 - |feet gap - guide feet gap| / 0.30 m, 0, 1); gap = left-minus-right sole centre sideways, pelvis frame (needs lift_weight)
    foot_width: float = 0.30  # with foot_bonus: the gap error (m) at which the bonus reaches 0
    foot_end: int = 523  # with foot_bonus: the last tick of the window (from 202)
    balance_bonus: float = 0.0  # one-foot ticks: bonus outside the clamp, W * (0.5 clamp(1 - d/0.25 m, 0, 1) + 0.5 exp(-(d/0.04 m)^2)), d = horizontal distance of the centre of mass from its place over the standing foot in the guide
    hold_drill: bool = False  # practise only the first one-leg stand: start in the guide's pose at a tick in HOLD_FROM, end at HOLD_END, on a fall, or when the raised foot carries over 5 N; score terms read the guide
    drill_start: int = 215  # with hold_drill: first start tick. Earlier than 215, the raised foot may touch until tick 215
    drill_end: int = 430  # with hold_drill: the tick an episode ends at; past 430 the raised foot may land, and only a fall ends it
    touch_end: int = 430  # with hold_drill: from this tick on the raised foot may touch down
    drill_last: int = 400  # with hold_drill: last start tick
    drill_stand_share: float = 0.0  # with hold_drill: this share of starts sits at tick 215 exactly, so the stand itself is not forgotten
    drill_zero_share: float = (
        0.0  # with hold_drill: this share of starts is the kit's own standing start at tick 0
    )
    balance_from: int = 0  # >0, with balance_bonus: the bonus also runs over the left foot from this tick, while both feet are down, to the first stand
    cross_cost: float = 0.0  # one-foot ticks: cost on the raised leg's hip yaw and roll mean distance from the guide beyond 5 deg (this much at 9.5 deg)
    pump_cost: float = 0.0  # one-foot ticks: cost per rad/s of the standing leg's mean joint speed beyond the guide's, outside the clamp
    plant_cost: float = 0.0  # cost per tick for a foot in contact where the reference has it > 3 cm up (needs lift_weight)
    lift_weight: float = 0.0  # reward for raising a foot the reference has in the air (>3 cm up there), toward its height
    lean: bool = False  # guide motion: a one-leg stance the kit's ankle can hold (lean.py); scoring unchanged
    lean_entry: int = (
        0  # >0: the weight moves over the stance foot this many ticks before lift-off (lean.py)
    )
    lean_ahead: float = 0.0  # >0, with lean: the first stand's centre of mass this far ahead of the standing ankle, m (lean.shift_support)
    lean_left: float = 0.0075  # with lean_ahead: and this far to its left, m
    flat_until: int = 0  # >0, with lean_ahead: the guide's right sole stays on the floor up to this tick (lean.flat_sole)
    land: tuple = ()  # with lean_ahead: (tick the right foot is down, tick the left foot stays down until) after the first stand (lean.land)
    assist: float = (
        0.0  # upward force on the pelvis on one-foot ticks, share of body weight at assist_scale 1
    )
    ladder_fraction: float = 0.0  # share of episodes on the official-style ladder (model.LADDER): level uniform from 0 to ladder_top, all settings moved together, sensors late and gyro biased by level, no command delay; the rest are drawn as without it
    ladder_zero: float = 0.0  # share of ladder episodes from the standing start (tick 0), taken from the random-tick starts; the pose starts keep their share; 0 keeps the default shares
    ladder_band: tuple[float, float] = (
        0.0,
        3.0,
    )  # levels the ladder worlds cover; the whole band is open at once unless train.py ramps ladder_top
    ladder_short: float = 0.0  # share of the ladder's standing starts that play only ticks 0 to SHORT_END; the cut is bootstrapped (env.cut, env.cut_truth), not scored as an end
    calm_plain: bool = False  # with ladder_fraction: the episodes off the ladder have no pushes, kick, noise, bias, delay or lag
    ladder_pool: int = 1024  # ladder worlds, spread evenly over the levels
    domain: DomainRanges = field(default_factory=DomainRanges)


LAND_STARTS = (440, 524)
LAND_HOLD = 464  # from here the landing guide stands in the dance's own place (within 1 cm)
SHORT_END = 200  # --ladder-short: last tick of a short standing-start drill
HOLD_FROM, HOLD_END = (
    (215, 400),
    430,
)  # --hold-drill: first and last start tick, and the tick a held stand ends at


def credit(value: torch.Tensor, full: float, zero: float) -> torch.Tensor:
    return ((zero - value) / (zero - full)).clamp(0.0, 1.0)


def up_vector(quat: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat.unbind(-1)
    return torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)


def gravity_in_base(quat: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat.unbind(-1)
    return torch.stack([2 * (w * y - x * z), -2 * (w * x + y * z), 2 * (x * x + y * y) - 1], -1)


def turning_motion(motion: Motion) -> Motion:
    """The official standing start faces 0 degrees but the dance faces about 109. Tilt is scored in world axes, so turn
    on the spot while the reference stands still: ramp the heading and add small steps as a starting point for the
    policy. The steps cost little, because joint credit is full up to a 5 degree mean error over the 23 joints.
    Joints here guide resets, shaping and the action bias. The scored reference is kept apart in DanceEnv."""
    yaw = np.unwrap(2 * np.arctan2(motion.qpos[:, 6], motion.qpos[:, 3]))
    a, b = TURN
    # Turn the short way: Temple's dance faces about 191 degrees, so turn -169 rather than +191. Street's 109 is unchanged.
    target = yaw[b] - 2 * np.pi * np.round(yaw[b] / (2 * np.pi))

    def heading(k: np.ndarray) -> np.ndarray:
        s = np.clip((k - a) / (b - a), 0, 1)
        return target * s * s * (3 - 2 * s)

    k = np.arange(b)
    qpos, qvel = motion.qpos.copy(), motion.qvel.copy()
    pelvis = heading(k)
    qpos[:b, 3:7] = np.stack([np.cos(pelvis / 2), 0 * k, 0 * k, np.sin(pelvis / 2)], -1)
    for side, phase in ((0, 0.25), (6, 0.75)):  # first joint of the left and right leg
        foot, lift = np.zeros(b), np.zeros(b)
        for middle in np.arange(a, b, STEP) + phase * STEP:
            u = np.clip((k - middle) / (2 * SWING * STEP) + 0.5, 0, 1)
            before = foot.copy()
            foot = before + (heading(np.array(middle + STEP / 2)) - before) * u * u * (3 - 2 * u)
            lift += np.sin(np.pi * u) ** 2
        qpos[:b, 7 + side + 2] += foot - pelvis  # hip yaw
        for joint, amount in ((0, -0.28), (3, 0.56), (4, -0.28)):  # hip pitch, knee, ankle pitch
            qpos[:b, 7 + side + joint] += amount * lift
    qvel[:b, 6:] = np.gradient(qpos[:, 7:], 1 / motion.fps, axis=0)[:b]
    return replace(motion, qpos=qpos, qvel=qvel)


def swing_table(length: int, turn: bool) -> np.ndarray:
    """[ticks, 4]: left swing, right swing, and the stepping phase as sine and cosine. All zero without a turn."""
    out, k = np.zeros((length, 4)), np.arange(*TURN)
    if turn:
        phase = ((k - TURN[0]) % STEP) / STEP
        out[k, 0] = np.abs(phase - 0.25) < 0.8 * SWING
        out[k, 1] = np.abs(phase - 0.75) < 0.8 * SWING
        out[k, 2], out[k, 3] = np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)
    return out


def policy_table(motion: Motion, turn: bool = False) -> np.ndarray:
    """Per-tick constants the policy memorises: upcoming poses, speeds, lean, foot contacts and turning steps."""
    n, default = len(motion.qpos), np.asarray(kit.interface()["default_joint_pos"])
    quat = torch.from_numpy(motion.qpos[:, 3:7])
    gravity, joints = gravity_in_base(quat).numpy(), motion.qpos[:, 7:] - default
    ahead = [np.minimum(np.arange(n) + d, n - 1) for d in LOOKAHEAD]
    parts = (
        [joints[i] for i in ahead]
        + [gravity[i] for i in ahead]
        + [motion.stance[i].astype(float) for i in ahead]
    )
    return np.concatenate(parts + [motion.qvel[:, 6:] * 0.2, swing_table(n, turn)], axis=1).astype(
        np.float32
    )


JITTER_BANK = 2048
ORACLE_SIZE = 114
DOMAIN_CENTRE, DOMAIN_SPREAD = (0.75, 0.95, 1.04, 0.01), (0.15, 0.07, 0.05, 0.006)


def oracle_inputs(
    gyro: torch.Tensor,
    gravity: torch.Tensor,
    joints: torch.Tensor,
    joint_vel: torch.Tensor,
    lin_vel: torch.Tensor,
    domain_scaled: torch.Tensor,
    noise: torch.Tensor,
    push: torch.Tensor,
    phase: torch.Tensor,
    bias_scale: torch.Tensor,
    delay: torch.Tensor,
    fresh: torch.Tensor,
    last_two: torch.Tensor,
) -> torch.Tensor:
    """The 114 inputs an oracle actor gets, scaled like the critic's: true sensors without noise or bias (52), base
    velocity (3), friction, gain, mass and roughness (4), noise level and push strength (2), push-cycle position (1),
    bias scales (4), delay ticks and form (2), the policy's own last two outputs (46). Training and the evaluator
    wrapper (band.py) both call this, so the two cannot drift apart."""
    return torch.cat(
        [
            gyro,
            gravity,
            joints,
            joint_vel * 0.2,
            lin_vel,
            domain_scaled,
            noise * 40,
            push * 4,
            phase,
            bias_scale * 20,
            delay,
            fresh,
            last_two.flatten(1),
        ],
        -1,
    )


def jitter_bank(
    qpos: np.ndarray, qvel: np.ndarray, tops: tuple[float, float, float], seed: int, contract: dict
) -> tuple[np.ndarray, np.ndarray]:
    """JITTER_BANK disturbed copies of each mid-dance start: joint offsets with a scale drawn from 0 to tops[0], a base
    velocity of 0 to tops[1] m/s in a random direction and a tilt of 0 to tops[2] degrees about a random horizontal axis.
    Joints are clipped to their limits and the base is raised until the deepest contact just touches a flat floor."""
    import mujoco

    rng = np.random.default_rng([seed, 7919])
    runner = kit.runner()
    flat = next(
        s for s in runner.read(kit.kit_dir() / "practice.json")["scenarios"] if s["roughness"] == 0
    )
    model = runner.scene(kit.asset(), flat)
    data = mujoco.MjData(model)
    lower, upper = np.asarray(contract["output"]["joint_limits"]).T
    out_q = np.repeat(qpos[:, None], JITTER_BANK, 1).astype(np.float64)
    out_v = np.repeat(qvel[:, None], JITTER_BANK, 1).astype(np.float64)
    floor = lambda c: model.geom_bodyid[c.geom1] == 0 or model.geom_bodyid[c.geom2] == 0
    for i in range(len(qpos)):
        for j in range(JITTER_BANK):
            while True:  # redraw a pose whose limbs cut into each other (Temple's knees start close together)
                q, v = qpos[i].astype(np.float64).copy(), qvel[i].astype(np.float64).copy()
                q[7:] = np.clip(q[7:] + rng.normal(0, rng.uniform(0, tops[0]), 23), lower, upper)
                a = rng.uniform(0, 2 * np.pi)
                v[:2] += rng.uniform(0, tops[1]) * np.array([np.cos(a), np.sin(a)])
                a, h = rng.uniform(0, 2 * np.pi), np.radians(rng.uniform(0, tops[2])) / 2
                tilt = np.array([np.cos(h), np.sin(h) * np.cos(a), np.sin(h) * np.sin(a), 0.0])
                result = np.zeros(4)
                mujoco.mju_mulQuat(result, tilt, q[3:7])
                q[3:7] = result
                data.qpos[:] = q
                mujoco.mj_forward(model, data)
                contacts = data.contact[: data.ncon]
                if min([c.dist for c in contacts if not floor(c)] or [0.0]) > -1e-3:
                    break
            q[2] += max(0.0, -min([c.dist for c in contacts if floor(c)] or [0.0]))
            out_q[i, j], out_v[i, j] = q, v
    return out_q.astype(np.float32), out_v.astype(np.float32)


ENTRY_BANK = 256


def entry_delta() -> np.ndarray:
    """The R2 runner's entry-stance joint offset at scale 1 (temple_entry): arms in, knees bent."""
    delta = np.zeros(23)
    delta[[13, 18]] = [-0.288, -0.294]
    delta[[16, 21]] = [-0.520, -0.524]
    for idx, knee in [(0, 0.101), (6, 0.108)]:
        delta[[idx, idx + 3, idx + 4]] = np.array([0.5, -1.0, 0.5]) * knee
    return delta


def entry_bank(qpos: np.ndarray, top: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """ENTRY_BANK copies of each official start with the entry offset at a scale drawn from 0 to top (times 0.18 on pose
    starts, as the runner does), joints clipped to their limits, then the base moved so the lowest sole sphere touches
    the floor. Returns the poses and their scales."""
    import mujoco

    rng = np.random.default_rng([seed, 9403])
    runner = kit.runner()
    flat = next(
        s for s in runner.read(kit.kit_dir() / "practice.json")["scenarios"] if s["roughness"] == 0
    )
    model = runner.scene(kit.asset(), flat)
    data = mujoco.MjData(model)
    out = np.repeat(qpos[:, None], ENTRY_BANK, 1).astype(np.float64)
    scales = rng.uniform(0, top, (len(qpos), ENTRY_BANK))
    for i in range(len(qpos)):
        for j in range(ENTRY_BANK):
            out[i, j] = entry_pose(
                model,
                data,
                out[i, j],
                scales[i, j] * (0.18 if i else 1.0) * rng.uniform(0.94, 1.06),
            )
    return out.astype(np.float32), scales.astype(np.float32)


def entry_pose(model, data, q: np.ndarray, magnitude: float) -> np.ndarray:
    """One start pose with the entry offset at this magnitude, placed as temple_entry places it."""
    import mujoco

    joints = model.actuator_trnid[:, 0]
    qi, limits = model.jnt_qposadr[joints], model.jnt_range[joints]
    feet = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{s}_ankle_roll_link")
        for s in ("left", "right")
    ]
    sole = np.concatenate(
        [
            np.flatnonzero(
                (model.geom_bodyid == b) & (model.geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE))
            )
            for b in feet
        ]
    )
    q = q.copy()
    q[qi] = np.clip(q[qi] + magnitude * entry_delta(), limits[:, 0], limits[:, 1])
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    q[2] -= float(np.min(data.geom_xpos[sole, 2] - model.geom_size[sole, 0]))
    return q


class DanceEnv:
    def __init__(self, cfg: EnvConfig, motion: Motion):
        self.cfg, self.device = cfg, torch.device(cfg.device)
        scored = motion.qpos[:, 7:]
        motion = turning_motion(motion) if cfg.turn else motion
        start_motion, scored_up = motion, motion.base_up
        if cfg.lean:
            from .lean import flat_sole, land, lean_motion, shift_support

            planted, motion = motion, lean_motion(motion, entry=cfg.lean_entry)
            if cfg.lean_ahead > 0:
                motion = shift_support(motion, cfg.lean_ahead, cfg.lean_left, cfg.lean_entry)
            if cfg.flat_until > 0:
                motion = flat_sole(motion, planted, cfg.flat_until)
            if cfg.land:
                motion = land(motion, planted, *cfg.land)
        if (
            cfg.hold_drill
        ):  # guide tracking only: the kit's joints and lean are not the ones this stand can hold
            scored, scored_up = motion.qpos[:, 7:], motion.base_up
        self.drill_from = (cfg.drill_start, cfg.drill_last)
        self.drill_zero = cfg.drill_zero_share
        self.drill_walk = 0  # >0 (train.py --drill-walk moves it): 70% of starts in the 10 ticks from here, the rest over ticks 190-215
        self.drill_jitter = 0.0  # size of the drill's start offsets: 1 is +-0.05 rad a joint and +-0.1 in speed (train.py ramps it)
        pool, scenarios = build_pool(cfg.pool, cfg.seed, cfg.domain, light=cfg.device != "cpu")
        world = np.arange(cfg.envs) % cfg.pool
        self.sim = make_sim(pool, world, cfg.device, cfg.threads)
        touch, vel = sensor_index(pool[0])
        t = lambda x, dtype=torch.float32: torch.as_tensor(
            np.asarray(x), dtype=dtype, device=self.device
        )
        self.touch, self.vel = t(touch, torch.long), t(vel, torch.long)
        if cfg.lift_weight > 0:
            self.sole, self.ref_sole = (
                t(sole_index(pool[0]), torch.long),
                t(sole_heights(motion.qpos)),
            )
        if cfg.balance_bonus > 0:
            self.sole, self.com = (
                t(sole_index(pool[0]), torch.long),
                t(com_index(pool[0]), torch.long),
            )
            self.forward, self.ref_support = t(sole_forward(pool[0])), t(guide_support(motion.qpos))
        if cfg.place_bonus > 0:
            self.sole = t(sole_index(pool[0]), torch.long)
            points = t(sole_points(motion.qpos))
            self.place_points = points
            self.ref_place, self.ref_rise = (
                feet_place(t(motion.qpos[:, 3:7]), points),
                points[:, 1, :, 2].mean(-1) - points[:, 0, :, 2].mean(-1),
            )
            self.start_lift = (0.005 - points[..., 2].amin((1, 2))).clamp(min=0)
        if cfg.land_starts > 0:
            from .lean import land, lean_motion, shift_support

            if cfg.lean or cfg.window_starts < cfg.land_starts:
                raise ValueError(
                    "--land-starts is part of --window-starts, and needs the dance as the guide (no --lean)"
                )
            guide = land(
                shift_support(lean_motion(motion, entry=40), 0.035, 0.0075, 40), motion, 450, 464
            )
            self.land_pose = torch.cat([t(guide.qpos), t(guide.qvel)], -1)
            self.land_pose[:, 2] += (0.005 - t(sole_points(guide.qpos))[..., 2].amin((1, 2))).clamp(
                min=0
            )
        if cfg.turn_bonus > 0:
            if cfg.place_bonus <= 0:
                raise ValueError("--turn-bonus needs --place-bonus (the sole points)")
            self.toe = t(sole_forward(pool[0]))
            self.waist = kit.interface()["joint_order"].index("waist_yaw_joint")
            assert kit.interface()["joint_order"][2] == "left_hip_yaw_joint"
            self.ref_turn = self._turned(t(motion.qpos), self.place_points)
            self.turn_start = torch.zeros(cfg.envs, 3, device=self.device)
            self.ref_toe = self._toe_out(
                self.place_points
            )  # from tick 436 to 480 the crossed stance's own angle: a foot that lands before it has turned out sticks, and the other foot spins instead
            self.ref_toe[436:480] = self.ref_toe[480:500].mean()
            self.turn_share = torch.tensor(cfg.turn_weights, device=self.device) / sum(
                cfg.turn_weights
            )
        if cfg.foot_bonus > 0:
            if cfg.lift_weight <= 0:
                raise ValueError("--foot-bonus needs --lift-weight (the sole sensors)")
            self.ref_gap = t(feet_gap(motion.qpos))
        if cfg.bank_starts > 0:
            from .bank import load_bank

            self.handed = {
                k: t(v, torch.long if k in ("tick", "start") else torch.float32)
                for k, v in load_bank(cfg.bank, motion).items()
            }
        contract = kit.interface()
        self.default, self.scale = t(contract["default_joint_pos"]), t(contract["output"]["scale"])
        self.lower, self.upper = t(contract["output"]["joint_limits"]).T
        self.ref_qpos, self.ref_qvel = t(motion.qpos), t(motion.qvel)
        self.scored_joints = t(scored)
        self.ref_yaw = t(np.unwrap(2 * np.arctan2(motion.qpos[:, 6], motion.qpos[:, 3])))
        self.ref_up, self.stance = t(motion.base_up), t(motion.stance)
        self.scored_up = t(scored_up)
        self.start_ref = (t(start_motion.qpos), t(start_motion.qvel))
        table = policy_table(motion, cfg.turn)
        self.lead = 23 if cfg.lead else 0
        if cfg.lead:
            table = np.concatenate([table, np.load(cfg.lead)["off"].astype(np.float32)], 1)
        self.table = t(table)
        self.swing = self.table[:, table.shape[1] - self.lead - 4 : table.shape[1] - self.lead - 2]
        self.length, n = len(motion.qpos), cfg.envs
        self.starts = t((0, *motion.pose_ticks), torch.long)
        self.start_share = t([0.4, 0.2, 0.2, 0.2] if cfg.turn else [0.25] * 4)
        if cfg.start_late:
            self.start_share = t([0.0, 0.0, 0.5, 0.5])
        if (
            cfg.start_late and cfg.start_zero > 0
        ):  # the standing start keeps this share, the two late starts split the rest
            self.start_share = t([cfg.start_zero, 0.0] + [(1 - cfg.start_zero) / 2] * 2)
        elif (
            cfg.start_zero > 0
        ):  # the walk-in from the standing start gets this share; the three pose starts split the rest
            self.start_share = t([cfg.start_zero] + [(1 - cfg.start_zero) / 3] * 3)
        if cfg.start_only >= 0:
            if cfg.start_only not in self.starts.tolist():
                raise ValueError(f"--start-only must be one of {self.starts.tolist()}")
            self.start_share = (self.starts == cfg.start_only).float()
        self.start_qpos, self.start_qvel = self._official_starts(contract, motion)
        if cfg.start_jitter_fraction > 0:
            bank_qpos, bank_qvel = jitter_bank(
                self.start_qpos[1:].cpu().numpy(),
                self.start_qvel[1:].cpu().numpy(),
                cfg.start_jitter,
                cfg.seed,
                contract,
            )
            self.bank_qpos, self.bank_qvel = t(bank_qpos), t(bank_qvel)
        if cfg.entry_fraction > 0:
            bank, scales = entry_bank(self.start_qpos.cpu().numpy(), cfg.entry_top, cfg.seed)
            self.entry_qpos, self.entry_scales = t(bank), t(scales)
        self.temple = (
            cfg.lag_fraction > 0
            or cfg.entry_fraction > 0
            or cfg.kick_fraction > 0
            or cfg.support_fraction > 0
            or cfg.hold_drill
        )
        if cfg.support_fraction > 0 or cfg.assist > 0:
            if not hasattr(self.sim, "xfrc"):
                raise NotImplementedError("the support force and the assist need the GPU backend")
            self.weight = t([pool[i].body_mass.sum() * 9.81 for i in world])
        self.assist_scale = 1.0  # train.py fades it to 0 over --assist-rounds
        self.one_foot = (self.stance.sum(-1) == 1).float()
        self.balance_feet = (
            self.stance * self.one_foot[:, None]
        )  # the foot the balance bonus is measured from
        if cfg.balance_from > 0:
            self.balance_feet[cfg.balance_from : int(self.one_foot.argmax()), 0] = 1.0
        if (
            cfg.ladder_fraction > 0
        ):  # models are swapped per episode: the plain pool first, then the ladder's
            if cfg.lag_fraction <= 0 or cfg.bias_fraction <= 0 or cfg.delay_fraction <= 0:
                raise ValueError(
                    "--ladder-fraction needs --lag-fraction, --bias-fraction and --delay-fraction (it uses their state)"
                )
            steps, rungs = build_ladder(
                cfg.ladder_pool, cfg.seed, light=cfg.device != "cpu", band=cfg.ladder_band
            )
            self.sim.set_bank(pool + steps)
            self.home = t(world, torch.long)
            every = scenarios + [{**r} for r in rungs]
            self.bank_domain = t(
                [[s[k] for k in ("friction", "gain", "mass", "roughness")] for s in every]
            )
            self.bank_noise, self.bank_push = (
                t([[s[k]] for s in every]) for k in ("noise_rad", "push")
            )
            self.rung_bias, self.rung_lag = (
                t([r["gyro_bias"] for r in rungs]),
                t([r["sensor_lag"] for r in rungs]),
            )
        self.ladder_top = (
            3.0  # train.py raises it from 1 (Hard) to 3 (Extreme) over --ladder-rounds
        )
        self.on_ladder = torch.zeros(cfg.envs, dtype=torch.bool, device=self.device)
        self.calm = torch.zeros(cfg.envs, dtype=torch.bool, device=self.device)
        self.short = torch.zeros(cfg.envs, dtype=torch.bool, device=self.device)
        self.cut, self.cut_truth, self.cut_tick = None, None, None
        self.rough = t([scenarios[i]["roughness"] for i in world])
        self.domain = t(
            [[scenarios[i][k] for k in ("friction", "gain", "mass", "roughness")] for i in world]
        )
        self.world_noise, self.world_push = (
            t([[scenarios[i][k]] for i in world]) for k in ("noise_rad", "push")
        )
        self.domain_scaled = (self.domain - t(DOMAIN_CENTRE)) / t(DOMAIN_SPREAD)
        torch.manual_seed(cfg.seed)
        self.difficulty = 0.0
        self.tick = torch.zeros(n, dtype=torch.long, device=self.device)
        self.age = torch.zeros_like(self.tick)
        self.phase = torch.zeros_like(
            self.tick
        )  # with start_only and bank starts: ticks since that start, so the pushes keep the kit's times (10 ticks after the start, then every 100)
        self.was_down = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.down = torch.zeros_like(
            self.tick
        )  # touch_ticks: ticks in a row the raised foot has been down
        self.prev = torch.zeros(n, 23, device=self.device)
        self.command = torch.zeros(
            n, 23, device=self.device
        )  # the last joint target of the policy's mean output (soft_bonus)
        self.noise = torch.zeros(n, 1, device=self.device)
        self.push = torch.zeros(n, 1, device=self.device)
        self.contact = torch.zeros(n, 2, device=self.device)
        self.shift = torch.zeros(n, 2, device=self.device)
        self.falls = torch.ones(-(-self.length // BIN), device=self.device)
        # Sensor bias: one constant offset per episode on each of the 52 sensor inputs (gyro, gravity, joints, speeds).
        self.bias = torch.zeros(n, 52, device=self.device)
        self.bias_scale = torch.zeros(n, 4, device=self.device)
        self.bias_top = t([2 * cfg.bias_top, cfg.bias_top, cfg.bias_top, 2 * cfg.bias_top])
        self.bias_group = t([0] * 3 + [1] * 3 + [2] * 23 + [3] * 23, torch.long)
        # Delay: the policy's latest outputs, newest first. Slot d is what a d-tick delay applies.
        self.delay = torch.zeros(n, dtype=torch.long, device=self.device)
        self.fresh = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.outputs = torch.zeros(n, max(cfg.delay_max + 1, 2), 23, device=self.device)
        self.last_out = torch.zeros(n, 23, device=self.device)
        # Temple: lag flag and the last sensors the policy saw; entry scale; kick speed and when; support share.
        self.lag = torch.zeros(
            n, dtype=torch.long, device=self.device
        )  # ticks the sensors are late
        self.seen = torch.zeros(n, 52, device=self.device)
        self.lagged = torch.zeros(
            n, 2 if cfg.ladder_fraction > 0 else 1, 52, device=self.device
        )  # earlier sensors, newest first
        self.entry = torch.zeros(n, device=self.device)
        self.kick = torch.zeros(n, device=self.device)
        self.kick_at = torch.full((n,), -1, dtype=torch.long, device=self.device)
        self.support = torch.zeros(n, device=self.device)
        # The drill keeps both critic blocks (all zeros) so a Temple checkpoint's critic and optimizer state still fit.
        # Any bias, delay or disturbed-start setting on: queue outputs every step and give the critic 52 more inputs.
        self.extra = (
            cfg.bias_fraction > 0
            or cfg.delay_fraction > 0
            or cfg.start_jitter_fraction > 0
            or cfg.hold_drill
        )
        self.reset(torch.arange(n, device=self.device))

    def _official_starts(self, contract: dict, motion: Motion) -> tuple[torch.Tensor, torch.Tensor]:
        """Organizer start states. The standing start is turned to the dance heading (see HANDOFF.md, heading issue)."""
        qpos, qvel = self.start_ref[0][self.starts].clone(), self.start_ref[1][self.starts].clone()
        yaw = 2 * math.atan2(motion.qpos[0, 6], motion.qpos[0, 3])
        stand = contract["reset"]
        qpos[0] = torch.tensor(
            [
                *motion.qpos[0, :2],
                stand["base_xyz_m"][2],
                math.cos(yaw / 2),
                0,
                0,
                math.sin(yaw / 2),
                *stand["joint_rad"],
            ]
        )
        qvel[0] = 0.0
        for i, pose in enumerate(kit.reference()["pose_starts"], 1):
            qpos[i, 2:] = torch.tensor(pose["qpos"][2:])
            qvel[i] = torch.tensor(pose["qvel"])
        return qpos, qvel

    def reset(self, ids: torch.Tensor) -> None:
        n = len(ids)
        if n == 0:
            return
        rand = lambda *s: torch.rand(*s, device=self.device)
        tick = self._random_ticks(n)
        qpos, qvel = self.ref_qpos[tick].clone(), self.ref_qvel[tick].clone()
        qpos[:, 7:] += (rand(n, 23) - 0.5) * 0.1
        qvel += (rand(n, 29) - 0.5) * 0.2
        # Falls in Practice B are slow tips the policy never steps out of, so start some runs already off balance.
        off = (rand(n, 1) < self.cfg.off_balance_fraction).float()
        qvel[:, :2] += torch.randn(n, 2, device=self.device) * 0.25 * off
        qpos[:, 7:19] += (rand(n, 12) - 0.5) * 0.2 * off
        official = rand(n) < self.cfg.official_start_fraction
        which = torch.multinomial(self.start_share, n, replacement=True)
        if self.cfg.ladder_fraction > 0:
            take = rand(n) < self.cfg.ladder_fraction
            if self.cfg.ladder_zero > 0:
                poses = self.cfg.official_start_fraction * self.start_share[1:].sum()
                draw, pose = (
                    rand(n),
                    torch.multinomial(self.start_share[1:], n, replacement=True) + 1,
                )
                stand = draw < self.cfg.ladder_zero
                official = torch.where(take, draw < self.cfg.ladder_zero + poses, official)
                which = torch.where(take, torch.where(stand, 0, pose), which)
        if self.cfg.window_starts > 0:
            here = rand(n) < self.cfg.window_starts
            calm = here & (rand(n) < self.cfg.calm_starts)
            there = torch.randint(
                self.cfg.place_from, self.cfg.place_end + 1, (n,), device=self.device
            )
            official = official & ~here
            pose = torch.cat([self.ref_qpos[there], self.ref_qvel[there]], -1)
            pose[:, 2] += self.start_lift[
                there
            ]  # the guide's soles sit up to 2 cm in the floor here; lowest point 0.5 cm above it, as in the kit's own pose starts
            if self.cfg.land_starts > 0:
                lands = rand(n) < self.cfg.land_starts / self.cfg.window_starts
                early = torch.randint(LAND_STARTS[0], LAND_STARTS[1] + 1, (n,), device=self.device)
                there, pose = (
                    torch.where(lands, early, there),
                    torch.where(lands[:, None], self.land_pose[early], pose),
                )
            pose[:, 7:30] += (
                rand(n, 23) - 0.5
            ) * 0.1  # the same small offsets as other mid-dance starts, no off-balance ones
            pose[:, 30:] += (rand(n, 29) - 0.5) * 0.2
            tick = torch.where(here, there, tick)
            qpos, qvel = (
                torch.where(here[:, None], pose[:, :30], qpos),
                torch.where(here[:, None], pose[:, 30:], qvel),
            )
        if self.cfg.hold_drill:  # the guide's own pose and speed, nothing added
            official, which = rand(n) < self.drill_zero, torch.zeros_like(which)
            tick = torch.randint(
                self.drill_from[0], self.drill_from[1] + 1, (n,), device=self.device
            )
            if self.cfg.drill_stand_share > 0:
                tick = torch.where(rand(n) < self.cfg.drill_stand_share, HOLD_FROM[0], tick)
            if self.drill_walk > 0:
                early = torch.randint(
                    self.drill_walk, self.drill_walk + 11, (n,), device=self.device
                )
                tick = torch.where(
                    rand(n) < 0.7,
                    early,
                    torch.randint(190, HOLD_FROM[0] + 1, (n,), device=self.device),
                )
            qpos, qvel = self.ref_qpos[tick].clone(), self.ref_qvel[tick].clone()
            if self.drill_jitter > 0:
                qpos[:, 7:] += (rand(n, 23) - 0.5) * 0.1 * self.drill_jitter
                qvel += (rand(n, 29) - 0.5) * 0.2 * self.drill_jitter
        handed = torch.zeros(n, dtype=torch.bool, device=self.device)
        if (
            self.cfg.bank_starts > 0
        ):  # where another policy hands over: its own states and last action, from a standing start
            handed, pick = (
                rand(n) < self.cfg.bank_starts,
                torch.randint(len(self.handed["tick"]), (n,), device=self.device),
            )
            official, which = official & ~handed, torch.where(handed, 0, which)
            tick = torch.where(handed, self.handed["tick"][pick], tick)
            qpos, qvel = (
                torch.where(handed[:, None], self.handed[k][pick], v)
                for k, v in (("qpos", qpos), ("qvel", qvel))
            )
        tick = torch.where(official, self.starts[which], tick)
        # The evaluator puts every start at the centre of the tile patch, so each run dances at its own offset.
        shift = -self.ref_qpos[self.starts[which], :2]
        qpos = torch.where(official[:, None], self.start_qpos[which], qpos)
        qvel = torch.where(official[:, None], self.start_qvel[which], qvel)
        if (
            self.cfg.start_jitter_fraction > 0
        ):  # a disturbed copy of a mid-dance official start, lifted onto a flat floor
            take = official & (which > 0) & (rand(n) < self.cfg.start_jitter_fraction)
            copy = torch.randint(0, self.bank_qpos.shape[1], (n,), device=self.device)
            pose = (which - 1).clamp(min=0)
            qpos = torch.where(take[:, None], self.bank_qpos[pose, copy], qpos)
            qvel = torch.where(take[:, None], self.bank_qvel[pose, copy], qvel)
        if self.temple:
            self._temple_reset(ids, official, which, qpos)
        if self.cfg.ladder_fraction > 0:
            rung = self._ladder_world(ids, take)
            if self.cfg.ladder_short > 0:
                self.short[ids] = take & official & (which == 0) & (rand(n) < self.cfg.ladder_short)
        strayed = torch.where(official[:, None], 0.0, torch.randn(n, 2, device=self.device) * 0.04)
        if self.cfg.hold_drill:
            strayed = torch.zeros_like(strayed)
        strayed = torch.where(
            handed[:, None], 0.0, strayed
        )  # a handed-over state keeps its own place and heading
        self.shift[ids] = shift + strayed
        qpos[:, :2] += self.shift[ids]
        veer = (
            torch.where(
                official | handed | self.cfg.hold_drill,
                0.0,
                torch.randn(n, device=self.device) * 0.12,
            )
            / 2
        )
        c, s, (w, x, y, z) = veer.cos(), veer.sin(), qpos[:, 3:7].unbind(-1)
        qpos[:, 3:7] = torch.stack([c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w], -1)
        qpos[:, 2] += torch.where(tick > 0, self.rough[ids], 0.0)
        qpos[:, 7:] = torch.clamp(qpos[:, 7:], self.lower, self.upper)
        self.sim.set_state(ids, qpos, qvel)
        self.tick[ids], self.age[ids], self.prev[ids], self.contact[ids] = (
            tick,
            0,
            0.0,
            self.stance[tick],
        )
        self.down[ids], self.was_down[ids] = 0, False
        if self.cfg.bank_starts > 0:
            if self.cfg.bank_cut > 0:
                self.short[ids] = handed
            self.prev[ids] = torch.where(handed[:, None], self.handed["prev"][pick], self.prev[ids])
            if "start" in self.handed:
                self.phase[ids] = torch.where(handed, tick - self.handed["start"][pick], 0)
            elif self.cfg.start_only >= 0:
                self.phase[ids] = torch.where(handed, tick - self.cfg.start_only, 0)
        self.noise[ids] = self.world_noise[ids] * self.difficulty
        if self.cfg.noise_level > 0:
            self.noise[ids] = (
                self.cfg.noise_level
                * self.difficulty
                * torch.where(rand(n, 1) < self.cfg.noise_share, 1.0, 0.5 * rand(n, 1))
            )
        self.push[ids] = (
            self.world_push[ids] * (0.8 + 0.3 * rand(n, 1)) * self.difficulty * self.cfg.push_scale
        )
        if self.cfg.push_level > 0:
            self.push[ids] = (
                self.cfg.push_level
                * self.difficulty
                * torch.where(rand(n, 1) < self.cfg.push_share, 1.0, rand(n, 1))
            )
        if self.cfg.bias_fraction > 0:
            chosen = (rand(n, 1) < self.cfg.bias_fraction * self._share()).float()
            scale = rand(n, 4) * self.bias_top * chosen
            self.bias_scale[ids] = scale
            self.bias[ids] = torch.randn(n, 52, device=self.device) * scale[:, self.bias_group]
        if self.cfg.delay_fraction > 0:
            chosen = rand(n) < self.cfg.delay_fraction * self._share()
            ticks = torch.randint(1, self.cfg.delay_max + 1, (n,), device=self.device)
            self.delay[ids] = torch.where(chosen, ticks, 0)
            self.fresh[ids] = chosen & (rand(n) < self.cfg.delay_fresh)
        if self.cfg.ladder_fraction > 0:
            self._ladder_episode(ids, rung)
            if self.cfg.calm_plain:
                quiet = ids[~take]
                for x in (
                    self.noise,
                    self.push,
                    self.bias,
                    self.bias_scale,
                    self.delay,
                    self.lag,
                    self.kick,
                ):
                    x[quiet] = 0
                self.fresh[quiet] = False
        if self.cfg.window_starts > 0:
            calm = calm & ~handed
            self.calm[ids], quiet = calm, ids[calm]
            for x in (self.noise, self.push, self.bias, self.bias_scale, self.delay, self.lag):
                x[quiet] = 0
            self.fresh[quiet] = False
        if self.extra:
            self.outputs[ids], self.last_out[ids] = 0.0, 0.0

    def _ladder_world(self, ids: torch.Tensor, take: torch.Tensor) -> torch.Tensor:
        """Give each new episode its world: where `take`, a ladder rung (its index is returned) or the world's own plain one (-1)."""
        n, plain = len(ids), len(self.bank_push) - len(self.rung_bias)
        open_rungs = max(1, round(len(self.rung_bias) * min(1.0, self.ladder_top / 3)))
        rung = torch.where(take, torch.randint(0, open_rungs, (n,), device=self.device), -1)
        entry = torch.where(take, plain + rung, self.home[ids])
        moved = (take | self.on_ladder[ids]).nonzero().squeeze(-1)  # plain to plain keeps its model
        if len(moved):
            self.sim.set_model(ids[moved], entry[moved])
        self.on_ladder[ids] = take
        self.domain[ids] = self.bank_domain[entry]
        self.domain_scaled[ids] = (
            self.domain[ids] - self.domain.new_tensor(DOMAIN_CENTRE)
        ) / self.domain.new_tensor(DOMAIN_SPREAD)
        self.rough[ids], self.world_noise[ids], self.world_push[ids] = (
            self.domain[ids, 3],
            self.bank_noise[entry],
            self.bank_push[entry],
        )
        return rung

    def _ladder_episode(self, ids: torch.Tensor, rung: torch.Tensor) -> None:
        """Ladder episodes: exact push strength, sensors late by the rung's ticks, the gyro off by its bias on each axis (signs
        drawn per episode), no other bias and no command delay."""
        on = (rung >= 0).nonzero().squeeze(-1)
        if len(on) == 0:
            return
        ids, rung = ids[on], rung[on]
        self.push[ids] = self.world_push[ids] * self.difficulty
        self.lag[ids] = (
            (self.rung_lag[rung] + torch.rand(len(on), device=self.device))
            .floor()
            .long()
            .clamp(max=2)
        )
        self.delay[ids], self.fresh[ids] = 0, False
        self.bias[ids], self.bias_scale[ids] = 0.0, 0.0
        self.bias_scale[ids, 0] = self.rung_bias[rung]
        sign = 2.0 * torch.randint(0, 2, (len(on), 3), device=self.device) - 1
        self.bias[ids, :3] = sign * self.rung_bias[rung][:, None]

    def _temple_reset(
        self, ids: torch.Tensor, official: torch.Tensor, which: torch.Tensor, qpos: torch.Tensor
    ) -> None:
        """Draw the Temple conditions of new episodes. The entry offset replaces qpos in place for chosen official starts."""
        n, cfg = len(ids), self.cfg
        rand = lambda *s: torch.rand(*s, device=self.device)
        self.lag[ids] = (rand(n) < cfg.lag_fraction * self._share()).long()
        self.entry[ids] = 0.0
        if cfg.entry_fraction > 0:
            take = official & (rand(n) < cfg.entry_fraction)
            copy = torch.randint(0, self.entry_qpos.shape[1], (n,), device=self.device)
            qpos[:] = torch.where(take[:, None], self.entry_qpos[which, copy], qpos)
            self.entry[ids] = torch.where(take, self.entry_scales[which, copy], 0.0)
        kicked = official & (rand(n) < cfg.kick_fraction)
        self.kick[ids] = torch.where(kicked, rand(n) * cfg.kick_top, 0.0)
        self.kick_at[ids] = torch.where(kicked, torch.where(which == 0, 152, 12), -1)
        self.support[ids] = torch.where(
            official & (rand(n) < cfg.support_fraction), rand(n) * cfg.support_top, 0.0
        )

    def _share(self) -> float:
        """How much of the bias, delay and lag shares is on: the push and noise ramp with --ramp-all, else all of it."""
        return self.difficulty if self.cfg.ramp_all else 1.0

    def _random_ticks(self, n: int) -> torch.Tensor:
        """Half uniform, half starting 0.4 to 2 s before the moments where the policy has been falling."""
        ahead = torch.stack(
            [torch.cat([self.falls[k:], self.falls.new_zeros(k)]) for k in range(1, 6)]
        ).sum(0)
        weight = 0.5 / len(ahead) + 0.5 * ahead / ahead.sum()
        bins = torch.multinomial(weight, n, replacement=True)
        return (bins * BIN + torch.randint(0, BIN, (n,), device=self.device)).clamp(
            max=self.length - 41
        )

    def apply_pushes(self) -> None:
        """The evaluator shoves the base 10 ticks after a start, then every 100 ticks."""
        due = ((self.age + self.phase) % 100 == 10).nonzero().squeeze(-1)
        if len(due):
            angle = torch.rand(len(due), device=self.device) * 2 * math.pi
            kick = self.push[due] * torch.stack([angle.cos(), angle.sin()], -1)
            self.sim.qvel[due, :2] += kick.to(self.sim.qvel.dtype)
        if (
            self.temple
        ):  # Temple's transition kick: sideways, once, before the observation of its tick
            due = (self.kick_at == self.age).nonzero().squeeze(-1)
            if len(due):
                self.sim.qvel[due, 1] += self.kick[due].to(self.sim.qvel.dtype)

    def observe(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Actor input (80 evaluator features) and critic input (adds simulator truth)."""
        qpos, qvel = self.sim.qpos.float(), self.sim.qvel.float()
        angle = 2 * math.pi * self.tick / self.length
        gravity, joints = gravity_in_base(qpos[:, 3:7]), qpos[:, 7:] - self.default
        clock, zero = (
            torch.stack([angle.sin(), angle.cos()], -1),
            torch.zeros(len(qpos), 3, device=self.device),
        )
        jitter = lambda x, k: x + torch.randn_like(x) * self.noise * k
        actor = torch.cat(
            [
                jitter(qvel[:, 3:6], 4),
                jitter(gravity, 1),
                zero,
                clock,
                jitter(joints, 1),
                jitter(qvel[:, 6:], 4),
                self.prev,
            ],
            -1,
        )
        if (
            self.cfg.lag_fraction > 0
        ):  # Temple's sensor delay: last tick's noisy sensors, clock and actions current
            sensors = torch.cat([actor[:, :6], actor[:, 11:57]], -1)
            self.seen = sensors
            back = torch.minimum(self.lag, self.age)  # the first packet is all there is before that
            late = torch.where(
                (back > 0)[:, None],
                self.lagged[torch.arange(len(back), device=self.device), (back - 1).clamp(min=0)],
                sensors,
            )
            actor = torch.cat([late[:, :6], actor[:, 6:11], late[:, 6:], actor[:, 57:]], -1)
        if self.cfg.bias_fraction > 0:  # added after the noise, to the actor's sensors only
            actor = (
                actor
                + torch.nn.functional.pad(self.bias[:, :6], (0, 74))
                + torch.nn.functional.pad(self.bias[:, 6:], (11, 23))
            )
        ref = self.ref_qpos[self.tick]
        truth = torch.cat(
            [
                qvel[:, 3:6],
                gravity,
                joints,
                qvel[:, 6:] * 0.2,
                self.prev,
                qvel[:, :3],
                qpos[:, :3] - ref[:, :3] - torch.nn.functional.pad(self.shift, (0, 1)),
                up_vector(qpos[:, 3:7]) - self.ref_up[self.tick],
                qpos[:, 7:] - ref[:, 7:],
                self.contact,
                self.domain_scaled,
                self.noise * 40,
                self.push * 4,
                ((self.age + self.phase)[:, None] % 100) / 100,
                clock,
                *self._heading_error(qpos, self.tick),
                self.shift * 5,
            ],
            -1,
        )
        if self.extra:  # what the episode hides from the actor: bias scales, delay, its form, the last two outputs
            truth = torch.cat(
                [
                    truth,
                    self.bias_scale * 20,
                    self.delay[:, None].float(),
                    self.fresh[:, None].float(),
                    self.outputs[:, :2].flatten(1),
                ],
                -1,
            )
        if self.temple:  # the Temple conditions of the episode, for the critic only
            truth = torch.cat(
                [
                    truth,
                    self.lag[:, None].float(),
                    self.entry[:, None],
                    self.kick[:, None] * 10,
                    self.support[:, None] * 10,
                ],
                -1,
            )
        return actor, truth

    def oracle_obs(self) -> torch.Tensor:
        qpos, qvel = self.sim.qpos.float(), self.sim.qvel.float()
        return oracle_inputs(
            qvel[:, 3:6],
            gravity_in_base(qpos[:, 3:7]),
            qpos[:, 7:] - self.default,
            qvel[:, 6:],
            qvel[:, :3],
            self.domain_scaled,
            self.noise,
            self.push,
            ((self.age + self.phase)[:, None] % 100) / 100,
            self.bias_scale,
            self.delay[:, None].float(),
            self.fresh[:, None].float(),
            self.outputs[:, :2],
        )

    def _heading_error(
        self, qpos: torch.Tensor, tick: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w, x, y, z = qpos[:, 3:7].unbind(-1)
        error = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)) - self.ref_yaw[tick]
        return error.sin()[:, None], error.cos()[:, None]

    def delayed(self, action: torch.Tensor) -> torch.Tensor:
        """Queue this output and return the one the motors get: d ticks old, or the episode's first output before that."""
        first = (self.age == 0)[:, None, None]
        queued = torch.cat([action[:, None], self.outputs[:, :-1]], 1)
        self.outputs = torch.where(first, action[:, None].expand_as(self.outputs), queued)
        return self.outputs[torch.arange(len(action), device=self.device), self.delay]

    def step(
        self, action: torch.Tensor, mean: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """mean: the policy's mean output behind this sampled action; only soft_bonus reads it (without it, the action)."""
        output = action
        wanted = torch.clamp(
            self.default + self.scale * (action if mean is None else mean), self.lower, self.upper
        )
        self.change, self.command = (wanted - self.command).abs().amax(-1) * (self.age > 0), wanted
        if self.extra:
            action = self.delayed(output)
        target = torch.clamp(self.default + self.scale * action, self.lower, self.upper)
        if self.cfg.lag_fraction > 0:
            self.lagged = torch.cat([self.seen[:, None], self.lagged[:, :-1]], 1)
        if self.cfg.support_fraction > 0 or self.cfg.assist > 0:
            lift = torch.zeros_like(self.weight)
            if (
                self.cfg.support_fraction > 0
            ):  # the runner's support force, averaged over the tick's 10 physics steps
                lift = lift + self.support * (1 - (10 * self.age + 4.5) / 200).clamp(min=0.0)
            if (
                self.cfg.assist > 0
            ):  # training help only: a fading upward force while one foot is down
                lift = lift + self.cfg.assist * self.assist_scale * self.one_foot[self.tick]
            self.sim.xfrc[:, 1, 2] = (lift * self.weight).to(self.sim.xfrc.dtype)
        self.sim.step(target)
        qpos, qvel = self.sim.qpos.float(), self.sim.qvel.float()
        finite = torch.isfinite(qpos).all(-1) & torch.isfinite(qvel).all(-1)
        up = up_vector(qpos[:, 3:7])
        fell = ~finite | (qpos[:, 2] < 0.42) | (up[:, 2] < 0.45)
        terms, reward = self._reward(qpos, qvel, up, output)
        reward = torch.where(fell, torch.full_like(reward, -self.cfg.fall_penalty), reward)
        late = (fell & (self.age > 40)).nonzero().squeeze(-1)
        self.falls *= 0.999
        self.falls.index_add_(0, self.tick[late] // BIN, torch.ones(len(late), device=self.device))
        if self.extra:  # stale: the applied action is fed back; fresh: the latest output
            self.prev = torch.where(self.fresh[:, None], output, action)
            self.last_out = output.clone()
        else:
            self.prev = action.clone()
        touched = (
            ((self.contact * (1 - self.stance[self.tick])).amax(-1) > 0)
            & (self.tick >= HOLD_FROM[0])
            & (self.tick < self.cfg.touch_end)
        )
        if self.cfg.touch_ticks > 0:
            lifting = (self.tick >= HOLD_FROM[0]) & (self.tick < self.cfg.touch_end)
            terms["foot_up"], terms["in_lift"] = (lifting & ~touched).float(), lifting.float()
            self.down = torch.where(touched, self.down + 1, 0)
            terms["relift"] = (lifting & ~touched & self.was_down).float()
            self.was_down = touched
            touched = self.down > self.cfg.touch_ticks
        self.tick, self.age = self.tick + 1, self.age + 1
        done = fell | (self.tick >= self.length)
        if self.cfg.leave_end > 0:  # self.placed_off is of the pose just scored, at the tick before
            k = self.tick - 1
            left = (
                self.calm
                & (k >= LAND_HOLD)
                & (k <= self.cfg.place_end)
                & (self.placed_off > self.cfg.leave_end)
                & ~fell
            )
            terms["left"] = left.float()
            done = done | left
        if self.cfg.hold_drill:
            ended = self.tick >= self.cfg.drill_end
            terms["touched"], terms["held"] = (
                (touched & ~fell).float(),
                (ended & ~touched & ~fell).float(),
            )
            done = done | touched | ended
        if self.cfg.ladder_short > 0 or self.cfg.bank_cut > 0 or self.cfg.cut_at > 0:
            self.cut = self.short & (self.tick >= (self.cfg.bank_cut or SHORT_END)) & ~done
            if self.cfg.cut_at > 0:
                self.cut = self.cut | ((self.tick >= self.cfg.cut_at) & ~done)
            self.cut_truth, self.cut_tick = None, None
            if self.cut.any():
                now, self.tick = (
                    self.tick,
                    self.tick.clamp(max=self.length - 1),
                )  # worlds that just finished the dance have no next tick to look up
                self.cut_truth, self.cut_tick, self.tick = self.observe()[1], self.tick, now
            done = done | self.cut
        terms["fell"] = fell.float()
        if (
            self.cfg.ladder_fraction > 0
        ):  # shares of all steps: falls on the ladder, and steps spent on it
            terms["fell_ladder"], terms["on_ladder"] = (
                (fell & self.on_ladder).float(),
                self.on_ladder.float(),
            )
        self.reset(done.nonzero().squeeze(-1))
        return reward, done, terms

    def _balance(self, sensors: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """0.5 clamp(1 - d/0.25, 0, 1) + 0.5 exp(-(d/0.04)^2) on one-foot ticks, else 0; d (m) is how far the centre of
        mass is, horizontally, from its place over the standing foot in the guide (in the foot's own heading)."""
        offset = support_offset(sensors[:, self.com], sensors[:, self.sole], self.forward)
        d = ((offset - self.ref_support[k]).norm(dim=-1) * self.balance_feet[k]).sum(
            -1
        )  # one foot down: that foot's distance
        return (
            0.5 * (1 - d / 0.25).clamp(0, 1) + 0.5 * torch.exp(-(d / 0.04).square())
        ) * self.balance_feet[k].sum(-1)

    def _placed(self, qpos: torch.Tensor, sensors: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """clamp(1 - d / place_width, 0, 1) on ticks place_from to place_end, else 0; d is the raised foot's distance from its place in the guide."""
        points = sensors[:, self.sole]
        off = feet_place(qpos[:, 3:7], points) - self.ref_place[k]
        self.placed_off = off.norm(dim=-1)
        if self.cfg.place_height:
            off = torch.cat(
                [
                    off,
                    (points[:, 1, :, 2].mean(-1) - points[:, 0, :, 2].mean(-1) - self.ref_rise[k])[
                        :, None
                    ],
                ],
                -1,
            )
        return (1 - off.norm(dim=-1) / self.cfg.place_width).clamp(0, 1) * (
            (k >= self.cfg.place_from) & (k <= self.cfg.place_end)
        ).float()

    def _toe_out(self, points: torch.Tensor) -> torch.Tensor:
        """[n]: the right foot's heading from the left's, radians."""
        foot = (points * self.toe[:, None]).sum(-2)
        a = torch.atan2(foot[..., 1], foot[..., 0])
        return torch.remainder(a[:, 1] - a[:, 0] + math.pi, 2 * math.pi) - math.pi

    def _turned(self, qpos: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        """[n, 3]: headings of the left foot (heel to toe on the floor), of the pelvis and of the torso, radians."""
        w, x, y, z = qpos[:, 3:7].unbind(-1)
        foot = (points[:, 0] * self.toe[:, None]).sum(-2)
        c, s = (
            torch.cos(qpos[:, 7 + self.waist]),
            torch.sin(qpos[:, 7 + self.waist]),
        )  # the torso is the pelvis turned about its own z
        ahead, across = (
            (1 - 2 * (y * y + z * z), 2 * (w * z + x * y)),
            (2 * (x * y - w * z), 1 - 2 * (x * x + z * z)),
        )
        return torch.stack(
            [
                torch.atan2(foot[:, 1], foot[:, 0]),
                torch.atan2(ahead[1], ahead[0]),
                torch.atan2(c * ahead[1] + s * across[1], c * ahead[0] + s * across[0]),
            ],
            -1,
        )

    def _foot_near(
        self, qpos: torch.Tensor, sensors: torch.Tensor, k: torch.Tensor
    ) -> torch.Tensor:
        """clamp(1 - |feet gap - guide feet gap| / foot_width, 0, 1) on ticks 202-foot_end (default 0.30 m, 523), else 0. The gap is the left-minus-right
        sole centre in the pelvis frame (the world vector turned by the pelvis quaternion's inverse), y axis."""
        centre = sensors[:, self.sole].mean(-2)  # [n, 2, 3]
        v = centre[:, 0] - centre[:, 1]
        w, u = qpos[:, 3:4], -qpos[:, 4:7]  # conjugate quaternion
        tv = 2 * torch.cross(u, v, dim=-1)
        local = v + w * tv + torch.cross(u, tv, dim=-1)
        window = ((k >= 202) & (k <= self.cfg.foot_end)).float()
        return (1 - (local[:, 1] - self.ref_gap[k]).abs() / self.cfg.foot_width).clamp(
            0, 1
        ) * window

    def _reward(
        self, qpos: torch.Tensor, qvel: torch.Tensor, up: torch.Tensor, action: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        k = self.tick
        sensors = self.sim.sensors.float()
        force = sensors[:, self.touch]
        speed = sensors[:, self.vel][..., :2].norm(dim=-1)
        loaded = (force > 0).float()
        self.contact = (force.sum(-1) > 5.0).float()
        slip = (speed * loaded).sum(-1) / loaded.sum(-1).clamp(min=1)
        want = self.stance[k]
        error = qpos[:, 7:] - self.ref_qpos[k, 7:]
        tilt = torch.rad2deg(torch.acos((up * self.ref_up[k]).sum(-1).clamp(-1, 1)))
        scored_tilt = torch.rad2deg(torch.acos((up * self.scored_up[k]).sum(-1).clamp(-1, 1)))
        terms = {
            "joint": credit(
                torch.rad2deg((qpos[:, 7:] - self.scored_joints[k]).abs().mean(-1)), 5, 25
            ),
            "tilt": credit(scored_tilt, 5, 25),
            "contact": (self.contact == want).float().mean(-1),
            "slip": (credit(slip * 100, 3, 15) * self.contact * want).sum(-1)
            / want.sum(-1).clamp(min=1),
        }
        score = (
            0.45 * terms["joint"]
            + 0.20
            + 0.15 * terms["tilt"]
            + 0.10 * terms["contact"]
            + 0.10 * terms["slip"]
        )
        drift = (qpos[:, :2] - self.ref_qpos[k, :2] - self.shift).square().sum(-1)
        shaping = (
            0.30 * torch.exp(-error.square().mean(-1) / 0.03)
            + 0.20 * torch.exp(-(tilt / 10).square())
            + 0.10 * torch.exp(-drift / 0.06)
            + 0.10 * torch.exp(-(qpos[:, 2] - self.ref_qpos[k, 2]).square() / 0.003)
            + 0.10 * torch.exp(-(slip.square() * self.contact).sum(-1) / 0.02)
        )
        if self.cfg.turn:
            sin, cos = self._heading_error(qpos, k)
            swing = self.swing[k]
            shaping = (
                shaping
                + 0.35 * torch.exp(-torch.atan2(sin, cos)[:, 0].abs() / 0.6)
                + 0.15 * (swing * (1 - self.contact)).sum(-1)
            )
        if (
            self.cfg.lift_weight > 0
        ):  # share of the reference foot height reached, on feet the reference has up
            height = sensors[:, self.sole][..., 2].amin(-1) - 0.005
            goal = self.ref_sole[k]
            aloft = (1 - want) * (goal > 0.03).float()
            shaping = shaping + self.cfg.lift_weight * (
                (height.clamp(min=0) / goal.clamp(min=0.03)).clamp(max=1) * aloft
            ).sum(-1)
        previous = self.last_out if self.extra else self.prev
        rate = (action - previous).square().mean(-1) * (
            self.age > 0
        )  # the policy's own consecutive outputs
        cost = (
            0.06 * rate
            + 0.0004 * qvel[:, 6:].square().mean(-1)
            + 0.002 * qvel[:, 3:5].square().sum(-1)
        )
        extra = self.cfg.smooth * rate if self.cfg.smooth > 0 else 0.0
        paid = 1.0  # touch_ticks: the place, soft and turn bonuses stop while the foot that should be up is down
        if self.cfg.touch_ticks > 0:
            paid = (
                1
                - (self.contact * (1 - want)).amax(-1)
                * ((k >= HOLD_FROM[0]) & (k < self.cfg.touch_end)).float()
            )
        if self.cfg.smooth_max > 0:
            extra = extra + self.cfg.smooth_max * (
                (action - previous).square().amax(-1) * (self.age > 0)
            )
        if (
            self.cfg.pose_cost > 0
            or self.cfg.pump_cost > 0
            or self.cfg.cross_cost > 0
            or self.cfg.cross_bonus > 0
        ):  # the one-leg stand's shape: legs near the guide, standing leg still
            one = self.one_foot[k]
            if self.cfg.pose_cost > 0:
                off = (
                    (torch.rad2deg((qpos[:, 7:19] - self.ref_qpos[k, 7:19]).abs()) - 5.0)
                    .clamp(min=0)
                    .mean(-1)
                )
                extra = extra + self.cfg.pose_cost * off / 9.5 * one
            if (
                self.cfg.cross_cost > 0
            ):  # the raised leg turned in across the body: its hip yaw and roll (joints 1, 2 and 7, 8)
                hips = torch.rad2deg((qpos[:, 7:19] - self.ref_qpos[k, 7:19]).abs())[
                    :, [1, 2, 7, 8]
                ]
                raised = (1 - want).repeat_interleave(2, dim=-1)
                extra = (
                    extra
                    + self.cfg.cross_cost
                    * ((hips - 5.0).clamp(min=0) * raised).sum(-1)
                    / 2
                    / 9.5
                    * one
                )
            if (
                self.cfg.cross_bonus > 0
            ):  # reward the raised leg's hip yaw and roll for nearing the guide (a cost made falling cheaper)
                err = torch.rad2deg((qpos[:, 7:19] - self.ref_qpos[k, 7:19]).abs())
                raised = 1 - want  # [n, 2]: left, right
                near = (1 - err / 30.0).clamp(0, 1)
                yaw = near[:, 2] * raised[:, 0] + near[:, 8] * raised[:, 1]
                roll = near[:, 1] * raised[:, 0] + near[:, 7] * raised[:, 1]
                extra = extra - self.cfg.cross_bonus * (1.0 * yaw + 0.4 * roll) * one
            if self.cfg.pump_cost > 0:
                stand = want.repeat_interleave(6, dim=-1)
                fast = (qvel[:, 6:18].abs() - self.ref_qvel[k, 6:18].abs()).clamp(min=0)
                extra = extra + self.cfg.pump_cost * (fast * stand).sum(-1) / 6 * one
        if (
            self.cfg.stand_cost > 0
        ):  # a quiet stand: the standing ankle at the guide's pitch and roll, not knee pumping
            one = self.one_foot[k]
            err = (
                torch.rad2deg((qpos[:, 7:19] - self.ref_qpos[k, 7:19]).abs())
                .view(-1, 2, 6)[..., 4:6]
                .mean(-1)
            )  # [n, 2 legs]
            ankle = ((err - 3.0).clamp(min=0) * want).sum(
                -1
            )  # the standing leg (labelled down) on one-foot ticks
            extra = extra + self.cfg.stand_cost * ankle / 9.5 * one
        if self.cfg.balance_bonus > 0:
            extra = extra - self.cfg.balance_bonus * self._balance(sensors, k)
        if self.cfg.place_bonus > 0:  # the raised foot brought across to its place in the guide
            placed = self._placed(qpos, sensors, k)
            extra = extra - self.cfg.place_bonus * placed * paid
            terms["placed"], terms["in_window"] = (
                placed,
                ((k >= self.cfg.place_from) & (k <= self.cfg.place_end)).float(),
            )
        if self.cfg.upright_bonus > 0:
            inside = ((k >= self.cfg.upright_window[0]) & (k <= self.cfg.upright_window[1])).float()
            off = torch.rad2deg(
                torch.acos(
                    (gravity_in_base(qpos[:, 3:7]) * gravity_in_base(self.ref_qpos[k, 3:7]))
                    .sum(-1)
                    .clamp(-1, 1)
                )
            )
            extra = (
                extra
                - self.cfg.upright_bonus
                * (0.5 * (1 - off / 15).clamp(0, 1) + 0.5 * torch.exp(-(off / 4).square()))
                * inside
            )
            terms["lean_off"], terms["in_upright"] = off * inside, inside
        if (
            self.cfg.soft_bonus > 0
        ):  # gentle motion: a bonus, never a cost, so that falling early does not pay
            inside = ((k >= self.cfg.soft_window[0]) & (k <= self.cfg.soft_window[1])).float()
            fast = torch.stack(
                [qvel[:, 6:].abs().amax(-1), qvel[:, 15].abs(), qvel[:, 16].abs()]
            )  # any joint, the right knee, the right ankle pitch
            soft = (
                0.5 / (1 + (self.change / 0.7).square())
                + 0.5 * (1 / (1 + (fast / 6.0).square())).mean(0)
            ) * inside
            extra = extra - self.cfg.soft_bonus * soft * paid
            terms["soft"], terms["in_soft"] = soft, inside
        if self.cfg.ease_bonus > 0:
            inside = ((k >= self.cfg.soft_window[0]) & (k <= self.cfg.soft_window[1])).float()
            down = (-sensors[:, self.vel][:, 1, ..., 2].reshape(len(k), -1).amin(-1) - 0.3).clamp(
                min=0
            )  # its fastest sole point
            extra = extra - self.cfg.ease_bonus * inside / (1 + (down / 0.3).square())
            terms["land_speed"] = (down + 0.3 * (down > 0).float()) * inside
        if (
            self.cfg.turn_bonus > 0
        ):  # no spin on the planted foot, and the pelvis turning as far as the dance's
            off = self._turned(qpos, sensors[:, self.sole]) - self.ref_turn[k]
            self.turn_start = torch.where((self.age == 0)[:, None], off, self.turn_start)
            off = torch.remainder(off - self.turn_start + math.pi, 2 * math.pi) - math.pi
            if self.cfg.turn_joints:
                off = torch.cat(
                    [off[:, :1], error[:, [2, self.waist, 6, 9][: len(self.cfg.turn_weights) - 1]]],
                    -1,
                )  # joint order: 2 left hip yaw, 6 right hip pitch, 9 right knee
            elif len(self.cfg.turn_weights) == 4:
                toe = self._toe_out(sensors[:, self.sole]) - self.ref_toe[k]
                off = torch.cat(
                    [off, (torch.remainder(toe + math.pi, 2 * math.pi) - math.pi)[:, None]], -1
                )
                terms["toe_out"] = off[:, 3].abs()
            near = torch.exp(-off.abs() / 0.35)
            extra = (
                extra
                - self.cfg.turn_bonus
                * (near * self.turn_share).sum(-1)
                * ((k >= self.cfg.turn_window[0]) & (k <= self.cfg.turn_window[1])).float()
                * paid
            )
            terms["foot_turn"], terms["body_turn"], terms["torso_turn"] = (
                off[:, :3].abs().unbind(-1)
            )
            if off.shape[1] > 4:
                terms["raised_hip"], terms["raised_knee"] = off[:, 3].abs(), off[:, 4].abs()
        if (
            self.cfg.foot_bonus > 0
        ):  # where the raised foot is, sideways from the standing one, against the guide (the cross)
            extra = extra - self.cfg.foot_bonus * self._foot_near(qpos, sensors, k)
        if (
            self.cfg.plant_cost > 0
        ):  # a planted foot the reference has up costs this much per tick, outside the clamp
            aloft = (1 - want) * (self.ref_sole[k] > 0.03).float()
            if (
                self.cfg.plant_quiet
            ):  # a touch-down is the only recovery after a push on one leg, and from a pose start
                pushed = (self.push[:, 0] > 0) & (self.age >= 10) & ((self.age - 10) % 100 < 40)
                aloft = aloft * (~pushed & (self.age >= 40)).float()[:, None]
            if (
                self.cfg.tip_quiet > 0
            ):  # a catching touch-down is free while the body tips sideways off the guide
                tip = (
                    gravity_in_base(qpos[:, 3:7])[:, 1]
                    - gravity_in_base(self.ref_qpos[k, 3:7])[:, 1]
                ).abs()
                aloft = aloft * (tip <= self.cfg.tip_quiet).float()[:, None]
            if self.cfg.plant_height:
                height = sensors[:, self.sole][..., 2].amin(-1) - 0.005
                ratio = height.clamp(min=0) / self.ref_sole[k].clamp(min=0.03)
                short = (
                    (1 - ratio).abs().clamp(0, 1)
                    if self.cfg.plant_band
                    else (1 - ratio).clamp(0, 1)
                )
                cost = cost.clamp(max=0.6) + self.cfg.plant_cost * (short * aloft).amax(-1)
            else:
                cost = cost.clamp(max=0.6) + self.cfg.plant_cost * (self.contact * aloft).amax(-1)
            if (
                self.cfg.label_cost > 0
            ):  # a foot labelled off while the other is labelled down: contact costs this much
                # (with --lean the left sole in 480-523 is 3.0-4.1 cm, so the plant cost already covers 43 of those 44 ticks
                # with a 4 cm target, and policies still stand on it; this adds a contact cost on top, by label only)
                low = (1 - want) * want.flip(-1) * (self.age >= 40).float()[:, None]
                if self.cfg.label_low:  # only where the reference sole is under 3 cm
                    low = low * (self.ref_sole[k] <= 0.03).float()
                cost = cost + self.cfg.label_cost * (self.contact * low).amax(-1)
            if (
                self.cfg.down_cost > 0
            ):  # land on time: a foot held up where the reference has it on the floor
                feet = (sensors[:, self.sole][..., 2].amin(-1) - 0.005).clamp(min=0)  # per foot
                down = (self.ref_sole[k] < 0.015).float() * (self.age >= 40).float()[:, None]
                cost = cost + self.cfg.down_cost * (((feet - 0.02) / 0.05).clamp(0, 1) * down).amax(
                    -1
                )
            return terms, score + shaping - cost - extra
        return terms, score + shaping - cost.clamp(max=0.6) - extra
