"""Rfs-LandRoll-1A75-MicroDuck (Part 4 step 1b): from the leap's landing on the far lip, roll
forward over the head in the duck's own frame, stand up, stay out of the pit.

The jump stays E3 (leapspot2_1a75 iteration 1500); this policy takes over from it near the first
far touch (in the CPU chain: chain.Trial post phase, post_onnx = this task's export), and
Pollen's velstand.onnx stands it and walks it on afterwards. The owner's gate (data/STATE.md
Part 4) scores the roll in the duck's own frame, Pollen's way: landing_roll.score(axis="pollen").

Built from 03's sprint cfg (1.75 A backlash robot, BAM, the DR / obs noise / delay stack, the
61-D actor and 76-D critic, the regularisers), so the observation is the shared 61-D layout. On
top:
  terrain   the leap tile (leap_terrain.py), one row per gap width the bank holds (BANK_WIDTHS:
            22.5 / 25 / 27.5 cm), the landing platform with the pit behind it
  spawn     reset_landroll_state (mdp_landroll): BANK_PROB of the episodes start from a CPU
            chain landing state (landing_bank.py -> landroll_bank.py: E3 at 1.75 A, the
            state at control step k_touch + o, o in -5..+5) at the far edge of a tile of its own
            width, heading and joints as recorded; HANDOFF_SHARE of those at the gate's hand-off
            offset HANDOFF_OFFSET, the rest spread over the other offsets. The other episodes are
            Pollen's own spawns (reset_roulade_state, its final-stage mix: standing 0.8,
            mid-roll 0.2), moved onto the landing platform 0.35-0.70 m past the edge, so the
            standing roll stays trained.
  hand-off  the bank state's last action (and the one before) restored into the action
            manager and the actuator delay buffers (LandRollHandoffCommand): the chain carries
            the leap's last action over at the swap
  command   all zero for the actor, as the roulade was trained (twist ~0, its own tiny ranges;
            head / body slots zero-padded: roulade.onnx's normaliser std is 0 on obs 51-60, so a
            non-zero there would read x100). Critic: the COM x past the far edge in head slot 0
            (privileged)
  rewards   Pollen's roulade set (microduck_roulade_env_cfg, mdp.py "roulade" section), its own
            functions and weights, STAND_Z = 03's measured stand height (0.1157 m, step 0:
            velstand.onnx at zero, as trained, on this robot; the vendor's 0.115 is its own):
              roulade_progress 8 (support-gated, flatness-weighted own-frame omega_y frontier,
              paid <= 5 rad/s), roulade_overspeed -0.1, roulade_head_pivot 0.5, the
              completion-gated landing set (landing_composite 4, upright_after_roll 1.5,
              height_after_roll 1, landing_sharp 2, stand_tax 5 [self-negating: +weight],
              rise_velocity 0.75), straightness (sagittal -0.1, lateral_vel -0.5, flatness -0.5)
            and its regularisers at their FINAL curriculum stage (the warm-started actor was
            trained under them, AGENTS.md "warm start"): action_rate -0.4, arrival_damping
            -0.05, joint_torque_rate -1e-3, gentle_landing +0.005 (self-negating), body_ang_vel
            -0.002, angular_momentum -0.001, self_collisions -0.1, dof_pos_limits (the sprint's)
            Added:
              fall          FALL_W x is_terminated: -10 units per pit fall (more than a whole
                            roll's progress pay, 8, so no roll is worth a fall)
              landroll_away +W_AWAY per AWAY_CAP (10 cm) of new record of the COM x past the far
                            edge, capped there, clawed back on a pit fall: the CPU landings sit
                            on the lip (median first contact +1.2 mm, step 0) and Pollen's roll
                            sent 52 of 57 back into the gap (step 1a); the pit fall alone is a
                            sparse, late signal, this pays the first move away from the edge
                            (at most 2 units an episode, a quarter of the roll's progress pay)
  head      the head_ground_contact sensor (jaw_soft vs the terrain) is re-added under the
            vendor's name (load-bearing: mdp._update_roulade_accum reads it for the head-top
            latch; JumpHigh had removed it)
  ends      fell_in_pit (trunk 3 cm below the platform tops), nan_state, time_out (5 s)
  accumulator  bank spawns start from the CPU gate's own running sum at that state (from the
            take-off, support-gated: ~0 at the first touch, since flight adds nothing), its
            frontier and its head latch (False on every state recorded so far), so the training
            reward and the gate count the same rotation; Pollen spawns as the vendor seeds them
            (standing 0, mid-roll = the spawn pitch, latch on).
PPO: the sprint's runner cfg (the roulade's 512-256-128 ELU, obs normalisation, mirror loss;
entropy 0.002, 02 gap v2's lesson) under CriticWarmupRunner (train_landroll.py --critic-warmup);
the actor warm-starts from roulade.onnx (train_landroll.py init).
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import rewards as mj_rewards
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_roulade_env_cfg import (
    LANDING_GATE_HI,
    LANDING_GATE_LO,
    MIDROLL_OMEGA_RANGE,
    MIDROLL_PITCH_MAX,
    MIDROLL_PITCH_MIN,
    RISE_GATE_HI,
    RISE_GATE_LO,
    TUCK_OVERRIDES,
)
from rfs_duck_tasks.robot import BAM_DEFAULT_CURRENT_A

from rfs_sprint_tasks.tasks import mdp_landroll, mdp_leap
from rfs_sprint_tasks.tasks.leap_env_cfg import DEMO_CURRENT_A
from rfs_sprint_tasks.tasks.leap_terrain import TILE_SIZE, RunupGapTerrainCfg
from rfs_sprint_tasks.tasks.sprint_env_cfg import _rl_cfg, make_sprint_env_cfg
from rfs_sprint_tasks.tasks.warmup import CriticWarmupRunner  # noqa: F401  (the task's runner)

BANK_DIR = Path(__file__).resolve().parents[2] / "data/bank"
TASK_LANDROLL_1A75 = "Rfs-LandRoll-1A75-MicroDuck"
LANDROLL_TASKS = {TASK_LANDROLL_1A75: (BAM_DEFAULT_CURRENT_A, "landing_e3")}
# pilot 2 (STATE.md, fixed before the run): + the end-of-episode outcome for bank spawns
TASK_LANDROLL2_1A75 = "Rfs-LandRoll2-1A75-MicroDuck"
LANDROLL2_TASKS = {TASK_LANDROLL2_1A75: (BAM_DEFAULT_CURRENT_A, "landing_e3")}
# step 1b-D: DEMO ONLY, sim only; the real XL330 may not take 2.5 A (owner 2026-12-04, as
# leap_env_cfg.DEMO_CURRENT_A). LandRoll2 unchanged (outcome term, finite horizon, the critic's
# time-left and spawn flag) with the robot's servos at 2.5 A and the bank recorded from E4
# (leapspot2_2a5_demo iteration 700) in the CPU chain at 2.5 A (landing_bank.py --demo-2a5 ->
# data/bank/landing_e4.pt). STAND_Z stays 0.1157 m (measured at 1.75 A; the gate scores with the
# same value). The warm-start actor (roulade.onnx) was trained at 1.75 A-class servos.
TASK_LANDROLL2_2A5_DEMO = "Rfs-LandRoll2-2A5-Demo-MicroDuck"
LANDROLL2_DEMO_TASKS = {TASK_LANDROLL2_2A5_DEMO: (DEMO_CURRENT_A, "landing_e4")}
# step 1b-R (STATE.md "owner: FALLBACK, REDESIGNED", fixed): LandRoll2 (outcome, finite horizon,
# the critic's time-left + spawn flag) + a potential-based crawl term for the COM's first
# CRAWL_CAP (0.4 m) past the far edge, clawed back on a pit fall; a 6 s episode; terrain rows at
# the bank's widths (20 / 22.5 cm); the bank landing_e3r = E3's CPU landings at 20 and 22.5 cm,
# feet / leg first only (landroll_bank.py build --landroll-r).
#   W_CRAWL 4 units for the 0.4 m (10 units / m). Why that size (arithmetic, not measured):
#   - half the roll's progress pay (roulade_progress 8 for a full turn): the roll stays the prize;
#   - under a pit fall (FALL_W: -10), and a crawl that ends in the pit is clawed back: no crawl is
#     worth risking the pit;
#   - above what a ~2 s crawl costs in the regularisers that bite on it: roulade_lateral_vel -0.5 x
#     v_y^2 at 0.2 m/s all lateral (the landings are yawed ~67 deg) is 0.04 units over 2 s;
#     roulade_sagittal -0.1 x (w_x^2 + w_z^2) at 1 rad/s is 0.2; action_rate -0.4 x |da|^2 at 0.1
#     to 0.3 rad per joint per step is 0.1 to 1.0; flatness (-0.5 on its side) is paid lying still;
#   - on top of landroll_away (2 units for the COM's first 10 cm, kept unchanged: it overlaps the
#     crawl's first 10 cm, which then pays 3 units).
#   Discounting (gamma 0.99): paid over the first ~2 s it is worth ~1.5-4 at the spawn, the
#   outcome at 6 s ~ +1 / -0.5 (0.99^300 = 0.05): the critic sees the crawl first, by design (the
#   feasibility search's recoveries all crawled first).
TASK_LANDROLL3_1A75 = "Rfs-LandRoll3-1A75-MicroDuck"
LANDROLL3_TASKS = {TASK_LANDROLL3_1A75: (BAM_DEFAULT_CURRENT_A, "landing_e3r")}
LANDROLL3_WIDTHS = (0.20, 0.225)
LANDROLL3_EPISODE_S = 6.0
W_CRAWL = 4.0
OUTCOME_WIN, OUTCOME_LOSE = 20.0, -10.0  # units at the time-out (lose = a pit fall's FALL_W)
UPRIGHT_Z_FRAC = 0.9  # landing_roll.UPRIGHT_Z_FRAC: the gate's z >= 0.9 x stand height
EPISODE_LENGTH_S = 5.0  # the vendor's (a paced roll ~2 s + rise ~1.5 s + settle)
STAND_Z = 0.1157  # m: step 0, velstand.onnx at zero command, as trained, 1.75 A, this robot
BANK_WIDTHS = (0.225, 0.25, 0.275)  # m: the gaps the bank's landings crossed (one row each)
BANK_PROB = 0.85
HANDOFF_OFFSET = 0  # control steps from k_touch: the gate's hand-off (RESUME.txt: declared)
HANDOFF_SHARE = 0.5
FALL_W = -500.0  # x dt (0.02) = -10 units per pit fall
W_AWAY = 2.0  # units for the first AWAY_CAP of COM x past the far edge
NCONMAX = 128
_LEG_JOINTS = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]  # vendor roulade: servo-index keyed
# Pollen's spawn at its final curriculum stage (roulade_spawn_mix from 6000 iterations on)
POLLEN_SPAWN = dict(
    standing_prob=0.8, midroll_prob=0.2, standing_z_min=0.11, standing_z_max=0.12,
    standing_tilt_max=math.radians(5.0), forward_vel_range=(0.0, 0.0),
    midroll_pitch_min=MIDROLL_PITCH_MIN, midroll_pitch_max=MIDROLL_PITCH_MAX,
    midroll_z_min=0.05, midroll_z_max=0.10, midroll_omega_range=MIDROLL_OMEGA_RANGE,
    tuck_overrides=TUCK_OVERRIDES, tuck_factor_range=(0.3, 1.0), joint_noise_std=0.08,
)  # fmt: skip
# the roulade's regularisers at their final curriculum stage (microduck_roulade_env_cfg)
FINAL_WEIGHTS = dict(action_rate_l2=-0.4, arrival_damping=-0.05, joint_torque_rate_l2=-1e-3,
                     gentle_landing=0.005)  # fmt: skip
COM_RANGE, HEAD_COM_RANGE = 0.015, 0.01  # the DR curricula's final ranges
# sprint-only terms that go (the roulade set comes in)
_SPRINT_REWARDS = ("sprint_progress", "yaw_rate_l2", "fall")
_ROULADE_TWIST = dict(lin_vel_x=(-0.01, 0.01), lin_vel_y=(-0.01, 0.01), ang_vel_z=(-0.05, 0.05))


def bank_path(name: str) -> str:
    return str(BANK_DIR / f"{name}.pt")


def _rt(func, w, /, **params) -> RewardTermCfg:
    return RewardTermCfg(func=func, weight=w, params=params)


def make_landroll_env_cfg(
    play: bool = False,
    max_current: float = BAM_DEFAULT_CURRENT_A,
    bank: str = "landing_e3",
    *,
    fixed_widths: tuple[float, ...] = BANK_WIDTHS,
    bank_prob: float = BANK_PROB,
    handoff_offset: int = HANDOFF_OFFSET,
    handoff_share: float = HANDOFF_SHARE,
    away: bool = True,
    outcome: bool = False,
    crawl: bool = False,
    episode_length_s: float = EPISODE_LENGTH_S,
) -> ManagerBasedRlEnvCfg:
    """`bank_prob` / `handoff_offset` / `handoff_share`: the spawn mix (eval: bank_prob 1.0,
    handoff_share 1.0 replays one hand-off). `away`: the edge term and its clawback.

    `outcome` (pilot 2, Rfs-LandRoll2): + landroll_outcome, on the time-out step of a bank spawn
    OUTCOME_WIN if the own-frame roll reached 270 deg with the head latch and the duck has been
    upright (tilt < 20 deg, trunk z >= 0.9 x STAND_Z) for >= 1 s since, else OUTCOME_LOSE.
    Two changes the term needs to work (nothing else in the reward changes):
      is_finite_horizon  the time-out ends the task: no gamma V(s) bootstrap added to the
                         time-out step's reward (mjlab's default bootstraps time-outs, which on
                         a step that pays a terminal +20 / -10 would chase r + gamma V and count
                         the outcome again and again)
      critic obs         head_command slots 1 / 2 = episode share left / bank-spawn flag
                         (mdp_landroll.edge_time_obs), so the value sees the end and whether it
                         pays; the actor's obs is unchanged

    `crawl` (step 1b-R, Rfs-LandRoll3): + landroll_crawl (W_CRAWL x the potential difference of
    clip(COM x - x_far, 0, CRAWL_CAP) / CRAWL_CAP) and its clawback on a pit fall, + the
    landroll_crawl_stats log. `episode_length_s`: the episode (and the twist's resampling time)."""
    cfg = make_sprint_env_cfg(play=play, max_current=max_current, upright=False)
    cfg.episode_length_s = episode_length_s
    cfg.sim.nconmax = max(cfg.sim.nconmax or 0, NCONMAX)

    # --- terrain: the leap tile, one row per bank width ------------------------------------
    terrain = cfg.scene.terrain
    terrain.terrain_type = "generator"
    terrain.terrain_generator = TerrainGeneratorCfg(
        size=TILE_SIZE, curriculum=True, num_rows=len(fixed_widths), num_cols=1,
        border_width=0.0, difficulty_range=(0.0, 1.0),
        sub_terrains={"leap_0": RunupGapTerrainCfg(fixed_widths=fixed_widths)}, seed=0,
    )  # fmt: skip
    terrain.max_init_terrain_level = None  # every row from the start (no curriculum)

    # --- sensors: + the roulade's head-ground contact (its vendor name is load-bearing) -------
    head = ContactSensorCfg(
        name="head_ground_contact",
        primary=ContactMatch(mode="body", pattern="jaw_soft", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",), reduce="none", num_slots=1,
    )  # fmt: skip
    cfg.scene.sensors = (*cfg.scene.sensors, head)

    # --- rewards ------------------------------------------------------------------------------
    for name in _SPRINT_REWARDS:
        cfg.rewards.pop(name, None)
    m = microduck_mdp
    gate = dict(gate_lo=LANDING_GATE_LO, gate_hi=LANDING_GATE_HI)
    trunk = SceneEntityCfg("robot", body_names=("trunk_base",))
    cfg.rewards.update({
        "roulade_progress": _rt(m.roulade_progress, 8.0, target_angle=2 * math.pi,
                                max_paid_rate=5.0),
        "roulade_overspeed": _rt(m.roulade_overspeed_penalty, -0.1, omega_max=7.0),
        "roulade_head_pivot": _rt(m.roulade_head_pivot, 0.5, sensor_name=head.name,
                                  angle_lo=math.radians(30.0), angle_hi=math.radians(240.0),
                                  rate_norm=2.0),
        "roulade_landing_composite": _rt(m.roulade_landing_composite, 4.0,
                                         target_height=STAND_Z, height_std=0.04,
                                         upright_std=0.40, pose_std=0.40,
                                         joint_indices=_LEG_JOINTS, target_overrides=None,
                                         **gate),
        "roulade_upright_after_roll": _rt(m.roulade_upright_after_roll, 1.5, **gate),
        "roulade_height_after_roll": _rt(m.roulade_height_after_roll, 1.0,
                                         target_height=STAND_Z, std=0.04, **gate),
        "roulade_landing_sharp": _rt(m.roulade_landing_sharp, 2.0, target_height=STAND_Z,
                                     height_std=0.015, upright_std=0.3, **gate),
        "roulade_stand_tax": _rt(m.roulade_stand_tax, 5.0, target_height=STAND_Z, **gate),
        "roulade_rise_velocity": _rt(m.roulade_rise_velocity, 0.75, max_height=STAND_Z + 0.01,
                                     gate_lo=RISE_GATE_LO, gate_hi=RISE_GATE_HI),
        "roulade_sagittal": _rt(m.roulade_sagittal_penalty, -0.1),
        "roulade_lateral_vel": _rt(m.roulade_lateral_velocity_penalty, -0.5),
        "roulade_flatness": _rt(m.roulade_flatness_penalty, -0.5),
        "arrival_damping": _rt(m.body_ang_vel_at_height, FINAL_WEIGHTS["arrival_damping"],
                               height_low=0.09, height_high=0.11, tilt_full_deg=20.0,
                               tilt_zero_deg=45.0, asset_cfg=trunk),
        # self-negating (returns -|a_z|) -> POSITIVE weight
        "gentle_landing": _rt(m.trunk_vertical_accel_penalty, FINAL_WEIGHTS["gentle_landing"],
                              asset_cfg=SceneEntityCfg("robot", body_names=("trunk_base",))),
    })  # fmt: skip
    cfg.rewards["action_rate_l2"].weight = FINAL_WEIGHTS["action_rate_l2"]
    cfg.rewards["joint_torque_rate_l2"].weight = FINAL_WEIGHTS["joint_torque_rate_l2"]
    if away:
        cfg.rewards["landroll_away"] = _rt(mdp_landroll.landroll_away, W_AWAY)
        cfg.rewards["landroll_away_clawback"] = _rt(mdp_landroll.landroll_away_clawback, -1.0,
                                                    weight=W_AWAY)  # fmt: skip
    cfg.rewards["fall"] = RewardTermCfg(func=mj_rewards.is_terminated, weight=FALL_W)

    # --- terminations -------------------------------------------------------------------------
    cfg.terminations["fell_in_pit"] = TerminationTermCfg(func=mdp_leap.fell_in_pit)

    # --- spawn: the sprint's goes, the landing bank (+ Pollen's) comes in last ----------------
    del cfg.events["reset_sprint"]
    cfg.events["reset_landroll"] = EventTermCfg(
        func=mdp_landroll.reset_landroll_state, mode="reset",
        params={"bank_path": bank_path(bank), "bank_prob": bank_prob,
                "main_offset": handoff_offset, "main_share": handoff_share,
                "pollen": dict(POLLEN_SPAWN)},
    )  # fmt: skip
    cfg.commands["handoff"] = mdp_landroll.LandRollHandoffCommandCfg(
        resampling_time_range=(1e9, 1e9)
    )

    # --- command: zero for the actor (the roulade's own tiny twist ranges), critic edge obs ---
    tw = cfg.commands["twist"]
    for k, v in _ROULADE_TWIST.items():
        setattr(tw.ranges, k, v)
    tw.resampling_time_range = (episode_length_s, episode_length_s * 2)
    cfg.observations["actor"].terms["head_command"] = ObservationTermCfg(
        func=microduck_mdp.zero_command_padding, params={"dim": 4}
    )
    cfg.observations["critic"].terms["head_command"] = ObservationTermCfg(
        func=mdp_landroll.edge_obs
    )

    # --- curricula: the DR ramps and the regularisers at their final stage; logging ----------
    cfg.curriculum["com_range"].params["range_stages"] = [{"step": 0, "range": COM_RANGE}]
    cfg.curriculum["head_com_range"].params["range_stages"] = [{"step": 0, "range": HEAD_COM_RANGE}]
    cfg.curriculum["action_rate_weight"].params["weight_stages"] = [
        {"step": 0, "weight": FINAL_WEIGHTS["action_rate_l2"]}
    ]
    cfg.curriculum["torque_rate_weight"].params["weight_stages"] = [
        {"step": 0, "weight": FINAL_WEIGHTS["joint_torque_rate_l2"]}
    ]
    if not play:
        cfg.curriculum["landroll_stats"] = CurriculumTermCfg(func=mdp_landroll.landroll_stats)

    # --- pilot 2: the end-of-episode outcome --------------------------------------------------
    if outcome:
        cfg.rewards["landroll_outcome"] = _rt(mdp_landroll.landroll_outcome, 1.0,
                                              win=OUTCOME_WIN, lose=OUTCOME_LOSE,
                                              z_min=UPRIGHT_Z_FRAC * STAND_Z)  # fmt: skip
        cfg.is_finite_horizon = True
        cfg.observations["critic"].terms["head_command"] = ObservationTermCfg(
            func=mdp_landroll.edge_time_obs
        )
        if not play:
            cfg.curriculum["landroll_outcome_stats"] = CurriculumTermCfg(
                func=mdp_landroll.landroll_outcome_stats
            )

    # --- step 1b-R: the crawl ------------------------------------------------------------------
    if crawl:
        cap = mdp_landroll.CRAWL_CAP
        cfg.rewards["landroll_crawl"] = _rt(mdp_landroll.landroll_crawl, W_CRAWL, cap=cap)
        cfg.rewards["landroll_crawl_clawback"] = _rt(mdp_landroll.landroll_crawl_clawback, -1.0,
                                                     weight=W_CRAWL, cap=cap)  # fmt: skip
        if not play:
            cfg.curriculum["landroll_crawl_stats"] = CurriculumTermCfg(
                func=mdp_landroll.landroll_crawl_stats
            )
    return cfg


def make_landroll3_env_cfg(play: bool = False, max_current: float = BAM_DEFAULT_CURRENT_A,
                           bank: str = "landing_e3r", **kw) -> ManagerBasedRlEnvCfg:  # fmt: skip
    """Rfs-LandRoll3 (step 1b-R): LandRoll2 + the crawl, a 6 s episode, rows at 20 / 22.5 cm.
    kw: make_landroll_env_cfg's keywords (eval: bank_prob, handoff_share)."""
    kw = {"fixed_widths": LANDROLL3_WIDTHS, "episode_length_s": LANDROLL3_EPISODE_S, **kw}
    return make_landroll_env_cfg(play=play, max_current=max_current, bank=bank, outcome=True,
                                 crawl=True, **kw)  # fmt: skip


RL_CFGS = {
    TASK_LANDROLL_1A75: dataclasses.replace(
        _rl_cfg("rfs_landroll_1a75"), max_iterations=1500, save_interval=100
    ),
    TASK_LANDROLL2_1A75: dataclasses.replace(
        _rl_cfg("rfs_landroll2_1a75"), max_iterations=1500, save_interval=100
    ),
    TASK_LANDROLL2_2A5_DEMO: dataclasses.replace(  # DEMO ONLY, sim only (2.5 A)
        _rl_cfg("rfs_landroll2_2a5_demo"), max_iterations=1500, save_interval=100
    ),
    TASK_LANDROLL3_1A75: dataclasses.replace(
        _rl_cfg("rfs_landroll3_1a75"), max_iterations=1500, save_interval=100
    ),
}
