"""Rfs-Leap-*-MicroDuck: take over from the sprint before a gap, cross it, land in any pose, stay.

Three tasks, one per run-up the leap is chained to (each warm-starts from that sprint's .pt):
  Rfs-Leap-Upright-MicroDuck     1.0 A, run-up = sprint upright iteration 800
  Rfs-Leap-Any-MicroDuck         1.0 A, run-up = sprint any-pose iteration 700
  Rfs-Leap-Any-1A75-MicroDuck    1.75 A, run-up = sprint any-pose 1.75 A iteration 1499
The leap itself is any pose in all three (no tilt termination, no upright terms).

Built from the sprint cfg (any pose), so the 61-D actor, 76-D critic, DR / noise / delay stack,
robot, regularisers and the constant twist command (vx 0.4) are the sprint's, and the sprint
checkpoint loads strictly. On top:
  terrain   a curriculum grid of leap tiles (leap_terrain.py, leap_geometry.py): 1.6 m run-up,
            gap 5-50 cm (NUM_LEVELS rows), landing box filling the tile, 0.30 m pit, 1.2 m wide
  spawn     a bank state (record_bank.py: the frozen sprint from a standing start, t in
            [0, 3] s) put d0 ~ U(D0_RANGE) before the take-off edge; the hand-off command term
            restores its last action after mjlab's action-manager reset
  command   head_command slot 0 (actor 51, critic 66) = the live distance to the edge (m),
            clipped to DIST_CLIP; no gap width: the leap always goes as far as it can
  rewards   leap_progress  +PROGRESS_W per 5 cm of the COM record past the take-off edge
                           while the COM is still REACH_Z (5 cm) above the platform tops,
                           capped 5 cm past the far edge (stopping short pays 0)
            leap_landed    +LANDED_W once: crossed and at rest for 0.5 s
            leap_clawback  on a termination, the landing bonus if it was paid (v2: the reach
                           stays; v1 clawed it back too, so a miss netted -5 however far it got,
                           and the pilot learned no lift: COM rise 0 cm in 20/20 CPU trials)
            fall           FALL_W x is_terminated: -5 units per pit fall
            + the sprint's regularisers (action_rate_l2 constant -0.05, entropy 0.002: 02 v2)
            minus sprint_progress and yaw_rate_l2
  ends      fell_in_pit (trunk 3 cm below the platform tops), nan_state, time_out
  curriculum  leap_levels: up a row when an episode ends crossed, down on a pit fall, 20 %
            explore on harder rows

Why progress counts only past the edge: stopping short earns 0, every attempt earns its reach
and a cross adds the landing bonus, while a miss pays reach - 5 (below any cross: it reaches at
most as far); paying the run-up too would make a stop before the edge safer than an attempt
(02 v1's collapse).

Reward v3, the real jump (Rfs-LeapJump-MicroDuck 1.0 A / bank any_1a0, Rfs-LeapJump-1A75-
MicroDuck 1.75 A / bank any_1a75; warm-started from the v2 leap checkpoints): v2 policies dived
(COM falling at take-off, no flight). Same env, obs, spawn and regularisers; the leap terms are
replaced (mdp_leap's "reward v3" section; a geometric touch test on the collision hulls):
  jump_takeoff   +W_VZ x clip(vz, 0, VZ_CAP) on a valid take-off (touching -> airborne with the
                 COM in TAKEOFF_WINDOW of the edge and rising), its rise over the episode's
                 record; retracted if the flight comes back down on the run-up (a hop)
  jump_flight    +PROGRESS_W per 5 cm of the COM record past the edge, only while airborne
                 since a valid take-off, capped 5 cm past the far edge
  jump_clear     +W_CLEAR once: the first touch after a valid flight is the far top (jumped)
  jump_landed    +LANDED_W once: jumped, crossed and at rest for 0.5 s
  jump_clawback  the hop retraction; on a termination, the clear and landing bonuses if paid
  fall           FALL_W x is_terminated, as v2
  curriculum     leap_jump_levels: up a row only when the episode jumped and crossed
The imitation prior (pilots 1-3 of v3 learned no lift):
  jump_imitate   +W_IMIT x exp(-|q - q_ref(phase)|^2 / IMIT_SIGMA^2) over 8 sagittal joints,
                 q_ref the scripted standing head-throw jump (imit_reference.py), its phase clock
                 started near the edge (leap_geometry IMIT_D_OFFSET / IMIT_V_CAP)
  imit_fade      curriculum: W_IMIT to 0 linearly over iterations IMIT_FADE
  spawn          bank t in JUMP_T_RANGE (slower run-up states) unless t_range is given
The take-off spot (E1, Rfs-LeapSpot-1A75-MicroDuck, reward="spot"): the v3 terms as pilots 1-3
ran them (W_VZ 20, no imitation, the whole bank: top-speed hand-off) plus
  jump_spot      +W_SPOT x exp(-((x0 - 3.5 cm) / 1.5 cm)^2) on a valid take-off, x0 = COM x past
                 the edge (the last foot on the lip); retracted on a hop and on a pit fall
Leapspot v2 (E3, Rfs-LeapSpot2-1A75-MicroDuck, owner 2026-12-01 "make the lunge reliable at
25 cm"): the spot task with W_SPOT2 = 10 (= W_CLEAR) and the curriculum's gap widths held to
SPOT2_WIDTHS (20-30 cm, 1 cm per row, 25 cm the centre); E1's pilots stalled at 10-14 cm rows,
where the take-off spot hardly matters. Warm-started from spot pilot 2's last checkpoint.
Land square (Part 4 step 1a, Rfs-LeapSquare-1A75-MicroDuck, square=True; owner 2026-12-03 "fix
the landing, then roll"): E3's spot2 task plus (mdp_leap "Part 4 step 1a" has the reasoning)
  jump_square    +W_SQ x exp(-(yaw / 60 deg)^2) x exp(-(roll_own / 40 deg)^2) once, at the clear
  jump_past_lip  +W_LIP x clip(rearmost far-top contact x past the far edge / 5 cm, 0, 1), once
  jump_twist     W_TWIST x (|body roll rate| + |body yaw rate|) per step of a valid flight
  square_stats   curriculum, logging only: |yaw|, |roll_own|, lip x at the clear
both one-shot pays clawed back on a pit fall. Warm-started from E3's model_1500.pt.
"""

from __future__ import annotations

import dataclasses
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
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
from rfs_duck_tasks.robot import BAM_DEFAULT_CURRENT_A, MAX_CURRENT_A

from rfs_sprint_tasks.tasks import mdp_leap
from rfs_sprint_tasks.tasks.leap_terrain import TILE_SIZE, RunupGapTerrainCfg, geometry
from rfs_sprint_tasks.tasks.sprint_env_cfg import _rl_cfg, make_sprint_env_cfg

BANK_DIR = Path(__file__).resolve().parents[2] / "data/bank"
TASK_UPRIGHT = "Rfs-Leap-Upright-MicroDuck"
TASK_ANY = "Rfs-Leap-Any-MicroDuck"
TASK_ANY_1A75 = "Rfs-Leap-Any-1A75-MicroDuck"
TASKS = {  # task id -> (max current A, bank name = the sprint run-up it is chained to)
    TASK_UPRIGHT: (MAX_CURRENT_A, "upright_1a0"),
    TASK_ANY: (MAX_CURRENT_A, "any_1a0"),
    TASK_ANY_1A75: (BAM_DEFAULT_CURRENT_A, "any_1a75"),
}
TASK_SPOT_1A75 = "Rfs-LeapSpot-1A75-MicroDuck"
SPOT_TASKS = {TASK_SPOT_1A75: (BAM_DEFAULT_CURRENT_A, "any_1a75")}  # reward "spot" (E1)
TASK_SPOT2_1A75 = "Rfs-LeapSpot2-1A75-MicroDuck"
SPOT2_TASKS = {TASK_SPOT2_1A75: (BAM_DEFAULT_CURRENT_A, "any_1a75")}  # E3: leapspot v2
# DEMO ONLY (owner 2026-12-01: "raise the motor current limit to 2.5 A just for this demo
# experiment"; the real XL330 may not take it): leapspot v2 with the GPU servos limited to 2.5 A,
# the hand-off bank still the 1.75 A sprint's (the run-up policy is not retrained)
DEMO_CURRENT_A = 2.5
TASK_SPOT2_2A5_DEMO = "Rfs-LeapSpot2-2A5-Demo-MicroDuck"
SPOT2_DEMO_TASKS = {TASK_SPOT2_2A5_DEMO: (DEMO_CURRENT_A, "any_1a75")}
TASK_SQUARE_1A75 = "Rfs-LeapSquare-1A75-MicroDuck"
SQUARE_TASKS = {TASK_SQUARE_1A75: (BAM_DEFAULT_CURRENT_A, "any_1a75")}  # Part 4 step 1a
TASK_JUMP = "Rfs-LeapJump-MicroDuck"
TASK_JUMP_1A75 = "Rfs-LeapJump-1A75-MicroDuck"
JUMP_TASKS = {  # reward v3 (the real jump): task id -> (max current A, bank name)
    TASK_JUMP: (MAX_CURRENT_A, "any_1a0"),
    TASK_JUMP_1A75: (BAM_DEFAULT_CURRENT_A, "any_1a75"),
}
EPISODE_LENGTH_S = 4.0
NUM_LEVELS = 10  # rows: widths [5, 9.5), [9.5, 14), ... [45.5, 50] cm
NUM_COLS = 8
EXPLORE_PROB = 0.2
PROGRESS_W = 1.0
LANDED_W = 20.0
FALL_W = -250.0  # x dt (0.02) = -5 units per fall
NCONMAX = 128  # a tumbling robot against box edges
# reward v3 (mdp_leap.jump_takeoff's docstring has the reasoning)
W_CLEAR = 10.0  # units, once: first touch after a valid flight on the far top (= 2 pit falls)
# units per m/s of take-off vz (capped VZ_CAP): 0.5 m/s pays W_CLEAR. Was 5 (pilots 1-2): the
# warm-started policy kept its 0.15-0.2 m/s running take-off (~0.9 units against a -5 fall),
# CPU rise 0.1-0.3 cm, and jumped&stayed at 25 cm did not move (2/64 at it0 and it299)
W_VZ = 20.0
# units per unit of mdp_leap.spot_score (1 at x0 = 3.5 cm): a perfect take-off spot pays 5 =
# W_CLEAR / 2, a spot 1.5 cm off pays 5 / e = 1.8, a take-off at the edge (x0 = 0) 0.02
W_SPOT = 5.0
# leapspot v2 (E3): a perfect take-off spot pays 10 = W_CLEAR (the clear bonus), 1.5 cm off
# 10 / e = 3.7, a take-off at the edge (x0 = 0) 0.04. E1's pilots at W_SPOT 5 earned 0.12-0.15
# spot units per episode (flat over 300 iterations)
W_SPOT2 = 10.0
# leapspot v2 (E3): the curriculum's gap widths (m): NUM_LEVELS rows, 1 cm per row, centre 25 cm
SPOT2_WIDTHS = (0.20, 0.30)
# land square (Part 4 step 1a; mdp_leap "Part 4 step 1a" has the measurements). A square landing
# (yaw = roll_own = 0) pays 10 = W_CLEAR, the target (both 20 deg) 7.0, E3's median landing
# (-69, -44 deg) 0.8: worth as much as the clear itself, so the warm-started jump has a reason to
# change how it lands, and clawed back with it if the duck then slides into the pit
W_SQ = 10.0
# the first far contact 5 cm past the edge pays 5 = W_CLEAR / 2 (E1's spot weight); E3's median
# +1.2 mm pays 0.12, its p90 +8 mm 0.8. Half the square pay: landing further is the means, square
# the aim, and the lip pay must not buy a longer dive that then lands on the side
W_LIP = 5.0
# per (rad/s) of |roll rate| + |yaw rate| per second of a valid flight. E3 in flight: ~4.4 rad/s
# of roll and ~3.7 rad/s of turn over 0.17 s, ~1.4 rad, so -1.4 units a flight: ~8 % of the jump's
# take-off + clear pay (W_VZ x 0.40 m/s + W_CLEAR = 18), so it shapes the flight, never taxes
# the jump itself out of existence
W_TWIST = -1.0
# the imitation prior (mdp_leap.jump_imitate; pilots 1-3 of v3 learned no lift). The reference
# window is K control steps (t = 0 .. t_takeoff + 0.2 s: K = 34 at 1.75 A, 32 at 1.0 A), so a
# perfect track pays W_IMIT x K x dt = 15 x 34 x 0.02 = 10.2 units at 1.75 A (9.6 at 1.0 A),
# about the clear bonus W_CLEAR
W_IMIT = 15.0
# rad, over the sum of 8 joints (hip_pitch, knee, ankle both sides, neck_pitch, head_pitch):
# 0.42 rad RMS per joint. Mean window score on the 1.75 A reference, held poses vs tracking (1):
#   SIGMA                                0.5     1.0     1.2     1.5
#   bank running poses, t in [0, 0.8] s  0.011   0.029   0.048   0.099
#   ... t in [0.4, 0.8] s (fast)         0.000   0.006   0.024   0.079
#   halfway from those to the reference  0.029   0.224   0.333   0.477
#   HOME (bank t = 0)                    0.145   0.258   0.318   0.412
# 0.5 left no gradient: the 64-env smoke at 0.5 scored 0.0000-0.0002 in-window (the warm-started
# policy runs through the window). 1.2 keeps the running pose clearly lower (0.05 vs 1) and pays
# a partial move (halfway 0.33). The CPU program's own joints against its servo targets score
# 0.105 at 0.5 (why the reference is the joints, mdp_leap)
IMIT_SIGMA = 1.2
STEPS_PER_IT = 24  # env steps per PPO iteration (the sprint rl cfg's num_steps_per_env)
IMIT_FADE = (600, 1200)  # iterations: W_IMIT at full weight up to the first, linearly 0 at the 2nd
# the jump tasks hand over from slower run-up states: bank t in [0, 0.8] s (standing to still
# accelerating; v2 used the whole bank, t in [0, 3] s). At 1.75 A the bank's root vx is 0 at
# t = 0, mean 0.14 m/s over [0, 0.2] s, 0.61 over [0.2, 0.4], 0.98 over [0.4, 0.6], 1.14 over
# [0.6, 0.8] (vs 1.12-1.16 later)
JUMP_T_RANGE = (0.0, 0.4)  # owner option C: 0 to ~0.6 m/s at 1.75 A (0.4-0.8 s is ~1.0-1.1)
REF_DIR = Path(__file__).resolve().parents[2] / "data/reference"


def bank_path(name: str) -> str:
    return str(BANK_DIR / f"{name}.pt")


def reference_path(bank: str) -> str:
    """The head-throw reference of a bank's current: any_1a75 -> headthrow_1a75.npz."""
    return str(REF_DIR / f"headthrow_{bank.rsplit('_', 1)[-1]}.npz")


def make_leap_env_cfg(
    play: bool = False,
    max_current: float = MAX_CURRENT_A,
    bank: str = "upright_1a0",
    fixed_widths: tuple[float, ...] | None = None,
    d0_range: tuple[float, float] | None = None,
    t_range: tuple[float, float] | None = None,
    zero_command: bool = False,
    reward: str = "leap",
    w_spot: float = W_SPOT,
    width_range: tuple[float, float] | None = None,
    *,
    square: bool = False,
) -> ManagerBasedRlEnvCfg:
    """`fixed_widths` (eval): one row per width, one column, no curriculum. `d0_range` and
    `t_range` (eval) narrow the spawn; `zero_command` feeds the sprint's all-zero head command
    (the iteration-0 baseline and the hand-off check). `reward`: "leap" (v2, the Rfs-Leap-*
    tasks), "jump" (v3, the Rfs-LeapJump-* tasks: the real jump) or "spot" (E1, the
    Rfs-LeapSpot-* task: v3 without the imitation prior or JUMP_T_RANGE, plus jump_spot).
    `w_spot`: jump_spot's weight ("spot" only). `width_range` (training): the curriculum rows
    span these gap widths instead of geometry W_MIN..W_MAX (fixed_widths, eval, wins).
    `square` ("spot" only; the Rfs-LeapSquare-* task): adds jump_square, jump_past_lip,
    jump_twist, their clawback and the square_stats log."""
    if reward not in ("leap", "jump", "spot"):
        raise ValueError(f"reward {reward!r}: 'leap', 'jump' or 'spot'")
    if square and reward != "spot":
        raise ValueError("square=True needs reward='spot'")
    spot = reward == "spot"
    cfg = make_sprint_env_cfg(play=play, max_current=max_current, upright=False)
    cfg.episode_length_s = EPISODE_LENGTH_S
    cfg.sim.nconmax = max(cfg.sim.nconmax or 0, NCONMAX)

    # --- terrain -------------------------------------------------------------------------------
    rows = len(fixed_widths) if fixed_widths else NUM_LEVELS
    cols = 1 if fixed_widths else NUM_COLS
    terrain = cfg.scene.terrain
    terrain.terrain_type = "generator"
    span = {} if width_range is None else {"w_min": width_range[0], "w_max": width_range[1]}
    terrain.terrain_generator = TerrainGeneratorCfg(
        size=TILE_SIZE, curriculum=True, num_rows=rows, num_cols=cols, border_width=0.0,
        difficulty_range=(0.0, 1.0),
        sub_terrains={f"leap_{c}": RunupGapTerrainCfg(fixed_widths=fixed_widths, **span)
                      for c in range(cols)},
        seed=0,
    )  # fmt: skip
    terrain.max_init_terrain_level = None if (play or fixed_widths) else 0

    # --- rewards -------------------------------------------------------------------------------
    for name in ("sprint_progress", "yaw_rate_l2", "fall"):
        cfg.rewards.pop(name, None)
    if reward == "leap":
        cfg.rewards["leap_progress"] = RewardTermCfg(func=mdp_leap.leap_progress,
                                                     weight=PROGRESS_W)  # fmt: skip
        cfg.rewards["leap_landed"] = RewardTermCfg(func=mdp_leap.leap_landed, weight=LANDED_W)
        cfg.rewards["leap_clawback"] = RewardTermCfg(
            func=mdp_leap.leap_clawback, weight=-1.0,
            params={"progress_weight": PROGRESS_W, "landed_weight": LANDED_W},
        )  # fmt: skip
    else:
        cfg.rewards["jump_takeoff"] = RewardTermCfg(func=mdp_leap.jump_takeoff, weight=W_VZ)
        cfg.rewards["jump_flight"] = RewardTermCfg(func=mdp_leap.jump_flight, weight=PROGRESS_W)
        cfg.rewards["jump_clear"] = RewardTermCfg(func=mdp_leap.jump_clear, weight=W_CLEAR)
        cfg.rewards["jump_landed"] = RewardTermCfg(func=mdp_leap.jump_landed, weight=LANDED_W)
        if spot:
            cfg.rewards["jump_spot"] = RewardTermCfg(func=mdp_leap.jump_spot, weight=w_spot)
        if square:  # before jump_clawback: it claws back their pay
            cfg.rewards["jump_square"] = RewardTermCfg(func=mdp_leap.jump_square, weight=W_SQ)
            cfg.rewards["jump_past_lip"] = RewardTermCfg(func=mdp_leap.jump_past_lip,
                                                         weight=W_LIP)  # fmt: skip
            cfg.rewards["jump_twist"] = RewardTermCfg(func=mdp_leap.jump_twist, weight=W_TWIST)
        claw = {"vz_weight": W_VZ, "clear_weight": W_CLEAR, "landed_weight": LANDED_W}
        if spot:
            claw["spot_weight"] = w_spot
        if square:
            claw.update(square_weight=W_SQ, lip_weight=W_LIP)
        cfg.rewards["jump_clawback"] = RewardTermCfg(  # after jump_landed: reads its latch
            func=mdp_leap.jump_clawback, weight=-1.0, params=claw
        )  # fmt: skip
        if not spot:
            cfg.rewards["jump_imitate"] = RewardTermCfg(
                func=mdp_leap.jump_imitate, weight=W_IMIT,
                params={"ref_path": reference_path(bank), "sigma": IMIT_SIGMA},
            )  # fmt: skip
            if t_range is None:
                t_range = JUMP_T_RANGE
    cfg.rewards["fall"] = RewardTermCfg(func=mj_rewards.is_terminated, weight=FALL_W)

    # --- terminations ----------------------------------------------------------------------------
    cfg.terminations["fell_in_pit"] = TerminationTermCfg(func=mdp_leap.fell_in_pit)

    # --- spawn: the sprint's goes, the bank comes in last ----------------------------------------
    del cfg.events["reset_sprint"]
    params = {"bank_path": bank_path(bank)}
    if d0_range is not None:
        params["d0_range"] = d0_range
    if t_range is not None:
        params["t_range"] = t_range
    cfg.events["reset_leap"] = EventTermCfg(
        func=mdp_leap.reset_leap_state, mode="reset", params=params
    )
    cfg.commands["handoff"] = mdp_leap.LeapHandoffCommandCfg(resampling_time_range=(1e9, 1e9))

    # --- the live distance in the head_command slots -------------------------------------------
    for group in ("actor", "critic"):
        cfg.observations[group].terms[geometry.CMD_TERM] = ObservationTermCfg(
            func=mdp_leap.leap_command, params={"zero": zero_command}
        )

    # --- curriculum ------------------------------------------------------------------------------
    if not (play or fixed_widths):
        levels = mdp_leap.leap_levels if reward == "leap" else mdp_leap.leap_jump_levels
        cfg.curriculum["leap_levels"] = CurriculumTermCfg(
            func=levels, params={"explore_prob": EXPLORE_PROB}
        )
        if reward == "jump":  # not "spot": no imitation prior to fade
            fade = (IMIT_FADE[0] * STEPS_PER_IT, IMIT_FADE[1] * STEPS_PER_IT)
            cfg.curriculum["imit_fade"] = CurriculumTermCfg(
                func=mdp_leap.imit_fade, params={"weight": W_IMIT, "fade_steps": fade}
            )
        if square:
            cfg.curriculum["square_stats"] = CurriculumTermCfg(func=mdp_leap.square_stats)
    return cfg


def _leap_rl_cfg(name: str):
    return dataclasses.replace(_rl_cfg(name), max_iterations=1500, save_interval=100)


RL_CFGS = {
    TASK_UPRIGHT: _leap_rl_cfg("rfs_leap_upright"),
    TASK_ANY: _leap_rl_cfg("rfs_leap_any"),
    TASK_ANY_1A75: _leap_rl_cfg("rfs_leap_any_1a75"),
    TASK_JUMP: _leap_rl_cfg("rfs_leapjump_1a0"),
    TASK_JUMP_1A75: _leap_rl_cfg("rfs_leapjump_1a75"),
    TASK_SPOT_1A75: _leap_rl_cfg("rfs_leapspot_1a75"),
    TASK_SPOT2_1A75: _leap_rl_cfg("rfs_leapspot2_1a75"),
    TASK_SPOT2_2A5_DEMO: _leap_rl_cfg("rfs_leapspot2_2a5_demo"),
    TASK_SQUARE_1A75: _leap_rl_cfg("rfs_leapsquare_1a75"),
}
