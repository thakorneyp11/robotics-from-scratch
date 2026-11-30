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


def bank_path(name: str) -> str:
    return str(BANK_DIR / f"{name}.pt")


def make_leap_env_cfg(
    play: bool = False,
    max_current: float = MAX_CURRENT_A,
    bank: str = "upright_1a0",
    fixed_widths: tuple[float, ...] | None = None,
    d0_range: tuple[float, float] | None = None,
    t_range: tuple[float, float] | None = None,
    zero_command: bool = False,
    reward: str = "leap",
) -> ManagerBasedRlEnvCfg:
    """`fixed_widths` (eval): one row per width, one column, no curriculum. `d0_range` and
    `t_range` (eval) narrow the spawn; `zero_command` feeds the sprint's all-zero head command
    (the iteration-0 baseline and the hand-off check). `reward`: "leap" (v2, the Rfs-Leap-*
    tasks) or "jump" (v3, the Rfs-LeapJump-* tasks: the real jump)."""
    if reward not in ("leap", "jump"):
        raise ValueError(f"reward {reward!r}: 'leap' or 'jump'")
    cfg = make_sprint_env_cfg(play=play, max_current=max_current, upright=False)
    cfg.episode_length_s = EPISODE_LENGTH_S
    cfg.sim.nconmax = max(cfg.sim.nconmax or 0, NCONMAX)

    # --- terrain -------------------------------------------------------------------------------
    rows = len(fixed_widths) if fixed_widths else NUM_LEVELS
    cols = 1 if fixed_widths else NUM_COLS
    terrain = cfg.scene.terrain
    terrain.terrain_type = "generator"
    terrain.terrain_generator = TerrainGeneratorCfg(
        size=TILE_SIZE, curriculum=True, num_rows=rows, num_cols=cols, border_width=0.0,
        difficulty_range=(0.0, 1.0),
        sub_terrains={f"leap_{c}": RunupGapTerrainCfg(fixed_widths=fixed_widths)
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
        cfg.rewards["jump_clawback"] = RewardTermCfg(  # after jump_landed: reads its latch
            func=mdp_leap.jump_clawback, weight=-1.0,
            params={"vz_weight": W_VZ, "clear_weight": W_CLEAR, "landed_weight": LANDED_W},
        )  # fmt: skip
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
    return cfg


def _leap_rl_cfg(name: str):
    return dataclasses.replace(_rl_cfg(name), max_iterations=1500, save_interval=100)


RL_CFGS = {
    TASK_UPRIGHT: _leap_rl_cfg("rfs_leap_upright"),
    TASK_ANY: _leap_rl_cfg("rfs_leap_any"),
    TASK_ANY_1A75: _leap_rl_cfg("rfs_leap_any_1a75"),
    TASK_JUMP: _leap_rl_cfg("rfs_leapjump_1a0"),
    TASK_JUMP_1A75: _leap_rl_cfg("rfs_leapjump_1a75"),
}
