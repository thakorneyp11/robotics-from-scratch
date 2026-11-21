"""Rfs-JumpGap-Backlash-MicroDuck: jump forward across a gap onto a landing platform, or refuse.

Phase 2c. Built from JumpHigh's cfg (itself Roulade by surgery), so the actor (61-D), VelStand's
76-D critic, the DR stack, the robot (groundcontact + backlash, the trunk collides, BAM limited to
max_current) and the regularisers are the same, and a JumpHigh checkpoint warm-starts strictly.

Terrain: a curriculum grid of two-platform gap tiles (gap_terrain.py; geometry constants in
projects/02-duck-jump/gap_geometry.py): NUM_LEVELS rows of widths W_MIN..W_MAX, NUM_COLS
identical columns (each tile draws its own width inside its row; columns abut along y).

Spawn: standing, facing +x (yaw within +/-5 deg), toe d ~ U(D_RANGE) behind the take-off edge.

Command (constant, v0 = the true gap): the head_command term carries [w, d, 0, 0] (actor obs 51
and 52, critic obs 66 and 67; the mirror leaves both unchanged). The twist command stays ~0.

Rewards (episode sums are weight x the stated quantity; mjlab scales every term by dt):
  gap_progress    +PROGRESS_W per 5 cm rise of the held progress phi: COM past the take-off
                  edge while standing (tilt < 30 deg, trunk > 0.08 m), capped 10 cm beyond the
                  far edge; phi stops rising 1 s before the timeout
  gap_success     +SUCCESS_W once: both foot sites over the landing platform, upright, trunk
                  > 0.08 m, held 0.5 s
  gap_clawback    -1 x every fall of phi (crouch, tilt, step back) on its step, and on a
                  termination everything the two terms above paid
  gap_alive       +ALIVE_W per s while upright (tilt < 30 deg)
  fall            FALL_W x is_terminated (pit, platform fall, tilt > 50 deg, NaN; not the
                  timeout): -5 units per fall at dt = 0.02
  + JumpHigh's trunk_head_impact and Roulade's regularisers.
No "infeasible" flag: a refusal (stay upright on the take-off platform) earns the alive term,
a miss earns the fall penalty, so the policy can learn to refuse a gap it cannot clear.

Terminations: fell_in_pit (trunk 3 cm below the platform tops), trunk_low_on_platform (trunk
below 0.05 m while not over the gap), fell_over (tilt 50 deg), nan_state, time_out.

Curriculum (gap_levels): up a level on a success, down on a fall; a share of every reset batch
goes to a harder tile than its level and moves no level, so refusals stay trained.

v2 (2026-11-21): action_rate_l2 stays at ACTION_RATE_W (JumpHigh ramps it -0.05 -> -0.1 at
iteration 600 -> -0.2 at 1200) and PPO's entropy_coef is ENTROPY_COEF (Roulade: 0.01).
diag_gap_rewards.py on v1 (data/diag/jump_gap_1a0): with the policy's own exploration noise
(std 1.3-2.0 per joint) a 150-step episode paid -13 to -31 in action_rate_l2 even at the
ramp's FIRST weight, against -5 for a fall, so ending the episode at once beat any attempt the
noise made uncertain. v1 learned exactly that: from iteration ~1000, any commanded gap > ~3 cm
dropped the trunk within 9 steps (trunk_low_on_platform), while its noise-free policy still
earned +20 for crossing 5 cm at iteration 400.
"""

from __future__ import annotations

import dataclasses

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

from rfs_duck_tasks.robot import MAX_CURRENT_A
from rfs_duck_tasks.tasks import mdp_gap
from rfs_duck_tasks.tasks.gap_terrain import TILE_SIZE, TwoPlatformGapTerrainCfg, geometry
from rfs_duck_tasks.tasks.jump_high_env_cfg import (
    MIN_TRUNK_Z,
    JumpHighRlCfg,
    make_jump_high_env_cfg,
)

TASK_ID = "Rfs-JumpGap-Backlash-MicroDuck"
TASK_ID_1A75 = "Rfs-JumpGap-Backlash-1A75-MicroDuck"
NUM_LEVELS = 10  # rows: widths [0, 3), [3, 6), ... [27, 30] cm
NUM_COLS = 8  # identical gap columns (80 tiles): 80 distinct widths, 8 per level
EXPLORE_PROB = 0.2  # share of resets put on a harder tile than their level
X_SCALE = 0.05
PROGRESS_W = 1.0
SUCCESS_W = 20.0
ALIVE_W = 0.5
FALL_W = -250.0  # x dt (0.02) = -5 units per fall
ACTION_RATE_W = -0.05  # constant (v2): no ramp, see the module docstring
ENTROPY_COEF = 0.002  # v2: Roulade's 0.01 kept the exploration noise (and its cost) growing
STEPS = 24

_JUMP_HIGH_ONLY_REWARDS = (
    "jump_height_air", "jump_height_ground", "jump_clawback", "jump_landing",
    "jump_upright_after_apex", "landing_accel",
)  # fmt: skip
_JUMP_HIGH_ONLY_CURRICULA = ("landing_accel_weight", "midair_spawn_mix")


def make_jump_gap_env_cfg(
    play: bool = False,
    max_current: float = MAX_CURRENT_A,
    fixed_widths: tuple[float, ...] | None = None,
) -> ManagerBasedRlEnvCfg:
    """`fixed_widths` (eval): one row per width, exactly that width, no curriculum."""
    cfg = make_jump_high_env_cfg(play=play, max_current=max_current)

    # --- terrain: curriculum grid of gap tiles -------------------------------------------
    # curriculum mode builds ONE column per sub-terrain entry (num_cols is ignored) and one tile
    # per (row, column), each with its own width drawn inside its row: NUM_COLS identical
    # entries give NUM_LEVELS x NUM_COLS distinct widths instead of 10. Eval: one column.
    rows = len(fixed_widths) if fixed_widths else NUM_LEVELS
    cols = 1 if fixed_widths else NUM_COLS
    terrain = cfg.scene.terrain
    terrain.terrain_type = "generator"
    terrain.terrain_generator = TerrainGeneratorCfg(
        size=TILE_SIZE,
        curriculum=True,
        num_rows=rows,
        num_cols=cols,
        border_width=0.0,
        difficulty_range=(0.0, 1.0),
        sub_terrains={
            f"gap_{c}": TwoPlatformGapTerrainCfg(fixed_widths=fixed_widths) for c in range(cols)
        },
        seed=0,
    )
    terrain.max_init_terrain_level = None if (play or fixed_widths) else 0
    cfg.sim.nconmax = max(cfg.sim.nconmax or 0, 100)  # box edges + a falling robot

    # --- rewards ---------------------------------------------------------------------------
    for name in _JUMP_HIGH_ONLY_REWARDS:
        del cfg.rewards[name]
    fall = cfg.rewards.pop("fall")
    impact = cfg.rewards.pop("trunk_head_impact")
    cfg.rewards["gap_progress"] = RewardTermCfg(
        func=mdp_gap.gap_progress, weight=PROGRESS_W,
        params={"x_scale": X_SCALE, "close_s": mdp_gap.CLOSE_S},
    )  # fmt: skip
    cfg.rewards["gap_success"] = RewardTermCfg(
        func=mdp_gap.gap_success, weight=SUCCESS_W, params={"hold_s": mdp_gap.HOLD_S}
    )
    # after the two terms it claws back (dict order = compute order)
    cfg.rewards["gap_clawback"] = RewardTermCfg(
        func=mdp_gap.gap_clawback, weight=-1.0,
        params={"progress_weight": PROGRESS_W, "success_weight": SUCCESS_W, "x_scale": X_SCALE},
    )  # fmt: skip
    cfg.rewards["gap_alive"] = RewardTermCfg(func=mdp_gap.gap_alive, weight=ALIVE_W)
    cfg.rewards["trunk_head_impact"] = impact
    assert fall.func is mj_rewards.is_terminated
    fall.weight = FALL_W
    cfg.rewards["fall"] = fall

    # --- terminations: the pit, and the trunk-too-low test made gap-aware ------------------
    del cfg.terminations["base_too_low"]
    # velocity-env truncation at the grid footprint minus 0.3 m: the grid is one 0.6 m column,
    # so it would truncate every episode; a duck that walks off the side falls into the pit
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.terminations["fell_in_pit"] = TerminationTermCfg(
        func=mdp_gap.fell_in_pit, params={"margin": mdp_gap.PIT_MARGIN}
    )
    cfg.terminations["trunk_low_on_platform"] = TerminationTermCfg(
        func=mdp_gap.trunk_too_low_on_platform, params={"minimum_height": MIN_TRUNK_Z}
    )

    # --- events: JumpHigh's spawn goes; the gap spawn comes in last ------------------------
    del cfg.events["reset_jump"]
    params = {"d_range": geometry.D_RANGE}
    cfg.events["reset_gap"] = EventTermCfg(
        func=mdp_gap.reset_gap_state, mode="reset", params=params
    )

    # --- twist command: ~0 for EVERY env. The inherited velocity cfg has rel_forward_envs =
    # 0.2 (20% of episodes get vx >= 0.3 despite the +/-0.01 ranges): a walk-forward command
    # here would push the duck off the take-off edge
    cfg.commands["twist"].rel_forward_envs = 0.0

    # --- observations: the gap command in the head_command slots (actor and critic) --------
    for group in ("actor", "critic"):
        cfg.observations[group].terms[geometry.CMD_TERM] = ObservationTermCfg(
            func=mdp_gap.gap_command, params={"scale": geometry.CMD_SCALE}
        )

    # --- curricula ---------------------------------------------------------------------------
    for name in _JUMP_HIGH_ONLY_CURRICULA:
        cfg.curriculum.pop(name, None)
    cfg.rewards["action_rate_l2"].weight = ACTION_RATE_W
    cfg.curriculum["action_rate_weight"].params["weight_stages"] = [
        {"step": 0, "weight": ACTION_RATE_W}
    ]
    if not (play or fixed_widths):
        cfg.curriculum["gap_levels"] = CurriculumTermCfg(
            func=mdp_gap.gap_levels, params={"explore_prob": EXPLORE_PROB}
        )
    return cfg


JumpGapRlCfg = dataclasses.replace(
    JumpHighRlCfg,  # same network, PPO + mirror loss
    algorithm=dataclasses.replace(JumpHighRlCfg.algorithm, entropy_coef=ENTROPY_COEF),
    experiment_name="rfs_jump_gap",
    run_name="rfs_jump_gap",
    max_iterations=2000,
    save_interval=200,
)
