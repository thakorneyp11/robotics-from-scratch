"""Rfs-Sprint-*-MicroDuck: run forward as fast as possible from a standstill.

Three tasks, nothing else differs between them:
  Rfs-Sprint-Any-MicroDuck        1.0 A servos (the real firmware limit), any pose
  Rfs-Sprint-Any-1A75-MicroDuck   1.75 A (BAM's XL330 default, microduck_rl's training value)
  Rfs-Sprint-Upright-MicroDuck    1.0 A, the episode ends when the trunk tilts past 70 deg

Built from 02's JumpHigh cfg (itself microduck_rl's Roulade by surgery), so the actor (61-D),
VelStand's 76-D critic (a VelStand checkpoint warm-starts strictly), the DR / obs noise / delay
stack and the robot are shared: groundcontact + backlash, BAM limited to max_current. Every
collision geom of that robot keeps MuJoCo's defaults (condim 3, friction 1.0) except the soles
(priority 1, friction 1.0 with DR 0.7-1.3), so a head, trunk or leg on the floor has friction:
an "any pose" gait cannot slide for free.

Command (constant, as a deployable skill must be): twist vx = CMD_VX, everything else 0. At
iteration 0 the warm-started VelStand reads it as "walk forward at its top trained speed".

Spawn: 02's standing spawn (random yaw, tilt < 3 deg, zero velocity), flat ground, no pushes.
Episode EPISODE_LENGTH_S: the acceleration from standing plus seconds at top speed.

Rewards (episode sums are weight x the stated quantity; mjlab scales by dt):
  sprint_progress  +PROGRESS_W per metre of new forward ground of the whole-robot COM along the
                   spawn heading (the record only: rocking or curving pays nothing)
  yaw_rate_l2      YAW_RATE_W x (rad/s)^2: hold the line (the leap needs a straight run-up)
  fall             FALL_W x is_terminated, upright task only (any-pose tasks only end on NaN)
  + JumpHigh's regularisers: action_rate_l2 (constant ACTION_RATE_W, 02 gap v2), dof_pos_limits,
    self_collisions, body_ang_vel / angular_momentum (tiny, so tumbling stays possible);
    JumpHigh's jump, landing and trunk/head impact terms come out.

PPO: Roulade's recipe (512-256-128 ELU, symmetry mirror loss) with entropy ENTROPY_COEF (02 gap
v2: Roulade's 0.01 let the exploration noise and its action-rate cost grow until ending the
episode paid best).
"""

from __future__ import annotations

import dataclasses
import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import rewards as mj_rewards
from mjlab.envs.mdp import terminations as mj_terms
from mjlab.managers import EventTermCfg, RewardTermCfg, TerminationTermCfg
from rfs_duck_tasks.robot import BAM_DEFAULT_CURRENT_A, MAX_CURRENT_A
from rfs_duck_tasks.tasks.jump_high_env_cfg import STAND_Z, JumpHighRlCfg, make_jump_high_env_cfg

from rfs_sprint_tasks.tasks import mdp_sprint

TASK_ANY = "Rfs-Sprint-Any-MicroDuck"
TASK_ANY_1A75 = "Rfs-Sprint-Any-1A75-MicroDuck"
TASK_UPRIGHT = "Rfs-Sprint-Upright-MicroDuck"
TASKS = {  # task id -> (max current A, upright)
    TASK_ANY: (MAX_CURRENT_A, False),
    TASK_ANY_1A75: (BAM_DEFAULT_CURRENT_A, False),
    TASK_UPRIGHT: (MAX_CURRENT_A, True),
}
EPISODE_LENGTH_S = 5.0
CMD_VX = 0.4  # m/s, VelStand's top trained command (velocity cfg lin_vel_x = +/-0.4)
PROGRESS_W = 10.0
YAW_RATE_W = -0.05
FALL_W = -100.0
FALL_TILT_DEG = 70.0  # mjlab velocity's fell_over
ACTION_RATE_W = -0.05
ENTROPY_COEF = 0.002
NCONMAX = 64  # a robot lying on its side touches with many geoms

_JUMP_ONLY_REWARDS = (
    "jump_height_air", "jump_height_ground", "jump_clawback", "jump_landing",
    "jump_upright_after_apex", "landing_accel", "trunk_head_impact", "fall",
)  # fmt: skip
_JUMP_ONLY_CURRICULA = ("landing_accel_weight", "midair_spawn_mix")


def make_sprint_env_cfg(
    play: bool = False, max_current: float = MAX_CURRENT_A, upright: bool = False
) -> ManagerBasedRlEnvCfg:
    cfg = make_jump_high_env_cfg(play=play, max_current=max_current)
    cfg.episode_length_s = EPISODE_LENGTH_S
    cfg.sim.nconmax = max(cfg.sim.nconmax or 0, NCONMAX)

    # --- rewards ---------------------------------------------------------------------------
    for name in _JUMP_ONLY_REWARDS:
        cfg.rewards.pop(name, None)
    cfg.rewards["sprint_progress"] = RewardTermCfg(
        func=mdp_sprint.sprint_progress, weight=PROGRESS_W
    )
    cfg.rewards["yaw_rate_l2"] = RewardTermCfg(func=mdp_sprint.yaw_rate_l2, weight=YAW_RATE_W)
    if upright:
        cfg.rewards["fall"] = RewardTermCfg(func=mj_rewards.is_terminated, weight=FALL_W)
    cfg.rewards["action_rate_l2"].weight = ACTION_RATE_W

    # --- terminations ------------------------------------------------------------------------
    cfg.terminations.pop("base_too_low", None)
    cfg.terminations.pop("out_of_terrain_bounds", None)  # a sprint leaves any tile
    if upright:
        cfg.terminations["fell_over"] = TerminationTermCfg(
            func=mj_terms.bad_orientation, params={"limit_angle": math.radians(FALL_TILT_DEG)}
        )
    else:
        cfg.terminations.pop("fell_over", None)
    nan = cfg.terminations["nan_state"]  # JumpHigh's: reads the feet + trunk/head sensors
    nan.params["sensor_names"] = tuple(
        n for n in nan.params["sensor_names"] if n != "trunk_head_impact"
    )

    # --- events: JumpHigh's spawn goes, the sprint spawn comes in last ---------------------
    del cfg.events["reset_jump"]
    cfg.events["reset_sprint"] = EventTermCfg(
        func=mdp_sprint.reset_sprint_state, mode="reset", params={"stand_z": STAND_Z}
    )

    # --- command: constant twist vx = CMD_VX for every env ---------------------------------
    tw = cfg.commands["twist"]
    tw.ranges.lin_vel_x = (CMD_VX, CMD_VX)
    tw.ranges.lin_vel_y = (0.0, 0.0)
    tw.ranges.ang_vel_z = (0.0, 0.0)
    for attr in ("rel_standing_envs", "rel_forward_envs", "rel_heading_envs",
                 "rel_turn_in_place_envs"):  # fmt: skip
        if hasattr(tw, attr):
            setattr(tw, attr, 0.0)
    tw.resampling_time_range = (2 * EPISODE_LENGTH_S, 2 * EPISODE_LENGTH_S)

    # --- curricula: constant action-rate weight, no torque-rate ramp -----------------------
    for name in _JUMP_ONLY_CURRICULA:
        cfg.curriculum.pop(name, None)
    cfg.curriculum["action_rate_weight"].params["weight_stages"] = [
        {"step": 0, "weight": ACTION_RATE_W}
    ]
    cfg.curriculum["torque_rate_weight"].params["weight_stages"] = [{"step": 0, "weight": 0.0}]
    return cfg


def _rl_cfg(name: str):
    return dataclasses.replace(
        JumpHighRlCfg,  # 512-256-128 ELU, obs normalisation, PPO + mirror loss
        algorithm=dataclasses.replace(JumpHighRlCfg.algorithm, entropy_coef=ENTROPY_COEF),
        experiment_name=name,
        run_name=name,
        max_iterations=1500,
        save_interval=100,
    )


RL_CFGS = {  # task id -> runner cfg; one experiment (logs/rsl_rl/<name>) per task
    TASK_ANY: _rl_cfg("rfs_sprint_any"),
    TASK_ANY_1A75: _rl_cfg("rfs_sprint_any_1a75"),
    TASK_UPRIGHT: _rl_cfg("rfs_sprint_upright"),
}
