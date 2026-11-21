"""The one-foot tasks (phase 2b), both built from JumpHigh's cfg (jump_high_env_cfg.py) by surgery,
so the robot (groundcontact + backlash, BAM at `max_current`), DR stack, terminations, 61-D actor
and VelStand's 76-D critic stay identical and warm starts load strictly.

Stage A, Rfs-OneFoot-Stand-Backlash[-1A75]-MicroDuck (4 s): from a standing spawn (no mid-air
spawns), shift the weight, lift the lifted foot clear and hold on the support foot. No jump.
Warm start: VelStand.
  onefoot_hold        +4  per s of hold (mdp_onefoot.py), from 0.1 s until 0.5 s before the
                          timeout
  com_over_support    +1  per s: exp(-d^2 / std^2), COM to support-foot site, support foot down
  onefoot_wrong_foot  -4  per s on the wrong foot alone (= -hold: a left-right stepping gait,
                          which the VelStand warm start walks under c = +/-1, nets <= 0)
  onefoot_clawback    -1  x everything the two pay terms paid, on a termination
  + JumpHigh's trunk_head_impact, fall (-100 x is_terminated = -2 per fall) and Roulade's
    regularisers (action_rate_l2 curriculum, dof_pos_limits, body_ang_vel, angular_momentum,
    self_collisions, joint_torque_rate_l2 curriculum)

Stage B, Rfs-JumpOneFoot-Backlash[-1A75]-MicroDuck (4 s): JumpHigh's vertical jump (COM frontier,
`jump_clawback`, imported from mdp.py), then land on the support foot and hold it. The frontier
closes 2 s before the timeout, so every paid jump has 2 s to land and confirm a 1 s hold. Warm
start: a JumpHigh checkpoint.
  jump_height_air/ground, jump_clawback  as JumpHigh (+10 / +2 per 5 cm, -1); v2: the air
                          frontier pays only up to HEIGHT_CAP = 3 cm above z0
  onefoot_hold          +4  per s of hold, for 2 s after the apex, x min(1, apex / 2 cm)
  com_over_support      +1  per s, same gate
  onefoot_landing_bonus +5  once: 1 s of consecutive hold after the apex, the lifted foot never
                            touched since the apex, x min(1, apex / 2 cm)
  onefoot_wrong_foot    -4  per s on the wrong foot alone, after the apex
  onefoot_clawback      -1  x everything the three one-foot pay terms paid, on a termination
  landing_accel, trunk_head_impact, fall and the regularisers as JumpHigh. JumpHigh's
  jump_landing (it multiplies by the both-feet fraction) and jump_upright_after_apex go.

Foot choice = constant command [0, c, 0], c = +1 left / -1 right support foot, in the lin_vel_y
slot, which microduck_rl's mirror negates: the mirror loss stays on (see mdp_onefoot.py).
"""

from __future__ import annotations

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import EventTermCfg, RewardTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from rfs_duck_tasks.robot import MAX_CURRENT_A
from rfs_duck_tasks.tasks import mdp
from rfs_duck_tasks.tasks import mdp_onefoot as of
from rfs_duck_tasks.tasks.jump_high_env_cfg import (
    AIR_W,
    GROUND_W,
    HEIGHT_SCALE,
    JumpHighRlCfg,
    make_jump_high_env_cfg,
)

STAND_TASK_ID = "Rfs-OneFoot-Stand-Backlash-MicroDuck"
STAND_TASK_ID_1A75 = "Rfs-OneFoot-Stand-Backlash-1A75-MicroDuck"
JUMP_TASK_ID = "Rfs-JumpOneFoot-Backlash-MicroDuck"
JUMP_TASK_ID_1A75 = "Rfs-JumpOneFoot-Backlash-1A75-MicroDuck"

EPISODE_LENGTH_S = 4.0
STAND_CLOSE_S = 0.5  # stage A hold pay closes this long before the timeout
JUMP_CLOSE_S = 2.0  # stage B frontier closes this long before the timeout
LAND_WINDOW_S = 2.0  # stage B one-foot pay window after the apex (= JUMP_CLOSE_S)
CONFIRM_S = 1.0  # stage B: consecutive hold that confirms a one-foot landing
LAND_FULL_HEIGHT = 0.02  # apex at which the stage B one-foot pay reaches full weight
# stage B v2: the in-flight height frontier pays only up to 3 cm above z0. v1 (no cap) kept
# raising the jump (COM +4.6 -> +5.6 cm at 1.0 A) while onefoot_landing_bonus stayed 0 for all
# 1500 iterations at both currents (height paid ~2.6 per episode vs hold ~0.8): trick 1 owns
# height, this task is the landing. 3 cm > LAND_FULL_HEIGHT, so a capped jump still earns the
# full landing pay.
HEIGHT_CAP = 0.03
# Measured on the built env (4 envs, play cfg, HOME targets for 0.5 s, 2026-11-20): foot sites
# 0.085 m apart, at base-frame y +0.044 (left) / -0.041 (right); the whole-robot COM sits
# 0.041-0.051 m from the left foot's site. std 0.03 pays exp(-(0.046 / 0.03)^2) ~ 0.1 of the
# weight for centred two-foot standing and 1 with the COM over the support foot.
COM_STD = 0.03
HOLD_W, COM_W, BONUS_W = 4.0, 1.0, 5.0
WRONG_W = -HOLD_W  # stepping left-right-left nets <= 0 (tests: test_alternating_feet_nets_nothing)

# JumpHigh's task terms that the one-foot tasks drop (stage B keeps the frontier + clawback)
_JUMP_LANDING_TERMS = ("jump_landing", "jump_upright_after_apex")
_JUMP_HEIGHT_TERMS = ("jump_height_air", "jump_height_ground", "jump_clawback", "landing_accel")


def _foot_sensor(name: str, side: str) -> ContactSensorCfg:
    return ContactSensorCfg(
        name=name,
        primary=ContactMatch(mode="geom", pattern=rf"^{side}_foot_collision$", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",),
        reduce="netforce",
        num_slots=1,
    )


def _onefoot_base(play: bool, max_current: float) -> ManagerBasedRlEnvCfg:
    cfg = make_jump_high_env_cfg(play=play, max_current=max_current)
    cfg.episode_length_s = EPISODE_LENGTH_S
    cfg.scene.sensors = (
        *cfg.scene.sensors,
        _foot_sensor(of.LEFT_FOOT_SENSOR, "left"),
        _foot_sensor(of.RIGHT_FOOT_SENSOR, "right"),
    )
    # constant foot choice, never resampled inside an episode
    cfg.commands[of.COMMAND] = of.FootChoiceCommandCfg(
        resampling_time_range=(2 * EPISODE_LENGTH_S, 2 * EPISODE_LENGTH_S), foot=None
    )
    for name in _JUMP_LANDING_TERMS:
        del cfg.rewards[name]
    # standing spawns only (JumpHigh's mid-air landing practice goes)
    cfg.events["reset_jump"].params["midair_prob"] = 0.0
    cfg.curriculum.pop("midair_spawn_mix", None)
    cfg.events["reset_onefoot"] = EventTermCfg(func=of.reset_onefoot_state, mode="reset")
    return cfg


def make_onefoot_stand_env_cfg(
    play: bool = False, max_current: float = MAX_CURRENT_A
) -> ManagerBasedRlEnvCfg:
    """Stage A: stand on the commanded foot."""
    cfg = _onefoot_base(play, max_current)
    for name in _JUMP_HEIGHT_TERMS:
        del cfg.rewards[name]
    cfg.curriculum.pop("landing_accel_weight")
    gate = {"mode": "stand", "close_s": STAND_CLOSE_S}
    cfg.rewards["onefoot_hold"] = RewardTermCfg(
        func=of.onefoot_hold, weight=HOLD_W, params={**gate, "key": "onefoot_hold"}
    )
    cfg.rewards["com_over_support"] = RewardTermCfg(
        func=of.com_over_support_foot,
        weight=COM_W,
        params={**gate, "std": COM_STD, "key": "com_over_support"},
    )
    cfg.rewards["onefoot_wrong_foot"] = RewardTermCfg(
        func=of.onefoot_wrong_foot, weight=WRONG_W, params={"mode": "stand"}
    )
    # after the pay terms (dict order = compute order): it reads what they paid
    cfg.rewards["onefoot_clawback"] = RewardTermCfg(
        func=of.onefoot_clawback,
        weight=-1.0,
        params={"weights": {"onefoot_hold": HOLD_W, "com_over_support": COM_W}},
    )
    return cfg


def make_jump_onefoot_env_cfg(
    play: bool = False, max_current: float = MAX_CURRENT_A, height_cap: float | None = HEIGHT_CAP
) -> ManagerBasedRlEnvCfg:
    """Stage B: jump (JumpHigh's frontier, paid up to `height_cap`; None = v1, uncapped), land
    on the commanded foot and hold it."""
    cfg = _onefoot_base(play, max_current)
    cfg.rewards["jump_height_air"].params["close_s"] = JUMP_CLOSE_S
    cfg.rewards["jump_height_air"].params["cap"] = height_cap
    assert cfg.rewards["jump_clawback"].params == {
        "air_weight": AIR_W, "ground_weight": GROUND_W, "height_scale": HEIGHT_SCALE
    }  # fmt: skip
    land = {"window_s": LAND_WINDOW_S, "full_height": LAND_FULL_HEIGHT}
    cfg.rewards["onefoot_hold"] = RewardTermCfg(
        func=of.onefoot_hold, weight=HOLD_W, params={"mode": "land", **land, "key": "onefoot_hold"}
    )
    cfg.rewards["com_over_support"] = RewardTermCfg(
        func=of.com_over_support_foot,
        weight=COM_W,
        params={"mode": "land", **land, "std": COM_STD, "key": "com_over_support"},
    )
    cfg.rewards["onefoot_landing_bonus"] = RewardTermCfg(
        func=of.onefoot_landing_bonus,
        weight=BONUS_W,
        params={"confirm_s": CONFIRM_S, **land, "key": "onefoot_landing_bonus"},
    )
    cfg.rewards["onefoot_wrong_foot"] = RewardTermCfg(
        func=of.onefoot_wrong_foot, weight=WRONG_W, params={"mode": "land"}
    )
    cfg.rewards["onefoot_clawback"] = RewardTermCfg(
        func=of.onefoot_clawback,
        weight=-1.0,
        params={"weights": {"onefoot_hold": HOLD_W, "com_over_support": COM_W,
                            "onefoot_landing_bonus": BONUS_W}},
    )  # fmt: skip
    assert mdp.FEET_SENSOR in {s.name for s in cfg.scene.sensors}
    return cfg


OneFootStandRlCfg = dataclasses.replace(
    JumpHighRlCfg,  # Roulade's PPO + mirror loss: the mirror maps c = +1 onto c = -1
    experiment_name="rfs_onefoot_stand",
    run_name="rfs_onefoot_stand",
    max_iterations=1000,
    save_interval=100,
)
JumpOneFootRlCfg = dataclasses.replace(
    JumpHighRlCfg,
    experiment_name="rfs_jump_onefoot",
    run_name="rfs_jump_onefoot",
    max_iterations=1500,
    save_interval=150,
)
