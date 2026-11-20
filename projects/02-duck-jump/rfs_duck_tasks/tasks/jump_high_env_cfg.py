"""Rfs-JumpHigh-Flat-Backlash-MicroDuck: a vertical jump, as high as possible, then stand.

Triggered episodic skill (Roulade / BallKick style): the policy switch starts the jump, the
command is constant (twist ~0, head/body slots zero-padded), the actor sees the shared 61-D obs
and outputs 14 joint targets, so it exports to the same [1, 61] -> [1, 14] ONNX contract.

Built from microduck_rl's Roulade cfg by surgery, so its DR / obs noise / delays / BAM friction
stack stays in sync: Roulade's rewards, spawn event and curricula come out; the robot becomes the
groundcontact + backlash model whose BAM servos are limited to 1.0 A (robot.py); the critic gets
VelStand's exact 76-D layout back (Roulade drops `foot_height`), so a VelStand checkpoint
warm-starts actor, critic and optimizer.

Reward (weights below; episode sums are weight x the stated quantity, mjlab scales by dt):
  jump_height_air    +10  per 5 cm of in-flight trunk-height record above z0 (frontier)
  jump_height_ground  +2  per 5 cm of trunk-height record without flight, capped at 2 cm
  jump_landing        +4  per s: upright x height ~ STAND_Z x low speed x feet down, for 1 s
                          after the apex, scaled by min(1, apex / 2 cm)
  jump_upright_after  +1  per s: cos(tilt), same gate
  landing_accel     +0.002 x -|a_z| after the apex with a foot down (self-negating -> +weight)
  trunk_head_impact  -0.01 x N above 1 N of trunk/head contact force
  fall              -100  x is_terminated (fell / too low / NaN; not the timeout): -2 per fall
  + Roulade's regularisers: action_rate_l2 (curriculum), dof_pos_limits, body_ang_vel,
    angular_momentum, self_collisions, joint_torque_rate_l2 (curriculum from 0)
"""

from __future__ import annotations

import dataclasses
import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import rewards as mj_rewards
from mjlab.envs.mdp import terminations as mj_terms
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.sensor import (
    ContactMatch,
    ContactSensorCfg,
    ObjRef,
    RingPatternCfg,
    TerrainHeightSensorCfg,
)
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.backlash import make_backlash_variant
from mjlab_microduck.tasks.microduck_roulade_env_cfg import (
    MicroduckRouladeRlCfg,
    make_microduck_roulade_env_cfg,
)

from rfs_duck_tasks.robot import BACKLASH_1A_ROBOT_CFG
from rfs_duck_tasks.tasks import mdp

TASK_ID = "Rfs-JumpHigh-Flat-Backlash-MicroDuck"
EPISODE_LENGTH_S = 3.0
# Trunk z standing at HOME: Pollen measured 0.115 in sim on the non-backlash groundcontact model
# (microduck_roulade_env_cfg.STAND_Z); the kinematic HOME pose with feet flat gives 0.117 on
# the backlash model (our kinematic check, 2026-11-20); a full Roulade tuck gives 0.071.
STAND_Z = 0.115
MIN_TRUNK_Z = 0.05  # base too low: below the deepest crouch (0.071), above a trunk on the floor
FALL_TILT_DEG = 70.0
LAND_WINDOW_S = 1.0
LAND_FULL_HEIGHT = 0.02  # apex at which the landing reward reaches full weight
HEIGHT_SCALE = 0.05  # one frontier weight unit per 5 cm
MIDAIR_STAGES = ((0, 0.30), (600, 0.20), (1200, 0.10))  # (iteration, mid-air spawn share)

# VelStand's critic, term by term (76 values), so its checkpoint loads strictly
CRITIC_ORDER = (
    "base_lin_vel", "base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions",
    "command", "foot_height", "foot_air_time", "foot_contact", "foot_contact_forces",
    "head_command", "body_command",
)  # fmt: skip
ACTOR_ORDER = (
    "base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions", "command",
    "head_command", "body_command",
)  # fmt: skip

_ROULADE_ONLY_REWARDS = ("arrival_damping", "gentle_landing")
_ROULADE_ONLY_CURRICULA = ("roulade_spawn_mix", "arrival_damping_weight", "gentle_landing_weight")
STEPS = 24  # env steps per PPO iteration (num_steps_per_env)
FOOT_SITES = ("left_foot", "right_foot")


def make_jump_high_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_roulade_env_cfg(play=play)
    cfg.episode_length_s = EPISODE_LENGTH_S

    # --- sensors: feet + self collision + whole-robot ground contact from Roulade (its
    # head-pivot sensor goes); + VelStand's foot height scan (critic) + trunk/head force
    sensors = {s.name: s for s in cfg.scene.sensors}
    sensors.pop("head_ground_contact")
    foot_height_scan = TerrainHeightSensorCfg(
        name="foot_height_scan",
        frame=tuple(ObjRef(type="site", name=s, entity="robot") for s in FOOT_SITES),
        pattern=RingPatternCfg.single_ring(radius=0.04, num_samples=2),
        ray_alignment="yaw",
        max_distance=1.0,
        exclude_parent_body=True,
        include_geom_groups=(0,),
        debug_vis=False,
    )  # fmt: skip
    trunk_head_impact = ContactSensorCfg(
        name="trunk_head_impact",
        primary=ContactMatch(mode="body", pattern=r"^(trunk_base|jaw_soft)$", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
    )
    assert mdp.ROBOT_GROUND_SENSOR in sensors and mdp.FEET_SENSOR in sensors
    cfg.scene.sensors = (*sensors.values(), foot_height_scan, trunk_head_impact)

    # --- rewards: drop Roulade's task terms, keep its regularisers -------------------------
    for name in [n for n in cfg.rewards if n.startswith("roulade_")] + list(_ROULADE_ONLY_REWARDS):
        del cfg.rewards[name]
    cfg.rewards["jump_height_air"] = RewardTermCfg(
        func=mdp.jump_height_air, weight=10.0, params={"height_scale": HEIGHT_SCALE}
    )
    cfg.rewards["jump_height_ground"] = RewardTermCfg(
        func=mdp.jump_height_ground,
        weight=2.0,
        params={"height_scale": HEIGHT_SCALE, "ground_cap": 0.02},
    )
    land = {"window_s": LAND_WINDOW_S, "full_height": LAND_FULL_HEIGHT}
    cfg.rewards["jump_landing"] = RewardTermCfg(
        func=mdp.jump_landing,
        weight=4.0,
        params={"target_height": STAND_Z, "height_std": 0.02, "upright_std": 0.3,
                "vel_std": 0.3, **land},
    )  # fmt: skip
    cfg.rewards["jump_upright_after_apex"] = RewardTermCfg(
        func=mdp.jump_upright_after_apex, weight=1.0, params=dict(land)
    )
    # self-negating (returns -|a_z|) -> POSITIVE weight
    cfg.rewards["landing_accel"] = RewardTermCfg(
        func=mdp.landing_vertical_accel_penalty, weight=0.002, params={"window_s": LAND_WINDOW_S}
    )
    cfg.rewards["trunk_head_impact"] = RewardTermCfg(
        func=microduck_mdp.body_impact_cost,
        weight=-0.01,
        params={"sensor_name": trunk_head_impact.name, "threshold": 1.0},
    )
    cfg.rewards["fall"] = RewardTermCfg(func=mj_rewards.is_terminated, weight=-100.0)
    cfg.rewards["action_rate_l2"].weight = -0.05

    # --- terminations: fall (tilt or trunk too low) + NaN guard + timeout ------------------
    cfg.terminations["fell_over"] = TerminationTermCfg(
        func=mj_terms.bad_orientation, params={"limit_angle": math.radians(FALL_TILT_DEG)}
    )
    cfg.terminations["base_too_low"] = TerminationTermCfg(
        func=mj_terms.root_height_below_minimum, params={"minimum_height": MIN_TRUNK_Z}
    )
    cfg.terminations["nan_state"] = TerminationTermCfg(
        func=microduck_mdp.robot_state_is_nan,
        params={"sensor_names": (mdp.FEET_SENSOR, trunk_head_impact.name)},
        time_out=False,
    )

    # --- events: Roulade's spawn goes, a standing / mid-air spawn comes in (last, so it runs
    # after reset_base and reset_robot_joints) ----------------------------------------------
    del cfg.events["set_roulade_state"]
    cfg.events["reset_jump"] = EventTermCfg(
        func=mdp.reset_jump_state,
        mode="reset",
        params={"stand_z": STAND_Z, "midair_prob": 0.0 if play else MIDAIR_STAGES[0][1]},
    )

    # --- critic: VelStand's 76-D layout and order, sensor terms NaN-safe -------------------
    critic = cfg.observations["critic"].terms
    critic["foot_height"] = ObservationTermCfg(
        func=microduck_mdp.foot_height_safe, params={"sensor_name": foot_height_scan.name}
    )
    for term, safe in (
        ("foot_contact_forces", microduck_mdp.foot_contact_forces_safe),
        ("foot_air_time", microduck_mdp.foot_air_time_safe),
    ):
        critic[term].func = safe
    cfg.observations["critic"].terms = {k: critic[k] for k in CRITIC_ORDER}
    assert tuple(cfg.observations["actor"].terms) == ACTOR_ORDER

    # --- curricula: Roulade's roll schedule goes; DR ramps stay (500/1000/1500 iterations) -
    for name in _ROULADE_ONLY_CURRICULA:
        cfg.curriculum.pop(name, None)
    cfg.curriculum["action_rate_weight"].params["weight_stages"] = [
        {"step": 0, "weight": -0.05},
        {"step": 600 * STEPS, "weight": -0.1},
        {"step": 1200 * STEPS, "weight": -0.2},
    ]
    cfg.curriculum["torque_rate_weight"].params["weight_stages"] = [
        {"step": 0, "weight": 0.0},
        {"step": 1000 * STEPS, "weight": -5e-4},
    ]
    cfg.curriculum["landing_accel_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "landing_accel",  # POSITIVE weights: the func is self-negating
            "weight_stages": [{"step": 0, "weight": 0.002},
                              {"step": 1000 * STEPS, "weight": 0.005}],
        },
    )  # fmt: skip
    if not play:
        cfg.curriculum["midair_spawn_mix"] = CurriculumTermCfg(
            func=microduck_mdp.event_param_curriculum,
            params={
                "event_name": "reset_jump",
                "param_stages": [{"step": it * STEPS, "params": {"midair_prob": p}}
                                 for it, p in MIDAIR_STAGES],
            },
        )  # fmt: skip

    # --- robot: groundcontact + backlash, BAM at 1.0 A; backlash obs (encoder view) --------
    return make_backlash_variant(cfg, BACKLASH_1A_ROBOT_CFG)


JumpHighRlCfg = dataclasses.replace(
    MicroduckRouladeRlCfg,  # 512-256-128 ELU, obs normalisation, PPO + mirror loss (symmetry)
    experiment_name="rfs_jump_high",
    run_name="rfs_jump_high",
    max_iterations=2000,
    save_interval=200,
)
