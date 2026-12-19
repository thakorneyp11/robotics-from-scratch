"""Rfs-Race-<Racer>: an office object learns to go forward along its lane, from a standstill.

One task per racer (TASKS below), nothing else differs between them. The racer is the MJCF of
assets/mjcf/<name>.xml with its own <position>/<velocity> actuators (XmlActuatorCfg: training
and the CPU replay share gains and force limits). Freejoint root, no motor on it.

Spawn: the rest pose of <name>.json at the env origin, yaw jittered +/-YAW_JITTER, zero
velocity. Episode EPISODE_LENGTH_S; it ends only on the timeout or a NaN state (any pose, no
fall penalty).

Action: one target per actuated joint. Position joints: target = mid + half_range * a (a = 1
is the top of the joint's range). Velocity joints (the chair's seat spin): target speed =
max_speed * a.

Rewards (episode sums are weight x the stated quantity; mjlab scales by dt):
  race_progress   +PROGRESS_W per metre of new forward ground of the root along the lane
                  (the record only: rocking pays nothing; mdp_race.py)
  lane_drift_l2   LANE_W x (lateral offset, m)^2
  action_rate_l2  ACTION_RATE_W x |a_t - a_{t-1}|^2
  effort_l2       EFFORT_W x mean (force / force limit)^2

Domain randomization at startup, per env: friction x[0.7, 1.3] on every racer geom, mass
(and inertia) x[0.85, 1.15] per body, actuator force limits x[0.8, 1.2] (not the chair: mjlab
1.3 cannot randomize a velocity actuator, so both chair motors keep their nominal limits).

PPO (rsl_rl): 256-128-64 ELU actor and critic, obs normalisation, adaptive learning rate.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np
from mjlab.actuator.xml_actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp import events as mj_events
from mjlab.envs.mdp import rewards as mj_rewards
from mjlab.envs.mdp import terminations as mj_terms
from mjlab.envs.mdp.actions import JointPositionActionCfg, JointVelocityActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig

from rfs_office_tasks.tasks import mdp_race

MJCF = Path(__file__).resolve().parents[2] / "assets" / "mjcf"
RACERS = ("laptop", "office_chair", "stapler", "filing_cabinet", "cardboard_box")
TASKS = {  # task id -> racer
    "Rfs-Race-Laptop": "laptop",
    "Rfs-Race-OfficeChair": "office_chair",
    "Rfs-Race-Stapler": "stapler",
    "Rfs-Race-FilingCabinet": "filing_cabinet",
    "Rfs-Race-CardboardBox": "cardboard_box",
}
EPISODE_LENGTH_S = 10.0
TIMESTEP = 0.002
DECIMATION = 10  # 50 Hz control
YAW_JITTER = math.radians(15)
PROGRESS_W = 10.0
LANE_W = -0.5
ACTION_RATE_W = -0.01
EFFORT_W = -0.05
ENTROPY_COEF = 0.005
FRICTION_DR = (0.7, 1.3)
MASS_DR = (0.85, 1.15)
EFFORT_DR = (0.8, 1.2)


def racer_meta(name: str) -> dict:
    return json.loads((MJCF / f"{name}.json").read_text())


def layout(meta: dict) -> dict:
    """Joint groups in the order the observation and the action use (position, then
    velocity, each in metadata order), with each position joint's mid and half range."""
    pos = [j for j in meta["joints"] if j["control"] == "position"]
    vel = [j for j in meta["joints"] if j["control"] == "velocity"]
    return {
        "pos_joints": tuple(j["name"] for j in pos),
        "mids": tuple(0.5 * (j["lo"] + j["hi"]) for j in pos),
        "halves": tuple(0.5 * (j["hi"] - j["lo"]) for j in pos),
        "vel_joints": tuple(j["name"] for j in vel),
        "max_speeds": tuple(j["hi"] for j in vel),
        "limits": tuple(j["effort"] for j in meta["joints"]),  # XML actuator order
    }


def _quat_from_euler_deg(e) -> tuple[float, float, float, float]:
    q = np.zeros(4)
    mujoco.mju_euler2Quat(q, np.radians(np.asarray(e, dtype=float)), "xyz")
    return tuple(float(v) for v in q)


def entity_cfg(name: str) -> EntityCfg:
    meta = racer_meta(name)
    lay = layout(meta)
    acts = []
    if lay["pos_joints"]:
        acts.append(XmlActuatorCfg(target_names_expr=lay["pos_joints"]))
    if lay["vel_joints"]:
        acts.append(XmlActuatorCfg(target_names_expr=lay["vel_joints"]))
    return EntityCfg(
        spec_fn=lambda: mujoco.MjSpec.from_file(str(MJCF / f"{name}.xml")),
        articulation=EntityArticulationInfoCfg(actuators=tuple(acts)),
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, meta["spawn_z"] + 0.002),
            rot=_quat_from_euler_deg(meta["spawn_euler"]),
            joint_pos={j["name"]: j["rest"] for j in meta["joints"]},
            joint_vel={".*": 0.0},
        ),
    )


def make_race_env_cfg(name: str, play: bool = False) -> ManagerBasedRlEnvCfg:
    meta = racer_meta(name)
    lay = layout(meta)

    obs_params = {k: lay[k] for k in ("pos_joints", "mids", "halves", "vel_joints")}
    actor = {"racer": ObservationTermCfg(func=mdp_race.racer_obs, params=obs_params)}
    critic = {**actor, "progress": ObservationTermCfg(func=mdp_race.race_progress_obs)}

    actions = {}
    if lay["pos_joints"]:
        actions["position"] = JointPositionActionCfg(
            entity_name="robot",
            actuator_names=lay["pos_joints"],
            preserve_order=True,
            use_default_offset=False,
            offset=dict(zip(lay["pos_joints"], lay["mids"], strict=True)),
            scale=dict(zip(lay["pos_joints"], lay["halves"], strict=True)),
        )
    if lay["vel_joints"]:
        actions["velocity"] = JointVelocityActionCfg(
            entity_name="robot",
            actuator_names=lay["vel_joints"],
            preserve_order=True,
            use_default_offset=False,
            scale=dict(zip(lay["vel_joints"], lay["max_speeds"], strict=True)),
        )

    events = {
        "reset_base": EventTermCfg(
            func=mj_events.reset_root_state_uniform,
            mode="reset",
            params={"pose_range": {"yaw": (-YAW_JITTER, YAW_JITTER)}, "velocity_range": {}},
        ),
        "reset_joints": EventTermCfg(
            func=mj_events.reset_joints_by_offset,
            mode="reset",
            params={
                "position_range": (0.0, 0.0),
                "velocity_range": (0.0, 0.0),
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
            },  # fmt: skip
        ),
        "reset_race": EventTermCfg(func=mdp_race.reset_race_state, mode="reset"),
        "friction": EventTermCfg(
            mode="startup",
            func=dr.geom_friction,
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=(".*",)),
                "operation": "scale",
                "ranges": FRICTION_DR,
            },  # fmt: skip
        ),
        "mass": EventTermCfg(
            mode="startup",
            func=dr.pseudo_inertia,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=(".*",)),
                "alpha_range": (0.5 * math.log(MASS_DR[0]), 0.5 * math.log(MASS_DR[1])),
            },  # fmt: skip
        ),
        "motor": EventTermCfg(
            mode="startup",
            func=dr.effort_limits,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "effort_limit_range": EFFORT_DR,
                "operation": "scale",
            },  # fmt: skip
        ),
    }
    if lay["vel_joints"]:
        # mjlab 1.3's dr.effort_limits takes whole actuator groups and refuses a velocity one,
        # so the chair keeps its nominal motor limits (friction and mass DR still apply)
        events.pop("motor")
    if play:
        for k in ("friction", "mass", "motor"):
            events.pop(k, None)

    rewards = {
        "race_progress": RewardTermCfg(func=mdp_race.race_progress, weight=PROGRESS_W),
        "lane_drift_l2": RewardTermCfg(func=mdp_race.lane_drift_l2, weight=LANE_W),
        "action_rate_l2": RewardTermCfg(func=mj_rewards.action_rate_l2, weight=ACTION_RATE_W),
        "effort_l2": RewardTermCfg(
            func=mdp_race.effort_l2, weight=EFFORT_W, params={"limits": lay["limits"]}
        ),  # fmt: skip
    }
    terminations = {
        "time_out": TerminationTermCfg(func=mj_terms.time_out, time_out=True),
        "nan_state": TerminationTermCfg(func=mj_terms.nan_detection),
    }

    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(terrain_type="plane"),
            entities={"robot": entity_cfg(name)},
            num_envs=1,
            env_spacing=4.0,
        ),
        observations={
            "actor": ObservationGroupCfg(actor, enable_corruption=False),
            "critic": ObservationGroupCfg(critic, enable_corruption=False),
        },
        actions=actions,
        events=events,
        rewards=rewards,
        terminations=terminations,
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name="base",
            distance=3.0,
            elevation=-20.0,
            azimuth=135.0,
        ),
        sim=SimulationCfg(
            nconmax=meta["nconmax"],
            njmax=4 * meta["nconmax"] + 16,
            mujoco=MujocoCfg(timestep=TIMESTEP, integrator="implicitfast", cone="elliptic"),
        ),
        decimation=DECIMATION,
        episode_length_s=1e9 if play else EPISODE_LENGTH_S,
    )


def make_rl_cfg(name: str) -> RslRlOnPolicyRunnerCfg:
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=(256, 128, 64),
            activation="elu",
            obs_normalization=True,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
            },  # fmt: skip
        ),
        critic=RslRlModelCfg(
            hidden_dims=(256, 128, 64), activation="elu", obs_normalization=True
        ),  # fmt: skip
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=ENTROPY_COEF,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=1.0e-3,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
        experiment_name=f"rfs_race_{name}",
        run_name=f"race_{name}",
        save_interval=100,
        num_steps_per_env=24,
        max_iterations=1500,
    )
