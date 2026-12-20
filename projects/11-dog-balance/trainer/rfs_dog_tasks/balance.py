"""The training task: keep your footing on a board that leans, while being shoved.

The policy answers 50 times a second with 12 leg targets around a wide stance. It sees the
last five readings and its last three answers, nothing else. Everything uncertain about the real
dog (servo strength, drag, stiction and delay, friction, weight) differs from world to world.
"""

import mujoco
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import (
    dr,
    nan_detection,
    reset_joints_by_offset,
    reset_scene_to_default,
    time_out,
)
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg

from . import mdp
from .plant import plant
from .trouble import TroubleCfg

TIMESTEP, DECIMATION = 0.004, 5  # 50 answers a second
POSE, POSE_HEIGHT = plant.BRACED, plant.BRACED_HEIGHT  # what an answer of zero means
ACTION_SCALE = 0.3  # rad of leg target per unit of network output
READINGS, ANSWERS = 5, 3  # how many of each the policy sees
LEG, WHEEL = r"(fl|fr|br|bl)_(hip|thigh|calf)_joint", r".*_wheel_joint"


def dog() -> mujoco.MjSpec:
    spec = plant.dog_spec()
    spec.option.timestep = TIMESTEP
    for geom in spec.geoms:
        if geom.name not in plant.WHEELS:
            geom.contype = geom.conaffinity = 0  # see mdp.body_touched
    return spec


def board() -> mujoco.MjSpec:
    spec = plant.board_spec(half=2.0)
    spec.option.timestep = TIMESTEP
    spec.body("plate").pos = [0, 0, -plant.BOARD_PIVOT]
    return spec


def scene_cfg(num_envs: int = 4096) -> ManagerBasedRlEnvCfg:
    pose = dict(zip(plant.JOINTS, map(float, POSE), strict=True))
    servo = XmlActuatorCfg(
        target_names_expr=plant.JOINTS,
        delay_min_lag=1, delay_max_lag=8, delay_hold_prob=0.995,  # 4 to 32 ms, changing rarely
    )  # fmt: skip
    robot = EntityCfg(
        spec_fn=dog,
        init_state=EntityCfg.InitialStateCfg(
            pos=(0, 0, POSE_HEIGHT), joint_pos=pose | {WHEEL: 0.0, "hand.*": 0.0}
        ),
        articulation=EntityArticulationInfoCfg(actuators=(servo,)),
    )
    plate = EntityCfg(
        spec_fn=board,
        articulation=EntityArticulationInfoCfg(
            actuators=(XmlActuatorCfg(target_names_expr=("board_roll", "board_pitch")),)
        ),
    )
    legs = lambda: SceneEntityCfg("robot", joint_names=LEG)  # noqa: E731
    body = lambda name: SceneEntityCfg("robot", body_names=name)  # noqa: E731
    wheels = lambda: SceneEntityCfg("robot", geom_names=plant.WHEELS)  # noqa: E731

    def once(func, **params):
        return EventTermCfg(func=func, mode="startup", params=params)

    def each(func, **params):
        return EventTermCfg(func=func, mode="reset", params=params)

    last = ObservationTermCfg(func=mdp.last_action, history_length=ANSWERS)
    return ManagerBasedRlEnvCfg(
        decimation=DECIMATION,
        episode_length_s=10.0,
        scene=SceneCfg(num_envs=num_envs, env_spacing=0.0,
                       entities={"robot": robot, "board": plate}),
        sim=SimulationCfg(
            nconmax=24, njmax=90,
            mujoco=MujocoCfg(timestep=TIMESTEP, iterations=10, ls_iterations=20),
        ),
        actions={
            "legs": JointPositionActionCfg(
                entity_name="robot", actuator_names=(LEG,), scale=ACTION_SCALE
            ),
            "trouble": TroubleCfg(),
        },
        observations={
            "actor": ObservationGroupCfg(terms={
                "readings": ObservationTermCfg(
                    func=mdp.readings, history_length=READINGS,
                    delay_min_lag=0, delay_max_lag=2, delay_hold_prob=0.98,
                ),
                "answers": last,
            }),
            "critic": ObservationGroupCfg(terms={
                "truth": ObservationTermCfg(func=mdp.truth),
                "answers": ObservationTermCfg(func=mdp.last_action),
            }),
        },
        events={
            "reset": each(reset_scene_to_default),
            "pose": each(reset_joints_by_offset, position_range=(-0.05, 0.05),
                         velocity_range=(0.0, 0.0), asset_cfg=legs()),
            "servos": each(mdp.servos, stiffness=(0.4, 1.3), torque=(0.6, 1.15), each=0.1),
            "drag": each(dr.joint_damping, ranges=(0.7, 2.0), operation="scale",
                         shared_random=True, asset_cfg=legs()),
            "stiction": each(dr.joint_friction, ranges=(0.0, 0.06), operation="abs",
                             shared_random=True, asset_cfg=legs()),
            "axles": each(dr.joint_friction, ranges=(0.003, 0.12), operation="abs",
                          distribution="log_uniform", shared_random=True,
                          asset_cfg=SceneEntityCfg("robot", joint_names=WHEEL)),
            "zeros": each(dr.encoder_bias, bias_range=(-0.035, 0.035), asset_cfg=legs()),
            "grip": each(dr.geom_friction, ranges=(0.25, 1.2), operation="abs", axes=[0],
                         shared_random=True, asset_cfg=wheels()),
            "ground": once(mdp.ground, soft_share=0.1, asset_cfg=wheels()),
            "mass": once(dr.pseudo_inertia, alpha_range=(-0.06, 0.06), asset_cfg=body(plant.TRUNK)),
            "balance": once(dr.body_com_offset, operation="add", asset_cfg=body(plant.TRUNK),
                            ranges={0: (-0.012, 0.012), 1: (-0.008, 0.008), 2: (-0.008, 0.008)}),
            "load": once(dr.body_mass, ranges=(0.0001, 0.3), operation="abs",
                         asset_cfg=body("payload")),
        },
        rewards={
            "level": RewardTermCfg(func=mdp.level, weight=2.0, params={"std": 0.2}),
            "home": RewardTermCfg(func=mdp.home, weight=1.0, params={"std": 0.08}),
            "turning": RewardTermCfg(func=mdp.turning, weight=-0.02),
            "posture": RewardTermCfg(func=mdp.posture, weight=-0.1),
            "joint_speed": RewardTermCfg(func=mdp.joint_speed, weight=-0.001),
            "torque": RewardTermCfg(func=mdp.torque, weight=-0.1),
            "action_rate": RewardTermCfg(func=mdp.action_rate, weight=-0.015),
            "feet_in_air": RewardTermCfg(func=mdp.feet_in_air, weight=-0.05),
            # less than the 7 mm the stance has standing still: a margin of 12 mm charged it all
            # the time, and the policies paid by standing up and narrower, so shoves tipped them
            "low_knees": RewardTermCfg(func=mdp.low_knees, weight=-0.5, params={"margin": 0.004}),
            "alive": RewardTermCfg(func=lambda env: ~env.termination_manager.terminated * 1.0,
                                   weight=1.0),
        },
        terminations={
            "time_out": TerminationTermCfg(func=time_out, time_out=True),
            # about one world in 60 million steps blows up: restart it, do not end the run
            "blew_up": TerminationTermCfg(func=nan_detection),
            "tipped": TerminationTermCfg(func=mdp.tipped),
            "body_touched": TerminationTermCfg(func=mdp.body_touched),
            "left_board": TerminationTermCfg(func=mdp.left_board),
        },
        curriculum={
            "level": CurriculumTermCfg(func=lambda env, ids: mdp.trouble(env).promote(ids)),
        },
    )  # fmt: skip


def ppo_cfg() -> RslRlOnPolicyRunnerCfg:
    def net(sizes, **more):
        return RslRlModelCfg(hidden_dims=sizes, activation="elu", obs_normalization=True, **more)

    noise = {"class_name": "GaussianDistribution", "init_std": 0.5, "std_type": "scalar"}
    return RslRlOnPolicyRunnerCfg(
        actor=net((256, 128, 64), distribution_cfg=noise),
        critic=net((512, 256, 128)),
        algorithm=RslRlPpoAlgorithmCfg(entropy_coef=0.002, gamma=0.99, lam=0.95),
        experiment_name="rfs_dog_balance",
        num_steps_per_env=24,
        max_iterations=2000,
        save_interval=200,
        logger="tensorboard",
        upload_model=False,
    )
