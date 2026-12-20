"""The training task: get up along the slow motion, whatever is different about this dog.

The network answers 50 times a second with a correction to each of the 15 servo targets
(``follow.py``). It sees the last five readings, the slow motion and its last two answers. Servos,
friction, weight and load differ from world to world, by more than the falls the motion was
searched on, because correcting for that is the one thing a blind motion cannot do.

The dog's parts pass through each other here (the GPU has no time for their meshes). What keeps
them apart is staying close to a motion in which they do not meet; the test's simulator is solid.
"""

import mujoco
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr, nan_detection, reset_scene_to_default, time_out
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from rfs_dog_tasks.mdp import servos

from . import mdp
from .follow import FollowCfg
from .shared import STANCE, plant

TIMESTEP, DECIMATION = 0.004, 5  # 50 answers a second
READINGS, ANSWERS = 5, 2
SECONDS = 8.0
SERVO, WHEEL = r"(fl|fr|br|bl)_(hip|thigh|calf)_joint|arm_.*_joint", r".*_wheel_joint"


def dog() -> mujoco.MjSpec:
    spec = plant.dog_spec()
    spec.option.timestep = TIMESTEP
    for geom in spec.geoms:
        if geom.name.endswith("_collision") and geom.name not in plant.WHEELS:
            geom.priority, geom.condim = 1, 3  # its own friction counts, not the floor's
    return spec


def floor() -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    spec.worldbody.add_body(name="ground").add_geom(
        name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05],
        contype=2, conaffinity=1,
    )  # fmt: skip
    return spec


def scene_cfg(num_envs: int = 4096) -> ManagerBasedRlEnvCfg:
    pose = dict(zip(plant.JOINTS, map(float, STANCE), strict=True))
    servo = XmlActuatorCfg(
        target_names_expr=plant.JOINTS,
        delay_min_lag=1, delay_max_lag=8, delay_hold_prob=0.995,  # 4 to 32 ms, changing rarely
    )  # fmt: skip
    robot = EntityCfg(
        spec_fn=dog,
        init_state=EntityCfg.InitialStateCfg(pos=(0, 0, 0.122), joint_pos=pose | {WHEEL: 0.0}),
        articulation=EntityArticulationInfoCfg(actuators=(servo,)),
    )
    moving = lambda: SceneEntityCfg("robot", joint_names=SERVO)  # noqa: E731
    body = lambda name: SceneEntityCfg("robot", body_names=name)  # noqa: E731
    geoms = lambda name: SceneEntityCfg("robot", geom_names=name)  # noqa: E731

    def once(func, **params):
        return EventTermCfg(func=func, mode="startup", params=params)

    def each(func, **params):
        return EventTermCfg(func=func, mode="reset", params=params)

    last = ObservationTermCfg(func=mdp.last_answer, history_length=ANSWERS)
    plan = ObservationTermCfg(func=mdp.motion)
    return ManagerBasedRlEnvCfg(
        decimation=DECIMATION,
        episode_length_s=SECONDS,
        scene=SceneCfg(num_envs=num_envs, env_spacing=0.0,
                       entities={"robot": robot, "ground": EntityCfg(spec_fn=floor)}),
        sim=SimulationCfg(
            nconmax=48, njmax=200,
            mujoco=MujocoCfg(timestep=TIMESTEP, iterations=10, ls_iterations=20),
        ),
        actions={"follow": FollowCfg()},
        observations={
            "actor": ObservationGroupCfg(terms={
                "readings": ObservationTermCfg(
                    func=mdp.readings, history_length=READINGS,
                    delay_min_lag=0, delay_max_lag=2, delay_hold_prob=0.98,
                ),
                "motion": plan,
                "answers": last,
            }),
            "critic": ObservationGroupCfg(terms={
                "truth": ObservationTermCfg(func=mdp.truth), "motion": plan,
                "answers": ObservationTermCfg(func=mdp.last_answer),
            }),
        },
        events={
            "reset": each(reset_scene_to_default),
            "lie_down": each(mdp.lie_down),
            "servos": each(servos, stiffness=(0.4, 1.3), torque=(0.5, 1.15), each=0.1),
            "drag": each(dr.joint_damping, ranges=(0.7, 2.0), operation="scale",
                         shared_random=True, asset_cfg=moving()),
            "stiction": each(dr.joint_friction, ranges=(0.0, 0.06), operation="abs",
                             shared_random=True, asset_cfg=moving()),
            "axles": each(dr.joint_friction, ranges=(0.003, 0.12), operation="abs",
                          distribution="log_uniform", shared_random=True,
                          asset_cfg=SceneEntityCfg("robot", joint_names=WHEEL)),
            "zeros": each(dr.encoder_bias, bias_range=(-0.035, 0.035), asset_cfg=moving()),
            "grip": each(dr.geom_friction, ranges=(0.25, 1.2), operation="abs", axes=[0],
                         shared_random=True, asset_cfg=geoms(plant.WHEELS)),
            "skin": each(dr.geom_friction, ranges=(0.1, 0.9), operation="abs", axes=[0],
                         shared_random=True, asset_cfg=geoms(r"(?!.*wheel).*_collision")),
            "mass": once(dr.pseudo_inertia, alpha_range=(-0.06, 0.06), asset_cfg=body(plant.TRUNK)),
            "balance": once(dr.body_com_offset, operation="add", asset_cfg=body(plant.TRUNK),
                            ranges={0: (-0.012, 0.012), 1: (-0.008, 0.008), 2: (-0.008, 0.008)}),
            "load": once(dr.body_mass, ranges=(0.0001, 0.3), operation="abs",
                         asset_cfg=body("payload")),
        },
        rewards={
            "stood": RewardTermCfg(func=mdp.stood, weight=4.0),
            "upright": RewardTermCfg(func=mdp.upright, weight=1.0),
            "on_track": RewardTermCfg(func=mdp.on_track, weight=0.5, params={"std": 0.25}),
            "correction": RewardTermCfg(func=mdp.correction, weight=-0.5),
            "answer_rate": RewardTermCfg(func=mdp.answer_rate, weight=-0.02),
            "tumbling": RewardTermCfg(func=mdp.tumbling, weight=-0.02),
            "joint_speed": RewardTermCfg(func=mdp.joint_speed, weight=-0.002),
            "torque": RewardTermCfg(func=mdp.torque, weight=-0.1),
        },
        terminations={
            "time_out": TerminationTermCfg(func=time_out, time_out=True),
            "blew_up": TerminationTermCfg(func=nan_detection),
        },
    )  # fmt: skip


def ppo_cfg() -> RslRlOnPolicyRunnerCfg:
    def net(sizes, **more):
        return RslRlModelCfg(hidden_dims=sizes, activation="elu", obs_normalization=True, **more)

    noise = {"class_name": "GaussianDistribution", "init_std": 0.3, "std_type": "scalar"}
    return RslRlOnPolicyRunnerCfg(
        actor=net((256, 128, 64), distribution_cfg=noise),
        critic=net((512, 256, 128)),
        algorithm=RslRlPpoAlgorithmCfg(entropy_coef=0.001, gamma=0.99, lam=0.95),
        experiment_name="rfs_dog_getup",
        num_steps_per_env=24,
        max_iterations=1500,
        save_interval=150,
        logger="tensorboard",
        upload_model=False,
    )
