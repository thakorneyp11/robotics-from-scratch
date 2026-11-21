"""Cfg invariants of Rfs-JumpHigh-Flat-Backlash-MicroDuck (CPU, no env built)."""

import dataclasses

import pytest
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg
from mjlab_microduck.robot import microduck_constants as mc
from mjlab_microduck.tasks import mdp as microduck_mdp
from rfs_duck_tasks.robot import CurrentLimitedBacklashBamActuatorCfg
from rfs_duck_tasks.tasks import mdp
from rfs_duck_tasks.tasks.jump_high_env_cfg import (
    ACTOR_ORDER,
    CRITIC_ORDER,
    TASK_ID,
    TASK_ID_1A75,
)

AMPS = {TASK_ID: 1.0, TASK_ID_1A75: 1.75}

# every reward term and the sign its weight must have (AGENTS.md: cost >= 0 -> weight < 0;
# self-negating *_penalty <= 0 -> weight > 0; reward >= 0 -> weight > 0)
EXPECTED_SIGN = {
    "jump_height_air": +1,
    "jump_height_ground": +1,
    "jump_landing": +1,
    "jump_upright_after_apex": +1,
    "jump_clawback": -1,  # cost, the height pay of a fallen episode
    "landing_accel": +1,  # self-negating
    "trunk_head_impact": -1,  # cost
    "fall": -1,  # is_terminated, 1 on a fall
    "action_rate_l2": -1,
    "dof_pos_limits": -1,
    "body_ang_vel": -1,
    "angular_momentum": -1,
    "self_collisions": -1,
    "joint_torque_rate_l2": 0,  # 0 until the curriculum turns it on (negative)
}
SELF_NEGATING = {mdp.landing_vertical_accel_penalty, microduck_mdp.trunk_vertical_accel_penalty}


CASES = [(t, p) for t in AMPS for p in (False, True)]


@pytest.fixture(params=CASES, ids=[f"{t}-{'play' if p else 'train'}" for t, p in CASES])
def cfg(request):
    task, play = request.param
    c = load_env_cfg(task, play=play)
    c._rfs_task = task
    return c


def test_registered():
    assert TASK_ID in list_tasks() and TASK_ID_1A75 in list_tasks()


def test_clawback_after_frontier_and_matching_weights(cfg):
    names = list(cfg.rewards)
    assert names.index("jump_clawback") > max(
        names.index("jump_height_air"), names.index("jump_height_ground")
    )
    p = cfg.rewards["jump_clawback"].params
    assert p["air_weight"] == cfg.rewards["jump_height_air"].weight
    assert p["ground_weight"] == cfg.rewards["jump_height_ground"].weight
    assert p["height_scale"] == cfg.rewards["jump_height_air"].params["height_scale"]


def test_obs_layout(cfg):
    assert tuple(cfg.observations["actor"].terms) == ACTOR_ORDER
    assert tuple(cfg.observations["critic"].terms) == CRITIC_ORDER
    # backlash variant: joints observed through the encoder
    for group in ("actor", "critic"):
        assert cfg.observations[group].terms["joint_pos"].func is mc_obs("joint_pos_rel_backlash")
    # constant command: twist sampled within +/-0.01 (+/-0.05 yaw), head/body zero-padded
    r = cfg.commands["twist"].ranges
    assert (
        max(map(abs, (*r.lin_vel_x, *r.lin_vel_y))) <= 0.01 and max(map(abs, r.ang_vel_z)) <= 0.05
    )
    for slot in ("head_command", "body_command"):
        assert cfg.observations["actor"].terms[slot].func is microduck_mdp.zero_command_padding


def mc_obs(name):
    return getattr(microduck_mdp, name)


def test_reward_signs(cfg):
    assert set(cfg.rewards) == set(EXPECTED_SIGN), set(cfg.rewards) ^ set(EXPECTED_SIGN)
    for name, sign in EXPECTED_SIGN.items():
        w = cfg.rewards[name].weight
        assert (w > 0) if sign > 0 else (w < 0) if sign < 0 else (w == 0), (name, w)
        if cfg.rewards[name].func in SELF_NEGATING:
            assert w > 0, f"{name}: self-negating penalty needs a POSITIVE weight"
    for cur in cfg.curriculum.values():
        if cur.func is microduck_mdp.reward_weight:
            name = cur.params["reward_name"]
            for stage in cur.params["weight_stages"]:
                w, sign = stage["weight"], EXPECTED_SIGN[name]
                assert w * (sign or -1) >= 0, (name, stage)


def test_no_roulade_leftovers(cfg):
    assert not [n for n in cfg.rewards if n.startswith("roulade")]
    assert "set_roulade_state" not in cfg.events
    assert not [n for n in cfg.curriculum if "roulade" in n or "arrival" in n]
    assert "head_ground_contact" not in {s.name for s in cfg.scene.sensors}
    assert list(cfg.events)[-1] == "reset_jump"  # after reset_base / reset_robot_joints


def test_terminations(cfg):
    t = cfg.terminations
    assert {"time_out", "fell_over", "base_too_low", "nan_state"} <= set(t)
    assert t["nan_state"].params["sensor_names"]
    assert t["base_too_low"].params["minimum_height"] < 0.071  # deepest (full tuck) crouch


def test_robot_is_backlash_at_its_current_limit(cfg):
    robot = cfg.scene.entities["robot"]
    assert robot.spec_fn is mc.get_backlash_spec  # groundcontact + backlash model
    (act,) = robot.articulation.actuators
    assert (
        type(act) is CurrentLimitedBacklashBamActuatorCfg and act.max_current == AMPS[cfg._rfs_task]
    )
    # everything else as the vendor's backlash actuator
    (ref,) = mc.MICRODUCK_BACKLASH_ROBOT_CFG.articulation.actuators
    for f in dataclasses.fields(ref):
        if f.name != "max_current":
            assert getattr(act, f.name) == getattr(ref, f.name), f.name


def test_rl_cfg():
    rl = load_rl_cfg(TASK_ID)
    assert rl.experiment_name == "rfs_jump_high"
    assert rl.algorithm.symmetry_cfg is not None  # two-foot jump: mirror loss on
    assert rl.actor.obs_normalization and rl.actor.hidden_dims == (512, 256, 128)
