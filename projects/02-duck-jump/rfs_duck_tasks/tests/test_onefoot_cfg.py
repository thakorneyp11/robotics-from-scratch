"""Cfg invariants of the one-foot tasks, stage A and B at 1.0 and 1.75 A (CPU, no env built)."""

import pytest
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg
from mjlab_microduck.robot import microduck_constants as mc
from mjlab_microduck.tasks import mdp as microduck_mdp
from rfs_duck_tasks.robot import CurrentLimitedBacklashBamActuatorCfg
from rfs_duck_tasks.tasks import mdp
from rfs_duck_tasks.tasks import mdp_onefoot as of
from rfs_duck_tasks.tasks import onefoot_env_cfg as cfgmod
from rfs_duck_tasks.tasks.jump_high_env_cfg import ACTOR_ORDER, CRITIC_ORDER
from test_jump_high_cfg import SELF_NEGATING

STAND = {cfgmod.STAND_TASK_ID: 1.0, cfgmod.STAND_TASK_ID_1A75: 1.75}
JUMP = {cfgmod.JUMP_TASK_ID: 1.0, cfgmod.JUMP_TASK_ID_1A75: 1.75}
AMPS = {**STAND, **JUMP}

_REGULARISERS = {
    "trunk_head_impact": -1, "fall": -1, "action_rate_l2": -1, "dof_pos_limits": -1,
    "body_ang_vel": -1, "angular_momentum": -1, "self_collisions": -1,
    "joint_torque_rate_l2": 0,  # 0 until the curriculum turns it on (negative)
}  # fmt: skip
STAND_SIGN = {**_REGULARISERS, "onefoot_hold": +1, "com_over_support": +1,
              "onefoot_wrong_foot": -1, "onefoot_clawback": -1}  # fmt: skip
JUMP_SIGN = {**STAND_SIGN, "jump_height_air": +1, "jump_height_ground": +1, "jump_clawback": -1,
             "landing_accel": +1, "onefoot_landing_bonus": +1}  # fmt: skip
TASK_REWARDS = {"onefoot_hold", "com_over_support", "onefoot_landing_bonus", "jump_height_air",
                "jump_height_ground"}  # fmt: skip


def expected_sign(task):
    return STAND_SIGN if task in STAND else JUMP_SIGN


CASES = [(t, p) for t in AMPS for p in (False, True)]


@pytest.fixture(params=CASES, ids=[f"{t}-{'play' if p else 'train'}" for t, p in CASES])
def cfg(request):
    task, play = request.param
    c = load_env_cfg(task, play=play)
    c._rfs_task = task
    return c


def test_registered():
    assert set(AMPS) <= set(list_tasks())


def test_current_limit(cfg):
    robot = cfg.scene.entities["robot"]
    assert robot.spec_fn is mc.get_backlash_spec
    (act,) = robot.articulation.actuators
    assert type(act) is CurrentLimitedBacklashBamActuatorCfg
    assert act.max_current == AMPS[cfg._rfs_task]


def test_obs_layout(cfg):
    assert tuple(cfg.observations["actor"].terms) == ACTOR_ORDER  # 61-D
    assert tuple(cfg.observations["critic"].terms) == CRITIC_ORDER  # VelStand's 76-D
    assert cfg.observations["actor"].terms["command"].params == {"command_name": of.COMMAND}


def test_foot_choice_command(cfg):
    cmd = cfg.commands[of.COMMAND]
    assert type(cmd) is of.FootChoiceCommandCfg and cmd.foot is None  # 50/50 left / right
    assert min(cmd.resampling_time_range) > cfg.episode_length_s  # constant per episode
    assert list(cfg.commands) == [of.COMMAND]


def test_episode_and_spawn(cfg):
    assert cfg.episode_length_s == cfgmod.EPISODE_LENGTH_S == 4.0
    assert cfg.events["reset_jump"].params["midair_prob"] == 0.0
    assert "midair_spawn_mix" not in cfg.curriculum
    assert list(cfg.events)[-2:] == ["reset_jump", "reset_onefoot"]


def test_reward_signs(cfg):
    sign = expected_sign(cfg._rfs_task)
    assert set(cfg.rewards) == set(sign), set(cfg.rewards) ^ set(sign)
    for name, s in sign.items():
        w = cfg.rewards[name].weight
        assert (w > 0) if s > 0 else (w < 0) if s < 0 else (w == 0), (name, w)
        if cfg.rewards[name].func in SELF_NEGATING:
            assert w > 0, name
    for cur in cfg.curriculum.values():
        if cur.func is microduck_mdp.reward_weight:
            name = cur.params["reward_name"]
            assert name in cfg.rewards, f"curriculum on a removed reward: {name}"
            for stage in cur.params["weight_stages"]:
                assert stage["weight"] * (sign[name] or -1) >= 0, (name, stage)
        if cur.func is microduck_mdp.event_param_curriculum:
            assert cur.params["event_name"] in cfg.events


def test_clawbacks_follow_what_they_claw_back(cfg):
    names = list(cfg.rewards)
    claw = cfg.rewards["onefoot_clawback"].params["weights"]
    paying = {n for n in names if n in TASK_REWARDS and not n.startswith("jump_")}
    assert set(claw) == paying  # every one-foot pay term, nothing else
    for key, w in claw.items():
        assert cfg.rewards[key].weight == w and cfg.rewards[key].params["key"] == key
        assert names.index("onefoot_clawback") > names.index(key)
    if "jump_clawback" in cfg.rewards:
        p = cfg.rewards["jump_clawback"].params
        assert p["air_weight"] == cfg.rewards["jump_height_air"].weight
        assert p["ground_weight"] == cfg.rewards["jump_height_ground"].weight
        assert names.index("jump_clawback") > names.index("jump_height_ground")


def test_gates(cfg):
    r = cfg.rewards
    if cfg._rfs_task in STAND:
        for n in ("onefoot_hold", "com_over_support", "onefoot_wrong_foot"):
            assert r[n].params["mode"] == "stand", n
        assert not {n for n in r if n.startswith("jump_")}
    else:
        for n in ("onefoot_hold", "com_over_support", "onefoot_wrong_foot"):
            assert r[n].params["mode"] == "land", n
        # the frontier closes early enough for a landing + the confirmed 1 s hold
        close = r["jump_height_air"].params["close_s"]
        assert close >= r["onefoot_landing_bonus"].params["confirm_s"] + 0.5
        assert r["onefoot_landing_bonus"].params["window_s"] <= close
        assert r["jump_height_air"].func is mdp.jump_height_air  # imported, not copied
        assert r["jump_clawback"].func is mdp.jump_clawback


def test_per_foot_sensors(cfg):
    sensors = {s.name: s for s in cfg.scene.sensors}
    for name, side in ((of.LEFT_FOOT_SENSOR, "left"), (of.RIGHT_FOOT_SENSOR, "right")):
        assert sensors[name].primary.pattern == rf"^{side}_foot_collision$"
    assert {mdp.FEET_SENSOR, mdp.ROBOT_GROUND_SENSOR} <= set(sensors)


@pytest.mark.parametrize(
    "task,exp,iters,every",
    [(cfgmod.STAND_TASK_ID, "rfs_onefoot_stand", 1000, 100),
     (cfgmod.JUMP_TASK_ID, "rfs_jump_onefoot", 1500, 150)],
)  # fmt: skip
def test_rl_cfg(task, exp, iters, every):
    rl = load_rl_cfg(task)
    assert (rl.experiment_name, rl.max_iterations, rl.save_interval) == (exp, iters, every)
    assert rl.algorithm.symmetry_cfg is not None  # the mirror maps c = +1 onto c = -1
    assert rl.actor.obs_normalization and rl.actor.hidden_dims == (512, 256, 128)
