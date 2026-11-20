"""Build the one-foot envs (4 worlds; CUDA if available, else CPU) and read back: the current
limit inside the BAM actuators, obs/action dims, the foot choice in actor obs slot 49, which
foot each per-foot sensor and site is, and the per-step sign of every reward term."""

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.lab_api.math import quat_apply_inverse
from rfs_duck_tasks.robot import CurrentLimitedBacklashBamActuator
from rfs_duck_tasks.tasks import mdp_onefoot as of
from test_onefoot_cfg import AMPS, TASK_REWARDS, expected_sign

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
PARAMS = [(t, p) for t in AMPS for p in (False, True)]


@pytest.fixture(scope="module", params=PARAMS,
                ids=[f"{t}-{'play' if p else 'train'}" for t, p in PARAMS])  # fmt: skip
def env(request):
    task, play = request.param
    cfg = load_env_cfg(task, play=play)
    cfg.scene.num_envs = 4
    e = ManagerBasedRlEnv(cfg=cfg, device=DEVICE)
    e._rfs_task = task
    yield e
    e.close()


def test_current_limit_inside_actuators(env):
    acts = env.scene["robot"].actuators
    assert acts and all(type(a) is CurrentLimitedBacklashBamActuator for a in acts)
    for a in acts:
        assert a._bam_model.actuator.max_current == AMPS[env._rfs_task]


def test_dims_and_foot_choice_slot(env):
    obs, _ = env.reset()
    assert obs["actor"].shape == (4, 61) and obs["critic"].shape == (4, 76)
    assert env.action_manager.total_action_dim == 14
    cmd = env.command_manager.get_command(of.COMMAND)
    assert set(cmd[:, of.FOOT_SLOT].tolist()) <= {of.LEFT, of.RIGHT}
    assert (cmd[:, 0] == 0).all() and (cmd[:, 2] == 0).all()
    assert torch.equal(obs["actor"][:, of.FOOT_OBS_INDEX], cmd[:, of.FOOT_SLOT])


def test_left_is_left(env):
    env.reset()
    for _ in range(10):
        env.step(torch.zeros(4, 14, device=env.device))
    for name, geom in ((of.LEFT_FOOT_SENSOR, "left_foot_collision"),
                       (of.RIGHT_FOOT_SENSOR, "right_foot_collision")):  # fmt: skip
        assert [s.primary_name for s in env.scene.sensors[name]._slots] == [geom]
        assert bool((env.scene.sensors[name].data.found > 0).all())  # standing: both down
    robot = env.scene["robot"]
    ids = of.foot_site_ids(env, robot)
    assert [robot.site_names[i] for i in ids] == list(of.FOOT_SITES)
    rel = robot.data.site_pos_w[:, ids] - robot.data.root_link_pos_w[:, None]
    y = torch.stack([quat_apply_inverse(robot.data.root_link_quat_w, rel[:, k])[:, 1]
                     for k in range(2)], dim=-1)  # fmt: skip
    assert bool((y[:, 0] > 0).all() and (y[:, 1] < 0).all())  # +y = left in the base frame


def test_fixed_foot_command():
    task = next(iter(AMPS))
    cfg = load_env_cfg(task, play=True)
    cfg.scene.num_envs = 4
    cfg.commands[of.COMMAND].foot = of.RIGHT
    e = ManagerBasedRlEnv(cfg=cfg, device=DEVICE)
    try:
        e.reset()
        assert (e.command_manager.get_command(of.COMMAND)[:, of.FOOT_SLOT] == of.RIGHT).all()
    finally:
        e.close()


def test_reward_terms_have_their_sign(env):
    env.reset()
    names = env.reward_manager.active_terms
    worst = {n: 0.0 for n in names}
    best = {n: 0.0 for n in names}
    for _ in range(60):
        env.step(0.5 * torch.randn(4, 14, device=env.device))
        for n in names:
            v = env.reward_manager._step_reward[:, names.index(n)]
            assert torch.isfinite(v).all(), n
            worst[n] = min(worst[n], float(v.min()))
            best[n] = max(best[n], float(v.max()))
    for n in expected_sign(env._rfs_task):
        if n in TASK_REWARDS:
            assert worst[n] >= 0.0, (n, worst[n])
        else:
            assert best[n] <= 0.0, (n, best[n])
