"""The sprint tasks: progress pays only new forward ground; the built envs carry the right
current limit, terminations, command and dims; every reward term has its sign."""

from types import SimpleNamespace

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from rfs_duck_tasks.robot import CurrentLimitedBacklashBamActuator
from rfs_sprint_tasks.tasks import mdp_sprint
from rfs_sprint_tasks.tasks import sprint_env_cfg as S

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


# --- the progress record, on a fake env ------------------------------------------------------
def fake_env(n=3, heading=0.0):
    com = torch.zeros(n, 2, 3)
    data = SimpleNamespace(data=SimpleNamespace(subtree_com=com),
                           heading_w=torch.full((n,), heading))  # fmt: skip
    asset = SimpleNamespace(data=data, indexing=SimpleNamespace(root_body_id=1))
    env = SimpleNamespace(num_envs=n, device="cpu", common_step_counter=0, step_dt=0.02,
                          scene={"robot": asset})  # fmt: skip
    return env, com


def step(env, com, xy):
    env.common_step_counter += 1
    com[:, 1, :2] = torch.as_tensor(xy, dtype=torch.float32)
    return mdp_sprint.sprint_progress(env) * env.step_dt  # metres of new ground this step


def test_progress_pays_only_new_forward_ground():
    env, com = fake_env(n=1)
    assert step(env, com, [[0.5, 0.0]]) == 0.0  # first update takes the reference
    assert abs(step(env, com, [[0.6, 0.0]]) - 0.1) < 1e-6  # forward: pays 0.1 m
    assert step(env, com, [[0.4, 0.0]]) == 0.0  # back: nothing (and no cost)
    assert step(env, com, [[0.6, 0.0]]) == 0.0  # back to the record: nothing again
    assert abs(step(env, com, [[0.7, 0.0]]) - 0.1) < 1e-6  # past the record: pays
    assert step(env, com, [[0.7, 0.5]]) == 0.0  # sideways: nothing


def test_progress_follows_the_spawn_heading():
    env, com = fake_env(n=1, heading=torch.pi / 2)  # facing +y
    step(env, com, [[0.0, 0.0]])
    assert step(env, com, [[0.3, 0.0]]) == 0.0
    assert abs(step(env, com, [[0.3, 0.2]]) - 0.2) < 1e-6


def test_reset_retakes_the_reference():
    env, com = fake_env(n=2)
    step(env, com, [[0.0, 0.0], [0.0, 0.0]])
    step(env, com, [[1.0, 0.0], [1.0, 0.0]])
    s = mdp_sprint.sprint_state(env)
    s["need"][1] = True  # what reset_sprint_state sets
    s["best"][1] = 0.0
    paid = step(env, com, [[1.0, 0.0], [1.0, 0.0]])
    assert paid.tolist() == [0.0, 0.0]
    assert torch.allclose(s["origin"][1], torch.tensor([1.0, 0.0]))


# --- the built envs --------------------------------------------------------------------------
@pytest.fixture(scope="module", params=list(S.TASKS))
def env(request):
    cfg = load_env_cfg(request.param, play=False)
    cfg.scene.num_envs = 4
    e = ManagerBasedRlEnv(cfg=cfg, device=DEVICE)
    e._rfs = (request.param, *S.TASKS[request.param])
    yield e
    e.close()


def test_current_limit_inside_training_actuators(env):
    _, amps, _ = env._rfs
    acts = env.scene["robot"].actuators
    assert acts and all(type(a) is CurrentLimitedBacklashBamActuator for a in acts)
    assert all(a._bam_model.actuator.max_current == amps for a in acts)


def test_dims_and_command(env):
    obs, _ = env.reset()
    assert obs["actor"].shape == (4, 61)
    assert obs["critic"].shape == (4, 76)
    assert env.action_manager.total_action_dim == 14
    cmd = env.command_manager.get_command("twist")
    assert torch.allclose(cmd[:, 0], torch.full((4,), S.CMD_VX, device=cmd.device))
    assert torch.all(cmd[:, 1:3] == 0)


def test_terminations(env):
    _, _, upright = env._rfs
    terms = set(env.termination_manager.active_terms)
    assert {"time_out", "nan_state"} <= terms
    assert ("fell_over" in terms) == upright
    assert "base_too_low" not in terms
    assert ("fall" in env.reward_manager.active_terms) == upright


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
    assert worst["sprint_progress"] >= 0.0
    for n in names:
        if n != "sprint_progress":
            assert best[n] <= 0.0, (n, best[n])
