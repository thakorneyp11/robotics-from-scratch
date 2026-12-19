"""What the network is fed, held to what experiments/control/policy.py will feed it on the CPU.

cd projects/11-dog-balance/trainer && .venv/bin/python -m pytest tests     (needs the GPU)
"""

import re

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from rfs_dog_tasks import balance, mdp
from rfs_dog_tasks.plant import FILE, plant

N, R, A = 32, 18 * balance.READINGS, 12 * balance.ANSWERS


@pytest.fixture(scope="module")
def env():
    cfg = load_env_cfg("Rfs-Balance-Mini2SW")
    cfg.scene.num_envs = N
    cfg.observations["actor"].terms["readings"].delay_max_lag = 0
    e = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    yield e
    e.close()


def test_the_cpu_side_uses_the_same_numbers():
    text = (FILE.parents[1] / "control/policy.py").read_text()
    got = re.search(r"ACTION_SCALE, READINGS, ANSWERS = ([\d.]+), (\d+), (\d+)", text).groups()
    assert (float(got[0]), int(got[1]), int(got[2])) == (
        balance.ACTION_SCALE, balance.READINGS, balance.ANSWERS)  # fmt: skip


def test_layout(env):
    obs = env.reset()[0]["actor"]
    first = obs[:, :18]
    assert torch.equal(obs[:, :R], first.repeat(1, balance.READINGS))  # filled with the first one
    assert (obs[:, R:] == 0).all()
    data = env.scene["robot"].data
    for _ in range(6):
        action = 0.3 * torch.randn(N, 12, device=env.device)
        got, _, lost, late, _ = env.step(action)
        new, on = got["actor"], ~(lost | late)  # a world that just ended starts a new history
        assert on.sum() > N / 2
        assert torch.equal(new[on, : R - 18], obs[on, 18:R])  # oldest first
        assert torch.equal(new[on, R : R + A - 12], obs[on, R + 12 :])
        assert torch.equal(new[on, R + A - 12 :], action[on])
        now = new[:, R - 18 : R]
        ids = mdp.legs(env)
        assert (now[:, :3] - data.projected_gravity_b).abs().max() < 0.06
        assert (now[:, 3:6] - data.root_link_ang_vel_b).abs().max() < 0.2
        assert (now[:, 6:] - data.joint_pos_biased[:, ids]).abs().max() < 0.04
        obs = new


def test_targets_are_the_pose_plus_scaled_answers(env):
    env.reset()
    robot, action = env.scene["robot"], 0.2 * torch.ones(N, 12, device=env.device)
    env.step(action)
    want = torch.tensor(plant.STAND[:12], device=env.device) + balance.ACTION_SCALE * 0.2
    got = robot.data.joint_pos_target[:, mdp.legs(env)] + robot.data.encoder_bias[:, mdp.legs(env)]
    assert (got - want).abs().max() < 1e-5
