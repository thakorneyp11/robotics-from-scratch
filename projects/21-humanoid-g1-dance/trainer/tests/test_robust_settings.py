"""Robustness settings: sensor bias, control delay, disturbed starts."""

import mujoco
import numpy as np
import pytest
import torch

from g1dance import kit
from g1dance.env import DanceEnv, EnvConfig
from g1dance.reference import build_motion


@pytest.fixture(scope="module")
def motion():
    return build_motion()


def test_bias_is_constant_per_episode_and_within_its_top(motion):
    env = DanceEnv(EnvConfig(envs=400, pool=4, threads=2, bias_fraction=0.5, bias_top=0.03), motion)
    env.noise.zero_()
    chosen = env.bias_scale.sum(1) > 0
    assert 0.4 < chosen.float().mean() < 0.6
    assert (env.bias[~chosen] == 0).all()
    assert (env.bias_scale <= torch.tensor([0.06, 0.03, 0.03, 0.06])).all()
    actor, truth = env.observe()
    true = torch.cat([truth[:, 0:3], truth[:, 3:6], truth[:, 6:29], truth[:, 29:52] * 5], -1)
    seen = torch.cat([actor[:, 0:3], actor[:, 3:6], actor[:, 11:34], actor[:, 34:57]], -1)
    torch.testing.assert_close(seen - true, env.bias, atol=2e-6, rtol=0)
    before = env.bias.clone()
    action = env.table[env.tick][:, :23] / env.scale
    env.step(action)
    kept = env.age > 0
    assert torch.equal(env.bias[kept], before[kept])
    env.reset(torch.arange(400))
    assert not torch.equal(env.bias, before)


def test_delay_applies_old_outputs_and_feeds_back_the_right_form(motion):
    env = DanceEnv(
        EnvConfig(envs=64, pool=4, threads=2, delay_fraction=1.0, delay_max=2, delay_fresh=0.5),
        motion,
    )
    assert set(env.delay.tolist()) == {1, 2} and 0.2 < env.fresh.float().mean() < 0.8
    applied, step = [], env.sim.step
    env.sim.step = lambda target: (applied.append(target.clone()), step(target))[1]
    outputs = []
    for k in range(5):
        out = torch.full((64, 23), 0.001 * (k + 1))
        outputs.append(out)
        env.step(out)
        prev = env.prev.clone()
        for i in range(64):
            d = int(env.delay[i])
            want = outputs[max(0, k - d)][i]
            target = torch.clamp(env.default + env.scale * want, env.lower, env.upper)
            torch.testing.assert_close(applied[-1][i], target)
            torch.testing.assert_close(prev[i], out[i] if env.fresh[i] else want)


def test_delay_and_bias_are_as_frequent_at_official_starts(motion):
    env = DanceEnv(
        EnvConfig(envs=4000, pool=4, threads=2, bias_fraction=0.5, delay_fraction=0.5), motion
    )
    official = torch.isin(env.tick, env.starts)
    for chosen in (env.bias_scale.sum(1) > 0, env.delay > 0):
        a, b = chosen[official].float().mean(), chosen[~official].float().mean()
        assert abs(a - b) < 0.06


def test_start_bank_is_on_the_floor_within_range_and_standing_start_is_untouched(motion):
    env = DanceEnv(
        EnvConfig(
            envs=3000, pool=4, threads=2, start_jitter_fraction=0.5, official_start_fraction=1.0
        ),
        motion,
    )
    runner = kit.runner()
    flat = next(
        s for s in runner.read(kit.kit_dir() / "practice.json")["scenarios"] if s["roughness"] == 0
    )
    model = runner.scene(kit.asset(), flat)
    data = mujoco.MjData(model)
    bank_q, bank_v = env.bank_qpos.numpy(), env.bank_qvel.numpy()
    base_q, base_v = env.start_qpos[1:].numpy(), env.start_qvel[1:].numpy()
    lower, upper = np.asarray(kit.interface()["output"]["joint_limits"]).T
    for i in range(3):
        for j in range(0, bank_q.shape[1], 16):
            data.qpos[:] = bank_q[i, j]
            mujoco.mj_forward(model, data)
            assert min([c.dist for c in data.contact[: data.ncon]] or [0.0]) > -1e-3
        speed = np.linalg.norm(bank_v[i, :, :2] - base_v[i, None, :2], axis=1)
        assert speed.max() <= 0.4 + 1e-4
        up = np.stack(
            [
                2 * (bank_q[i, :, 4] * bank_q[i, :, 6] + bank_q[i, :, 3] * bank_q[i, :, 5]),
                2 * (bank_q[i, :, 5] * bank_q[i, :, 6] - bank_q[i, :, 3] * bank_q[i, :, 4]),
                1 - 2 * (bank_q[i, :, 4] ** 2 + bank_q[i, :, 5] ** 2),
            ],
            1,
        )
        w, x, y, z = base_q[i, 3:7]
        up0 = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
        assert np.degrees(np.arccos(np.clip(up @ up0, -1, 1))).max() <= 6.0 + 0.05
        assert (bank_q[i, :, 7:] >= lower - 1e-5).all() and (bank_q[i, :, 7:] <= upper + 1e-5).all()
    # Standing starts are exactly the official one; about half of the mid-dance starts are bank copies.
    qpos = env.sim.qpos.float()
    standing = env.tick == 0
    assert torch.allclose(
        qpos[standing, 7:], env.start_qpos[0, 7:].expand(int(standing.sum()), -1), atol=1e-6
    )
    mid = ~standing
    moved = (
        qpos[mid, 7:]
        - env.start_qpos[(env.tick[mid][:, None] == env.starts[None]).float().argmax(1), 7:]
    ).abs().amax(1) > 1e-6
    assert 0.35 < moved.float().mean() < 0.65
