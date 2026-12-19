import math

import numpy as np
import pytest
import torch

from g1dance import kit
from g1dance.env import DanceEnv, EnvConfig, policy_table
from g1dance.export import export_onnx
from g1dance.policy import Actor, ActorCritic
from g1dance.reference import build_motion


@pytest.fixture(scope="module")
def motion():
    return build_motion()


@pytest.fixture(scope="module")
def env(motion):
    return DanceEnv(EnvConfig(envs=16, pool=4, threads=2), motion)


def _clock_obs(ticks, length):
    obs = torch.randn(len(ticks), 80)
    angle = torch.tensor([2 * math.pi * t / length for t in ticks], dtype=torch.float64)
    obs[:, 9], obs[:, 10] = angle.sin().float(), angle.cos().float()
    return obs


def test_clock_lookup_recovers_every_tick(motion):
    table = torch.from_numpy(policy_table(motion))
    actor = Actor(table, torch.ones(23))
    ticks = list(range(len(table)))
    assert (actor.lookup(_clock_obs(ticks, len(table))) - table).abs().max() < 1e-3


def test_export_is_accepted_and_identical(motion, tmp_path):
    table = torch.from_numpy(policy_table(motion))
    actor = Actor(table, torch.tensor(kit.interface()["output"]["scale"]))
    with torch.no_grad():
        for p in actor.net.parameters():
            p.add_(torch.randn_like(p) * 0.02)
    path = tmp_path / "policy.onnx"
    export_onnx(actor, path)
    infer = kit.runner().preflight(path, kit.interface())
    for obs in _clock_obs([0, 1, 255, 256, 447, 640, 895], len(table)):
        with torch.no_grad():
            np.testing.assert_allclose(
                infer(obs[None].numpy()), actor(obs[None])[0].numpy(), atol=2e-3
            )


def test_actor_input_matches_evaluator_features(env):
    env.noise.zero_()
    actor, _ = env.observe()
    q, v = env.sim.qpos[3].numpy(), env.sim.qvel[3].numpy()
    w, x, y, z = q[3:7]
    down = [2 * (w * y - x * z), -2 * (w * x + y * z), 2 * (x * x + y * y) - 1]
    expected = kit.runner().feature_builder(
        q[7:], v[6:], v[3:6], down, env.prev[3].numpy(), int(env.tick[3]), kit.round_id()
    )
    np.testing.assert_allclose(actor[3].numpy(), expected[0], atol=2e-5)


def test_step_is_finite_and_resets(env):
    net = ActorCritic(env.table, env.scale, env.observe()[1].shape[1])
    for _ in range(60):
        env.apply_pushes()
        actor, truth = env.observe()
        with torch.no_grad():
            reward, done, terms = env.step(net.actor.act(actor, env.table[env.tick]))
        assert torch.isfinite(reward).all() and torch.isfinite(truth).all()
        assert (env.tick < env.length).all()
        assert all(((t >= 0) & (t <= 1)).all() for t in terms.values())


def test_command_offsets_are_added_hidden_from_the_net_and_exported(motion, tmp_path):
    from g1dance.env import policy_table

    torch.manual_seed(0)
    table, scale = torch.from_numpy(policy_table(motion)), torch.full((23,), 0.4)
    off = torch.zeros(len(table), 23)
    off[130:460, 2] = -0.3
    plain, led = Actor(table, scale), Actor(torch.cat([table, off], 1), scale, lead=23)
    led.load_state_dict({**plain.state_dict(), "table": led.table})
    tick = torch.arange(0, len(table), 7)
    obs = torch.randn(len(tick), 80) * 0.3
    obs[:, 9], obs[:, 10] = plain.sin[0, tick], plain.cos[0, tick]
    with torch.no_grad():
        a, b = plain(obs), led(obs)
    assert torch.allclose(b - a, off[tick] / scale, atol=1e-4) and torch.allclose(
        led.act(obs, led.table[tick]), b, atol=2e-3
    )
    export_onnx(led, tmp_path / "led.onnx")
    infer = kit.runner().preflight(tmp_path / "led.onnx", kit.interface())
    out = np.stack([np.asarray(infer(o[None].numpy())).ravel() for o in obs])
    np.testing.assert_allclose(out, b.numpy(), atol=2e-3)
