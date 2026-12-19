"""Randomization covers Practice A and B, starts match the evaluator, and old checkpoints load unchanged."""

import numpy as np
import pytest
import torch

from g1dance import kit
from g1dance.env import TURN, DanceEnv, EnvConfig, policy_table, turning_motion
from g1dance.model import DomainRanges, sample_scenario
from g1dance.policy import ActorCritic
from g1dance.reference import build_motion
from g1dance.train import widen


@pytest.fixture(scope="module")
def motion():
    return build_motion()


def test_many_worlds_are_at_least_as_hard_as_practice_b():
    rng = np.random.default_rng(0)
    worlds = [sample_scenario(rng, DomainRanges()) for _ in range(4000)]
    b = kit.runner().read(kit.kit_dir() / "practice.json")["scenarios"][2]
    sign = {"friction": -1, "gain": -1, "mass": 1, "roughness": 1, "noise_rad": 1, "push": 1}
    harder = np.mean(
        [all(v * w[k] >= v * b[k] * (1 - 0.05 * v) for k, v in sign.items()) for w in worlds]
    )
    assert harder > 0.2


@pytest.mark.parametrize("turn", [False, True])
def test_official_starts_sit_where_the_evaluator_puts_them(motion, turn):
    env = DanceEnv(
        EnvConfig(envs=64, pool=4, threads=2, official_start_fraction=1.0, turn=turn), motion
    )
    assert env.sim.qpos[:, :2].abs().max() < 1e-6
    if turn:
        standing = env.tick == 0
        assert standing.any() and torch.allclose(
            env.sim.qpos[standing, 3:7].float(), torch.tensor([1.0, 0, 0, 0])
        )
    env.sim.close()


def test_turn_only_touches_the_opening_stand_and_stays_cheap(motion):
    turned, scored = turning_motion(motion), motion.qpos[:, 7:]
    assert np.array_equal(turned.qpos[TURN[1] :], motion.qpos[TURN[1] :]) and np.allclose(
        turned.qpos[0, 3:7], [1, 0, 0, 0]
    )
    assert np.degrees(np.abs(turned.qpos[:, 7:] - scored).mean(1)).max() < 5.0
    low, high = np.asarray(kit.interface()["output"]["joint_limits"]).T
    assert ((turned.qpos[: TURN[1], 7:] >= low) & (turned.qpos[: TURN[1], 7:] <= high)).all()
    assert np.abs(np.diff(turned.qpos[:130, 7:], axis=0)).max() < 8.0 / motion.fps  # rad/s


def test_older_checkpoint_acts_the_same_after_widening(motion):
    env = DanceEnv(EnvConfig(envs=16, pool=4, threads=2), motion)
    obs, truth = env.observe()
    old = ActorCritic(torch.from_numpy(policy_table(motion))[:, :-4], env.scale, truth.shape[1] - 4)
    torch.nn.init.normal_(old.actor.net[-1].weight, std=0.1)
    new = ActorCritic(env.table, env.scale, truth.shape[1])
    new.load_state_dict(widen({**old.state_dict(), "_critic": truth.shape[1] - 4}, new))
    row = env.table[env.tick]
    assert torch.allclose(old.actor.act(obs, row[:, :-4]), new.actor.act(obs, row), atol=1e-5)
    assert torch.allclose(old.value(truth[:, :-4], row[:, :-4]), new.value(truth, row), atol=1e-5)
    env.sim.close()
