"""Oracle run: at round 0 it acts like the plain actor, and the evaluator wrapper hands it the inputs training does."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from g1dance import band, kit
from g1dance.env import ORACLE_SIZE, DanceEnv, EnvConfig
from g1dance.policy import Actor, ActorCritic
from g1dance.reference import build_motion
from g1dance.train import widen

CHECKPOINT = Path(__file__).parents[1] / "runs" / "street-04" / "checkpoint-03000.pt"


def test_fresh_oracle_inputs_start_with_zero_weight():
    actor = Actor(torch.zeros(10, 40), torch.ones(23), oracle=ORACLE_SIZE)
    assert actor.net[0].in_features == 80 + 40 + ORACLE_SIZE
    assert (actor.net[0].weight[:, -ORACLE_SIZE:] == 0).all()
    assert (actor.net[0].weight[:, :-ORACLE_SIZE] != 0).any()


@pytest.mark.skipif(not CHECKPOINT.exists(), reason="needs runs/street-04/checkpoint-03000.pt")
def test_round0_oracle_acts_like_the_plain_actor():
    saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["net"]
    table, scale, critic = (
        saved["actor.table"],
        saved["actor.scale"],
        len(saved["critic_norm.mean"]),
    )
    plain, oracle = (
        ActorCritic(table, scale, 174),
        ActorCritic(table, scale, 174, oracle=ORACLE_SIZE),
    )
    for net in (plain, oracle):
        net.load_state_dict(
            widen({**{k: v.clone() for k, v in saved.items()}, "_critic": critic}, net)
        )
    gen = torch.Generator().manual_seed(0)
    obs = torch.randn(256, 80, generator=gen)
    obs[:, 9:11] = torch.nn.functional.normalize(obs[:, 9:11], dim=-1)  # a real phase (sin, cos)
    extra = torch.randn(256, ORACLE_SIZE, generator=gen) * 3
    with torch.no_grad():
        torch.testing.assert_close(oracle.actor(obs, extra), plain.actor(obs), atol=1e-5, rtol=0)


def test_wrapper_hands_the_oracle_the_inputs_training_does():
    """The same state through env.oracle_obs (training) and band.oracle_features (the evaluator wrapper)."""
    env = DanceEnv(
        EnvConfig(
            envs=16,
            pool=4,
            threads=2,
            seed=4,
            bias_fraction=1.0,
            delay_fraction=1.0,
            delay_fresh=0.5,
        ),
        build_motion(),
    )
    sent = []
    for _ in range(3):
        env.apply_pushes()
        out = env.table[env.tick][:, :23] / env.scale + 0.01 * torch.randn(16, 23)
        sent.append(out.numpy().astype(np.float32))
        env.step(out)
    assert (env.age == 3).all(), "no episode may reset during the test"
    expected = env.oracle_obs()
    contract, runner = kit.interface(), kit.runner()
    model = runner.scene(
        kit.asset(), kit.runner().read(kit.kit_dir() / "practice.json")["scenarios"][0]
    )
    joints = model.actuator_trnid[:, 0]
    qi, vi = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    assert np.array_equal(qi, np.arange(7, 30)) and np.array_equal(vi, np.arange(6, 29))
    assert torch.equal(
        torch.tensor(contract["default_joint_pos"], dtype=torch.float32), env.default.cpu()
    )
    for i in range(16):
        friction, gain, mass, roughness = env.domain[i].tolist()
        scenario = dict(
            friction=friction,
            gain=gain,
            mass=mass,
            roughness=roughness,
            noise_rad=float(env.noise[i]),
            push=float(env.push[i]),
        )
        cell = band.Cell(
            "test",
            bias=float(env.bias_scale[i, 1]),
            delay=int(env.delay[i]),
            form="fresh" if bool(env.fresh[i]) else "stale",
        )
        data = SimpleNamespace(
            qpos=env.sim.qpos[i].double().numpy(), qvel=env.sim.qvel[i].double().numpy()
        )
        band._SEEN.state = (data, qi, vi, 500 + int(env.age[i]))
        got = band.oracle_features(cell, scenario, 500)([s[i] for s in sent])[0]
        keep = torch.ones(ORACLE_SIZE, dtype=torch.bool)
        keep[62:66] = (
            False  # bias scales: training draws each group's scale, the test cells fix them at 2b, b, b, 2b
        )
        torch.testing.assert_close(got[keep], expected[i][keep], atol=1e-5, rtol=0)
        b = float(env.bias_scale[i, 1])
        torch.testing.assert_close(
            got[62:66], torch.tensor([2 * b, b, b, 2 * b]) * 20, atol=1e-6, rtol=0
        )
