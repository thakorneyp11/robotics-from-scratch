"""The critic warm-up (rfs_sprint_tasks.tasks.warmup) on a real rsl_rl PPO: during the warm-up
the actor (MLP, action std, obs normaliser) stays bit-identical while the critic learns; after
it, PPO updates the actor as usual; N = 0 installs nothing."""

import torch
from rfs_sprint_tasks.tasks import warmup
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

N_ENVS, STEPS, OBS, ACT = 8, 6, 5, 3


def obs_td(g):
    return TensorDict(
        {"actor": torch.randn(N_ENVS, OBS, generator=g) * 3 + 1,
         "critic": torch.randn(N_ENVS, OBS, generator=g) * 3 + 1},
        batch_size=[N_ENVS],
    )  # fmt: skip


def make_ppo(seed=0):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    obs = obs_td(g)
    groups = {"actor": ["actor"], "critic": ["critic"]}
    actor = MLPModel(
        obs,
        groups,
        "actor",
        ACT,
        hidden_dims=(16,),
        obs_normalization=True,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.5},
    )
    critic = MLPModel(obs, groups, "critic", 1, hidden_dims=(16,), obs_normalization=True)
    storage = RolloutStorage("rl", N_ENVS, STEPS, obs, (ACT,))
    ppo = PPO(actor, critic, storage, num_learning_epochs=2, num_mini_batches=2,
              learning_rate=1e-3)  # fmt: skip
    return ppo, g


def rollout(ppo, g):
    obs = obs_td(g)
    with torch.inference_mode():
        for _ in range(STEPS):
            ppo.act(obs)
            obs = obs_td(g)
            rew = torch.randn(N_ENVS, generator=g) * 5
            ppo.process_env_step(obs, rew, torch.zeros(N_ENVS), {})
        ppo.compute_returns(obs)


def snap(module):
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def same(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


def test_warmup_keeps_the_actor_bit_identical_then_releases_it():
    ppo, g = make_ppo()
    state = warmup.install_critic_warmup(ppo, 2)
    a0, c0, lr0 = snap(ppo.actor), snap(ppo.critic), ppo.learning_rate
    for k in range(2):
        rollout(ppo, g)
        ppo.update()
        assert same(snap(ppo.actor), a0), k  # MLP, std_param and the normaliser's buffers
        assert ppo.learning_rate == lr0
        assert all(p.requires_grad for p in ppo.actor.parameters())  # restored after the update
    assert not same(snap(ppo.critic), c0)
    assert state["left"] == 0
    rollout(ppo, g)
    ppo.update()
    after = snap(ppo.actor)
    assert not same(after, a0)
    assert not torch.equal(after["obs_normalizer._mean"], a0["obs_normalizer._mean"])


def test_without_warmup_the_first_update_moves_the_actor():
    ppo, g = make_ppo()
    assert warmup.install_critic_warmup(ppo, 0) == {"left": 0}
    assert "update" not in vars(ppo)  # nothing wrapped
    a0 = snap(ppo.actor)
    rollout(ppo, g)
    ppo.update()
    assert not same(snap(ppo.actor), a0)


def test_spot_task_uses_the_warmup_runner_and_train_leap_names_the_same_variable():
    import rfs_sprint_tasks.tasks  # noqa: F401
    from mjlab.tasks.registry import load_runner_cls
    from rfs_sprint_tasks.tasks import leap_env_cfg as L

    assert load_runner_cls(L.TASK_SPOT_1A75) is warmup.CriticWarmupRunner
    assert warmup.ENV_VAR == "RFS_CRITIC_WARMUP"
