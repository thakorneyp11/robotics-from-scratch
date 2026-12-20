"""--gentle-init's two update rules, on a small network (CPU, no simulator)."""

import copy

import torch

from g1dance.policy import ActorCritic
from g1dance.train import PPOConfig, actor_cap, gentle_optimizer, update, update_critic


def setup():
    torch.manual_seed(0)
    table = torch.randn(50, 40)
    net = ActorCritic(table, torch.ones(23), 30, std=0.05)
    optimizer = torch.optim.Adam(net.parameters(), lr=2e-4)
    n, tick = 256, torch.randint(0, 50, (256,))
    obs, truth = torch.randn(n, 80), torch.randn(n, 30)
    with torch.no_grad():
        dist = net.distribution(obs, table[tick])
        action = dist.sample()
        data = {
            "obs": obs,
            "truth": truth,
            "tick": tick,
            "action": action,
            "logp": dist.log_prob(action).sum(-1),
            "adv": torch.randn(n),
            "ret": 5 + torch.randn(n),
        }
    return net, optimizer, data, table


def same(a, b):
    return {k: torch.equal(a[k], b[k]) for k in a}


def test_critic_rounds_leave_the_actor_alone():
    net, optimizer, data, table = setup()
    before = copy.deepcopy(net.state_dict())
    update_critic(net, optimizer, data, table, PPOConfig())
    held = same(before, net.state_dict())
    assert all(v for k, v in held.items() if not k.startswith("critic."))
    assert not any(v for k, v in held.items() if k.startswith("critic.") and k.endswith("weight"))


def test_rollback_restores_the_weights_and_keeps_adams_moments():
    cfg = PPOConfig(target_kl=1e-9)  # any step trips the guard
    for rollback in (False, True):
        net, optimizer, data, table = setup()
        before = copy.deepcopy(net.state_dict())
        stats = update(net, optimizer, data, table, cfg, rollback=rollback)
        assert stats["guard"] == 1
        assert all(same(before, net.state_dict()).values()) is rollback
        assert len(optimizer.state_dict()["state"]) > 0
        assert optimizer.param_groups[0]["lr"] == 1e-4


def test_ramp_keeps_the_actor_under_its_ceiling():
    cfg = PPOConfig(
        lr=2e-4, lr_max=4e-4, target_kl=1.0
    )  # KL far below target: the schedule always wants to speed up
    net, _, data, table = setup()
    optimizer = gentle_optimizer(net, cfg)
    actor, critic = optimizer.param_groups
    assert len(actor["params"]) + len(critic["params"]) == len(list(net.parameters()))
    assert any(p is net.log_std for p in actor["params"])
    for rounds in (1, 15, 30, 31):
        actor["cap"] = actor_cap(rounds, cfg)
        update(net, optimizer, data, table, cfg, rollback=True)
        assert actor["lr"] <= actor["cap"] and critic["lr"] <= cfg.lr_max
    assert (
        actor_cap(1, cfg) == 1e-5
        and 9e-5 < actor_cap(30, cfg) <= 1e-4
        and actor_cap(31, cfg) == cfg.lr_max
    )


def test_guard_fires_slow_the_actor_down_to_its_own_floor():
    cfg = PPOConfig(lr=2e-4, lr_max=4e-4, target_kl=1e-9)  # every update trips the guard
    net, _, data, table = setup()
    optimizer = gentle_optimizer(net, cfg)
    actor, critic = optimizer.param_groups
    actor.update(lr=1e-4, cap=cfg.lr_max, floor=1e-5)
    for _ in range(6):
        update(net, optimizer, data, table, cfg, rollback=True)
    assert actor["lr"] == 1e-5 and critic["lr"] == 5e-5
