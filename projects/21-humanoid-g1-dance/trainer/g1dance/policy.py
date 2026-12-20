"""Actor and critic. The actor turns the 80 evaluator inputs into 23 raw actions on its own.

Inputs 9-10 encode the dance clock. Inside the network a triangular lookup on that clock recovers
the tick and reads a constant table of target poses, so the MLP only learns the balance corrections.
"""

from __future__ import annotations

import math

import torch
from torch import nn


def mlp(sizes: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.ELU()]
    return nn.Sequential(*layers[:-1])


class Normalizer(nn.Module):
    def __init__(self, size: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("var", torch.ones(size))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        n, delta = len(x), x.mean(0) - self.mean
        total = self.count + n
        var = (
            self.var * self.count
            + x.var(0, unbiased=False) * n
            + delta.square() * self.count * n / total
        ) / total
        self.mean.copy_(self.mean + delta * n / total)
        self.var.copy_(var)
        self.count.copy_(total)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / (self.var.sqrt() + 0.01)).clamp(-8.0, 8.0)


class Actor(nn.Module):
    def __init__(
        self,
        table: torch.Tensor,
        scale: torch.Tensor,
        hidden: tuple[int, ...] = (512, 256, 128),
        oracle: int = 0,
        lead: int = 0,
    ):
        super().__init__()
        self.oracle = oracle  # extra inputs only an oracle run sees; 0 for every real policy
        self.length = len(table)
        self.features = (
            table.shape[1] - lead
        )  # the table's last `lead` columns are joint command offsets: added to the output, never shown to the net
        angle = 2 * math.pi * torch.arange(self.length, dtype=torch.float64) / self.length
        self.register_buffer("sin", angle.sin().float()[None])
        self.register_buffer("cos", angle.cos().float()[None])
        self.width = math.sin(2 * math.pi / self.length)
        self.register_buffer("table", table.clone())
        self.register_buffer("scale", scale.clone())
        self.norm = Normalizer(80)
        self.net = mlp([80 + self.features + oracle, *hidden, 23])
        with torch.no_grad():
            self.net[-1].weight.mul_(0.01)
            self.net[-1].bias.zero_()
            if oracle:
                self.net[0].weight[:, -oracle:] = (
                    0.0  # the oracle inputs start with no weight: round 0 acts like the plain actor
                )
        if oracle:
            self.onorm = Normalizer(oracle)

    def lookup(self, obs: torch.Tensor) -> torch.Tensor:
        s, c = obs[:, 9:10], obs[:, 10:11]
        offset = (s @ self.cos - c @ self.sin).abs() / self.width
        behind = torch.relu(-(s @ self.sin + c @ self.cos))
        return torch.relu(1.0 - offset - behind * 10.0) @ self.table

    def act(
        self, obs: torch.Tensor, row: torch.Tensor, extra: torch.Tensor | None = None
    ) -> torch.Tensor:
        parts = [self.norm(obs), row[:, : self.features]] + (
            [self.onorm(extra)] if self.oracle else []
        )
        raw = self.net(torch.cat(parts, -1)) + row[:, :23] / self.scale
        if row.shape[1] > self.features:
            raw = raw + row[:, self.features :] / self.scale
        return raw.clamp(-20.0, 20.0)

    def forward(self, obs: torch.Tensor, extra: torch.Tensor | None = None) -> torch.Tensor:
        return self.act(obs, self.lookup(obs), extra)


class ActorCritic(nn.Module):
    def __init__(
        self,
        table: torch.Tensor,
        scale: torch.Tensor,
        critic_size: int,
        std: float = 0.35,
        oracle: int = 0,
        lead: int = 0,
    ):
        super().__init__()
        self.actor = Actor(table, scale, oracle=oracle, lead=lead)
        self.critic_norm = Normalizer(critic_size)
        self.critic = mlp([critic_size + self.actor.features, 512, 256, 128, 1])
        self.log_std = nn.Parameter(torch.full((23,), math.log(std)))

    def distribution(
        self, obs: torch.Tensor, row: torch.Tensor, extra: torch.Tensor | None = None
    ) -> torch.distributions.Normal:
        return torch.distributions.Normal(
            self.actor.act(obs, row, extra), self.log_std.clamp(-3.5, 0.0).exp()
        )

    def value(self, truth: torch.Tensor, row: torch.Tensor) -> torch.Tensor:
        return self.critic(
            torch.cat([self.critic_norm(truth), row[:, : self.actor.features]], -1)
        ).squeeze(-1)
