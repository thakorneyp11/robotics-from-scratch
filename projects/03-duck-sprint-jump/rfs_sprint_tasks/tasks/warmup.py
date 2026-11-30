"""Critic warm-up (E1 pilot 2, 2026-11-30): the first N PPO updates train the critic only.

Why: rsl_rl saves model_0 AFTER the first PPO update, and in every leapjump / leapspot pilot that
update moved the warm-started actor a lot (pilot 1 of E1: iter_0000.onnx vs the v2 leap it was
warm-started from, up to 0.26 rad on 20 random inputs), most likely because the critic was
trained on the v2 reward and meets the v3 one: large advantages. Warming the critic up first
leaves the actor exactly as loaded while the value function adapts.

During the warm-up the actor is frozen whole: every actor parameter (its MLP and the action
std) has requires_grad False for the update (Adam skips parameters without a gradient), its
observation normaliser does not update during the rollouts, and the learning rate is restored
after each update (with a frozen actor PPO's KL is 0, which leaves the adaptive rate as is; the
restore is a guard). After N updates everything is as rsl_rl has it.

Opt in with the environment variable RFS_CRITIC_WARMUP=N (train_leap.py --critic-warmup N);
unset or 0 = MicroduckOnPolicyRunner unchanged.
"""

from __future__ import annotations

import os

from mjlab_microduck.tasks import MicroduckOnPolicyRunner

ENV_VAR = "RFS_CRITIC_WARMUP"


def install_critic_warmup(alg, n: int) -> dict:
    """Wrap `alg.update` and `alg.actor.update_normalization` so the first `n` updates (and
    the rollouts before them) leave the actor untouched. Returns the shared counter state."""
    state = {"left": int(n)}
    if state["left"] <= 0:
        return state
    update, norm = alg.update, alg.actor.update_normalization

    def warm_update(*a, **kw):
        if state["left"] <= 0:
            return update(*a, **kw)
        params = list(alg.actor.parameters())
        flags = [p.requires_grad for p in params]
        lr = alg.learning_rate
        for p in params:
            p.requires_grad_(False)
        try:
            out = update(*a, **kw)
        finally:
            for p, f in zip(params, flags, strict=True):
                p.requires_grad_(f)
            alg.learning_rate = lr
            for g in alg.optimizer.param_groups:
                g["lr"] = lr
        state["left"] -= 1
        if state["left"] == 0:
            print(f"[critic warm-up] {n} critic-only updates done; actor unfrozen", flush=True)
        return out

    def warm_norm(obs):
        if state["left"] > 0:
            return None
        return norm(obs)

    alg.update = warm_update
    alg.actor.update_normalization = warm_norm
    print(f"[critic warm-up] the first {n} PPO updates train the critic only", flush=True)
    return state


class CriticWarmupRunner(MicroduckOnPolicyRunner):
    """MicroduckOnPolicyRunner + install_critic_warmup(RFS_CRITIC_WARMUP)."""

    def __init__(self, env, train_cfg: dict, log_dir=None, device="cpu", **kwargs):
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        self.critic_warmup = install_critic_warmup(self.alg, int(os.environ.get(ENV_VAR, "0")))
