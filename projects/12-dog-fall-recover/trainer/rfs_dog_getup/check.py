"""Before training: does the slow motion alone (an answer of zero) stand up on the GPU too, what
does each reward pay it, and how fast is it?

    .venv/bin/python -m rfs_dog_getup.check [--envs 2048]
"""

import argparse
import time

import torch
from mjlab.envs import ManagerBasedRlEnv

from . import mdp
from .getup import scene_cfg
from .shared import plan


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--envs", type=int, default=2048)
    a = p.parse_args()
    env = ManagerBasedRlEnv(cfg=scene_cfg(a.envs), device="cuda:0")
    obs, _ = env.reset()
    print({k: tuple(v.shape) for k, v in obs.items()})
    zero, total = torch.zeros(a.envs, 15, device=env.device), {}
    t0, steps = time.time(), env.max_episode_length - 1
    for _ in range(steps):
        env.step(zero)
        for name, value in zip(env.reward_manager.active_terms, env.reward_manager._step_reward.T,
                               strict=True):  # fmt: skip
            total[name] = total.get(name, 0.0) + value.mean().item() / steps
    print(f"{a.envs * steps / (time.time() - t0):.0f} steps a second")
    print("an answer of zero is paid, per second:", {k: round(v, 3) for k, v in total.items()})
    f, ok = mdp.follow(env), mdp.standing(env) > 0
    load = env.sim.model.body_mass[:, env.scene["robot"].indexing.body_ids[
        env.scene["robot"].find_bodies("payload")[0][0]]]  # fmt: skip
    print(f"stands at the end: {ok.float().mean():.1%}")
    for k, (how, flipped) in enumerate(plan.WAYS):
        some = f.way == k
        print(f"  {how}{' mirrored' * flipped}: {ok[some].float().mean():.1%} of {some.sum()}")
    for low, high in ((0, 0.1), (0.1, 0.2), (0.2, 0.3)):
        some = (load >= low) & (load < high)
        print(f"  load {low} to {high} kg: {ok[some].float().mean():.1%}")


if __name__ == "__main__":
    main()
