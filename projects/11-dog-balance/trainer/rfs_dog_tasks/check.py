"""Look at the training scene before spending an hour on it: does the board lean as the test's does,
do the checks fire, how fast is it? Nothing is trained.

    .venv/bin/python -m rfs_dog_tasks.check [--envs 4096]
"""

import argparse
import time

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import rfs_dog_tasks  # noqa: F401

from . import mdp
from .plant import plant


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--envs", type=int, default=1024)
    p.add_argument("--level", type=float, default=0.3)
    a = p.parse_args()
    cfg = load_env_cfg("Rfs-Balance-Mini2SW")
    cfg.scene.num_envs = a.envs
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    obs, _ = env.reset()
    print({k: tuple(v.shape) for k, v in obs.items()}, "actions", env.action_manager.action.shape)
    robot = env.scene["robot"]
    names = [robot.joint_names[i] for i in env.action_manager.get_term("legs").target_ids]
    assert tuple(names) == plant.LEG_JOINTS, names
    term = mdp.trouble(env)
    term.level[:] = a.level
    env.reset()
    zero = torch.zeros(a.envs, env.action_manager.total_action_dim, device=env.device)
    worst = torch.zeros(1, device=env.device)
    ends = {}
    first = torch.zeros(a.envs, dtype=torch.bool, device=env.device)
    t0 = time.time()
    steps = 500
    for i in range(steps):
        lean = term._lean(term.waves, term.t[:, None])[:, 0]
        obs, rew, done, out, extra = env.step(zero)
        if i == 25:
            base = mdp.in_board(env, robot.data.root_link_pos_w[:, None])[:, 0]
            print("trunk above the board at 0.5 s:", base[:, 2].mean().item())
        plate = env.scene["board"].data.joint_pos
        ok = ~(done | out)
        want = torch.stack(plant.board_angles(lean[:, 0], lean[:, 1], torch), -1)
        worst = torch.maximum(worst, ((plate - want).abs() * ok[:, None]).max())
        for k in env.termination_manager.active_terms:
            hit = env.termination_manager.get_term(k) & ~first
            ends[k] = ends.get(k, 0) + int(hit.sum())
        first |= done | out
    wall = time.time() - t0
    print(f"board within {torch.rad2deg(worst).item():.2f} deg of its command")
    print("first attempts ended by", ends, f"of {a.envs}")
    print(f"{steps * a.envs / wall:,.0f} control steps a second")
    print("any NaN:", bool(torch.isnan(obs["actor"]).any()))


if __name__ == "__main__":
    main()
