"""Why does the gap policy collapse? Per-term episode returns of gap checkpoints (GPU, mjlab).

Runs in microduck_rl's venv (like eval_gap.py, whose env builder it reuses):

  P=projects/01-duck-brain/vendor/microduck_rl/.venv/bin/python
  $P projects/02-duck-jump/diag_gap_rewards.py --run <run dir> --iters 400 1000 \
      --out data/diag/jump_gap_1a0

For each checkpoint and each action mode, every env's FIRST episode is rolled out on the fixed
width x distance grid and every reward term is summed exactly as mjlab sums it into the PPO
reward (value x weight x dt, from the reward manager's per-step rates), up to and including the
step the episode ends. Action modes:
  mean     the deterministic policy (what eval_gap measures)
  sampled  mean + std x N(0, 1) with the checkpoint's own learned std: what PPO collects
  zero     action 0 every step (default joint targets, no policy): a "do nothing" baseline
Also logged: episode length, how it ended (timeout / which termination), the largest |action|
the policy output, and the per-step net reward while alive. Writes <out>/rows.jsonl (one row per
episode) and prints, per checkpoint x mode x width, the mean return per term.

The question it answers: is falling at once worth more than attempting the gap (or standing
still) under this reward? If the "falls in place" checkpoint's return beats the attempting
checkpoint's on the same widths, the collapse is the reward's optimum, not an optimiser failure.
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from eval_gap import DISTS, WIDTHS, build  # noqa: E402

MODES = ("mean", "sampled", "zero")


def learned_std(ckpt: Path) -> torch.Tensor | None:
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    actor = sd.get("actor_state_dict", sd.get("model_state_dict", {}))
    for k, v in actor.items():
        if k.startswith("obs_normalizer"):
            continue
        if k.endswith("std_param") and v.ndim == 1:  # rsl_rl's Gaussian head (scalar type)
            return v
        if k.endswith("log_std"):
            return v.exp()
        if k.endswith("std") and v.ndim == 1:
            return v
    return None


def rollout(env, wrapped, policy, mode: str, std, steps: int, seed: int) -> list[dict]:
    rm, tm = env.reward_manager, env.termination_manager
    names = list(rm.active_terms)
    n, dt = env.num_envs, env.step_dt
    gen = torch.Generator(device=env.device).manual_seed(seed)
    obs = wrapped.get_observations()
    alive = torch.ones(n, dtype=torch.bool, device=env.device)
    ret = torch.zeros(n, len(names), device=env.device)
    length = torch.zeros(n, dtype=torch.long, device=env.device)
    max_a = torch.zeros(n, device=env.device)
    ended = ["timeout"] * n
    term_names = list(tm.active_terms)
    w = env._gap["w"].clone()
    for _ in range(steps):
        with torch.no_grad():
            act = policy(obs)
        max_a = torch.where(alive, torch.maximum(max_a, act.abs().max(dim=-1).values), max_a)
        if mode == "sampled" and std is not None:
            noise = torch.randn(act.shape, generator=gen, device=env.device)
            act = act + std.to(env.device) * noise
        elif mode == "zero":
            act = torch.zeros_like(act)
        obs, _, dones, _ = wrapped.step(act)
        dones = dones.bool()
        # the reward of this step (computed before the reset) counts for envs alive at its start
        ret += rm._step_reward * dt * alive[:, None].float()
        length += alive.long()
        first = alive & dones
        if first.any():
            for e in first.nonzero().flatten().tolist():
                fired = [t for t in term_names if bool(tm.get_term(t)[e])]
                ended[e] = "+".join(fired) or "timeout"
        alive &= ~dones
    rows = []
    for e in range(n):
        r = {k: float(v) for k, v in zip(names, ret[e].tolist(), strict=True)}
        rows.append(dict(env=e, width_cm=round(100 * float(w[e]), 1), steps=int(length[e]),
                         ended=ended[e], max_abs_action=float(max_a[e]),
                         total=float(sum(r.values())), terms=r))  # fmt: skip
    return rows


def report(it: int, mode: str, rows: list[dict]) -> None:
    widths = sorted({r["width_cm"] for r in rows})
    names = list(rows[0]["terms"])
    for wc in widths:
        g = [r for r in rows if r["width_cm"] == wc]
        mean = {k: np.mean([r["terms"][k] for r in g]) for k in names}
        big = {k: v for k, v in mean.items() if abs(v) >= 0.05}
        ends = {}
        for r in g:
            ends[r["ended"]] = ends.get(r["ended"], 0) + 1
        ret = np.mean([r["total"] for r in g])
        print(f"iter {it:5d} {mode:7s} w {wc:4.0f} cm  return {ret:6.2f}"
              f"  steps {np.mean([r['steps'] for r in g]):5.1f}  max|a| "
              f"{np.median([r['max_abs_action'] for r in g]):7.1f}  ends {ends}")  # fmt: skip
        terms = sorted(big.items(), key=lambda x: x[1])
        print("      " + "  ".join(f"{k} {v:+.2f}" for k, v in terms))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--task", default="Rfs-JumpGap-Backlash-MicroDuck")
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--iters", nargs="+", type=int, required=True)
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    ap.add_argument("--widths", nargs="+", type=float, default=WIDTHS)
    ap.add_argument("--dists", nargs="+", type=float, default=DISTS)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    env, wrapped, runner = build(a.task, a.widths, a.dists, a.reps, a.device, False)
    print(f"clip_actions = {wrapped.clip_actions}")
    steps = int(round(env.max_episode_length))
    with (a.out / "rows.jsonl").open("a") as fh:
        for it in a.iters:
            ckpt = a.run / f"model_{it}.pt"
            runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=a.device)
            policy = runner.get_inference_policy(device=a.device)
            std = learned_std(ckpt)
            print(f"iter {it}: learned std mean {float(std.mean()) if std is not None else 'n/a'}")
            for mode in a.modes:
                torch.manual_seed(0)
                wrapped.reset()
                rows = rollout(env, wrapped, policy, mode, std, steps, seed=0)
                for r in rows:
                    fh.write(json.dumps(dict(iter=it, mode=mode, **r)) + "\n")
                report(it, mode, rows)


if __name__ == "__main__":
    main()
