"""GPU evaluation of a race run's checkpoints (mjlab play env: no DR, yaw jitter +/-15 deg as in
training), and the parity dump the CPU replay is tested against. microduck_rl's venv:

  cd projects/11-desk-derby; P=../01-duck-brain/vendor/microduck_rl/.venv/bin/python
  $P -m experiments.race.eval_race grid --run data/training/race_laptop_full_s42 [--envs 256]
  $P -m experiments.race.eval_race parity --run data/training/race_laptop_pilot_s42

grid: every exported checkpoint (iter_NNNN.onnx's .pt), --envs worlds for --seconds of sim with
the deterministic actor; per checkpoint the progress along the lane (root x from the spawn) at
10 s and at the end, its spread, the share of worlds that ended upright (up > 0.5), and the
mean |lateral| offset -> data/eval/<run name>/grid.jsonl.

parity: one world, the last checkpoint, 100 control steps; logs qpos, qvel, the actor obs
and the action of each step, and the env origin -> data/parity/<racer>.npz
(tests/test_parity.py replays it on the CPU).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from rfs_office_tasks.tasks import race_env_cfg as R

from ..core.paths import DATA, HERE
from .train_race import actor_module


def _env(racer: str, envs: int, device: str) -> ManagerBasedRlEnv:
    cfg = R.make_race_env_cfg(racer, play=True)
    cfg.scene.num_envs = envs
    return ManagerBasedRlEnv(cfg, device=device)


def _checkpoints(run_out: Path) -> list[tuple[int, Path]]:
    rows = [json.loads(x) for x in (run_out / "exports.jsonl").read_text().splitlines()]
    return [(r["iteration"], Path(r["checkpoint"])) for r in rows]


def rollout(env, actor, seconds: float, seed: int = 0) -> dict:
    torch.manual_seed(seed)
    obs, _ = env.reset()
    steps = round(seconds / env.step_dt)
    asset = env.scene["robot"]
    origin = env.scene.env_origins[:, :2].clone()
    at10 = None
    with torch.no_grad():
        for i in range(steps):
            a = actor(obs["actor"].cpu()).to(env.device)
            obs, *_ = env.step(a)
            if i + 1 == round(10.0 / env.step_dt):
                at10 = (asset.data.root_link_pos_w[:, 0] - origin[:, 0]).cpu().numpy()
    x = (asset.data.root_link_pos_w[:, 0] - origin[:, 0]).cpu().numpy()
    y = (asset.data.root_link_pos_w[:, 1] - origin[:, 1]).cpu().numpy()
    up = asset.data.projected_gravity_b[:, 2].neg().cpu().numpy()
    at10 = x if at10 is None else at10
    return {"seconds": seconds, "dist10_mean": float(np.mean(at10)),
            "dist10_median": float(np.median(at10)), "dist_mean": float(np.mean(x)),
            "dist_median": float(np.median(x)), "dist_p10": float(np.percentile(x, 10)),
            "dist_p90": float(np.percentile(x, 90)), "dist_max": float(np.max(x)),
            "upright_share": float(np.mean(up > 0.5)), "lateral_abs_mean": float(np.mean(
                np.abs(y)))}  # fmt: skip


def grid(a) -> None:
    run_out = (HERE / a.run).resolve()
    racer = json.loads((run_out / "run.json").read_text())["racer"]
    env = _env(racer, a.envs, a.device)
    out = DATA / "eval" / run_out.name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "grid.jsonl", "w") as f:
        for it, ckpt in _checkpoints(run_out):
            row = {"racer": racer, "iteration": it, "envs": a.envs,
                   **rollout(env, actor_module(ckpt), a.seconds)}  # fmt: skip
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(json.dumps({k: round(v, 3) if isinstance(v, float) else v
                              for k, v in row.items()}), flush=True)  # fmt: skip
    env.close()


def parity(a) -> None:
    run_out = (HERE / a.run).resolve()
    racer = json.loads((run_out / "run.json").read_text())["racer"]
    it, ckpt = _checkpoints(run_out)[-1]
    actor = actor_module(ckpt)
    env = _env(racer, 1, a.device)
    obs, _ = env.reset()
    d = env.sim.data
    log = {k: [] for k in ("qpos", "qvel", "obs", "action")}
    with torch.no_grad():
        for _ in range(100):
            act = actor(obs["actor"].cpu())
            log["qpos"].append(d.qpos[0].cpu().numpy().copy())
            log["qvel"].append(d.qvel[0].cpu().numpy().copy())
            log["obs"].append(obs["actor"][0].cpu().numpy().copy())
            log["action"].append(act[0].numpy().copy())
            obs, *_ = env.step(act.to(env.device))
    out = DATA / "parity"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{racer}.npz", **{k: np.array(v) for k, v in log.items()},
             origin=env.scene.env_origins[0].cpu().numpy(), iteration=it,
             onnx=str(run_out / f"iter_{it:04d}.onnx"))  # fmt: skip
    print(f"parity log -> {out / f'{racer}.npz'}", flush=True)
    env.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("grid", "parity"))
    p.add_argument("--run", required=True, help="data/training/<run name>")
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    grid(a) if a.mode == "grid" else parity(a)


if __name__ == "__main__":
    main()
