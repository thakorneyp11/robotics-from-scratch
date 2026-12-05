"""Roll out sprint checkpoints in the task's play env (GPU, mjlab) and measure the sprint.

Runs in microduck_rl's venv (like train_sprint.py):

  cd projects/03-duck-sprint-jump; P=../01-duck-brain/vendor/microduck_rl/.venv/bin/python
  $P -m experiments.sprint.eval_sprint --task Rfs-Sprint-Any-MicroDuck \
      --run <run dir> --iters 0 100 300 --envs 64 --out data/eval/sprint_any_1a0
  $P ... --ckpt velstand=<path/model_2999.pt>     # any checkpoint with the same layout

Each env's FIRST episode (standing spawn, 5 s) is logged per control step: forward progress of
the whole-robot COM along the spawn heading (the training reward's own measure), lateral offset,
heading change, tilt, trunk height, whole-robot and per-foot ground contact, 14 joint velocities
and actuator torques. Summary per episode (sprint_metrics.summarise, shared with the CPU replay):
top 1 s forward speed, time and distance to 90 % of it, mean speed, upright share, airborne
share. Writes <out>/<label>.npz and <out>/summary.jsonl, prints a table.
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

if not __package__:  # run by path: sprint_results --gpu runs this file from the vendor folder
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "experiments.sprint"

from ..core.paths import HERE  # noqa: E402

sys.path.insert(0, str(HERE.parent / "02-duck-jump"))
import eval_jumps as ej  # noqa: E402

from . import sprint_metrics as sm  # noqa: E402


def rollout(env, wrapped, policy, steps: int) -> dict:
    import rfs_sprint_tasks.tasks  # noqa: F401
    from rfs_sprint_tasks.tasks import mdp_sprint

    robot = env.scene["robot"]
    gnd = env.scene.sensors["robot_ground_contact"]
    feet_s = env.scene.sensors["feet_ground_contact"]
    names = list(robot.joint_names)  # all joints; keep the 14 actuated ones by name
    act = [i for i, nm in enumerate(names) if not nm.startswith("passive_")]
    n = env.num_envs
    obs = wrapped.get_observations()
    alive = torch.ones(n, dtype=torch.bool, device=env.device)
    keys = ("progress", "lateral", "yaw", "tilt", "trunk_z", "airborne", "feet", "qd", "tau",
            "alive")  # fmt: skip
    rec = {k: [] for k in keys}
    origins_z = env.scene.env_origins[:, 2]
    yaw0 = None
    for k in range(steps):
        d = robot.data
        s = mdp_sprint.sprint_state(env)
        if k == 0:  # the reference is taken on the episode's first update: take it here too
            mdp_sprint._update(env, robot)
            yaw0 = d.heading_w.clone()
        rel = mdp_sprint.com_xy(robot) - s["origin"]
        rec["progress"].append((rel * s["dir"]).sum(-1).cpu().numpy())
        perp = torch.stack([-s["dir"][:, 1], s["dir"][:, 0]], dim=-1)
        rec["lateral"].append((rel * perp).sum(-1).cpu().numpy())
        dyaw = torch.atan2(torch.sin(d.heading_w - yaw0), torch.cos(d.heading_w - yaw0))
        rec["yaw"].append(torch.rad2deg(dyaw).cpu().numpy())
        cos_t = (-d.projected_gravity_b[:, 2]).clamp(-1, 1)
        rec["tilt"].append(torch.rad2deg(torch.acos(cos_t)).cpu().numpy())
        rec["trunk_z"].append((d.root_link_pos_w[:, 2] - origins_z).cpu().numpy())
        found = gnd.data.found.reshape(n, -1) > 0
        rec["airborne"].append((~found.any(dim=-1)).cpu().numpy())
        rec["feet"].append(feet_s.data.found.reshape(n, 2, -1).gt(0).any(dim=-1).cpu().numpy())
        rec["qd"].append(d.joint_vel[:, act].cpu().numpy())
        rec["tau"].append(d.actuator_force.cpu().numpy())
        rec["alive"].append(alive.cpu().numpy().copy())
        with torch.no_grad():
            a = policy(obs)
        obs, _, dones, _ = wrapped.step(a)
        alive &= ~dones.bool()
    out = {k: np.stack(v) for k, v in rec.items()}
    out["joint_names"] = np.array([names[i] for i in act])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--run", type=Path)
    ap.add_argument("--iters", nargs="*", type=int, default=[])
    ap.add_argument("--ckpt", nargs="*", default=[], help="label=path/to/model.pt")
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(str(it), a.run / f"model_{it}.pt") for it in a.iters]
    jobs += [(s.split("=", 1)[0], Path(s.split("=", 1)[1])) for s in a.ckpt]
    import mjlab_microduck.tasks  # noqa: F401
    import rfs_sprint_tasks.tasks  # noqa: F401  (registers the sprint tasks)

    env, wrapped, runner = ej.build(a.task, a.envs, a.device, None)
    steps = int(round(env.max_episode_length))
    dt = env.step_dt
    with (a.out / "summary.jsonl").open("a") as fh:
        for label, ckpt in jobs:
            runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=a.device)
            policy = runner.get_inference_policy(device=a.device)
            torch.manual_seed(0)
            wrapped.reset()
            r = rollout(env, wrapped, policy, steps)
            np.savez_compressed(a.out / f"{label}.npz", **r)
            rows = sm.summarise_batch(r, dt)
            for row in rows:
                fh.write(json.dumps(dict(label=label, ckpt=str(ckpt), **row)) + "\n")
            print(sm.line(label, rows), flush=True)


if __name__ == "__main__":
    main()
