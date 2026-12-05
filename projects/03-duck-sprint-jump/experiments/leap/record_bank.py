"""Record the hand-off bank: sprint states from a standing start, for the leap task's reset.

Runs in microduck_rl's venv (GPU, mjlab), like eval_sprint.py:

  cd projects/03-duck-sprint-jump; P=../01-duck-brain/vendor/microduck_rl/.venv/bin/python
  $P -m experiments.leap.record_bank --bank upright_1a0 [--envs 1024]

For each bank, the frozen sprint checkpoint it is chained to runs in its own sprint task's play
env (DR on, as in training) from 02's standing spawn for T_S seconds. Before every control step
k (t = k dt, including k = 0, the standing spawn) each env that has not terminated contributes
one state, in the frame of its own spawn heading h0 and spawn root xy p0:

  qpos  full row: root (progress along h0, lateral, z above the env origin), root quaternion
        with h0 taken out, then every joint (actuated and passive_ backlash) as recorded
  qvel  full row: world linear velocity rotated by -h0, body angular velocity, joints
  action  the last action (what the policy's last-action slots read at that state)
  t, progress (whole-robot COM along h0), speed (root velocity along h0), v_next (COM progress
        over the next NEXT_S / NEXT_S: what the hand-off check compares against; NaN at the end)

Writes data/bank/<bank>.pt (a dict of tensors) and prints the speed distribution.
"""

import argparse
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch  # noqa: E402

from ..core.paths import HERE

sys.path.insert(0, str(HERE.parent / "02-duck-jump"))
import eval_jumps as ej  # noqa: E402

LOGS = HERE.parent / "01-duck-brain/vendor/microduck_rl/logs/rsl_rl"
BANKS = {  # bank -> (sprint task, experiment, iteration)
    "upright_1a0": ("Rfs-Sprint-Upright-MicroDuck", "rfs_sprint_upright", 800),
    "any_1a0": ("Rfs-Sprint-Any-MicroDuck", "rfs_sprint_any", 700),
    "any_1a75": ("Rfs-Sprint-Any-1A75-MicroDuck", "rfs_sprint_any_1a75", 1499),
}
T_S = 3.0
NEXT_S = 0.5


def sprint_ckpt(bank: str) -> Path:
    _, exp, it = BANKS[bank]
    hits = sorted((LOGS / exp).glob(f"*/model_{it}.pt"))
    if len(hits) != 1:
        raise FileNotFoundError(f"{exp} model_{it}.pt: {hits}")
    return hits[0]


def quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=-1)  # fmt: skip


def record(bank: str, envs: int, device: str) -> dict:
    import mjlab_microduck.tasks  # noqa: F401
    import rfs_sprint_tasks.tasks  # noqa: F401

    task = BANKS[bank][0]
    env, wrapped, runner = ej.build(task, envs, device, None)
    runner.load(str(sprint_ckpt(bank)), load_cfg={"actor": True}, strict=True, map_location=device)
    policy = runner.get_inference_policy(device=device)
    torch.manual_seed(0)
    obs, _ = wrapped.reset()
    obs = wrapped.get_observations()
    robot = env.scene["robot"]
    rid = robot.indexing.root_body_id
    steps = int(round(T_S / env.step_dt))
    alive = torch.ones(envs, dtype=torch.bool, device=device)
    qp, qv, act, prog, spd, al = [], [], [], [], [], []
    p0 = h0 = None
    oz = env.scene.env_origins[:, 2]
    for k in range(steps):
        qpos = env.sim.data.qpos.clone()
        qvel = env.sim.data.qvel.clone()
        if k == 0:
            p0 = qpos[:, :2].clone()
            h0 = robot.data.heading_w.clone()
        c, s = torch.cos(h0), torch.sin(h0)
        dx, dy = qpos[:, 0] - p0[:, 0], qpos[:, 1] - p0[:, 1]
        qpos[:, 0], qpos[:, 1] = c * dx + s * dy, -s * dx + c * dy
        qpos[:, 2] = qpos[:, 2] - oz
        z = torch.zeros_like(h0)
        unyaw = torch.stack([torch.cos(-h0 / 2), z, z, torch.sin(-h0 / 2)], dim=-1)
        qpos[:, 3:7] = quat_mul(unyaw, qpos[:, 3:7])
        vx, vy = qvel[:, 0].clone(), qvel[:, 1].clone()
        qvel[:, 0], qvel[:, 1] = c * vx + s * vy, -s * vx + c * vy
        com = robot.data.data.subtree_com[:, rid, :2]
        cdx, cdy = com[:, 0] - p0[:, 0], com[:, 1] - p0[:, 1]
        qp.append(qpos)
        qv.append(qvel)
        act.append(env.action_manager.action.clone())
        prog.append(c * cdx + s * cdy)
        spd.append(qvel[:, 0].clone())
        al.append(alive.clone())
        with torch.no_grad():
            a = policy(obs)
        obs, _, dones, _ = wrapped.step(a)
        alive &= ~dones.bool()
    P = torch.stack(prog)  # (steps, envs)
    nxt = int(round(NEXT_S / env.step_dt))
    v_next = torch.full_like(P, math.nan)
    v_next[:-nxt] = (P[nxt:] - P[:-nxt]) / NEXT_S
    A = torch.stack(al)
    A_next = torch.zeros_like(A)
    A_next[:-nxt] = A[nxt:]  # still alive NEXT_S later
    v_next = torch.where(A_next, v_next, torch.full_like(v_next, math.nan))
    keep = A.flatten()
    t = (torch.arange(steps, device=device, dtype=torch.float32) * env.step_dt)[:, None]
    t = t.expand(steps, envs)
    out = {
        "qpos": torch.stack(qp).flatten(0, 1)[keep].cpu(),
        "qvel": torch.stack(qv).flatten(0, 1)[keep].cpu(),
        "action": torch.stack(act).flatten(0, 1)[keep].cpu(),
        "t": t.flatten()[keep].cpu(),
        "progress": P.flatten()[keep].cpu(),
        "speed": torch.stack(spd).flatten()[keep].cpu(),
        "v_next": v_next.flatten()[keep].cpu(),
        "env": torch.arange(envs, device=device).repeat(steps)[keep].cpu(),
        "meta": dict(bank=bank, task=task, ckpt=str(sprint_ckpt(bank)), envs=envs, T_S=T_S,
                     dt=env.step_dt, NEXT_S=NEXT_S),
    }  # fmt: skip
    env.close()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--bank", required=True, choices=sorted(BANKS))
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", type=Path, default=HERE / "data/bank")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    b = record(a.bank, a.envs, a.device)
    torch.save(b, a.out / f"{a.bank}.pt")
    t, v = b["t"], b["speed"]
    print(f"{a.bank}: {len(t)} states from {b['meta']['ckpt']}")
    for lo, hi in ((0, 0.1), (0.1, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 3.0)):
        m = (t >= lo) & (t < hi)
        print(f"  t in [{lo}, {hi}): {int(m.sum())} states, root vx median {v[m].median():.3f}")


if __name__ == "__main__":
    main()
