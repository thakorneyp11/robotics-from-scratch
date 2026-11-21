"""Roll out jump checkpoints in the task's play env (GPU, mjlab) and log what the duck really does.

Runs in microduck_rl's venv (like train_jumps.py):

  P=projects/01-duck-brain/vendor/microduck_rl/.venv/bin/python
  $P projects/02-duck-jump/eval_jumps.py --task Rfs-JumpHigh-Flat-Backlash-MicroDuck \
      --run <run dir> --iters 200 400 1999 --envs 64 --out data/eval/jump_high_v1

For each checkpoint, each env's FIRST episode (play cfg: standing spawns, no mid-air spawns) is
logged per control step until it terminates or times out:
  trunk z (root link), COM z (whole robot), lowest foot-site z, robot/feet ground contact,
  tilt, max |joint velocity|, per-servo current (BAM, A) when readable.
Summary per episode: COM rise and trunk rise above their step-ARM values, longest flight
(whole robot off the ground) and its foot-site clearance, fell / survived, upright at the end.
Writes <out>/<iter>.npz (per-step arrays) and <out>/summary.jsonl, prints a table.
"""

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

ARM = 5  # steps after reset before rises count (matches mdp.ARM_STEPS)


def build(task: str, envs: int, device: str, max_current: float | None):
    import mjlab_microduck.tasks  # noqa: F401
    import rfs_duck_tasks.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    cfg = load_env_cfg(task, play=True)
    cfg.scene.num_envs = envs
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    agent = load_rl_cfg(task)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    from dataclasses import asdict

    runner = load_runner_cls(task)(wrapped, asdict(agent), device=device)
    return env, wrapped, runner


def currents(env) -> np.ndarray | None:
    """Per-servo current (A) from BAM, if the actuator exposes it; None otherwise."""
    try:
        robot = env.scene["robot"]
        out = []
        for act in robot.actuators:
            c = getattr(act, "last_current", None)
            if c is None:
                return None
            out.append(c.detach().abs().cpu().numpy())
        return np.concatenate(out, axis=-1)
    except Exception:  # noqa: BLE001
        return None


def rollout(env, wrapped, policy, steps: int) -> dict:
    robot = env.scene["robot"]
    feet = robot.find_sites(("left_foot", "right_foot"))[0]
    gnd = env.scene.sensors["robot_ground_contact"]
    feet_s = env.scene.sensors["feet_ground_contact"]
    n = env.num_envs
    obs = wrapped.get_observations()
    alive = torch.ones(n, dtype=torch.bool, device=env.device)
    rec = {k: [] for k in ("trunk_z", "com_z", "foot_z", "airborne", "feet", "tilt", "qd", "alive")}
    onefoot = "onefoot_hold" in env.reward_manager.active_terms
    if onefoot:  # one-foot tasks: the commanded support foot (constant within an episode)
        from rfs_duck_tasks.tasks.mdp_onefoot import support_is_left

        rec["support_left"] = []
    origins_z = env.scene.env_origins[:, 2]
    for _ in range(steps):
        d = robot.data
        com = d.data.subtree_com[:, robot.indexing.root_body_id]
        rec["trunk_z"].append((d.root_link_pos_w[:, 2] - origins_z).cpu().numpy())
        rec["com_z"].append((com[:, 2] - origins_z).cpu().numpy())
        rec["foot_z"].append(
            (d.site_pos_w[:, feet, 2].min(dim=-1).values - origins_z).cpu().numpy()
        )
        found = gnd.data.found.reshape(n, -1) > 0
        rec["airborne"].append((~found.any(dim=-1)).cpu().numpy())
        ff = feet_s.data.found.reshape(n, 2, -1).gt(0).any(dim=-1)
        rec["feet"].append(ff.cpu().numpy())
        cos_t = (-d.projected_gravity_b[:, 2]).clamp(-1, 1)
        rec["tilt"].append(torch.rad2deg(torch.acos(cos_t)).cpu().numpy())
        rec["qd"].append(d.joint_vel.abs().max(dim=-1).values.cpu().numpy())
        rec["alive"].append(alive.cpu().numpy().copy())
        if onefoot:
            rec["support_left"].append(support_is_left(env).cpu().numpy())
        with torch.no_grad():
            act = policy(obs)
        obs, _, dones, extras = wrapped.step(act)
        alive &= ~dones.bool()
    return {k: np.stack(v) for k, v in rec.items()}


def longest_run(mask: np.ndarray) -> tuple[int, int]:
    best, start, cur, cur_start = 0, -1, 0, 0
    for i, m in enumerate(mask):
        if m:
            if cur == 0:
                cur_start = i
            cur += 1
            if cur > best:
                best, start = cur, cur_start
        else:
            cur = 0
    return best, start


def summarise(r: dict, dt: float) -> list[dict]:
    T, n = r["alive"].shape
    rows = []
    for e in range(n):
        alive = r["alive"][:, e]
        last = int(alive.sum())  # steps logged before the first done
        sl = slice(0, last)
        com, trunk, foot = r["com_z"][sl, e], r["trunk_z"][sl, e], r["foot_z"][sl, e]
        air = r["airborne"][sl, e]
        flight, fstart = longest_run(air[ARM:])
        fstart = fstart + ARM if flight else -1
        clear = float(foot[fstart : fstart + flight].max() - foot[ARM]) if flight else 0.0
        rows.append(
            dict(
                env=e,
                steps=last,
                survived=bool(last == T),
                com_rise_cm=100 * float(com[ARM:].max() - com[ARM]) if last > ARM else 0.0,
                trunk_rise_cm=100 * float(trunk[ARM:].max() - trunk[ARM]) if last > ARM else 0.0,
                flight_ms=1000 * flight * dt,
                foot_clear_cm=100 * clear,
                max_tilt_deg=float(r["tilt"][sl, e].max()) if last else 0.0,
                end_tilt_deg=float(r["tilt"][last - 1, e]) if last else 0.0,
                max_qd=float(r["qd"][sl, e].max()) if last else 0.0,
            )
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--iters", nargs="+", type=int, required=True)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--steps", type=int, default=0, help="0 = one full episode")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    env, wrapped, runner = build(a.task, a.envs, a.device, None)
    steps = a.steps or int(round(env.max_episode_length))
    summ = a.out / "summary.jsonl"
    with summ.open("a") as fh:
        for it in a.iters:
            ckpt = a.run / f"model_{it}.pt"
            runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=a.device)
            policy = runner.get_inference_policy(device=a.device)
            torch.manual_seed(0)
            wrapped.reset()
            r = rollout(env, wrapped, policy, steps)
            np.savez_compressed(a.out / f"{it:04d}.npz", **r)
            rows = summarise(r, env.step_dt)
            for row in rows:
                fh.write(json.dumps(dict(iter=it, **row)) + "\n")
            k = len(rows)
            surv = sum(x["survived"] for x in rows)
            jumped = [x for x in rows if x["flight_ms"] >= 40]
            med = lambda key, xs=rows: float(np.median([x[key] for x in xs])) if xs else math.nan  # noqa: E731
            print(
                f"iter {it:5d}  survived {surv}/{k}  flight>=40ms {len(jumped)}/{k}  "
                f"COM rise med {med('com_rise_cm'):.2f} "
                f"max {max(x['com_rise_cm'] for x in rows):.2f} cm  "
                f"trunk rise med {med('trunk_rise_cm'):.2f} cm  "
                f"flight med {med('flight_ms'):.0f} ms  "
                f"foot clear max {max(x['foot_clear_cm'] for x in rows):.2f} cm  "
                f"max|qd| {max(x['max_qd'] for x in rows):.1f} rad/s  "
                f"steps med {med('steps'):.0f}",
                flush=True,
            )
            if jumped:
                print(
                    f"           jumpers: COM rise med {med('com_rise_cm', jumped):.2f} cm, "
                    f"survived {sum(x['survived'] for x in jumped)}/{len(jumped)}, "
                    f"end tilt med {med('end_tilt_deg', jumped):.0f} deg",
                    flush=True,
                )


if __name__ == "__main__":
    main()
