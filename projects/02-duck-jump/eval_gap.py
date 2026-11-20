"""Roll gap-jump checkpoints over a fixed grid of gap widths x spawn distances (GPU, mjlab).

Runs in microduck_rl's venv (like train_jumps.py and eval_jumps.py):

  P=projects/01-duck-brain/vendor/microduck_rl/.venv/bin/python
  $P projects/02-duck-jump/eval_gap.py --task Rfs-JumpGap-Backlash-MicroDuck \
      --run <run dir> --iters 0 200 1999 --out data/eval/jump_gap_1a0

The env is the task's play cfg built with one terrain row per width (gap_terrain's
`fixed_widths`: every tile of a row has exactly that width) and no curriculum; env i sits on
width i // (len(dists) * reps) at spawn distance dists[i % len(dists)]. Each env's FIRST episode
is classified:
  success  the task's success latch fired (both foot sites over the landing platform, upright,
           trunk up, 0.5 s)
  pit      terminated with the last alive COM over the gap (0 < x - x_near < w), or by
           fell_in_pit (trunk 3 cm below the platform tops); the tilt limit usually fires first
           as the duck tips over the edge, so the termination term alone under-counts misses
           (the row's `pit_term` says whether fell_in_pit itself fired)
  fall     any other termination (tilt, trunk low on a platform, NaN)
  refusal  reached the timeout upright, both foot sites still behind the take-off edge
  other    reached the timeout otherwise (e.g. standing on the landing platform unconfirmed,
           straddling the gap)
plus the horizontal COM travel (last alive step minus step ARM, along +x). --blind zeroes the
gap command (does the policy use it?). Writes <out>/<iter>.npz (per-step arrays) and
<out>/summary.jsonl (one row per episode), prints one line per width.
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

ARM = 5  # matches mdp_gap.ARM_STEPS
WIDTHS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
DISTS = (0.01, 0.025, 0.04)


def build(task: str, widths, dists, reps: int, device: str, blind: bool):
    import mjlab_microduck.tasks  # noqa: F401
    import rfs_duck_tasks.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers import ObservationTermCfg
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
    from mjlab_microduck.tasks import mdp as microduck_mdp
    from rfs_duck_tasks.robot import BAM_DEFAULT_CURRENT_A, MAX_CURRENT_A
    from rfs_duck_tasks.tasks import jump_gap_env_cfg as gap

    amps = {gap.TASK_ID: MAX_CURRENT_A, gap.TASK_ID_1A75: BAM_DEFAULT_CURRENT_A}[task]
    cfg = gap.make_jump_gap_env_cfg(play=True, max_current=amps, fixed_widths=tuple(widths))
    n = len(widths) * len(dists) * reps
    cfg.scene.num_envs = n
    cfg.events["reset_gap"].params["d_grid"] = tuple(dists)
    if blind:
        for group in ("actor", "critic"):
            cfg.observations[group].terms[gap.geometry.CMD_TERM] = ObservationTermCfg(
                func=microduck_mdp.zero_command_padding, params={"dim": 4}
            )
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    terrain = env.scene.terrain
    idx = torch.arange(n, device=env.device)
    terrain.terrain_levels[:] = idx // (len(dists) * reps)
    terrain.terrain_types[:] = 0
    terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, 0]
    agent = load_rl_cfg(task)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    from dataclasses import asdict

    runner = load_runner_cls(task)(wrapped, asdict(agent), device=device)
    return env, wrapped, runner


def rollout(env, wrapped, policy, steps: int) -> dict:
    robot = env.scene["robot"]
    feet = robot.find_sites(("left_foot", "right_foot"))[0]
    tm = env.termination_manager
    n = env.num_envs
    obs = wrapped.get_observations()
    alive = torch.ones(n, dtype=torch.bool, device=env.device)
    end = {k: torch.zeros(n, dtype=torch.bool, device=env.device) for k in ("pit", "fall")}
    success = torch.zeros(n, dtype=torch.bool, device=env.device)
    keys = ("com_x", "com_z", "trunk_z", "feet_x", "tilt", "alive")
    rec = {k: [] for k in keys}
    s = env._gap
    x_near, x_far, w, d = (s[k].clone() for k in ("x_near", "x_far", "w", "d"))
    for _ in range(steps):
        dat = robot.data
        com = dat.data.subtree_com[:, robot.indexing.root_body_id]
        rec["com_x"].append((com[:, 0] - x_near).cpu().numpy())
        rec["com_z"].append(com[:, 2].cpu().numpy())
        rec["trunk_z"].append(dat.root_link_pos_w[:, 2].cpu().numpy())
        rec["feet_x"].append((dat.site_pos_w[:, feet, 0] - x_near[:, None]).cpu().numpy())
        cos_t = (-dat.projected_gravity_b[:, 2]).clamp(-1, 1)
        rec["tilt"].append(torch.rad2deg(torch.acos(cos_t)).cpu().numpy())
        rec["alive"].append(alive.cpu().numpy().copy())
        success |= s["success"] & alive
        with torch.no_grad():
            act = policy(obs)
        obs, _, dones, _ = wrapped.step(act)
        dones = dones.bool()
        first = alive & dones & tm.terminated
        pit = tm.get_term("fell_in_pit")
        end["pit"] |= first & pit
        end["fall"] |= first & ~pit
        alive &= ~dones
    out = {k: np.stack(v) for k, v in rec.items()}
    out.update(x_near=x_near.cpu().numpy(), x_far=x_far.cpu().numpy(), w=w.cpu().numpy(),
               d=d.cpu().numpy(), success=success.cpu().numpy(),
               pit=end["pit"].cpu().numpy(), fall=end["fall"].cpu().numpy())  # fmt: skip
    return out


def classify(r: dict) -> list[dict]:
    T, n = r["alive"].shape
    rows = []
    for e in range(n):
        last = int(r["alive"][:, e].sum())  # steps logged before the first done
        com = r["com_x"][:last, e]
        terminated = bool(r["pit"][e] or r["fall"][e])
        # a pit fall by position, whichever term fired: the tilt limit (50 deg) usually ends the
        # episode while the duck is still tipping over the edge, before the trunk is in the pit
        over_gap = last > 0 and 0.0 < com[-1] < float(r["w"][e])
        if r["success"][e]:
            outcome = "success"
        elif terminated and (r["pit"][e] or over_gap):
            outcome = "pit"
        elif terminated:
            outcome = "fall"
        elif (r["feet_x"][last - 1, e] < 0).all() and r["tilt"][last - 1, e] < 30.0:
            outcome = "refusal"
        else:
            outcome = "other"
        rows.append(
            dict(
                env=e,
                width_cm=round(100 * float(r["w"][e]), 2),
                dist_cm=round(100 * float(r["d"][e]), 2),
                outcome=outcome,
                pit_term=bool(r["pit"][e]),  # the fell_in_pit termination itself fired
                steps=last,
                com_travel_cm=100 * float(com[-1] - com[min(ARM, last - 1)]) if last else 0.0,
                com_max_past_edge_cm=100 * float(com.max()) if last else 0.0,
            )
        )
    return rows


def report(it: int, rows: list[dict]) -> None:
    for w in sorted({x["width_cm"] for x in rows}):
        xs = [x for x in rows if x["width_cm"] == w]
        k = len(xs)
        rate = {o: sum(x["outcome"] == o for x in xs) / k
                for o in ("success", "pit", "fall", "refusal", "other")}  # fmt: skip
        travel = float(np.median([x["com_travel_cm"] for x in xs]))
        line = (f"iter {it:5d}  w {w:5.1f} cm  n {k:3d}  success {rate['success']:.2f}  "
                f"pit {rate['pit']:.2f}  fall {rate['fall']:.2f}  refusal {rate['refusal']:.2f}  "
                f"other {rate['other']:.2f}  COM travel med {travel:6.2f} cm")  # fmt: skip
        print(line, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="Rfs-JumpGap-Backlash-MicroDuck")
    ap.add_argument("--run", required=True, type=Path, help="run dir, or a dir holding --ckpt")
    ap.add_argument("--iters", nargs="+", type=int, default=None)
    ap.add_argument("--ckpt", type=Path, default=None, help="one checkpoint file instead")
    ap.add_argument("--widths", nargs="+", type=float, default=WIDTHS)
    ap.add_argument("--dists", nargs="+", type=float, default=DISTS)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--blind", action="store_true", help="zero the gap command")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    env, wrapped, runner = build(a.task, a.widths, a.dists, a.reps, a.device, a.blind)
    steps = int(round(env.max_episode_length))
    ckpts = [(it, a.run / f"model_{it}.pt") for it in (a.iters or [])]
    if a.ckpt:
        ckpts.append((-1, a.ckpt))
    with (a.out / "summary.jsonl").open("a") as fh:
        for it, ckpt in ckpts:
            runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=a.device)
            policy = runner.get_inference_policy(device=a.device)
            torch.manual_seed(0)
            wrapped.reset()
            r = rollout(env, wrapped, policy, steps)
            np.savez_compressed(a.out / f"{it:04d}{'_blind' if a.blind else ''}.npz", **r)
            rows = classify(r)
            for row in rows:
                fh.write(json.dumps(dict(iter=it, ckpt=str(ckpt), blind=a.blind, **row)) + "\n")
            report(it, rows)
    if not ckpts:
        print("nothing to evaluate: pass --iters or --ckpt", flush=True)


if __name__ == "__main__":
    main()
