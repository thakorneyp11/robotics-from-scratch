"""GPU eval of leap checkpoints (mjlab), and the hand-off check. Runs in microduck_rl's venv:

  P=projects/01-duck-brain/vendor/microduck_rl/.venv/bin/python
  $P projects/03-duck-sprint-jump/eval_leap.py grid --task leap_upright_1a0 \
      --run <run dir> --iters 0 100 300 [--zero-iters 0] --out data/eval/leap_upright_1a0
  $P projects/03-duck-sprint-jump/eval_leap.py handoff --task leap_upright_1a0

grid: one row per width in leap_geometry.W_GRID, REPS envs each, the bank state handed over at
the switch distance (d0 = D_SWITCH) from two parts of the sprint: "top" (t in 1.3-3.0 s, top
speed) and "mid" (t in 0.4-0.8 s, still accelerating). One episode per env (4 s, the task's):
crossed / landed (at rest) at the end, pit falls, the COM's end point past the far edge, the
hand-off speed, and reward v3's jump outcomes (mdp_leap._update_jump, on every task): a valid
take-off, jumped (a valid flight whose first touch was the far top) and jumped & stayed (jumped,
no pit fall). `--zero-iters` also runs those checkpoints with the distance slot zeroed (what
the sprint was trained with: the iteration-0 baseline is iteration 0 zeroed). Writes
<out>/summary.jsonl (one row per checkpoint x part x width).

handoff: the unmodified sprint checkpoint the task is chained to, distance slot zeroed, a top-
speed bank state put 1.0 m before the edge: its COM speed over the next 0.5 s against what the
same state did in the bank recording (v_next). Valid hand-off if the median ratio is within
15 % of 1 and nothing falls. Also prints the first observation's command and last-action slots.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "02-duck-jump"))
sys.path.insert(0, str(HERE))
import leap_geometry as lg  # noqa: E402
import record_bank as rb  # noqa: E402

TASKS = {  # train_leap task -> (task id, bank, amps, reward version)
    "leap_upright_1a0": ("Rfs-Leap-Upright-MicroDuck", "upright_1a0", 1.0, "leap"),
    "leap_any_1a0": ("Rfs-Leap-Any-MicroDuck", "any_1a0", 1.0, "leap"),
    "leap_any_1a75": ("Rfs-Leap-Any-1A75-MicroDuck", "any_1a75", 1.75, "leap"),
    "leapjump_1a0": ("Rfs-LeapJump-MicroDuck", "any_1a0", 1.0, "jump"),
    "leapjump_1a75": ("Rfs-LeapJump-1A75-MicroDuck", "any_1a75", 1.75, "jump"),
    "leapspot_1a75": ("Rfs-LeapSpot-1A75-MicroDuck", "any_1a75", 1.75, "spot"),
    "leapspot2_1a75": ("Rfs-LeapSpot2-1A75-MicroDuck", "any_1a75", 1.75, "spot"),
    "leapspot2_2a5_demo": ("Rfs-LeapSpot2-2A5-Demo-MicroDuck", "any_1a75", 2.5, "spot"),
}
PARTS = {"top": (1.3, 3.0), "mid": (0.4, 0.8), "slow": (0.0, 0.4)}
REPS = 16


def build(task_id, bank, amps, *, widths, d0, t_range, zero, envs, device, reward="leap"):
    from dataclasses import asdict

    import mjlab_microduck.tasks  # noqa: F401
    import rfs_sprint_tasks.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
    from rfs_sprint_tasks.tasks import leap_env_cfg as L

    cfg = L.make_leap_env_cfg(play=True, max_current=amps, bank=bank, fixed_widths=tuple(widths),
                              d0_range=(d0, d0), t_range=t_range, zero_command=zero,
                              reward=reward)  # fmt: skip
    cfg.scene.num_envs = envs
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    terrain = env.scene.terrain
    idx = torch.arange(envs, device=env.device)
    terrain.terrain_levels[:] = idx * len(widths) // envs
    terrain.terrain_types[:] = 0
    terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, 0]
    agent = load_rl_cfg(task_id)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = load_runner_cls(task_id)(wrapped, asdict(agent), device=device)
    return env, wrapped, runner


def episode(env, wrapped, policy) -> dict:
    """One episode per env (max_episode_length - 1 steps, so no timeout reset)."""
    from rfs_sprint_tasks.tasks import mdp_leap

    torch.manual_seed(0)
    wrapped.reset()
    obs = wrapped.get_observations()
    robot = env.scene["robot"]
    s = mdp_leap.leap_state(env)
    n = env.num_envs
    alive = torch.ones(n, dtype=torch.bool, device=env.device)
    pit = torch.zeros_like(alive)
    v0 = robot.data.root_link_lin_vel_w[:, 0].clone()
    w = s["w"].clone()
    # v3's jump state, latched over each env's first episode (an auto-reset clears it in the
    # step that terminates, so it is read on every step the env is still in that episode). On
    # a v2 task nothing advances it inside the step: it is advanced here, after the step.
    jumped = torch.zeros_like(alive)
    valid = torch.zeros_like(alive)
    jump_vz = torch.full_like(w, math.nan)  # the take-off vz of the flight that jumped
    first_far = torch.zeros_like(s["far_code"])  # mdp_leap.CODE_*: far top / far face / pit
    for _ in range(int(env.max_episode_length) - 1):
        with torch.no_grad():
            a = policy(obs)
        obs, _, dones, _ = wrapped.step(a)
        mdp_leap._update_jump(env, robot)
        d = dones.bool() & alive
        pit |= d & env.termination_manager.terminated
        alive &= ~dones.bool()
        new = s["jumped"] & alive & ~jumped
        jump_vz = torch.where(new, s["vz_to"], jump_vz)
        jumped |= s["jumped"] & alive
        first_far = torch.where((first_far == 0) & alive, s["far_code"], first_far)
        valid |= (s["n_valid"] > 0) & alive
    mdp_leap._update(env, robot)
    com_x = robot.data.data.subtree_com[:, robot.indexing.root_body_id, 0]
    return dict(
        w=w, v0=v0, pit=pit, alive=alive,
        crossed=s["crossed_ever"], stayed=s["crossed_ever"] & alive, landed=s["landed"] & alive,
        past_far=torch.where(alive, com_x - s["x_far"], torch.full_like(com_x, math.nan)),
        valid=valid, jumped=jumped, jumped_stayed=jumped & alive, jump_vz=jump_vz,
        first_far=first_far,
    )  # fmt: skip


def grid(a) -> None:
    from rfs_sprint_tasks.tasks import mdp_leap

    task_id, bank, amps, reward = TASKS[a.task]
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(str(it), a.run / f"model_{it}.pt", False) for it in a.iters]
    jobs += [(f"{it}z", a.run / f"model_{it}.pt", True) for it in a.zero_iters]
    jobs += [(s.split("=", 1)[0], Path(s.split("=", 1)[1]), False) for s in a.ckpt]
    widths = lg.W_GRID
    with (a.out / "summary.jsonl").open("a") as fh:
        for part, t_range in PARTS.items():
            for zero in (False, True):
                todo = [j for j in jobs if j[2] == zero]
                if not todo:
                    continue
                env, wrapped, runner = build(task_id, bank, amps, widths=widths,
                                             d0=lg.D_SWITCH, t_range=t_range, zero=zero,
                                             envs=len(widths) * a.reps, device=a.device,
                                             reward=reward)  # fmt: skip
                for label, ckpt, _ in todo:
                    runner.load(str(ckpt), load_cfg={"actor": True}, strict=True,
                                map_location=a.device)  # fmt: skip
                    r = episode(env, wrapped, runner.get_inference_policy(device=a.device))
                    cells = []
                    for wv in widths:
                        m = (r["w"] - wv).abs() < 1e-3
                        row = dict(label=label, ckpt=str(ckpt), part=part, zero=zero,
                                   width=wv, n=int(m.sum()),
                                   crossed=int(r["crossed"][m].sum()),
                                   stayed=int(r["stayed"][m].sum()),
                                   landed=int(r["landed"][m].sum()), pit=int(r["pit"][m].sum()),
                                   past_far_med=float(r["past_far"][m].nanmedian()),
                                   v0_med=float(r["v0"][m].median()),
                                   valid_takeoff=int(r["valid"][m].sum()),
                                   jumped=int(r["jumped"][m].sum()),
                                   jumped_stayed=int(r["jumped_stayed"][m].sum()),
                                   jump_vz=[round(v, 3) for v in
                                            r["jump_vz"][m & r["jumped"]].tolist()],
                                   first_far={mdp_leap.CODE_NAMES[k]:
                                              int(((r["first_far"] == k) & m).sum())
                                              for k in (0, 3, 4, 5)})  # fmt: skip
                        fh.write(json.dumps(row) + "\n")
                        cells.append(f"{int(wv * 100)}:{row['crossed']}/{row['landed']}"
                                     f"/{row['jumped']}/{row['jumped_stayed']}")  # fmt: skip
                    print(f"{part:4s} {label:>6s} crossed/landed/jumped/jumped&stayed of "
                          f"{a.reps}: " + " ".join(cells), flush=True)  # fmt: skip
                env.close()


def handoff(a) -> None:
    from rfs_sprint_tasks.tasks import mdp_leap

    task_id, bank, amps, reward = TASKS[a.task]
    env, wrapped, runner = build(task_id, bank, amps, widths=(0.30,), d0=1.0,
                                 t_range=PARTS["top"], zero=True, envs=a.envs,
                                 device=a.device, reward=reward)  # fmt: skip
    runner.load(str(rb.sprint_ckpt(bank)), load_cfg={"actor": True}, strict=True,
                map_location=a.device)  # fmt: skip
    policy = runner.get_inference_policy(device=a.device)
    torch.manual_seed(0)
    wrapped.reset()
    obs = wrapped.get_observations()
    robot = env.scene["robot"]
    rid = robot.indexing.root_body_id
    s = mdp_leap.leap_state(env)
    b = env._leap_bank
    v_bank = b["v_next"][s["bank_idx"]]
    a0 = b["action"][s["bank_idx"]]
    act0 = obs["actor"]
    print(
        "first obs, env 0: twist",
        act0[0, 48:51].tolist(),
        "head",
        act0[0, 51:55].tolist(),
        "| last action == bank action:",
        bool(torch.allclose(act0[:, 34:48], a0, atol=1e-5)),
    )
    x0 = robot.data.data.subtree_com[:, rid, 0].clone()
    steps = int(round(rb.NEXT_S / env.step_dt))
    fell = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for _ in range(steps):
        with torch.no_grad():
            act = policy(obs)
        obs, _, dones, _ = wrapped.step(act)
        cos_t = (-robot.data.projected_gravity_b[:, 2]).clamp(-1, 1)
        fell |= dones.bool() | (torch.rad2deg(torch.acos(cos_t)) > 60)
    v = (robot.data.data.subtree_com[:, rid, 0] - x0) / rb.NEXT_S
    ok = torch.isfinite(v_bank) & ~fell
    ratio = (v[ok] / v_bank[ok]).median().item()
    print(f"{a.task}: hand-off speed over {rb.NEXT_S} s: median {v[ok].median():.3f} m/s vs bank "
          f"{v_bank[ok].median():.3f}; median ratio {ratio:.3f}; fell {int(fell.sum())}/"
          f"{env.num_envs}")  # fmt: skip
    verdict = abs(ratio - 1) <= 0.15 and int(fell.sum()) == 0
    print("HANDOFF", "PASS" if verdict else "FAIL")
    env.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("mode", choices=("grid", "handoff"))
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    ap.add_argument("--run", type=Path)
    ap.add_argument("--iters", nargs="*", type=int, default=[])
    ap.add_argument("--zero-iters", nargs="*", type=int, default=[])
    ap.add_argument("--ckpt", nargs="*", default=[], help="label=path/to/model.pt")
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--reps", type=int, default=REPS * 4, help="grid envs per width")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    grid(a) if a.mode == "grid" else handoff(a)


if __name__ == "__main__":
    main()
