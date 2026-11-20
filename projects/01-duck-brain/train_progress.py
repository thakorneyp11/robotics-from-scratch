"""Retrain a duck's walk with the vendor's own code, keeping a checkpoint every N PPO
iterations (from iteration 0 to the end) so the progress can be watched. Each checkpoint gets a
deployable ONNX export, a probe check (export vs the training framework on fixed inputs) and a
metrics row.

Runs in the duck's vendor environment, not the rfs workspace, so the imports on this path stay
light (ducks/__init__.py and fetch_vendor.py are stdlib-only):

  vendor/Open_Duck_Playground/.venv/bin/python train_progress.py              # 1000 iters
  vendor/Open_Duck_Playground/.venv/bin/python train_progress.py --iterations 2 --every 1

  vendor/microduck_rl/.venv/bin/python train_progress.py --duck micro --task walk [--dry-run]
  vendor/microduck_rl/.venv/bin/python train_progress.py --duck micro --task velstand
  vendor/microduck_rl/.venv/bin/python train_progress.py --duck micro --export <run dir>

--duck open: nothing in the training is changed: the env is `joystick.Joystick` (flat terrain,
imitation reward on), the randomiser is `randomize.domain_randomize` and the PPO hyperparameters
are the ones the vendor runner uses (MuJoCo Playground's BerkeleyHumanoidJoystickFlatTerrain).
Only the schedule differs: num_timesteps = iterations x 163,840 (one PPO iteration = batch 256 x
unroll 20 x 32 minibatches), and an eval + ONNX export every `every` iterations. Writes
data/open/training/: iter_0000.onnx ... , iter_NNNN_probe.npz, metrics.jsonl (brax eval metrics).

--duck micro: runs microduck_rl's `uv run train <task>` (mjlab 1.3.0 + rsl_rl 5.0.1) with the
exact flags of our runs (`--dry-run` prints them), then exports the run (below).
  walk      Mjlab-Velocity-Rough-Backlash-MicroDuck, 2048 envs (4096 does not fit in 16 GB),
            4000 iterations, seed 42: the command run as walk_rb_s42 on 2026-11-20.
  velstand  Mjlab-VelStand-Rough-Backlash-MicroDuck (walk + fall recovery), warm-started from
            our walk's model_3999.pt (MICRODUCK_WARM_START=1 + --init-checkpoint: weights,
            normalizers and optimizer kept, iteration and curricula restart at 0). Its BC
            teachers (stand expert 69u48n8l@9750, walk anchor 441tzs6d@3750) download from the HF
            training repo pollen-robotics/microduck-training on first use: local training only,
            never commit or redistribute them. Before launching, a patch sets
            ENABLE_ANCHOR_YAW_REMAP = False in the vendor cfg (`patch_velstand`): the Hub v7/v9
            recipe, which the shipped velstand.onnx was trained with, did not have the remap.
            mjlab's tyro CLI cannot express it (the flag adds/removes a reward term and a bc_cfg
            entry at import time), so it is a one-line, idempotent edit; mjlab records it in the
            run dir's git/microduck_rl.diff.
rsl_rl saves model_<it>.pt every save_interval iterations AFTER that iteration's update (so
model_0 = one update; the untrained init is never saved) plus a final model_<max-1>.pt.

--export <run dir>: for every model_<it>.pt, data/micro/training/<task>/iter_<it>.onnx (or
training/<run name>/ for a run not named as above, e.g. a smoke test) (vendor
scripts/export.py: obs [1,61] -> actions [1,14], normalizer baked in, provenance metadata),
iter_<it>_probe.npz (obs, act = the checkpoint's actor + normalizer rebuilt in torch, onnx =
the export's output; asserted equal to 1e-4), exports.jsonl (one row per checkpoint) and
metrics.jsonl (every per-iteration tensorboard scalar, one row per logged iteration, wall_s
since the first, `checkpoint` true on
the saved ones). Idempotent: existing exports are re-probed, not re-exported.
"""

import argparse
import functools
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from ducks import add_duck_arg, data_dir, get_duck
from fetch_vendor import MICRO_RL, PLAYGROUND

# --- Microduck (--duck micro) -----------------------------------------------------------
WALK_RUN = MICRO_RL / "logs/rsl_rl/velocity/2026-11-20_09-38-04_walk_rb_s42"
MICRO_TASKS = {
    "walk": dict(
        task_id="Mjlab-Velocity-Rough-Backlash-MicroDuck",
        experiment="velocity",
        num_envs=2048,
        iterations=4000,
        run_name="walk_rb_s42",
        init_checkpoint=None,
        warm_start=False,
        offline=True,  # nothing on the velocity path comes from the Hub
    ),
    "velstand": dict(
        task_id="Mjlab-VelStand-Rough-Backlash-MicroDuck",
        experiment="velstand",
        num_envs=2048,
        iterations=3000,  # last curriculum stage (prone spawns 45 %) is at iteration 1400
        run_name="velstand_rb_ws_s42",
        init_checkpoint=WALK_RUN / "model_3999.pt",
        warm_start=True,
        offline=False,  # the two BC teachers download from the Hub on first use
    ),
}
EXPERIMENT_TASK = {v["experiment"]: k for k, v in MICRO_TASKS.items()}
SAVE_INTERVAL, MICRO_SEED = 250, 42

VELSTAND_CFG = MICRO_RL / "src/mjlab_microduck/tasks/microduck_velstand_env_cfg.py"
YAW_REMAP_ON = "ENABLE_ANCHOR_YAW_REMAP = True  #"
YAW_REMAP_OFF = "ENABLE_ANCHOR_YAW_REMAP = False  #"
PROBE_SEED, PROBE_N, PROBE_TOL = 123, 16, 1e-4


def patch_velstand() -> str:
    """ENABLE_ANCHOR_YAW_REMAP True -> False in the vendor velstand cfg (idempotent).

    With it off the env drops the `track_yaw_fine` reward and keeps the velocity recipe's
    turn-in-place bucket (rel 0.15, min frac 0.4), and bc_cfg["anchor_yaw_remap"] stays None.
    Returns "applied" or "already applied"; raises if the line is not exactly as pinned."""
    text = VELSTAND_CFG.read_text()
    if text.count(YAW_REMAP_OFF) == 1 and YAW_REMAP_ON not in text:
        return "already applied"
    if text.count(YAW_REMAP_ON) != 1:
        raise SystemExit(f"{VELSTAND_CFG}: expected one line starting {YAW_REMAP_ON!r}")
    VELSTAND_CFG.write_text(text.replace(YAW_REMAP_ON, YAW_REMAP_OFF))
    return "applied"


def micro_command(args) -> tuple[dict, list[str]]:
    """(extra env vars, argv run from vendor/microduck_rl) for --task."""
    t = MICRO_TASKS[args.task]
    env = {"PYTHONUNBUFFERED": "1", "WANDB_MODE": "disabled"}
    if t["offline"] or args.offline:
        env["HF_HUB_OFFLINE"] = "1"
    if t["warm_start"]:
        env["MICRODUCK_WARM_START"] = "1"
    cmd = ["uv", "run", "train", t["task_id"],
           "--env.scene.num-envs", str(args.num_envs or t["num_envs"]),
           "--agent.max-iterations", str(args.iterations or t["iterations"]),
           "--agent.save-interval", str(args.every or SAVE_INTERVAL),
           "--agent.logger", "tensorboard",
           "--agent.run-name", args.run_name or t["run_name"],
           "--agent.seed", str(MICRO_SEED if args.seed is None else args.seed)]  # fmt: skip
    init = args.init_checkpoint or t["init_checkpoint"]
    if init:
        cmd += ["--init-checkpoint", str(init)]
    return env, cmd


def train_micro(args) -> None:
    env, cmd = micro_command(args)
    shown = " ".join(f"{k}={v}" for k, v in env.items()) + " " + " ".join(cmd)
    print(f"cd {MICRO_RL} && {shown}", flush=True)
    if args.dry_run:
        return
    if args.task == "velstand":
        print(f"patch {VELSTAND_CFG.name}: ENABLE_ANCHOR_YAW_REMAP = False, {patch_velstand()}",
              flush=True)  # fmt: skip
    t0 = time.time()
    subprocess.run(cmd, cwd=MICRO_RL, env={**os.environ, **env}, check=True)
    exp_dir = MICRO_RL / "logs/rsl_rl" / MICRO_TASKS[args.task]["experiment"]
    name = args.run_name or MICRO_TASKS[args.task]["run_name"]
    runs = [d for d in exp_dir.glob(f"*_{name}") if d.stat().st_mtime >= t0 - 60]
    run = max(runs, key=lambda d: d.name)
    print(f"done in {time.time() - t0:.0f} s, run dir {run}; exporting", flush=True)
    export_micro(run, args.task, args.device)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def torch_actor(ckpt: Path):
    """The checkpoint's deterministic actor, rebuilt from its state dict (not via rsl_rl):
    obs -> (obs - mean) / (std + 1e-2) [rsl_rl EmpiricalNormalization] -> Linear/ELU x3 -> Linear
    = the Gaussian's mean."""
    import torch

    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["actor_state_dict"]
    mean, std = sd["obs_normalizer._mean"], sd["obs_normalizer._std"]
    layers = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.")})

    def act(obs):
        with torch.no_grad():
            x = (torch.as_tensor(obs) - mean) / (std + 1e-2)
            for i, li in enumerate(layers):
                x = x @ sd[f"mlp.{li}.weight"].T + sd[f"mlp.{li}.bias"]
                if i < len(layers) - 1:
                    x = torch.nn.functional.elu(x)
        return x.numpy()

    return act, mean.numpy()[0], std.numpy()[0]


def probe_check(ckpt: Path, onnx: Path, out: Path) -> float:
    """Fixed in-distribution probe obs (normalizer mean + std x N(0,1), seed 123): torch actor
    vs the ONNX, saved to `out`; returns max |diff| (asserted below PROBE_TOL)."""
    import numpy as np
    import onnxruntime as ort

    act, mean, std = torch_actor(ckpt)
    z = np.random.default_rng(PROBE_SEED).standard_normal((PROBE_N, mean.size))
    obs = (mean + std * z).astype(np.float32)
    ref = act(obs)
    sess = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    got = np.concatenate([sess.run(None, {name: o[None]})[0] for o in obs])
    diff = float(np.abs(got - ref).max())
    np.savez(out, obs=obs, act=ref, onnx=got, max_abs_diff=diff)
    assert diff < PROBE_TOL, f"{onnx.name}: export differs from the checkpoint by {diff:.2e}"
    return diff


def tb_metrics(run: Path, ckpts: set[int], out: Path) -> int:
    """Every tensorboard scalar of `run`, one row per logged iteration -> out (jsonl)."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ea = EventAccumulator(str(run), size_guidance={"scalars": 0})
    ea.Reload()
    rows: dict[int, dict] = {}
    t0 = None
    # rsl_rl's Train/*/time tags use elapsed seconds as the step, not the iteration: skipped
    # (wall_s below carries the time axis)
    for tag in (t for t in ea.Tags()["scalars"] if not t.endswith("/time")):
        for e in ea.Scalars(tag):
            t0 = e.wall_time if t0 is None else min(t0, e.wall_time)
            row = rows.setdefault(e.step, {"iteration": e.step, "wall": e.wall_time})
            row["wall"] = max(row["wall"], e.wall_time)
            row[tag] = e.value
    with open(out, "w") as f:
        for it in sorted(rows):
            row = rows[it]
            row["wall_s"] = round(row.pop("wall") - t0, 1)
            row["checkpoint"] = it in ckpts
            f.write(json.dumps(row) + "\n")
    return len(rows)


def export_micro(run: Path, task: str | None = None, device: str | None = None) -> None:
    task = task or EXPERIMENT_TASK[run.parent.name]
    task_id = MICRO_TASKS[task]["task_id"]
    run_name = run.name[len("YYYY-MM-DD_HH-MM-SS_") :]  # mjlab: <timestamp>_<run name>
    # our run -> training/<task>/; anything else (smoke, probes) -> training/<run name>/
    out = data_dir("micro") / "training" / (task if run_name == MICRO_TASKS[task]["run_name"]
                                            else run_name)  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    ckpts = sorted((int(re.fullmatch(r"model_(\d+)\.pt", p.name)[1]), p)
                   for p in run.glob("model_*.pt"))  # fmt: skip
    with open(out / "exports.jsonl", "w") as log:
        for it, pt in ckpts:
            onnx = out / f"iter_{it:04d}.onnx"
            t0 = time.time()
            if not onnx.exists():
                cmd = ["uv", "run", "scripts/export.py", task_id, "--checkpoint-file", str(pt),
                       "--onnx-file", str(onnx)]  # fmt: skip
                if device:
                    cmd += ["--device", device]
                subprocess.run(cmd, cwd=MICRO_RL, check=True, stdout=subprocess.DEVNULL)
            diff = probe_check(pt, onnx, out / f"iter_{it:04d}_probe.npz")
            row = {"iteration": it, "checkpoint": str(pt), "checkpoint_sha256": _sha256(pt),
                   "onnx": onnx.name, "onnx_sha256": _sha256(onnx), "probe_max_abs_diff": diff,
                   "export_s": round(time.time() - t0, 1)}  # fmt: skip
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(f"iter {it:5d}  {onnx.name}  probe max|diff| {diff:.2e}", flush=True)
    n = tb_metrics(run, {it for it, _ in ckpts}, out / "metrics.jsonl")
    print(f"{len(ckpts)} checkpoints, {n} metrics rows -> {out}", flush=True)


def main_micro(args) -> None:
    if args.export:
        export_micro(Path(args.export).resolve(), args.task, args.device)
    elif args.task:
        train_micro(args)
    else:
        raise SystemExit("--duck micro needs --task {walk,velstand} or --export <run dir>")


# --- Open Duck Mini v2 (--duck open) ------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--iterations", type=int, default=None, help="open: 1000; micro: per task")
    p.add_argument("--every", type=int, default=None, help="open: 100; micro: 250")
    p.add_argument("--seed", type=int, default=None, help="open: 0; micro: 42")
    micro = p.add_argument_group("--duck micro")
    micro.add_argument("--task", choices=tuple(MICRO_TASKS))
    micro.add_argument("--export", metavar="RUN_DIR", help="export + probe + metrics, no training")
    micro.add_argument("--num-envs", type=int)
    micro.add_argument("--run-name")
    micro.add_argument("--init-checkpoint", help="velstand: default our walk's model_3999.pt")
    micro.add_argument("--offline", action="store_true", help="HF_HUB_OFFLINE=1 (teachers cached)")
    micro.add_argument("--device", help="export device (default cuda:0 if available)")
    micro.add_argument("--dry-run", action="store_true", help="print the train command only")
    args = add_duck_arg(p).parse_args()
    if args.duck == "micro":
        return main_micro(args)
    if args.duck != "open":  # the open adapter needs the rfs env; this runs in the vendor's
        get_duck(args.duck).require("train_progress")
    args.iterations = 1000 if args.iterations is None else args.iterations
    args.every = 100 if args.every is None else args.every
    args.seed = 0 if args.seed is None else args.seed
    OUT = data_dir(args.duck) / "training"
    assert args.iterations % args.every == 0

    sys.path.insert(0, str(PLAYGROUND))
    os.chdir(PLAYGROUND)  # the env loads its reference motion from a relative path
    from brax.training.agents.ppo import networks as ppo_networks
    from brax.training.agents.ppo import train as ppo
    from mujoco_playground import wrapper
    from mujoco_playground.config import locomotion_params
    from playground.common import randomize
    from playground.common.export_onnx import export_onnx
    from playground.open_duck_mini_v2 import joystick

    OUT.mkdir(parents=True, exist_ok=True)
    env = joystick.Joystick(task="flat_terrain")
    eval_env = joystick.Joystick(task="flat_terrain")
    obs_size = int(env.observation_size["state"][0])

    ppo_params = locomotion_params.brax_ppo_config("BerkeleyHumanoidJoystickFlatTerrain")
    train_params = dict(ppo_params)
    net = functools.partial(ppo_networks.make_ppo_networks, **ppo_params.network_factory)
    del train_params["network_factory"]
    per_iter = (train_params["batch_size"] * train_params["unroll_length"]
                * train_params["num_minibatches"])  # fmt: skip
    train_params["num_timesteps"] = args.iterations * per_iter
    train_params["num_evals"] = args.iterations // args.every + 1
    train_params["seed"] = args.seed

    log = open(OUT / "metrics.jsonl", "w")
    t0 = time.time()

    def progress(step: int, metrics: dict) -> None:
        it = round(step / per_iter)
        row = {"iteration": it, "env_steps": int(step), "wall_s": round(time.time() - t0, 1)}
        row.update({k: float(v) for k, v in metrics.items()})
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(f"iter {it:5d}  steps {step:>11,}  wall {row['wall_s']:7.1f} s  "
              f"eval reward {row.get('eval/episode_reward', float('nan')):8.2f}  "
              f"len {row.get('eval/avg_episode_length', float('nan')):6.1f}",
              flush=True)  # fmt: skip

    import jax
    import numpy as np

    probe = np.asarray(jax.random.normal(jax.random.PRNGKey(123), (16, obs_size)))

    def save(step, make_policy, params) -> None:
        it = round(step / per_iter)
        export_onnx(params, env.action_size, ppo_params, obs_size,
                    output_path=str(OUT / f"iter_{it:04d}.onnx"))  # fmt: skip
        # what the JAX policy itself outputs on fixed probe inputs, to check the export
        policy = make_policy(params, deterministic=True)
        act, _ = policy({"state": probe}, jax.random.PRNGKey(0))
        np.savez(OUT / f"iter_{it:04d}_probe.npz", obs=probe, act=np.asarray(act))

    print(f"obs {obs_size}, actions {env.action_size}, {args.iterations} iterations x "
          f"{per_iter:,} steps, checkpoint every {args.every}", flush=True)  # fmt: skip
    ppo.train(environment=env, eval_env=eval_env, wrap_env_fn=wrapper.wrap_for_brax_training,
              network_factory=net, randomization_fn=randomize.domain_randomize,
              progress_fn=progress, policy_params_fn=save, **train_params)  # fmt: skip
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
