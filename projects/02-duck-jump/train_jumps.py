"""Train 02's Microduck jumps with microduck_rl's own trainer, keeping a checkpoint every N PPO
iterations (from iteration 0 to the end); each checkpoint gets a deployable ONNX export, a probe
check (export vs the checkpoint's actor rebuilt in torch on fixed inputs) and a metrics row.

Runs in microduck_rl's venv (it needs torch, onnxruntime and tensorboard; our task package
rfs_duck_tasks is installed there editable), never through `uv run`, whose sync could drop that
editable install:

  P=projects/01-duck-brain/vendor/microduck_rl/.venv/bin/python
  $P projects/02-duck-jump/train_jumps.py --task jump_high --dry-run   # print the unit + command
  $P projects/02-duck-jump/train_jumps.py --task jump_high --launch    # systemd unit, returns
  $P projects/02-duck-jump/train_jumps.py --task jump_high --foreground  # train, then export
  $P projects/02-duck-jump/train_jumps.py --export <run dir | run name> [--task jump_high]

--launch starts a transient systemd user unit (MemoryMax 14G, so an OOM or a crash of the
calling session cannot take the run down) that runs --foreground and logs to
data/training/<run name>.log. --foreground trains, then exports the run whatever the exit code.

--export: for every model_<it>.pt of the run, data/training/<task>/iter_<it>.onnx (or
training/<run name>/ for a run not named as in TASKS, e.g. a smoke test) via microduck_rl's
scripts/export.py (obs [1,61] -> actions [1,14], normaliser baked in, provenance metadata),
iter_<it>_probe.npz (fixed obs, torch actor output, ONNX output; asserted equal to 1e-4),
exports.jsonl (one row per checkpoint, with the ONNX shapes) and metrics.jsonl (every
tensorboard scalar, one row per logged iteration). Idempotent: existing exports are re-probed.

Same scheme as 01's train_progress.py (whose helpers live outside 01's installed modules and
import `ducks`, which this venv does not have), reimplemented thinly here.
"""

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MICRO_RL = HERE.parent / "01-duck-brain/vendor/microduck_rl"
PY, TRAIN = MICRO_RL / ".venv/bin/python", MICRO_RL / ".venv/bin/train"
DATA = HERE / "data/training"
VELSTAND_RUN = MICRO_RL / "logs/rsl_rl/velstand/2026-11-20_14-09-35_velstand_rb_ws_s42"

_JUMP_HIGH_V2 = dict(
    experiment="rfs_jump_high",
    num_envs=4096,
    iterations=2000,
    every=200,
    init_checkpoint=VELSTAND_RUN / "model_2999.pt",
    warm_start=True,
)
# phase 2b, one foot. Stage A warm-starts from VelStand; stage B from the best JumpHigh v2
# checkpoint at the same current limit (same 61/76 layout).
_JH_RUNS = MICRO_RL / "logs/rsl_rl/rfs_jump_high"
# 1.0 A: iteration 1600 of the v2 run, the highest checkpoint that lands upright in eval_jumps
# (64/64 survived, COM +3.71 cm, end tilt 3 deg; 1999: +4.25 cm but end tilt 28 deg)
JUMP_HIGH_BEST_1A0 = _JH_RUNS / "2026-11-20_23-20-42_jump_high_v2_1a0_s42/model_1600.pt"
# 1.75 A: iteration 600 of the v2 run, the highest checkpoint that lands upright in eval_jumps
# (64/64 survived, COM +5.13 cm, end tilt 3 deg; from 800 on, end tilt 20-24 deg)
JUMP_HIGH_BEST_1A75 = _JH_RUNS / "2026-11-21_00-53-52_jump_high_v2_1a75_s42/model_600.pt"
_ONEFOOT_STAND = dict(
    experiment="rfs_onefoot_stand",
    num_envs=4096,
    iterations=1000,
    every=100,  # 11 checkpoints: 0, 100, ..., 900, 999
    init_checkpoint=VELSTAND_RUN / "model_2999.pt",
    warm_start=True,
)
_JUMP_ONEFOOT = dict(
    experiment="rfs_jump_onefoot",
    num_envs=4096,
    iterations=1500,
    every=150,  # 11 checkpoints: 0, 150, ..., 1350, 1499
    warm_start=True,
)
_JO_RUNS = MICRO_RL / "logs/rsl_rl/rfs_jump_onefoot"
JUMP_ONEFOOT_V1_1A0 = _JO_RUNS / "2026-11-21_02-46-35_jump_onefoot_1a0_s42/model_1499.pt"
JUMP_ONEFOOT_V1_1A75 = _JO_RUNS / "2026-11-21_04-10-58_jump_onefoot_1a75_s42/model_1499.pt"
# phase 2c, gap jump: warm start from the best JumpHigh v2 checkpoint at the same current limit
# (same 61/76 layout), the same checkpoints as the one-foot jump.
JUMP_GAP_INIT_1A0 = JUMP_HIGH_BEST_1A0
JUMP_GAP_INIT_1A75 = JUMP_HIGH_BEST_1A75
_JUMP_GAP = dict(
    experiment="rfs_jump_gap",
    num_envs=4096,
    iterations=2000,
    every=200,  # 11 checkpoints: 0, 200, ..., 1800, 1999
    warm_start=True,
)
TASKS = {
    # later: onefoot_stand, jump_onefoot (warm start from jump_high), jump_gap
    # reward v2 (COM frontier, clawback on a fall, frontier closes 1 s before the timeout)
    "jump_high_1a0": dict(
        _JUMP_HIGH_V2,
        task_id="Rfs-JumpHigh-Flat-Backlash-MicroDuck",
        unit="duck-jump-high-1a0",
        run_name="jump_high_v2_1a0_s42",
    ),
    "jump_high_1a75": dict(
        _JUMP_HIGH_V2,
        task_id="Rfs-JumpHigh-Flat-Backlash-1A75-MicroDuck",
        unit="duck-jump-high-1a75",
        run_name="jump_high_v2_1a75_s42",
    ),
    # reward v1 (trunk frontier, no clawback): the record of 2026-11-20 21:23, data/training/
    # jump_high/. Its task id now builds v2, so re-running this entry does not reproduce v1.
    "jump_high": dict(
        task_id="Rfs-JumpHigh-Flat-Backlash-MicroDuck",
        experiment="rfs_jump_high",
        unit="duck-jump-high",
        num_envs=4096,  # 2.2 s/it, 7.3 GB peak (data/training/RUN.md scale probe)
        iterations=2000,  # 2x AGENTS.md budget for a simple trick (1000 at 4096); see RUN.md
        every=200,  # 11 checkpoints: 0, 200, ..., 1800, 1999
        run_name="jump_high_ws_s42",
        init_checkpoint=VELSTAND_RUN / "model_2999.pt",
        warm_start=True,
    ),
    # phase 2b: stage A, stand on the commanded foot (rfs_duck_tasks/tasks/onefoot_env_cfg.py)
    "onefoot_stand_1a0": dict(
        _ONEFOOT_STAND,
        task_id="Rfs-OneFoot-Stand-Backlash-MicroDuck",
        unit="duck-onefoot-stand-1a0",
        run_name="onefoot_stand_1a0_s42",
    ),
    "onefoot_stand_1a75": dict(
        _ONEFOOT_STAND,
        task_id="Rfs-OneFoot-Stand-Backlash-1A75-MicroDuck",
        unit="duck-onefoot-stand-1a75",
        run_name="onefoot_stand_1a75_s42",
    ),
    # phase 2b: stage B, jump and land on the commanded foot
    "jump_onefoot_1a0": dict(
        _JUMP_ONEFOOT,
        task_id="Rfs-JumpOneFoot-Backlash-MicroDuck",
        unit="duck-jump-onefoot-1a0",
        run_name="jump_onefoot_1a0_s42",
        init_checkpoint=JUMP_HIGH_BEST_1A0,
    ),
    "jump_onefoot_1a75": dict(
        _JUMP_ONEFOOT,
        task_id="Rfs-JumpOneFoot-Backlash-1A75-MicroDuck",
        unit="duck-jump-onefoot-1a75",
        run_name="jump_onefoot_1a75_s42",
        init_checkpoint=JUMP_HIGH_BEST_1A75,
    ),
    # stage B v2 (height pay capped at 3 cm, onefoot_env_cfg.HEIGHT_CAP): continues from v1's
    # last checkpoint at the same current, which already lands and briefly holds one foot
    "jump_onefoot_v2_1a0": dict(
        _JUMP_ONEFOOT,
        iterations=1000,
        every=100,
        task_id="Rfs-JumpOneFoot-Backlash-MicroDuck",
        unit="duck-jump-onefoot-v2-1a0",
        run_name="jump_onefoot_v2_1a0_s42",
        init_checkpoint=JUMP_ONEFOOT_V1_1A0,
    ),
    "jump_onefoot_v2_1a75": dict(
        _JUMP_ONEFOOT,
        iterations=1000,
        every=100,
        task_id="Rfs-JumpOneFoot-Backlash-1A75-MicroDuck",
        unit="duck-jump-onefoot-v2-1a75",
        run_name="jump_onefoot_v2_1a75_s42",
        init_checkpoint=JUMP_ONEFOOT_V1_1A75,
    ),
    # phase 2c: gap jump (rfs_duck_tasks/tasks/jump_gap_env_cfg.py), warm start from JumpHigh v2
    "jump_gap_1a0": dict(
        _JUMP_GAP,
        task_id="Rfs-JumpGap-Backlash-MicroDuck",
        unit="duck-jump-gap-1a0",
        run_name="jump_gap_1a0_s42",
        init_checkpoint=JUMP_GAP_INIT_1A0,
    ),
    # run 2026-11-21 with --iterations 600 --every 100: the 1.0 A run peaked at iteration 400
    # and collapsed after ~1000 (falls in place at every gap >= 5 cm; raw actions |a| ~ 1600)
    "jump_gap_1a75": dict(
        _JUMP_GAP,
        task_id="Rfs-JumpGap-Backlash-1A75-MicroDuck",
        unit="duck-jump-gap-1a75",
        run_name="jump_gap_1a75_s42",
        init_checkpoint=JUMP_GAP_INIT_1A75,
    ),
}
EXPERIMENT_TASK = {v["experiment"]: k for k, v in TASKS.items()}
SEED = 42
PROBE_SEED, PROBE_N, PROBE_TOL = 123, 16, 1e-4
SCRIPT = Path(__file__).resolve()  # what --launch runs with --foreground


def configure(tasks: dict, data: Path, script: Path) -> None:
    """Reuse this trainer for another project's tasks (03's train_sprint.py): its task table,
    its data/training folder, and the script --launch re-runs. 02's own defaults are above."""
    global TASKS, EXPERIMENT_TASK, DATA, SCRIPT
    TASKS, DATA, SCRIPT = tasks, Path(data), Path(script).resolve()
    EXPERIMENT_TASK = {v["experiment"]: k for k, v in TASKS.items()}


def train_command(args) -> tuple[dict, list[str]]:
    t = TASKS[args.task]
    env = {"PYTHONUNBUFFERED": "1", "WANDB_MODE": "disabled", "HF_HUB_OFFLINE": "1"}
    if t["warm_start"]:
        env["MICRODUCK_WARM_START"] = "1"
    cmd = [str(TRAIN), t["task_id"],
           "--env.scene.num-envs", str(args.num_envs or t["num_envs"]),
           "--agent.max-iterations", str(args.iterations or t["iterations"]),
           "--agent.save-interval", str(args.every or t["every"]),
           "--agent.logger", "tensorboard",
           "--agent.run-name", run_name(args),
           "--agent.seed", str(SEED if args.seed is None else args.seed)]  # fmt: skip
    if t["init_checkpoint"]:
        cmd += ["--init-checkpoint", str(t["init_checkpoint"])]
    return env, cmd


def run_name(args) -> str:
    return args.run_name or TASKS[args.task]["run_name"]


def launch(args) -> None:
    """systemd user unit running this script with --foreground."""
    t = TASKS[args.task]
    name = run_name(args)
    unit = args.unit or (t["unit"] if name == t["run_name"] else f"{t['unit']}-{name}")
    log = DATA / f"{name}.log"
    inner = [str(PY), str(SCRIPT), "--task", args.task, "--foreground"]
    for flag in ("num_envs", "iterations", "every", "seed", "run_name"):
        if getattr(args, flag) is not None:
            inner += [f"--{flag.replace('_', '-')}", str(getattr(args, flag))]
    shell = f"{shlex.join(inner)} > {shlex.quote(str(log))} 2>&1"
    cmd = ["systemd-run", "--user", f"--unit={unit}", "--collect", "--property=MemoryMax=14G",
           f"--working-directory={MICRO_RL}", f"--setenv=PATH={os.environ['PATH']}",
           f"--setenv=HOME={os.environ['HOME']}", "--setenv=PYTHONUNBUFFERED=1",
           "--setenv=WANDB_MODE=disabled", "/bin/bash", "-c", shell]  # fmt: skip
    print(shlex.join(cmd), flush=True)
    if not args.dry_run:
        DATA.mkdir(parents=True, exist_ok=True)
        subprocess.run(cmd, check=True)
        print(f"unit {unit}; log {log}; journalctl --user -u {unit}", flush=True)


def foreground(args) -> None:
    env, cmd = train_command(args)
    print(f"cd {MICRO_RL} && " + " ".join(f"{k}={v}" for k, v in env.items()) + " "
          + shlex.join(cmd), flush=True)  # fmt: skip
    if args.dry_run:
        return
    t0 = time.time()
    rc = subprocess.run(cmd, cwd=MICRO_RL, env={**os.environ, **env}).returncode
    print(f"train exit {rc} after {time.time() - t0:.0f} s; exporting", flush=True)
    run = find_run(TASKS[args.task]["experiment"], run_name(args), since=t0 - 60)
    export_run(run, args.task, args.device)
    sys.exit(rc)


def find_run(experiment: str, name: str, since: float = 0.0) -> Path:
    runs = [d for d in (MICRO_RL / "logs/rsl_rl" / experiment).glob(f"*_{name}")
            if d.is_dir() and d.stat().st_mtime >= since]  # fmt: skip
    if not runs:
        raise SystemExit(f"no run dir logs/rsl_rl/{experiment}/*_{name}")
    return max(runs, key=lambda d: d.name)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def torch_actor(ckpt: Path):
    """The checkpoint's deterministic actor rebuilt from its state dict (not via rsl_rl):
    (obs - mean) / (std + 1e-2) [rsl_rl EmpiricalNormalization] -> Linear/ELU x3 -> Linear."""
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


def probe_check(ckpt: Path, onnx: Path, out: Path) -> dict:
    """Fixed in-distribution obs (normaliser mean + std x N(0,1), seed 123): torch actor vs the
    ONNX -> `out`. Returns max |diff| (asserted < PROBE_TOL) and the ONNX io shapes."""
    import numpy as np
    import onnxruntime as ort

    act, mean, std = torch_actor(ckpt)
    z = np.random.default_rng(PROBE_SEED).standard_normal((PROBE_N, mean.size))
    obs = (mean + std * z).astype(np.float32)
    ref = act(obs)
    sess = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    inp, outp = sess.get_inputs()[0], sess.get_outputs()[0]
    got = np.concatenate([sess.run(None, {inp.name: o[None]})[0] for o in obs])
    diff = float(np.abs(got - ref).max())
    np.savez(out, obs=obs, act=ref, onnx=got, max_abs_diff=diff)
    # float32 rounding grows with the action size: the gap run's raw actions reached |a| ~ 1600
    # on the probe obs by iteration 1000 (diff 1.2e-4, i.e. 1.4e-7 relative), so the tolerance
    # scales with max |a| above 1
    tol = PROBE_TOL * max(1.0, float(np.abs(ref).max()))
    msg = f"{onnx.name}: export differs from the checkpoint by {diff:.2e} (tol {tol:.1e})"
    assert diff < tol, msg
    assert list(inp.shape) == [1, 61] and list(outp.shape) == [1, 14], (inp.shape, outp.shape)
    return {"probe_max_abs_diff": diff, "onnx_in": list(inp.shape), "onnx_out": list(outp.shape)}


def tb_metrics(run: Path, ckpts: set[int], out: Path) -> int:
    """Every tensorboard scalar of `run`, one row per logged iteration -> out (jsonl)."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ea = EventAccumulator(str(run), size_guidance={"scalars": 0})
    ea.Reload()
    rows: dict[int, dict] = {}
    t0 = None
    # rsl_rl's Train/*/time tags use elapsed seconds as the step: skipped (wall_s has time)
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


def export_run(run: Path, task: str | None = None, device: str | None = None) -> Path:
    task = task or EXPERIMENT_TASK[run.parent.name]
    t = TASKS[task]
    name = run.name[len("YYYY-MM-DD_HH-MM-SS_") :]  # mjlab: <timestamp>_<run name>
    out = DATA / (task if name == t["run_name"] else name)
    out.mkdir(parents=True, exist_ok=True)
    ckpts = sorted((int(re.fullmatch(r"model_(\d+)\.pt", p.name)[1]), p)
                   for p in run.glob("model_*.pt"))  # fmt: skip
    with open(out / "exports.jsonl", "w") as log:
        for it, pt in ckpts:
            onnx = out / f"iter_{it:04d}.onnx"
            t0 = time.time()
            if not onnx.exists():
                cmd = [str(PY), "scripts/export.py", t["task_id"], "--checkpoint-file", str(pt),
                       "--onnx-file", str(onnx), "--num-envs", "1"]  # fmt: skip
                if device:
                    cmd += ["--device", device]
                subprocess.run(cmd, cwd=MICRO_RL, check=True, stdout=subprocess.DEVNULL)
            row = {"iteration": it, "checkpoint": str(pt), "checkpoint_sha256": _sha256(pt),
                   "onnx": onnx.name, "onnx_sha256": _sha256(onnx),
                   **probe_check(pt, onnx, out / f"iter_{it:04d}_probe.npz"),
                   "export_s": round(time.time() - t0, 1)}  # fmt: skip
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(f"iter {it:5d}  {onnx.name}  probe max|diff| {row['probe_max_abs_diff']:.2e}"
                  f"  {row['onnx_in']} -> {row['onnx_out']}", flush=True)  # fmt: skip
    n = tb_metrics(run, {it for it, _ in ckpts}, out / "metrics.jsonl")
    print(f"{len(ckpts)} checkpoints, {n} metrics rows -> {out}", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--task", choices=tuple(TASKS))
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--launch", action="store_true", help="start the systemd unit")
    mode.add_argument("--foreground", action="store_true", help="train here, then export")
    mode.add_argument("--export", metavar="RUN", help="run dir or run name: export + probe")
    p.add_argument("--num-envs", type=int)
    p.add_argument("--iterations", type=int)
    p.add_argument("--every", type=int, help="checkpoint (save) interval, iterations")
    p.add_argument("--seed", type=int)
    p.add_argument("--run-name")
    p.add_argument("--unit", help="systemd unit name (default per task)")
    p.add_argument("--device", help="export device (default cuda:0 if available)")
    p.add_argument("--dry-run", action="store_true", help="print the commands only")
    args = p.parse_args()
    if args.export:
        run = Path(args.export)
        if not run.is_dir():
            if not args.task:
                raise SystemExit("--export <run name> needs --task")
            run = find_run(TASKS[args.task]["experiment"], args.export)
        export_run(run.resolve(), args.task, args.device)
    elif not args.task:
        raise SystemExit("--launch/--foreground need --task")
    elif args.launch:
        launch(args)
    else:
        foreground(args)


if __name__ == "__main__":
    main()
