"""Train the race tasks with mjlab's trainer (rsl_rl PPO), keeping a checkpoint every N iterations
from iteration 0 to the end; each gets an ONNX export, a probe check and a metrics row (the
scheme of 02's train_jumps.py, written for these tasks' obs/action sizes).

Runs in microduck_rl's venv (mjlab, torch, onnx, onnxruntime, tensorboard; rfs_office_tasks is
installed there editable), never through `uv run` (its sync could drop that install):

  cd projects/91-desk-derby; P=../01-duck-brain/vendor/microduck_rl/.venv/bin/python
  $P -m experiments.race.train_race --racer laptop --launch --dry-run   # print the unit
  $P -m experiments.race.train_race --racer laptop --launch             # systemd unit
  $P -m experiments.race.train_race --racer laptop --pilot --launch     # 200 iterations
  $P -m experiments.race.train_race --export <run dir> [--racer laptop]

--launch starts a transient systemd user unit (MemoryMax 14G) that runs --foreground and logs to
data/training/<run name>.log. --foreground trains (cwd data/, so mjlab writes
data/logs/rsl_rl/<experiment>/<timestamp>_<run name>/), then exports whatever the exit code.

--export: for every model_<it>.pt of the run, data/training/<run name>/iter_<it>.onnx (obs
[1, n_obs] -> actions [1, n_act], the observation normaliser baked in), iter_<it>_probe.npz
(fixed obs: the checkpoint's actor in torch vs the ONNX, asserted equal), exports.jsonl and
metrics.jsonl (every tensorboard scalar, one row per iteration, with env steps).
"""

from __future__ import annotations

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

from ..core.paths import DATA, HERE

PY = HERE.parent / "01-duck-brain/vendor/microduck_rl/.venv/bin/python"
LOGS = DATA / "logs" / "rsl_rl"
TRAINING = DATA / "training"
RACERS = {  # racer -> task id
    "laptop": "Rfs-Race-Laptop",
    "office_chair": "Rfs-Race-OfficeChair",
    "stapler": "Rfs-Race-Stapler",
    "filing_cabinet": "Rfs-Race-FilingCabinet",
    "cardboard_box": "Rfs-Race-CardboardBox",
}
NUM_ENVS = 4096
STEPS_PER_ENV = 24  # rsl_rl rollout length (race_env_cfg.make_rl_cfg)
FULL = dict(iterations=1500, every=100)  # 16 checkpoints: 0, 100, ..., 1400, 1499
PILOT = dict(iterations=200, every=50)  # 5 checkpoints: 0, 50, 100, 150, 199
SEED = 42
PROBE_SEED, PROBE_N, PROBE_TOL = 123, 16, 1e-4


def experiment(racer: str) -> str:
    return f"rfs_race_{racer}"


def default_run_name(racer: str, pilot: bool, seed: int) -> str:
    return f"race_{racer}_{'pilot' if pilot else 'full'}_s{seed}"


def train_command(a) -> list[str]:
    return [str(PY), "-m", "mjlab.scripts.train", RACERS[a.racer],
            "--env.scene.num-envs", str(a.num_envs),
            "--agent.max-iterations", str(a.iterations),
            "--agent.save-interval", str(a.every),
            "--agent.logger", "tensorboard",
            "--agent.run-name", a.run_name,
            "--agent.seed", str(a.seed)]  # fmt: skip


def launch(a) -> None:
    unit = f"desk-{a.run_name.replace('_', '-')}"
    log = TRAINING / f"{a.run_name}.log"
    inner = [str(PY), "-m", "experiments.race.train_race", "--racer", a.racer, "--foreground",
             "--num-envs", str(a.num_envs), "--iterations", str(a.iterations),
             "--every", str(a.every), "--seed", str(a.seed), "--run-name", a.run_name]  # fmt: skip
    shell = f"{shlex.join(inner)} > {shlex.quote(str(log))} 2>&1"
    cmd = ["systemd-run", "--user", f"--unit={unit}", "--collect", "--property=MemoryMax=14G",
           f"--working-directory={HERE}", f"--setenv=PATH={os.environ['PATH']}",
           f"--setenv=HOME={os.environ['HOME']}", "--setenv=PYTHONUNBUFFERED=1",
           "--setenv=WANDB_MODE=disabled", "/bin/bash", "-c", shell]  # fmt: skip
    print(shlex.join(cmd), flush=True)
    if not a.dry_run:
        TRAINING.mkdir(parents=True, exist_ok=True)
        subprocess.run(cmd, check=True)
        print(f"unit {unit}; log {log}; journalctl --user -u {unit}", flush=True)


def foreground(a) -> None:
    cmd = train_command(a)
    print(f"cd {DATA} && " + shlex.join(cmd), flush=True)
    if a.dry_run:
        return
    DATA.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "WANDB_MODE": "disabled"}
    rc = subprocess.run(cmd, cwd=DATA, env=env).returncode
    print(f"train exit {rc} after {time.time() - t0:.0f} s; exporting", flush=True)
    export_run(find_run(a.racer, a.run_name, since=t0 - 60), a.racer)
    sys.exit(rc)


def find_run(racer: str, name: str, since: float = 0.0) -> Path:
    runs = [d for d in (LOGS / experiment(racer)).glob(f"*_{name}")
            if d.is_dir() and d.stat().st_mtime >= since]  # fmt: skip
    if not runs:
        raise SystemExit(f"no run dir {LOGS / experiment(racer)}/*_{name}")
    return max(runs, key=lambda d: d.name)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def actor_module(ckpt: Path):
    """The checkpoint's deterministic actor as a torch module: (obs - mean) / (std + 1e-2)
    [rsl_rl EmpiricalNormalization] -> Linear/ELU ... -> Linear (the Gaussian's mean)."""
    import torch

    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["actor_state_dict"]
    layers = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.")})

    class Actor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mean", sd["obs_normalizer._mean"].reshape(1, -1).clone())
            self.register_buffer("std", sd["obs_normalizer._std"].reshape(1, -1).clone())
            mods = []
            for i, li in enumerate(layers):
                w = sd[f"mlp.{li}.weight"]
                lin = torch.nn.Linear(w.shape[1], w.shape[0])
                lin.weight.data.copy_(w)
                lin.bias.data.copy_(sd[f"mlp.{li}.bias"])
                mods.append(lin)
                if i < len(layers) - 1:
                    mods.append(torch.nn.ELU())
            self.mlp = torch.nn.Sequential(*mods)

        def forward(self, obs):
            return self.mlp((obs - self.mean) / (self.std + 1e-2))

    return Actor().eval()


def export_onnx(ckpt: Path, onnx: Path) -> tuple[int, int]:
    import torch

    actor = actor_module(ckpt)
    n_obs = actor.mean.shape[1]
    torch.onnx.export(actor, torch.zeros(1, n_obs), str(onnx), input_names=["obs"],
                      output_names=["actions"], opset_version=18, dynamo=False)  # fmt: skip
    return n_obs, actor.mlp[-1].out_features


def probe_check(ckpt: Path, onnx: Path, out: Path, n_obs: int, n_act: int) -> dict:
    """Fixed in-distribution obs (normaliser mean + std x N(0,1), seed 123): torch actor vs
    the ONNX -> `out`. Returns max |diff| (asserted < PROBE_TOL x max(1, max |a|))."""
    import numpy as np
    import onnxruntime as ort
    import torch

    actor = actor_module(ckpt)
    mean, std = actor.mean.numpy()[0], actor.std.numpy()[0]
    z = np.random.default_rng(PROBE_SEED).standard_normal((PROBE_N, mean.size))
    obs = (mean + std * z).astype(np.float32)
    with torch.no_grad():
        ref = actor(torch.as_tensor(obs)).numpy()
    sess = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    inp, outp = sess.get_inputs()[0], sess.get_outputs()[0]
    got = np.concatenate([sess.run(None, {inp.name: o[None]})[0] for o in obs])
    diff = float(np.abs(got - ref).max())
    np.savez(out, obs=obs, act=ref, onnx=got, max_abs_diff=diff)
    tol = PROBE_TOL * max(1.0, float(np.abs(ref).max()))
    assert diff < tol, f"{onnx.name}: export differs from the checkpoint by {diff:.2e}"
    assert list(inp.shape) == [1, n_obs] and list(outp.shape) == [1, n_act]
    return {"probe_max_abs_diff": diff, "onnx_in": list(inp.shape), "onnx_out": list(outp.shape)}


def tb_metrics(run: Path, ckpts: set[int], out: Path, num_envs: int) -> int:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ea = EventAccumulator(str(run), size_guidance={"scalars": 0})
    ea.Reload()
    rows: dict[int, dict] = {}
    t0 = None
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
            row["env_steps"] = (it + 1) * STEPS_PER_ENV * num_envs
            row["checkpoint"] = it in ckpts
            f.write(json.dumps(row) + "\n")
    return len(rows)


def export_run(run: Path, racer: str | None = None) -> Path:
    racer = racer or run.parent.name.removeprefix("rfs_race_")
    name = run.name[len("YYYY-MM-DD_HH-MM-SS_") :]
    out = TRAINING / name
    out.mkdir(parents=True, exist_ok=True)
    params = run / "params" / "env.yaml"
    num_envs = NUM_ENVS
    if params.exists():
        m = re.search(r"num_envs: (\d+)", params.read_text())
        num_envs = int(m[1]) if m else NUM_ENVS
    ckpts = sorted((int(re.fullmatch(r"model_(\d+)\.pt", p.name)[1]), p)
                   for p in run.glob("model_*.pt"))  # fmt: skip
    with open(out / "exports.jsonl", "w") as log:
        for it, pt in ckpts:
            onnx = out / f"iter_{it:04d}.onnx"
            n_obs, n_act = export_onnx(pt, onnx)
            row = {
                "racer": racer,
                "task_id": RACERS[racer],
                "iteration": it,
                "env_steps": (it + 1) * STEPS_PER_ENV * num_envs,
                "checkpoint": str(pt),
                "checkpoint_sha256": _sha256(pt),
                "onnx": onnx.name,
                "onnx_sha256": _sha256(onnx),
                **probe_check(pt, onnx, out / f"iter_{it:04d}_probe.npz", n_obs, n_act),
            }
            log.write(json.dumps(row) + "\n")
            print(f"iter {it:5d}  {onnx.name}  probe {row['probe_max_abs_diff']:.2e}  "
                  f"{row['onnx_in']} -> {row['onnx_out']}", flush=True)  # fmt: skip
    n = tb_metrics(run, {it for it, _ in ckpts}, out / "metrics.jsonl", num_envs)
    (out / "run.json").write_text(json.dumps({"racer": racer, "run": str(run),
                                              "num_envs": num_envs}) + "\n")  # fmt: skip
    print(f"{len(ckpts)} checkpoints, {n} metrics rows -> {out}", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--racer", choices=tuple(RACERS))
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--launch", action="store_true")
    mode.add_argument("--foreground", action="store_true")
    mode.add_argument("--export", metavar="RUN_DIR")
    p.add_argument("--pilot", action="store_true", help="200 iterations, a checkpoint every 50")
    p.add_argument("--num-envs", type=int, default=NUM_ENVS)
    p.add_argument("--iterations", type=int)
    p.add_argument("--every", type=int)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--run-name")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.export:
        export_run(Path(a.export).resolve(), a.racer)
        return
    if not a.racer:
        raise SystemExit("--launch/--foreground need --racer")
    plan = PILOT if a.pilot else FULL
    a.iterations = a.iterations or plan["iterations"]
    a.every = a.every or plan["every"]
    a.run_name = a.run_name or default_run_name(a.racer, a.pilot, a.seed)
    launch(a) if a.launch else foreground(a)


if __name__ == "__main__":
    main()
