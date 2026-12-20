"""Train 11's policy, keeping a checkpoint every N iterations from the first to the last. Each gets
an ONNX export, a probe (does the export give the same answers as the network it came from?) and
every metric of the run is written out, one row per iteration.

From projects/11-dog-balance/trainer, in this folder's own environment (``uv sync`` once):
    .venv/bin/python -m rfs_dog_tasks.run --launch first          a capped systemd unit, returns
    .venv/bin/python -m rfs_dog_tasks.run --here first            the same, in this shell
    .venv/bin/python -m rfs_dog_tasks.run --export <run folder>   export again
Output: ../data/training/<name>/{iter_NNNN.onnx, iter_NNNN_probe.npz, exports.jsonl, metrics.jsonl}
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "data/training"
TASK = "Rfs-Balance-Mini2SW"


def train(name, envs: int, iterations: int, every: int, seed: int, start, entropy) -> Path:
    """``start``: a checkpoint to go on from, at the difficulty a trained policy can take."""
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from mjlab.utils.torch import configure_torch_backends

    import rfs_dog_tasks  # noqa: F401  (registers the task)

    from .balance import POSE

    configure_torch_backends()
    env_cfg, rl = load_env_cfg(TASK), load_rl_cfg(TASK)
    env_cfg.scene.num_envs, env_cfg.seed = envs, seed
    rl.seed, rl.max_iterations, rl.save_interval, rl.run_name = seed, iterations, every, name
    if entropy is not None:
        rl.algorithm.entropy_coef = entropy
    if start:
        env_cfg.actions["trouble"].start_level = 0.7
    run = OUT / name / "run"
    if run.exists():
        raise SystemExit(f"{run} exists: pick another name")
    run.mkdir(parents=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device))
    runner = MjlabOnPolicyRunner(env, _as_dict(rl), str(run), device)
    if start:
        runner.load(str(start), map_location=device)
    (run.parent / "run.json").write_text(json.dumps({
        "envs": envs, "iterations": iterations, "every": every, "seed": seed,
        "start": str(start) if start else None, "entropy": rl.algorithm.entropy_coef,
        "noise": rl.actor.distribution_cfg["init_std"], "pose": [float(x) for x in POSE],
        "rewards": {k: v.weight for k, v in env_cfg.rewards.items()},
        "knee_margin": env_cfg.rewards["low_knees"].params["margin"],
        "soft_share": env_cfg.events["ground"].params["soft_share"],
    }, indent=1) + "\n")  # fmt: skip
    runner.learn(num_learning_iterations=iterations, init_at_random_ep_len=False)
    env.close()
    return run


def _as_dict(rl) -> dict:
    from dataclasses import asdict

    return asdict(rl)


class Actor:
    """The trained network rebuilt from a checkpoint's numbers alone, to check the export."""

    def __init__(self, checkpoint: Path):
        import torch

        s = torch.load(checkpoint, map_location="cpu", weights_only=False)["actor_state_dict"]
        self.mean, self.std = s["obs_normalizer._mean"], s["obs_normalizer._std"]
        names = sorted({k.rsplit(".", 1)[0] for k in s if k.startswith("mlp.")},
                       key=lambda k: int(k.split(".")[1]))  # fmt: skip
        self.layers = [(s[f"{k}.weight"], s[f"{k}.bias"]) for k in names]

    def __call__(self, x):
        import torch

        x = (x - self.mean) / (self.std + 1e-2)
        for i, (w, b) in enumerate(self.layers):
            x = x @ w.T + b
            if i < len(self.layers) - 1:
                x = torch.nn.functional.elu(x)
        return x


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def to_onnx(actor: Actor, path: Path) -> None:
    """The network, with what an answer of zero means (pose) and how far one unit goes (scale)."""
    import onnx
    import torch

    from .balance import ACTION_SCALE, POSE

    class Net(torch.nn.Module):
        def forward(self, readings):
            return actor(readings)

    torch.onnx.export(
        Net(), torch.zeros(1, actor.layers[0][0].shape[1]), str(path), opset_version=18,
        input_names=["obs"], output_names=["actions"], dynamo=False,
    )  # fmt: skip
    model = onnx.load(path)
    about = {"pose": json.dumps([float(x) for x in POSE]), "action_scale": str(ACTION_SCALE)}
    onnx.helper.set_model_props(model, about)
    onnx.save(model, path)


def export(run: Path) -> None:
    import numpy as np
    import onnxruntime as ort
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

    import rfs_dog_tasks  # noqa: F401

    out = run.parent
    # mjlab's own network, to probe against: the rebuilt one must agree with it
    cfg = load_env_cfg(TASK)
    cfg.scene.num_envs = 16
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device))
    runner = MjlabOnPolicyRunner(env, _as_dict(load_rl_cfg(TASK)), None, device)
    obs, _ = env.reset()
    for _ in range(20):  # real readings, not random numbers
        obs, *_ = env.step(0.5 * torch.randn(16, env.num_actions, device=device))
    x = obs["actor"].detach().cpu().float()
    rows = []
    points = sorted(run.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    for pt in points:
        it = int(re.fullmatch(r"model_(\d+)", pt.stem)[1])
        onnx = out / f"iter_{it:04d}.onnx"
        to_onnx(Actor(pt), onnx)
        runner.load(str(pt), map_location=device)
        with torch.no_grad():
            # on the CPU: the GPU's fast matrix products round to 1e-3, which would hide a mistake
            want = runner.get_inference_policy(device="cpu")(obs.to("cpu")).numpy()
        session = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
        got = np.concatenate([session.run(None, {"obs": r[None]})[0] for r in x.numpy()])
        off = float(np.abs(got - want).max())
        assert off < 1e-4, f"{onnx.name} is off by {off}"
        np.savez(out / f"iter_{it:04d}_probe.npz", obs=x.numpy(), actions=want)
        rows.append({"iteration": it, "onnx": onnx.name, "probe_max_diff": off,
                     "onnx_sha256": sha(onnx), "checkpoint_sha256": sha(pt)})  # fmt: skip
        print(rows[-1], flush=True)
    (out / "exports.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    env.close()
    metrics(run, {r["iteration"] for r in rows}, out / "metrics.jsonl")


def metrics(run: Path, kept: set[int], path: Path) -> None:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = EventAccumulator(str(run), size_guidance={"scalars": 0})
    events.Reload()
    rows: dict[int, dict] = {}
    for tag in (t for t in events.Tags()["scalars"] if not t.endswith("/time")):
        for e in events.Scalars(tag):
            row = rows.setdefault(e.step, {"iteration": e.step, "checkpoint": e.step in kept})
            row["wall"] = max(row.get("wall", 0), e.wall_time)
            row[tag] = round(e.value, 5)
    start = min(r["wall"] for r in rows.values())
    for r in rows.values():
        r["wall_s"] = round(r.pop("wall") - start, 1)
    path.write_text("".join(json.dumps(rows[k]) + "\n" for k in sorted(rows)))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--launch", metavar="NAME")
    mode.add_argument("--here", metavar="NAME")
    mode.add_argument("--export", metavar="RUN", type=Path)
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--iterations", type=int, default=2000)
    p.add_argument("--every", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--start", type=lambda x: str(Path(x).resolve()), help="checkpoint to go on from"
    )
    p.add_argument("--entropy", type=float, help="how much trying things out is worth")
    a = p.parse_args()
    if a.export:
        export(a.export.resolve())
    elif a.here:
        export(train(a.here, a.envs, a.iterations, a.every, a.seed, a.start, a.entropy))
    else:
        log = OUT / f"{a.launch}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        keep = ("envs", "iterations", "every", "seed", "start", "entropy")
        same = [f"--{k}={getattr(a, k)}" for k in keep if getattr(a, k) is not None]
        cmd = ["systemd-run", "--user", "-q", f"--unit=rfs11-{a.launch}", "-p", "MemoryMax=14G",
               f"--working-directory={PROJECT / 'trainer'}", "-p", f"StandardOutput=append:{log}",
               "-p", f"StandardError=append:{log}", "--setenv=PYTHONUNBUFFERED=1",
               sys.executable, "-m", "rfs_dog_tasks.run", "--here", a.launch, *same]  # fmt: skip
        subprocess.run(cmd, check=True)
        print(f"rfs11-{a.launch}: {log}")


if __name__ == "__main__":
    main()
