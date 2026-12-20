"""Train 12's get-up, keeping a checkpoint every N iterations from the first to the last, each with
an ONNX export and a probe (does the export answer as the network it came from?), and every metric
of the run, one row per iteration.

From projects/12-dog-fall-recover/trainer, in this folder's own environment (``uv sync`` once):
    .venv/bin/python -m rfs_dog_getup.run --launch first          a capped systemd unit, returns
    .venv/bin/python -m rfs_dog_getup.run --here first            the same, in this shell
Output: ../data/training/<name>/{iter_NNNN.onnx, iter_NNNN_probe.npz, exports.jsonl, metrics.jsonl}
"""

import argparse
import json
import re
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from .shared import PROJECT

OUT = PROJECT / "data/training"


def train(name: str, envs: int, iterations: int, every: int, seed: int) -> Path:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.utils.torch import configure_torch_backends

    from .getup import ppo_cfg, scene_cfg

    configure_torch_backends()
    cfg, rl = scene_cfg(envs), ppo_cfg()
    cfg.seed = rl.seed = seed
    rl.max_iterations, rl.save_interval, rl.run_name = iterations, every, name
    run = OUT / name / "run"
    if run.exists():
        raise SystemExit(f"{run} exists: pick another name")
    run.mkdir(parents=True)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0"))
    runner = MjlabOnPolicyRunner(env, asdict(rl), str(run), "cuda:0")
    (run.parent / "run.json").write_text(json.dumps({
        "envs": envs, "iterations": iterations, "every": every, "seed": seed,
        "rewards": {k: v.weight for k, v in cfg.rewards.items()},
    }, indent=1) + "\n")  # fmt: skip
    runner.learn(num_learning_iterations=iterations, init_at_random_ep_len=True)
    env.close()
    return run


def to_onnx(actor, path: Path) -> None:
    import torch

    class Net(torch.nn.Module):
        def forward(self, readings):
            return actor(readings)

    torch.onnx.export(
        Net(), torch.zeros(1, actor.layers[0][0].shape[1]), str(path), opset_version=18,
        input_names=["obs"], output_names=["actions"], dynamo=False,
    )  # fmt: skip


def export(run: Path) -> None:
    import numpy as np
    import onnxruntime as ort
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from rfs_dog_tasks.run import Actor, metrics, sha

    from .getup import ppo_cfg, scene_cfg

    out, rows = run.parent, []
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=scene_cfg(16), device="cuda:0"))
    runner = MjlabOnPolicyRunner(env, asdict(ppo_cfg()), None, "cuda:0")
    obs, _ = env.reset()
    for _ in range(20):  # real readings, not random numbers
        obs, *_ = env.step(0.5 * torch.randn(16, env.num_actions, device="cuda:0"))
    x = obs["actor"].detach().cpu().float()
    for pt in sorted(run.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1])):
        it = int(re.fullmatch(r"model_(\d+)", pt.stem)[1])
        onnx = out / f"iter_{it:04d}.onnx"
        to_onnx(Actor(pt), onnx)
        runner.load(str(pt), map_location="cuda:0")
        with torch.no_grad():
            # on the CPU: the GPU's fast matrix products round to 1e-3, which would hide a mistake
            want = runner.get_inference_policy(device="cpu")(obs.to("cpu")).numpy()
        session = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
        got = np.concatenate([session.run(None, {"obs": r[None]})[0] for r in x.numpy()])
        off = float(np.abs(got - want).max())
        assert off < 1e-3, f"{onnx.name} is off by {off}"
        np.savez(out / f"iter_{it:04d}_probe.npz", obs=x.numpy(), actions=want)
        rows.append({"iteration": it, "onnx": onnx.name, "probe_max_diff": off,
                     "onnx_sha256": sha(onnx), "checkpoint_sha256": sha(pt)})  # fmt: skip
        print(rows[-1], flush=True)
    (out / "exports.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    env.close()
    metrics(run, {r["iteration"] for r in rows}, out / "metrics.jsonl")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--launch", metavar="NAME")
    mode.add_argument("--here", metavar="NAME")
    mode.add_argument("--export", metavar="RUN", type=Path)
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--iterations", type=int, default=1500)
    p.add_argument("--every", type=int, default=150)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if a.export:
        export(a.export.resolve())
    elif a.here:
        export(train(a.here, a.envs, a.iterations, a.every, a.seed))
    else:
        log = OUT / f"{a.launch}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        same = [f"--{k}={getattr(a, k)}" for k in ("envs", "iterations", "every", "seed")]
        cmd = ["systemd-run", "--user", "-q", f"--unit=rfs12-{a.launch}", "-p", "MemoryMax=14G",
               f"--working-directory={PROJECT / 'trainer'}", "-p", f"StandardOutput=append:{log}",
               "-p", f"StandardError=append:{log}", "--setenv=PYTHONUNBUFFERED=1",
               sys.executable, "-m", "rfs_dog_getup.run", "--here", a.launch, *same]  # fmt: skip
        subprocess.run(cmd, check=True)
        print(f"rfs12-{a.launch}: {log}")


if __name__ == "__main__":
    main()
