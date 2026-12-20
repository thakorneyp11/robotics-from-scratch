"""First thing to run on a new machine: does this backend agree with the evaluator, and how fast is it?"""

from __future__ import annotations

import argparse
import time

import mujoco
import numpy as np
import torch

from . import kit
from .model import build_model, build_pool
from .sim import CpuSim, WarpSim, make_sim


def evaluator_states(scenario: dict, targets: np.ndarray) -> np.ndarray:
    """Reproduce runner.rollout's physics loop from the first organizer pose start."""
    runner, contract, pose = kit.runner(), kit.interface(), kit.reference()["pose_starts"][0]
    model = runner.scene(kit.asset(), scenario)
    data = mujoco.MjData(model)
    model.body_mass[1:] *= scenario["mass"]
    model.body_inertia[1:] *= scenario["mass"]
    mujoco.mj_setConst(model, data)
    data.qpos[:], data.qvel[:] = pose["qpos"], pose["qvel"]
    kp, kd = (np.asarray(contract[k]) * scenario["gain"] for k in ("kp", "kd"))
    mujoco.mj_forward(model, data)
    states = []
    for target in targets:
        for _ in range(10):
            data.ctrl[:] = kp * (target - data.qpos[7:]) - kd * data.qvel[6:]
            mujoco.mj_step(model, data)
        states.append(data.qpos.copy())
    return np.array(states)


def load_pose(sim: CpuSim | WarpSim) -> None:
    pose, ids = kit.reference()["pose_starts"][0], torch.arange(sim.n, device=sim.device)
    expand = lambda x: torch.tensor(x, device=sim.device).expand(sim.n, -1)
    sim.set_state(ids, expand(pose["qpos"]), expand(pose["qvel"]))


def agreement(device: str, ticks: int = 20) -> float:
    """Largest qpos difference (m or rad) from the evaluator over half a second."""
    scenario = {
        "friction": 0.65,
        "gain": 0.87,
        "mass": 1.08,
        "roughness": 0.016,
        "terrain_seed": 12,
    }
    first = kit.reference()["pose_starts"][0]["tick"]
    targets = np.asarray(kit.reference()["joints"])[first : first + ticks]
    sim = make_sim([build_model(scenario)], np.zeros(4, dtype=int), device, 2)
    load_pose(sim)
    worst, truth = 0.0, evaluator_states(scenario, targets)
    for target, expected in zip(targets, truth):
        sim.step(torch.tensor(target, dtype=torch.float32, device=sim.device).expand(sim.n, -1))
        worst = max(worst, float(np.abs(sim.qpos[0].double().cpu().numpy() - expected).max()))
    sim.close()
    return worst


def throughput(device: str, envs: int, threads: int, ticks: int = 60) -> tuple[float, str]:
    pool, _ = build_pool(32, 0)
    sim = make_sim(pool, np.arange(envs) % 32, device, threads)
    load_pose(sim)
    joints = torch.tensor(
        kit.reference()["pose_starts"][0]["qpos"][7:], dtype=torch.float32, device=sim.device
    )
    target = joints.expand(envs, -1)
    for _ in range(3):
        sim.step(target)
    began = time.time()
    for _ in range(ticks):
        sim.step(target)
    finite = bool(torch.isfinite(sim.qpos).all())  # also waits for the GPU to finish
    rate, usage = envs * ticks / (time.time() - began), "n/a"
    if isinstance(sim, WarpSim):
        data = sim.data
        usage = (
            f"constraints {int(data.nefc.numpy().max())}/{data.njmax} per world, "
            f"contacts {int(data.nacon.numpy()[0])}/{data.naconmax} total"
        )
    sim.close()
    return rate, f"finite={finite}, {usage}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--envs", type=int, nargs="+", default=[2048, 4096, 8192])
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    error = agreement(args.device)
    print(
        f"evaluator agreement on {args.device}: max error {error:.5f} -> {'PASS' if error < 0.02 else 'FAIL'}"
    )
    for envs in args.envs:
        rate, note = throughput(args.device, envs, args.threads)
        print(f"{envs} envs: {rate:,.0f} control steps/s ({note})", flush=True)


if __name__ == "__main__":
    main()
