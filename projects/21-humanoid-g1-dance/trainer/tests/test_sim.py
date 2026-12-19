"""Our batched physics must reproduce the evaluator, or training scores mean nothing."""

import mujoco
import numpy as np
import torch

from g1dance import kit
from g1dance.model import build_model
from g1dance.sim import CpuSim, WarpSim

SCENARIO = {"friction": 0.65, "gain": 0.87, "mass": 1.08, "roughness": 0.016, "terrain_seed": 12}


def _targets(n=40):
    ref = np.asarray(kit.reference()["joints"])[256 : 256 + n]
    return ref + 0.05 * np.sin(np.arange(n)[:, None] * 0.4 + np.arange(23))


def _evaluator_states(targets):
    """The exact loop in runner.rollout: torque recomputed at every 400 Hz step."""
    runner, c = kit.runner(), kit.interface()
    model = runner.scene(kit.asset(), SCENARIO)
    data = mujoco.MjData(model)
    model.body_mass[1:] *= SCENARIO["mass"]
    model.body_inertia[1:] *= SCENARIO["mass"]
    mujoco.mj_setConst(model, data)
    pose = kit.reference()["pose_starts"][0]
    data.qpos[:], data.qvel[:] = pose["qpos"], pose["qvel"]
    kp, kd = (np.asarray(c[k]) * SCENARIO["gain"] for k in ("kp", "kd"))
    mujoco.mj_forward(model, data)
    out = []
    for target in targets:
        for _ in range(10):
            data.ctrl[:] = kp * (target - data.qpos[7:]) - kd * data.qvel[6:]
            mujoco.mj_step(model, data)
        out.append(data.qpos.copy())
    return np.array(out)


def _ours(sim, targets):
    pose = kit.reference()["pose_starts"][0]
    ids = torch.arange(sim.n)
    sim.set_state(
        ids,
        torch.tensor(pose["qpos"]).expand(sim.n, -1),
        torch.tensor(pose["qvel"]).expand(sim.n, -1),
    )
    out = []
    for target in targets:
        sim.step(torch.tensor(target, dtype=torch.float32).expand(sim.n, -1))
        out.append(sim.qpos[0].double().numpy().copy())
    return np.array(out)


def test_cpu_backend_matches_evaluator():
    targets = _targets()
    sim = CpuSim([build_model(SCENARIO)], np.zeros(2, dtype=int), threads=2)
    error = np.abs(_ours(sim, targets) - _evaluator_states(targets))
    sim.close()
    assert error.max() < 2e-3


def test_warp_backend_tracks_evaluator():
    targets = _targets(20)
    other = {**SCENARIO, "friction": 0.9, "mass": 1.0, "gain": 1.0}
    sim = WarpSim([build_model(SCENARIO), build_model(other)], np.array([0, 1]), "cpu")
    error = np.abs(_ours(sim, targets) - _evaluator_states(targets))
    assert error.max() < 2e-2
    assert not torch.allclose(sim.qpos[0], sim.qpos[1]), "per-world randomization had no effect"
