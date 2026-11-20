"""Build the real env (4 worlds; CUDA if available, else CPU) and read back what matters:
the 1.0 A limit INSIDE the constructed BAM actuators (guards against BAM internals changing),
obs/action dims, and the per-step sign of every reward term under random actions."""

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from rfs_duck_tasks.robot import CurrentLimitedBacklashBamActuator
from rfs_duck_tasks.tasks.jump_high_env_cfg import TASK_ID
from test_jump_high_cfg import EXPECTED_SIGN

TASK_REWARDS = {"jump_height_air", "jump_height_ground", "jump_landing", "jump_upright_after_apex"}
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module", params=[False, True], ids=["train", "play"])
def env(request):
    cfg = load_env_cfg(TASK_ID, play=request.param)
    cfg.scene.num_envs = 4
    e = ManagerBasedRlEnv(cfg=cfg, device=DEVICE)
    yield e
    e.close()


def test_current_limit_inside_training_actuators(env):
    acts = env.scene["robot"].actuators
    assert acts and all(type(a) is CurrentLimitedBacklashBamActuator for a in acts)
    for a in acts:
        bam = a._bam_model.actuator  # what VoltageControlledActuator.compute_control reads
        assert bam.max_current == 1.0
        assert a.max_current == 1.0
        assert bam.backend.__class__.__name__ == "TorchBackend"  # initialised by mjlab


def test_dims(env):
    obs, _ = env.reset()
    assert obs["actor"].shape == (4, 61)
    assert obs["critic"].shape == (4, 76)
    assert env.action_manager.total_action_dim == 14


def test_reward_terms_have_their_sign(env):
    env.reset()
    names = env.reward_manager.active_terms
    worst = {n: 0.0 for n in names}
    best = {n: 0.0 for n in names}
    for _ in range(60):
        act = 0.5 * torch.randn(4, 14, device=env.device)
        env.step(act)
        for n in names:
            v = env.reward_manager._step_reward[:, names.index(n)]
            assert torch.isfinite(v).all(), n
            worst[n] = min(worst[n], float(v.min()))
            best[n] = max(best[n], float(v.max()))
    # AGENTS.md's check, on the WEIGHTED terms: task rewards never cost; every penalty (a cost
    # x negative weight, or a self-negating penalty x positive weight) never pays
    for n in EXPECTED_SIGN:
        if n in TASK_REWARDS:
            assert worst[n] >= 0.0, (n, worst[n])
        else:
            assert best[n] <= 0.0, (n, best[n])
