"""The leap task: progress pays only past the take-off edge and stops 5 cm past the far edge,
landing pays only at rest, a pit fall nets the fall penalty, an attempt that succeeds 40 % of
the time beats stopping at the edge; the built env restores the bank's last action, carries the
live distance in obs 51 / 66 and has the right dims and terms."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from rfs_sprint_tasks.tasks import leap_env_cfg as L
from rfs_sprint_tasks.tasks import mdp_leap
from rfs_sprint_tasks.tasks.leap_terrain import geometry as G

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
DT = 0.02
X_NEAR, W = 0.0, 0.20


# --- the reward terms on a fake env ------------------------------------------------------------
class _Scene(SimpleNamespace):
    def __getitem__(self, key):
        return self.entities[key]


def fake_env():
    com = torch.zeros(1, 2, 3)
    root = torch.zeros(1, 3)
    vel = torch.zeros(1, 3)
    data = SimpleNamespace(data=SimpleNamespace(subtree_com=com), root_link_pos_w=root,
                           root_link_lin_vel_w=vel)  # fmt: skip
    asset = SimpleNamespace(data=data, indexing=SimpleNamespace(root_body_id=1))
    term = SimpleNamespace(terminated=torch.zeros(1, dtype=torch.bool))
    scene = _Scene(env_origins=torch.zeros(1, 3), entities={"robot": asset})
    env = SimpleNamespace(num_envs=1, device="cpu", common_step_counter=0, step_dt=DT,
                          scene=scene, termination_manager=term)  # fmt: skip
    s = mdp_leap.leap_state(env)
    s["x_near"][:] = X_NEAR
    s["x_far"][:] = X_NEAR + W
    s["w"][:] = W
    return env, com, root, vel


def episode(xs, zs=None, speeds=None, terminate_last=False):
    """Total reward (weights applied, x dt as mjlab does) of a COM-x path, one value per step."""
    env, com, root, vel = fake_env()
    total = 0.0
    for i, x in enumerate(xs):
        env.common_step_counter += 1
        com[:, 1, 0] = x
        root[:, 0] = x
        root[:, 2] = 0.12 if zs is None else zs[i]
        com[:, 1, 2] = root[:, 2]
        vel[:, 0] = 0.0 if speeds is None else speeds[i]
        last = terminate_last and i == len(xs) - 1
        env.termination_manager.terminated[:] = last
        r = L.PROGRESS_W * mdp_leap.leap_progress(env)
        r = r + L.LANDED_W * mdp_leap.leap_landed(env)
        r = r - mdp_leap.leap_clawback(env, L.PROGRESS_W, L.LANDED_W)
        r = r + L.FALL_W * env.termination_manager.terminated.float()
        total += float(r) * DT
    return total


def path(x0, x1, n):
    return [x0 + (x1 - x0) * k / (n - 1) for k in range(n)]


REST = int(round(G.REST_S / DT)) + 2


def test_nothing_before_the_edge():
    assert episode(path(-0.5, -0.01, 30)) == pytest.approx(0.0, abs=1e-6)


def test_progress_capped_past_the_far_edge():
    cap = (W + G.CROSS_MARGIN) / mdp_leap.X_SCALE * L.PROGRESS_W
    run_on = episode(path(-0.3, W + 1.0, 60), speeds=[0.8] * 60)
    assert run_on == pytest.approx(cap, rel=1e-4)


def test_landing_pays_only_at_rest():
    xs = path(-0.3, W + 0.10, 30) + [W + 0.10] * REST
    landed = episode(xs, speeds=[0.8] * 30 + [0.0] * REST)
    running = episode(path(-0.3, W + 1.0, 30 + REST), speeds=[0.8] * (30 + REST))
    off_edge = episode(path(-0.3, 0.05, 20) + [0.05] * 3, zs=[0.12] * 20 + [-0.1] * 3,
                       terminate_last=True)  # fmt: skip
    assert landed > running > off_edge
    assert landed == pytest.approx(running + L.LANDED_W, rel=1e-4)


def test_a_fall_after_landing_loses_the_bonus_and_scores_below_a_cross():
    xs = path(-0.3, W + 0.10, 30) + [W + 0.10] * REST + [W + 0.10]
    zs = [0.12] * (30 + REST) + [-0.1]
    got = episode(xs, zs=zs, speeds=[0.8] * 30 + [0.0] * (REST + 1), terminate_last=True)
    reach = (W + G.CROSS_MARGIN) / mdp_leap.X_SCALE * L.PROGRESS_W
    assert got == pytest.approx(reach + L.FALL_W * DT, abs=1e-4)  # reach kept, bonus clawed
    crossed_moving = episode(path(-0.3, W + 1.0, 60), speeds=[0.8] * 60)
    assert got < crossed_moving


def test_a_longer_flight_pays_more_on_a_miss():
    xs = path(-0.3, 0.15, 30)
    low = [0.12 if x <= 0.02 else 0.03 for x in xs]  # drops below REACH_Z right off the edge
    high = [0.12 if x <= 0.12 else 0.03 for x in xs]  # stays up 12 cm out
    miss_low = episode(xs + [0.15], zs=low + [-0.1], terminate_last=True)
    miss_high = episode(xs + [0.15], zs=high + [-0.1], terminate_last=True)
    assert miss_high > miss_low
    reached = max(x for x in xs if x <= 0.02)  # the last step still above REACH_Z
    assert miss_low == pytest.approx(reached / mdp_leap.X_SCALE + L.FALL_W * DT, abs=1e-4)


def test_a_40_percent_attempt_beats_stopping_at_the_edge():
    stop = episode([-0.01] * 60)
    win = episode(path(-0.3, W + 0.10, 30) + [W + 0.10] * REST, speeds=[0.8] * 30 + [0.0] * REST)
    lose = episode(path(-0.3, 0.08, 20) + [0.08], zs=[0.12] * 20 + [-0.1], terminate_last=True)
    assert 0.4 * win + 0.6 * lose > stop


# --- the built env (needs the banks: record_bank.py) --------------------------------------------
BANK = Path(L.bank_path("upright_1a0"))


@pytest.fixture(scope="module")
def env():
    if not BANK.exists():
        pytest.skip(f"no bank at {BANK} (record_bank.py)")
    cfg = L.make_leap_env_cfg(max_current=1.0, bank="upright_1a0")
    cfg.scene.num_envs = 8
    e = ManagerBasedRlEnv(cfg=cfg, device=DEVICE)
    yield e
    e.close()


def test_dims_terms(env):
    obs, _ = env.reset()
    assert obs["actor"].shape == (8, 61)
    assert obs["critic"].shape == (8, 76)
    terms = set(env.termination_manager.active_terms)
    assert {"time_out", "nan_state", "fell_in_pit"} <= terms
    assert "fell_over" not in terms and "base_too_low" not in terms
    r = set(env.reward_manager.active_terms)
    assert {"leap_progress", "leap_landed", "leap_clawback", "fall"} <= r
    assert not ({"sprint_progress", "yaw_rate_l2"} & r)


def test_reset_restores_bank_state_distance_and_last_action(env):
    obs, _ = env.reset()
    s = mdp_leap.leap_state(env)
    bank = env._leap_bank
    robot = env.scene["robot"]
    d = s["x_near"] - robot.data.root_link_pos_w[:, 0]
    assert torch.allclose(d, s["d0"], atol=1e-4)
    lo, hi = G.D0_RANGE
    assert bool(((s["d0"] >= lo) & (s["d0"] <= hi)).all())
    assert torch.allclose(obs["actor"][:, G.CMD_SLOT], d.clamp(*G.DIST_CLIP), atol=1e-4)
    assert torch.allclose(obs["critic"][:, 66], d.clamp(*G.DIST_CLIP), atol=1e-4)
    a = bank["action"][s["bank_idx"]]
    assert torch.allclose(env.action_manager.action, a)
    # actor obs 34..47 = the last action
    assert torch.allclose(obs["actor"][:, 34:48], a, atol=1e-5)
    # joints as recorded
    q = env.sim.data.qpos
    assert torch.allclose(q[:, 7:], bank["qpos"][s["bank_idx"], 7:], atol=1e-5)
    assert torch.all(s["w"] >= G.W_MIN - 1e-6) and torch.all(s["w"] <= G.W_MAX + 1e-6)


def test_mirror_keeps_the_distance_slot():
    from mjlab_microduck.tasks import symmetry

    from tensordict import TensorDict

    actor = torch.zeros(2, 61)
    actor[:, G.CMD_SLOT] = 0.37
    obs = TensorDict({"actor": actor, "critic": torch.zeros(2, 76)}, batch_size=[2])
    aug, _ = symmetry.microduck_vel_symmetry(None, obs=obs, actions=None)
    assert aug["actor"].shape == (4, 61)
    assert torch.allclose(aug["actor"][:, G.CMD_SLOT], torch.full((4,), 0.37))


def test_reward_terms_have_their_sign(env):
    env.reset()
    names = env.reward_manager.active_terms
    for _ in range(40):
        env.step(0.3 * torch.randn(8, 14, device=env.device))
        for n in names:
            v = env.reward_manager._step_reward[:, names.index(n)]
            assert torch.isfinite(v).all(), n
            if n in ("leap_progress", "leap_landed"):
                assert float(v.min()) >= 0.0, n
            elif n not in ("body_ang_vel", "angular_momentum"):
                assert float(v.max()) <= 1e-9, (n, float(v.max()))
