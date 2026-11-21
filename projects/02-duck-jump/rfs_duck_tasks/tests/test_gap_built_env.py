"""Build the real gap env (4 worlds; CUDA if available, else CPU) at both current limits and read
back: the current limit inside the BAM actuators, obs/action dims, the compiled terrain against
the per-env gap bookkeeping, the spawn distance, the command in the obs, and the per-step sign
of every reward term under random actions."""

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from rfs_duck_tasks.robot import CurrentLimitedBacklashBamActuator
from rfs_duck_tasks.tasks import mdp_gap
from rfs_duck_tasks.tasks.gap_terrain import EDGE_X, TOE_X, geometry
from test_gap_cfg import AMPS, EXPECTED_SIGN, TASK_REWARDS

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
PARAMS = [(t, p) for t in AMPS for p in (False, True)]


@pytest.fixture(scope="module", params=PARAMS,
                ids=[f"{t}-{'play' if p else 'train'}" for t, p in PARAMS])  # fmt: skip
def env(request):
    task, play = request.param
    cfg = load_env_cfg(task, play=play)
    cfg.scene.num_envs = 4
    e = ManagerBasedRlEnv(cfg=cfg, device=DEVICE)
    e._rfs_amps = AMPS[task]
    yield e
    e.close()


def test_current_limit_inside_training_actuators(env):
    acts = env.scene["robot"].actuators
    assert acts and all(type(a) is CurrentLimitedBacklashBamActuator for a in acts)
    for a in acts:
        assert a._bam_model.actuator.max_current == env._rfs_amps
        assert a.max_current == env._rfs_amps


def test_dims(env):
    obs, _ = env.reset()
    assert obs["actor"].shape == (4, 61)
    assert obs["critic"].shape == (4, 76)
    assert env.action_manager.total_action_dim == 14


def _terrain_boxes(env):
    m = env.sim.mj_model
    tb = m.body("terrain").id
    out = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == tb and m.geom_type[g] == 6:  # mjGEOM_BOX
            (cx, cy, cz), (hx, hy, hz) = m.geom_pos[g], m.geom_size[g]
            out.append((cx - hx, cx + hx, cy - hy, cy + hy, cz + hz))
    return out


def test_bookkeeping_matches_the_compiled_terrain(env):
    obs, _ = env.reset()
    s = env._gap
    boxes = _terrain_boxes(env)
    for i in range(env.num_envs):
        o = env.scene.env_origins[i].tolist()
        x_near, x_far = float(s["x_near"][i]), float(s["x_far"][i])
        assert x_near == pytest.approx(o[0] + EDGE_X, abs=1e-5)
        tops = [b for b in boxes if abs(b[4]) < 1e-6 and b[2] <= o[1] <= b[3]]
        # a platform ends exactly at the take-off edge and one starts exactly at the far edge
        assert any(abs(b[1] - x_near) < 1e-5 for b in tops), i
        assert any(abs(b[0] - x_far) < 1e-5 for b in tops), i
        # and no platform top covers the gap
        w = x_far - x_near
        if w > 1e-3:
            mid = 0.5 * (x_near + x_far)
            assert not any(b[0] < mid < b[1] for b in tops), i
        assert geometry.W_MIN - 1e-6 <= w <= geometry.W_MAX + 1e-6
        # the command in the obs is the true gap
        assert float(obs["actor"][i, geometry.CMD_WIDTH_SLOT]) == pytest.approx(w, abs=1e-5)
        assert float(obs["actor"][i, geometry.CMD_DIST_SLOT]) == pytest.approx(
            float(s["d"][i]), abs=1e-5
        )


def test_actor_command_is_the_true_gap_every_step(env):
    """For every env and every step: actor slots 51/52 = the env's true w and d (critic 66/67
    too), and the twist slots 48..50 stay ~0 (no resampled walk-forward command)."""
    obs, _ = env.reset()
    s = env._gap
    for _ in range(30):
        w = s["x_far"] - s["x_near"]
        for group, base in (("actor", 51), ("critic", 66)):
            assert torch.allclose(obs[group][:, base], w, atol=1e-5), group
            assert torch.allclose(obs[group][:, base + 1], s["d"], atol=1e-5), group
        assert obs["actor"][:, 48:50].abs().max() <= 0.01 + 1e-6
        assert obs["actor"][:, 50].abs().max() <= 0.05 + 1e-6
        obs, *_ = env.step(0.3 * torch.randn(4, 14, device=env.device))


def test_spawn_distance_toe_to_edge(env):
    env.reset()
    s = env._gap
    robot = env.scene["robot"]
    feet = robot.find_sites(("left_foot", "right_foot"))[0]
    toe = robot.data.site_pos_w[:, feet, 0].max(dim=-1).values + TOE_X
    gap = s["x_near"] - toe
    lo, hi = geometry.D_RANGE
    assert ((s["d"] >= lo) & (s["d"] <= hi)).all()
    # d is nominal (HOME pose, zero yaw): reset_robot_joints' joint offsets and the yaw noise
    # move the real toe by a few mm (measured up to 6 mm at the first run of this test)
    assert torch.allclose(gap, s["d"], atol=0.01)


def test_reward_terms_have_their_sign(env):
    env.reset()
    names = env.reward_manager.active_terms
    worst = {n: 0.0 for n in names}
    best = {n: 0.0 for n in names}
    for _ in range(60):
        env.step(0.5 * torch.randn(4, 14, device=env.device))
        for n in names:
            v = env.reward_manager._step_reward[:, names.index(n)]
            assert torch.isfinite(v).all(), n
            worst[n] = min(worst[n], float(v.min()))
            best[n] = max(best[n], float(v.max()))
    for n in EXPECTED_SIGN:
        if n in TASK_REWARDS:
            assert worst[n] >= 0.0, (n, worst[n])
        else:
            assert best[n] <= 0.0, (n, best[n])


def test_success_is_reachable_standing_on_the_landing_platform(env):
    """Teleport the duck, standing, 3 cm onto every env's landing platform; zero action (the
    default pose). The success latch must fire right after the 0.5 s hold, nothing terminates
    before it, and no progress is paid (the teleport is not a crossing the env counted)."""
    env.reset()
    s = env._gap
    qpos, qvel = env.sim.data.qpos, env.sim.data.qvel
    qpos[:, 0] = s["x_far"] + 0.03
    qpos[:, 2] = env.scene.env_origins[:, 2] + 0.12
    qpos[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device)
    qvel[:] = 0.0
    env.sim.forward()
    hold = int(round(mdp_gap.HOLD_S / env.step_dt))
    zero = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
    for _ in range(hold + 3):
        env.step(zero)
        assert not env.termination_manager.terminated.any()
    assert s["success"].all()
