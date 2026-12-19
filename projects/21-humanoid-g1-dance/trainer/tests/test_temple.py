"""Temple (Round 2) training conditions mirror the R2 runner. Run with G1_KIT pointing at the Temple kit."""

import mujoco
import numpy as np
import pytest
import torch

from g1dance import kit
from g1dance.env import DanceEnv, EnvConfig, entry_pose
from g1dance.model import sole_heights
from g1dance.reference import build_motion

pytestmark = pytest.mark.skipif(kit.round_id() != "R2", reason="needs G1_KIT set to the Temple kit")


@pytest.fixture(scope="module")
def motion():
    return build_motion()


@pytest.mark.parametrize("scale, start", [(1.0, 0), (0.12, 0), (1.0, 680)])
def test_entry_pose_matches_the_runner(scale, start):
    runner, contract = kit.runner(), kit.interface()
    scenario = runner.read(kit.kit_dir() / "practice.json")["scenarios"][0]
    model = runner.scene(kit.asset(), scenario)
    joints = model.actuator_trnid[:, 0]
    qi = model.jnt_qposadr[joints]
    feet = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{s}_ankle_roll_link")
        for s in ("left", "right")
    ]
    data = mujoco.MjData(model)
    if start:
        data.qpos[:] = next(p for p in kit.reference()["pose_starts"] if p["tick"] == start)["qpos"]
    else:
        data.qpos[:3], data.qpos[3:7] = (
            contract["reset"]["base_xyz_m"],
            contract["reset"]["base_quaternion_wxyz"],
        )
        data.qpos[qi] = contract["reset"]["joint_rad"]
    before = data.qpos.copy()
    runner.temple_entry(model, data, qi, feet, scale, start, 124)
    magnitude = (
        scale
        * (0.18 if start else 1.0)
        * np.random.default_rng(124 + start + 9403).uniform(0.94, 1.06)
    )
    ours = entry_pose(model, mujoco.MjData(model), before, magnitude)
    np.testing.assert_allclose(ours, data.qpos, atol=1e-9, rtol=0)


def test_sensor_lag_feeds_last_ticks_sensors_and_keeps_clock_and_actions_current(motion):
    env = DanceEnv(EnvConfig(envs=16, pool=4, threads=2, lag_fraction=1.0), motion)
    env.noise.zero_()
    first, _ = env.observe()
    seen = env.seen.clone()
    out = env.table[env.tick][:, :23] / env.scale
    env.step(out)
    now, _ = env.observe()
    kept = env.age == 1
    assert kept.any()
    torch.testing.assert_close(torch.cat([now[kept, :6], now[kept, 11:57]], -1), seen[kept])
    angle = 2 * torch.pi * env.tick / env.length
    torch.testing.assert_close(now[:, 9], angle.sin())
    torch.testing.assert_close(now[kept, 57:], out[kept])
    assert not torch.equal(env.seen[kept], seen[kept])


def test_kick_is_sideways_once_at_the_runners_tick(motion):
    env = DanceEnv(
        EnvConfig(
            envs=64,
            pool=4,
            threads=2,
            official_start_fraction=1.0,
            kick_fraction=1.0,
            kick_top=0.08,
        ),
        motion,
    )
    assert (
        set(env.kick_at.tolist()) <= {152, 12}
        and (env.kick >= 0).all()
        and (env.kick <= 0.08).all()
    )
    assert torch.equal(env.kick_at == 152, env.tick == 0)
    env.age[:] = env.kick_at
    before = env.sim.qvel.clone()
    env.push.zero_()
    env.apply_pushes()
    torch.testing.assert_close(env.sim.qvel[:, 1] - before[:, 1], env.kick.double())
    torch.testing.assert_close(env.sim.qvel[:, 0], before[:, 0])


def test_entry_starts_and_critic_width(motion):
    plain = DanceEnv(EnvConfig(envs=8, pool=4, threads=2), motion)
    env = DanceEnv(
        EnvConfig(
            envs=256,
            pool=4,
            threads=2,
            official_start_fraction=1.0,
            entry_fraction=1.0,
            lag_fraction=0.5,
        ),
        motion,
    )
    assert env.observe()[1].shape[1] == plain.observe()[1].shape[1] + 4
    assert (env.entry > 0).float().mean() > 0.9 and (env.entry <= 1.3).all()
    assert 0.3 < env.lag.float().mean() < 0.7


def test_reference_sole_heights_lift_the_right_foot_in_the_diagnostic_window(motion):
    heights = sole_heights(motion.qpos[280:361])
    assert (heights[:, 1] > 0.19).all() and (heights[:, 1] < 0.25).all()
    assert np.abs(heights[:, 0]).max() < 0.01
    assert np.abs(sole_heights(motion.qpos[:1])).max() < 0.005


def test_lift_reward_pays_only_for_a_foot_the_reference_has_up(motion):
    make = lambda w: DanceEnv(
        EnvConfig(envs=64, pool=4, threads=2, official_start_fraction=1.0, lift_weight=w), motion
    )
    plain, lift = make(0.0), make(1.0)
    assert torch.equal(plain.tick, lift.tick) and set(plain.tick.tolist()) == {0, 332, 680, 1028}
    start = lift.tick.clone()
    out = lift.table[lift.tick][:, :23] / lift.scale
    base, _, _ = plain.step(out)
    paid, _, _ = lift.step(out)
    extra = paid - base
    raised = start == 332
    assert torch.equal(extra[~raised], torch.zeros_like(extra[~raised]))
    assert (extra[raised] > 0.5).all() and (extra[raised] <= 1.0).all()
    height = lift.sim.sensors.float()[:, lift.sole][..., 2].amin(-1) - 0.005
    assert (height[raised, 1] - lift.ref_sole[333, 1]).abs().max() < 0.03


def test_bank_starts_are_the_kit_states_turned_to_the_dance(motion, tmp_path):
    """A bank state starts with its own joints, spin, height and last action; what the policy observes is unchanged by the turn to the dance's heading."""
    from g1dance.bank import left_foot
    from g1dance.env import gravity_in_base

    rng, n = np.random.default_rng(0), 6
    q = np.repeat(motion.qpos[440:441], n, 0)
    q[:, :2] = rng.normal(0, 0.1, (n, 2))
    yaw = rng.normal(0, 0.3, n)
    q[:, 3:7] = np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], 1)
    v, prev = rng.normal(0, 0.2, (n, 29)), rng.normal(0, 0.5, (n, 23)).astype(np.float32)
    np.savez(tmp_path / "b.npz", tick=np.arange(440, 440 + n), qpos=q, qvel=v, prev=prev)
    env = DanceEnv(
        EnvConfig(envs=64, pool=4, threads=2, bank=str(tmp_path / "b.npz"), bank_starts=1.0), motion
    )
    i = (env.tick - 440).numpy()
    assert set(i) <= set(range(n)) and len(set(i)) > 1
    np.testing.assert_allclose(env.prev.numpy(), prev[i], atol=1e-6)
    qpos, qvel = env.sim.qpos.numpy(), env.sim.qvel.numpy()
    inside = np.clip(q[i, 7:], env.lower.numpy(), env.upper.numpy())
    np.testing.assert_allclose(qpos[:, 7:], inside, atol=1e-5)
    np.testing.assert_allclose(qvel[:, 2:], v[i, 2:], atol=1e-5)
    np.testing.assert_allclose(
        np.linalg.norm(qvel[:, :2], axis=1), np.linalg.norm(v[i, :2], axis=1), atol=1e-5
    )
    np.testing.assert_allclose(
        gravity_in_base(env.sim.qpos.float()[:, 3:7]).numpy(),
        np.tile([0, 0, -1], (64, 1)),
        atol=1e-5,
    )
    (yaw, place), (want, there) = (
        left_foot(qpos),
        left_foot(motion.qpos),
    )  # the standing foot points and stands where the dance has it
    np.testing.assert_allclose(np.cos(yaw - want[440 + i]), 1, atol=1e-3)
    np.testing.assert_allclose(place, there[440 + i], atol=0.02)


def test_start_only_and_cut_at(motion):
    """--start-only: official starts all at one tick; --cut-at: episodes stop there with a bootstrap, not as a fall."""
    env = DanceEnv(
        EnvConfig(
            envs=64, pool=4, threads=2, official_start_fraction=1.0, start_only=332, cut_at=700
        ),
        motion,
    )
    assert (env.tick == 332).all()
    env.tick[:32] = 699
    a = env.table[env.tick][:, :23] / env.scale
    env.observe()
    _, done, terms = env.step(a, a)
    cut = env.cut[:32]
    assert (
        cut.sum() > 25
        and done[:32].all()
        and env.cut_truth is not None
        and (env.tick[:32] == 332).all()
    )
    assert not env.cut[32:].any()


def test_bank_starts_keep_the_kits_push_times(motion, tmp_path):
    """With --start-only 332 a run taken over at tick 400 is pushed at 442, as the kit does, not 10 ticks after it was taken over."""
    import numpy as np

    path = tmp_path / "bank.npz"
    np.savez(
        path,
        tick=np.array([400]),
        qpos=motion.qpos[400:401],
        qvel=motion.qvel[400:401],
        prev=np.zeros((1, 23), np.float32),
    )
    env = DanceEnv(
        EnvConfig(
            envs=32,
            pool=4,
            threads=2,
            official_start_fraction=1.0,
            start_only=332,
            cut_at=700,
            bank=str(path),
            bank_starts=0.5,
        ),
        motion,
    )
    handed = env.tick == 400
    assert (
        4 < handed.sum() < 28
        and (env.phase[handed] == 68).all()
        and (env.phase[~handed] == 0).all()
    )
    env.push[:] = 0.3
    for tick, hit in ((410, False), (442, True)):
        env.age[:] = torch.where(handed, tick - 400, 5)
        before = env.sim.qvel.clone()
        env.apply_pushes()
        moved = (env.sim.qvel - before).norm(dim=-1) > 0.1
        assert bool(moved[handed].all()) is hit and not moved[~handed].any()


def test_start_late_and_bank_start_ticks(motion, tmp_path):
    """--start-late: official starts at 680 and 1028 only; banked runs keep the push times of the start they came from."""
    import numpy as np

    path = tmp_path / "bank.npz"
    np.savez(
        path,
        tick=np.array([800, 1100]),
        start=np.array([680, 1028]),
        qpos=motion.qpos[[800, 1100]],
        qvel=motion.qvel[[800, 1100]],
        prev=np.zeros((2, 23), np.float32),
    )
    env = DanceEnv(
        EnvConfig(
            envs=64,
            pool=4,
            threads=2,
            official_start_fraction=1.0,
            start_late=True,
            bank=str(path),
            bank_starts=0.4,
        ),
        motion,
    )
    assert set(env.tick.tolist()) == {680, 800, 1028, 1100}
    for tick, phase in ((680, 0), (1028, 0), (800, 120), (1100, 72)):
        assert (env.phase[env.tick == tick] == phase).all()


def test_start_late_with_standing_share(motion):
    env = DanceEnv(
        EnvConfig(
            envs=64, pool=4, threads=2, official_start_fraction=1.0, start_late=True, start_zero=0.4
        ),
        motion,
    )
    assert (
        set(env.tick.tolist()) == {0, 680, 1028}
        and abs(float(env.start_share[0]) - 0.4) < 1e-6
        and float(env.start_share[1]) == 0
    )
