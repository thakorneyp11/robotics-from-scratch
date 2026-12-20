"""The holdable one-leg stance changes only the guide motion. Run with G1_KIT pointing at the Temple kit."""

import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from g1dance import kit, lean
from g1dance.env import DanceEnv, EnvConfig
from g1dance.reference import build_motion

pytestmark = pytest.mark.skipif(kit.round_id() != "R2", reason="needs G1_KIT set to the Temple kit")


@pytest.fixture(scope="module")
def motion():
    return build_motion()


@pytest.fixture(scope="module")
def leaned(motion):
    return lean.lean_motion(motion)


def test_stance_foot_stays_put_and_the_ankle_can_hold_the_leaned_pose(motion, leaned):
    kin = lean._Kin()
    a, b, f = max(
        lean._segments(motion.stance), key=lambda s: s[1] - s[0]
    )  # the long left-foot phase
    assert f == 0 and b - a > 200
    inside, need_before = [], []
    for t in range(a + lean.EDGE, b - lean.EDGE + 1):
        kin.pose(motion.qpos[t])
        p0, r0 = kin.data.xpos[kin.foot[f]].copy(), kin.data.xmat[kin.foot[f]].copy()
        kin.pose(leaned.qpos[t])
        np.testing.assert_allclose(kin.data.xpos[kin.foot[f]], p0, atol=1e-9)
        np.testing.assert_allclose(kin.data.xmat[kin.foot[f]], r0, atol=1e-9)
        need, lo, hi = kin.budget(leaned.qpos[t], f)
        inside.append(lo[0] < need[0] < hi[0])
        n0, lo0, hi0 = kin.budget(motion.qpos[t], f)
        need_before.append(lo0[0] < n0[0] < hi0[0])
    assert (
        np.mean(inside) > 0.9 and np.mean(need_before) < 0.1
    )  # the reference does not fit; the leaned stance does


def test_guide_changes_scoring_does_not(motion, leaned):
    plain = DanceEnv(EnvConfig(envs=8, pool=4, threads=2), motion)
    env = DanceEnv(EnvConfig(envs=8, pool=4, threads=2, lean=True), motion)
    assert env.scored_joints.equal(plain.scored_joints)
    assert env.scored_up.equal(plain.scored_up) and plain.scored_up.equal(plain.ref_up)
    assert env.start_qpos.equal(plain.start_qpos) and env.start_qvel.equal(plain.start_qvel)
    assert not env.ref_qpos.equal(plain.ref_qpos) and not env.table.equal(plain.table)
    np.testing.assert_allclose(env.ref_qpos.cpu().numpy(), leaned.qpos, atol=1e-5)
    outside = np.ones(len(motion.qpos), bool)
    for a, b, _ in lean._segments(motion.stance):
        outside[a : b + 1] = False
    np.testing.assert_allclose(leaned.qpos[outside], motion.qpos[outside], atol=1e-12)


def test_retimed_stance_shifts_the_weight_before_lift_off(motion, leaned):
    """--lean-entry 40: the lean is full at lift-off, reached with both feet down at under 0.25 m/s of added pelvis
    motion, the stance foot never moves, the guide never steps a joint faster than the reference does, and nothing
    changes before the entry window."""
    kin = lean._Kin()
    early = lean.lean_motion(motion, entry=40)
    a, b, f = max(lean._segments(motion.stance), key=lambda s: s[1] - s[0])
    shift = np.linalg.norm(early.qpos[:, :2] - motion.qpos[:, :2], axis=1)
    np.testing.assert_allclose(early.qpos[: a - 40], motion.qpos[: a - 40], atol=1e-12)
    assert shift[a] > 0.9 * shift[a + 20] > 0.05 and shift[a] > 2 * np.linalg.norm(
        leaned.qpos[a, :2] - motion.qpos[a, :2]
    )
    assert np.diff(shift[a - 40 : a + 1]).max() * motion.fps < 0.25
    for t in range(a - 40, b + 1):
        kin.pose(motion.qpos[t])
        p0 = kin.data.xpos[kin.foot[f]].copy()
        kin.pose(early.qpos[t])
        np.testing.assert_allclose(kin.data.xpos[kin.foot[f]], p0, atol=1e-9)
    assert (
        np.abs(np.diff(early.qpos[:, 7:], axis=0)).max()
        <= np.abs(np.diff(motion.qpos[:, 7:], axis=0)).max() + 1e-9
    )


@pytest.mark.skipif(
    not __import__("torch").cuda.is_available(), reason="the assist force needs the GPU backend"
)
def test_assist_pushes_up_only_on_one_foot_ticks_and_fades(motion):
    import torch

    env = DanceEnv(
        EnvConfig(envs=8, pool=4, device="cuda:0", official_start_fraction=1.0, assist=0.3), motion
    )
    zero = torch.zeros(8, 23, device=env.device)
    for tick, share in ((300, 0.3), (100, 0.0)):
        env.tick[:] = tick
        env.age[:] = 50
        env.step(zero)
        np.testing.assert_allclose(
            env.sim.xfrc[:, 1, 2].float().cpu().numpy(),
            (share * env.weight).cpu().numpy(),
            rtol=1e-5,
        )
    env.assist_scale = 0.0
    env.tick[:] = 300
    env.step(zero)
    assert env.sim.xfrc[:, 1, 2].abs().max().item() == 0.0


def test_pose_and_pump_costs_charge_only_the_one_leg_stand(motion):
    """--pose-cost: legs 15 deg from the guide on every joint cost pose_cost * 10/9.5 on a one-foot tick, nothing on a
    two-feet tick or at the guide pose. --pump-cost: only the standing leg's speed beyond the guide's is charged."""
    import torch

    kw = dict(envs=4, pool=2, threads=2, lean=True, lean_entry=40, official_start_fraction=1.0)
    base = DanceEnv(EnvConfig(**kw), motion)
    env = DanceEnv(EnvConfig(**kw, pose_cost=0.4, pump_cost=0.2), motion)
    action = torch.zeros(4, 23)
    for e in (base, env):
        e.tick[:] = torch.tensor([300, 300, 100, 300])
        e.age[:] = 50
    qpos, qvel = env.ref_qpos[env.tick].clone(), env.ref_qvel[env.tick].clone()
    qpos[[1, 2], 7:19] += np.radians(15.0)
    qvel[3, 6:12] = (
        env.ref_qvel[300, 6:12] + torch.sign(env.ref_qvel[300, 6:12]) * 1.5
    )  # standing (left) leg 1.5 rad/s faster
    qvel[3, 12:18] += 3.0  # swing leg: not charged
    up = env.ref_up[env.tick]
    _, r0 = base._reward(qpos, qvel, up, action)
    _, r1 = env._reward(qpos, qvel, up, action)
    extra = (r0 - r1).numpy()
    assert motion.stance[300].tolist() == [True, False] and motion.stance[100].tolist() == [
        True,
        True,
    ]
    np.testing.assert_allclose(extra, [0.0, 0.4 * 10 / 9.5, 0.0, 0.2 * 1.5], atol=1e-4)


def test_cross_cost_charges_only_the_raised_legs_hip_yaw_and_roll(motion):
    """--cross-cost: on a left-foot tick, the right hip yaw and roll 15 deg off the guide cost cross_cost * 10/9.5; the same
    offset on the standing (left) hip or on the right knee costs nothing, and so does a two-feet tick."""
    import torch

    kw = dict(envs=4, pool=2, threads=2, lean=True, lean_entry=40, official_start_fraction=1.0)
    base, env = (
        DanceEnv(EnvConfig(**kw), motion),
        DanceEnv(EnvConfig(**kw, cross_cost=0.25), motion),
    )
    for e in (base, env):
        e.tick[:] = torch.tensor([300, 300, 300, 100])
        e.age[:] = 50
    qpos, qvel = env.ref_qpos[env.tick].clone(), env.ref_qvel[env.tick].clone()
    d = np.radians(15.0)
    qpos[0, 7 + 7] += d
    qpos[0, 7 + 8] += d  # right hip roll and yaw
    qpos[1, 7 + 1] += d
    qpos[1, 7 + 2] += d
    qpos[1, 7 + 9] += d  # left hip roll, yaw; right knee
    qpos[3, 7 + 7] += d
    qpos[3, 7 + 8] += d  # two-feet tick
    up, action = env.ref_up[env.tick], torch.zeros(4, 23)
    extra = (
        base._reward(qpos, qvel, up, action)[1] - env._reward(qpos, qvel, up, action)[1]
    ).numpy()
    np.testing.assert_allclose(extra, [0.25 * 10 / 9.5, 0.0, 0.0, 0.0], atol=1e-4)


def test_cross_bonus_rewards_the_raised_hip_near_the_guide(motion):
    """--cross-bonus 1: at the guide the raised leg earns 1.4 per one-foot tick; 15 deg off on yaw and roll earns 0.7;
    the standing hip off by 15 deg still earns 1.4; a two-feet tick earns nothing."""
    import torch

    kw = dict(envs=4, pool=2, threads=2, lean=True, lean_entry=40, official_start_fraction=1.0)
    base, env = (
        DanceEnv(EnvConfig(**kw), motion),
        DanceEnv(EnvConfig(**kw, cross_bonus=1.0), motion),
    )
    for e in (base, env):
        e.tick[:] = torch.tensor([300, 300, 300, 100])
        e.age[:] = 50
    qpos, qvel = env.ref_qpos[env.tick].clone(), env.ref_qvel[env.tick].clone()
    d = np.radians(15.0)
    qpos[1, 7 + 7] += d
    qpos[1, 7 + 8] += d  # right (raised) hip roll and yaw
    qpos[2, 7 + 1] += d
    qpos[2, 7 + 2] += d  # left (standing) hip roll and yaw
    up, action = env.ref_up[env.tick], torch.zeros(4, 23)
    gain = (
        env._reward(qpos, qvel, up, action)[1] - base._reward(qpos, qvel, up, action)[1]
    ).numpy()
    np.testing.assert_allclose(gain, [1.4, 0.7, 1.4, 0.0], atol=1e-4)


def test_guide_nudge_mask_and_term(motion):
    """--guide-nudge: the mask marks the raised hip's roll and yaw on one-foot ticks only (the loss term itself is not
    tested here)."""
    import torch

    from g1dance.train import nudge_mask

    m = nudge_mask(torch.as_tensor(motion.stance))
    assert m[300].nonzero().flatten().tolist() == [7, 8] and m[
        500
    ].nonzero().flatten().tolist() == [1, 2]
    assert m[100].sum() == 0 and m[450].sum() == 0
    b = nudge_mask(torch.as_tensor(motion.stance), both_rolls=True)
    assert b[300].nonzero().flatten().tolist() == [1, 7, 8] and b[
        500
    ].nonzero().flatten().tolist() == [1, 2, 7]
    assert b[100].sum() == 0 and b[450].sum() == 0


def test_foot_bonus_scores_the_feet_gap_in_the_pelvis_frame(motion):
    """--foot-bonus 1: at the guide the bonus is 1.0 on ticks 202-523 and 0 outside; turning and moving the whole robot
    leaves it unchanged (pelvis frame); a raised hip rolled out by 20 deg earns clamp(1 - |gap change| / 0.30, 0, 1)."""
    import math

    import torch

    from g1dance.model import feet_gap, sole_points

    kw = dict(
        envs=4,
        pool=2,
        threads=2,
        lean=True,
        lean_entry=40,
        official_start_fraction=1.0,
        lift_weight=0.5,
    )
    env = DanceEnv(EnvConfig(**kw, foot_bonus=1.0), motion)
    k = torch.tensor([300, 300, 300, 100])
    env.tick[:] = k
    q = env.ref_qpos[k].clone().double().numpy()
    turn = 0.7  # whole robot: 0.7 rad more yaw, 1 m along x
    yaw = 2 * math.atan2(q[1, 6], q[1, 3]) + turn
    q[1, 3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    q[1, 0] += 1.0
    q[2, 7 + 7] -= math.radians(20)  # right (raised at 300) hip roll, outward
    sensors = env.sim.sensors.clone()
    pts = torch.as_tensor(sole_points(q), dtype=sensors.dtype)
    for i in range(4):
        sensors[i, env.sole] = pts[i]
    env.sim.sensors = sensors
    near = env._foot_near(torch.as_tensor(q, dtype=torch.float32), sensors.float(), k).numpy()
    want = max(
        0.0,
        1 - abs(feet_gap(q[2:3])[0] - feet_gap(env.ref_qpos[300:301].double().numpy())[0]) / 0.30,
    )
    assert 0.05 < want < 0.95
    np.testing.assert_allclose(near, [1.0, 1.0, want, 0.0], atol=1e-3)
    env.cfg = replace(env.cfg, foot_width=0.60, foot_end=1099)  # wider reach, longer window
    k2 = torch.tensor([300, 300, 300, 800])
    near = env._foot_near(torch.as_tensor(q, dtype=torch.float32), sensors.float(), k2).numpy()
    np.testing.assert_allclose(near[:3], [1.0, 1.0, 1 - (1 - want) / 2], atol=1e-3)
    assert near[3] > 0


def test_balance_bonus_reads_the_centre_of_mass_over_the_standing_foot(motion):
    """1.0 in the guide's pose on one-foot ticks, also with the whole robot turned and moved; 0 with both feet down; the
    stated curve when the body is shifted d metres over the same foot."""
    import math

    import mujoco
    import torch

    from g1dance.model import _sensor_asset, com_index

    env = DanceEnv(
        EnvConfig(envs=5, pool=2, threads=2, lean=True, lean_entry=40, balance_bonus=1.0), motion
    )
    k = torch.tensor([300, 300, 300, 100, 500])
    q = env.ref_qpos[k].double().numpy().copy()
    yaw = 2 * math.atan2(q[1, 6], q[1, 3]) + 0.7
    q[1, 3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    q[1, 0] += 1.0
    tilt = env.ref_qpos[300, 3:7].double().numpy()
    m = mujoco.MjModel.from_xml_path(str(_sensor_asset()))
    d = mujoco.MjData(m)
    sensors = torch.zeros(5, m.nsensordata)
    for i, pose in enumerate(q):
        d.qpos[:] = pose if i != 1 else np.concatenate([pose[:3], _turn(tilt, 0.7), pose[7:]])
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_sensorPos(m, d)
        sensors[i] = torch.as_tensor(d.sensordata.copy())
    sensors[2, com_index(m)[1]] += 0.05  # the body 5 cm to the side, feet where they were
    near = env._balance(sensors, k).numpy()
    want = 0.5 * (1 - 0.05 / 0.25) + 0.5 * math.exp(-((0.05 / 0.04) ** 2))
    np.testing.assert_allclose(near, [1.0, 1.0, want, 0.0, 1.0], atol=2e-3)


def test_balance_from_also_pays_the_lead_in_for_the_first_standing_foot(motion):
    """--balance-from adds the ticks up to the first one-foot tick, for that stand's (left) foot, and changes no other tick."""
    import torch

    plain, lead = (
        DanceEnv(
            EnvConfig(
                envs=2,
                pool=2,
                threads=2,
                lean=True,
                lean_entry=40,
                balance_bonus=1.0,
                balance_from=b,
            ),
            motion,
        )
        for b in (0, 162)
    )
    first = int(plain.one_foot.argmax())
    assert first == 202 and plain.balance_feet[:first].sum() == 0
    assert torch.equal(
        lead.balance_feet[162:first], torch.tensor([[1.0, 0.0]]).expand(first - 162, 2)
    )
    assert lead.balance_feet[:162].sum() == 0 and torch.equal(
        lead.balance_feet[first:], plain.balance_feet[first:]
    )


def _turn(quat, yaw):
    from scipy.spatial.transform import Rotation

    r = Rotation.from_euler("z", yaw) * Rotation.from_quat(quat[[1, 2, 3, 0]])
    return r.as_quat()[[3, 0, 1, 2]]


def test_hold_drill_starts_and_ends_where_it_should(motion):
    """Starts sit in the guide's pose at ticks 215-400; an episode ends when the raised foot lands, at 430, or on a fall."""
    import torch

    env = DanceEnv(
        EnvConfig(
            envs=16, pool=2, threads=2, lean=True, lean_entry=40, balance_bonus=1.0, hold_drill=True
        ),
        motion,
    )
    assert env.tick.min() >= 215 and env.tick.max() <= 400
    np.testing.assert_allclose(
        env.sim.qpos[:, 7:].numpy(), env.ref_qpos[env.tick, 7:].numpy(), atol=1e-5
    )
    ends = {"held": 0, "touched": 0, "fell": 0}
    for _ in range(230):
        before = env.tick.clone()
        _, done, terms = env.step(torch.zeros(16, 23) + env.table[env.tick][:, :23] / env.scale)
        out = sum(terms[n] for n in ends)
        assert torch.equal(out > 0, done) and (before < 430).all()
        for n in ends:
            ends[n] += int(terms[n].sum())
        assert (terms["held"] * (before != 429)).sum() == 0
    assert sum(ends.values()) > 16
    print(ends)


def test_shifted_support_moves_only_the_standing_ankle(motion):
    early = lean.lean_motion(motion, entry=40)
    new = lean.shift_support(early, 0.035, 0.0075, 40)
    kin = lean._Kin()
    for t in (202, 215, 230, 260, 320, 430, 434):
        np.testing.assert_allclose(
            kin.com_from_ankle(new.qpos[t], 0)[: 1 if t < 220 else 2],
            [0.035, 0.0075][: 1 if t < 220 else 2],
            atol=1e-5,
        )
        kin.pose(early.qpos[t])
        p0 = kin.data.xpos[kin.foot[0]].copy()
        kin.pose(new.qpos[t])
        np.testing.assert_allclose(kin.data.xpos[kin.foot[0]], p0, atol=1e-9)
    other = [j for j in range(23) if j not in kin.ank[0]]
    np.testing.assert_allclose(new.qpos[:, 7:][:, other], early.qpos[:, 7:][:, other], atol=1e-12)
    np.testing.assert_allclose(new.qpos[:162], early.qpos[:162], atol=1e-12)
    assert (new.qpos[:, 7:] >= kin.lim[:, 0] - 1e-9)[150:460, kin.ank[0]].all() and (
        new.qpos[:, 7:] <= kin.lim[:, 1] + 1e-9
    )[150:460, kin.ank[0]].all()


def test_drill_from_both_feet_down(motion):
    """Starts from tick 150; the right foot may touch until 215; the balance bonus runs from 162; jitter disturbs the start."""
    import torch

    env = DanceEnv(
        EnvConfig(
            envs=32,
            pool=2,
            threads=2,
            lean=True,
            lean_entry=40,
            lean_ahead=0.035,
            balance_bonus=1.0,
            hold_drill=True,
            drill_start=150,
            balance_from=162,
        ),
        motion,
    )
    feet = env.balance_feet
    assert (
        feet[:162].sum() == 0
        and (feet[162:435] == torch.tensor([1.0, 0.0])).all()
        and (feet[480:524] == torch.tensor([0.0, 1.0])).all()
    )
    # starts: a share exactly at 215, the rest spread from drill_start to drill_last
    spread = DanceEnv(
        EnvConfig(
            envs=400,
            pool=2,
            threads=2,
            lean=True,
            lean_entry=40,
            balance_bonus=1.0,
            hold_drill=True,
            drill_start=150,
            drill_last=215,
            drill_stand_share=0.3,
        ),
        motion,
    ).tick
    assert (
        spread.min() >= 150 and spread.max() == 215 and 0.2 < (spread == 215).float().mean() < 0.42
    )
    env.drill_from = (150, 150)
    env.drill_jitter = 2.0
    env.reset(torch.arange(32))
    off = (env.sim.qpos[:, 7:] - env.ref_qpos[150, 7:]).abs().max()
    assert 0.05 < off <= 0.1 + 1e-6
    for _ in range(30):
        tick = env.tick.clone()
        _, done, terms = env.step(torch.zeros(32, 23) + env.table[env.tick][:, :23] / env.scale)
        assert (terms["touched"] * (tick < 215)).sum() == 0


def test_drill_from_the_standing_start(motion):
    env = DanceEnv(
        EnvConfig(
            envs=400,
            pool=2,
            threads=2,
            lean=True,
            lean_entry=40,
            balance_bonus=1.0,
            hold_drill=True,
            drill_start=1,
            drill_last=215,
            drill_stand_share=0.3,
            drill_zero_share=0.4,
        ),
        motion,
    )
    zero = env.tick == 0
    assert 0.3 < zero.float().mean() < 0.5
    np.testing.assert_allclose(
        env.sim.qpos[zero][:, 7:].numpy(),
        env.start_qpos[0, 7:].expand(int(zero.sum()), 23).numpy(),
        atol=1e-5,
    )


def test_flat_sole_keeps_the_right_foot_planted_until_lift_off(motion):
    from g1dance.model import sole_heights

    guide = lean.shift_support(lean.lean_motion(motion, entry=40), 0.035, 0.0075, 40)
    flat = lean.flat_sole(guide, motion, 201)
    np.testing.assert_allclose(
        sole_heights(flat.qpos)[150:202, 1], sole_heights(motion.qpos)[150:202, 1], atol=3e-3
    )  # 2.8 mm off at tick 198
    np.testing.assert_allclose(flat.qpos[214:], guide.qpos[214:], atol=1e-9)
    rest = [j for j in range(23) if not 6 <= j < 12]
    np.testing.assert_allclose(flat.qpos[:, 7:][:, rest], guide.qpos[:, 7:][:, rest], atol=1e-12)


def test_walking_range_places_the_starts_and_the_check_leaves_the_drill_as_it_was(motion):
    import torch

    from g1dance.train import held_from

    env = DanceEnv(
        EnvConfig(
            envs=400,
            pool=2,
            threads=4,
            lean=True,
            lean_entry=40,
            balance_bonus=1.0,
            hold_drill=True,
        ),
        motion,
    )
    env.drill_walk, env.drill_jitter = 180, 1.0
    env.reset(torch.arange(400))
    early = env.tick < 190
    assert env.tick.min() == 180 and env.tick.max() == 215 and 0.55 < early.float().mean() < 0.75
    seen = []

    class Frozen:  # holds the guide's pose: counts the steps and the start tick the check really uses
        def act(self, obs, row):
            seen.append(env.tick.clone())
            return row[:, :23] / env.scale

    share = held_from(env, Frozen(), 425)
    assert len(seen) == 5 and (seen[0] == 425).all() and 0.9 < share <= 1.0
    assert (env.drill_walk, env.drill_jitter, env.drill_from) == (
        180,
        1.0,
        (215, 400),
    ) and env.tick.max() <= 215


def test_landing_guide(motion):
    """Right foot down at its place in the dance from tick 450, left foot down until 464 and up by 480, the centre of mass 3.5 cm
    ahead of the right ankle in 480-523, and nothing before tick 438 changed."""
    from g1dance.model import sole_heights

    guide = lean.shift_support(lean.lean_motion(motion, entry=40), 0.035, 0.0075, 40)
    new = lean.land(guide, motion, 450, 464)
    h, ref = sole_heights(new.qpos), sole_heights(motion.qpos)
    np.testing.assert_allclose(h[450:461, 1], ref[450:461, 1], atol=2e-3)
    np.testing.assert_allclose(h[456:465, 0], ref[456:465, 0], atol=2e-3)
    assert h[480:515, 0].min() > 0.03
    np.testing.assert_allclose(new.qpos[:438], guide.qpos[:438], atol=1e-12)
    kin = lean._Kin()
    np.testing.assert_allclose(
        [kin.com_from_ankle(new.qpos[t], 1) for t in (482, 500, 523)],
        [[0.035, -0.0075]] * 3,
        atol=1e-4,
    )
    assert (new.qpos[:, 7:] <= kin.lim[:, 1] + 1e-6)[430:524].all() and (
        new.qpos[:, 7:] >= kin.lim[:, 0] - 1e-6
    )[430:524].all()


def test_drill_past_the_stand_lets_the_raised_foot_land(motion):
    import torch

    env = DanceEnv(
        EnvConfig(
            envs=64,
            pool=2,
            threads=4,
            lean=True,
            lean_entry=40,
            lean_ahead=0.035,
            land=(450, 464),
            balance_bonus=1.0,
            hold_drill=True,
            drill_start=440,
            drill_last=440,
            drill_end=470,
        ),
        motion,
    )
    ended, touches = torch.zeros(64, dtype=torch.bool), 0
    for _ in range(30):
        _, done, terms = env.step(env.table[env.tick][:, :23] / env.scale)
        touches += int(terms["touched"].sum())
        ended |= terms["held"] > 0
    assert touches == 0 and ended.float().mean() > 0.5


def test_place_bonus_pays_for_the_raised_foot_at_its_crossed_place(motion):
    """--place-bonus: 1 at the guide whichever way the robot faces, 1 - d / width when the raised foot is d off in any
    horizontal direction, 0 outside ticks 215-434."""
    import math

    import torch

    from g1dance.model import sole_points

    env = DanceEnv(
        EnvConfig(
            envs=5, pool=2, threads=2, lean=True, lean_entry=40, hold_drill=True, place_bonus=2.0
        ),
        motion,
    )
    k = torch.tensor([300, 300, 300, 100, 440])
    q = env.ref_qpos[k].clone().double().numpy()
    yaw = math.radians(50)  # the whole robot turned 50 degrees and moved
    turn, (w, x, y, z) = (math.cos(yaw / 2), math.sin(yaw / 2)), q[1, 3:7].copy()
    q[1, 3:7] = [
        turn[0] * w - turn[1] * z,
        turn[0] * x - turn[1] * y,
        turn[0] * y + turn[1] * x,
        turn[0] * z + turn[1] * w,
    ]
    q[1, :2] += 1.0
    sensors = env.sim.sensors.clone().float()
    pts = torch.as_tensor(sole_points(q), dtype=torch.float32)
    pts[2, 1, :, :2] += torch.tensor([0.12, -0.09])  # 15 cm off
    for i in range(5):
        sensors[i, env.sole] = pts[i]
    near = env._placed(torch.as_tensor(q, dtype=torch.float32), sensors, k).numpy()
    np.testing.assert_allclose(near, [1.0, 1.0, 1 - 0.15 / 0.50, 0.0, 0.0], atol=1e-3)
    env.cfg = replace(env.cfg, place_height=True, place_end=470)
    pts[0, 1, :, 2] += 0.10  # 10 cm too high
    sensors[0, env.sole] = pts[0]
    near = env._placed(torch.as_tensor(q, dtype=torch.float32), sensors, k).numpy()
    np.testing.assert_allclose(near, [1 - 0.10 / 0.50, 1.0, 1 - 0.15 / 0.50, 0.0, 1.0], atol=1e-3)


def test_ramp_all_turns_the_hidden_faults_on_with_the_ramp(motion):
    import torch

    env = DanceEnv(
        EnvConfig(
            envs=2000,
            pool=2,
            threads=2,
            lag_fraction=0.5,
            delay_fraction=0.5,
            delay_max=1,
            bias_fraction=0.5,
            ramp_all=True,
        ),
        motion,
    )
    share = lambda: [
        float(x.float().mean()) for x in (env.lag, env.delay > 0, env.bias.abs().sum(-1) > 0)
    ]
    assert share() == [0.0, 0.0, 0.0]  # the first reset is at difficulty 0
    env.difficulty = 1.0
    env.reset(torch.arange(2000))
    assert all(0.4 < s < 0.6 for s in share())


def test_noise_level_sets_the_share_and_the_ramp(motion):
    env = DanceEnv(
        EnvConfig(envs=512, pool=4, threads=2, noise_level=0.012, noise_share=0.7, push_scale=0.0),
        motion,
    )
    env.difficulty = 1.0
    env.reset(torch.arange(512))
    full = env.noise.squeeze(-1).isclose(torch.tensor(0.012))
    assert (
        0.6 < full.float().mean() < 0.8
        and env.noise[~full].max() <= 0.006
        and env.push.abs().max() == 0
    )
    env.difficulty = 0.5
    env.reset(torch.arange(512))
    assert env.noise.max().isclose(torch.tensor(0.006))


def test_touch_ticks_lets_the_raised_foot_come_down_for_a_while(motion):
    """Standing on both feet inside the lift window: the episode runs on for touch_ticks ticks and no place, soft or turn bonus is paid; without the option the first touch ends it."""

    def stand(ticks, steps):
        env = DanceEnv(
            EnvConfig(
                envs=8,
                pool=2,
                threads=2,
                lean=True,
                lean_entry=40,
                balance_bonus=0.0,
                place_bonus=2.0,
                soft_bonus=0.4,
                soft_window=(230, 434),
                turn_bonus=0.6,
                turn_window=(130, 445),
                hold_drill=True,
                drill_start=1,
                drill_last=1,
                touch_ticks=ticks,
            ),
            motion,
        )
        pose = env.ref_qpos[0].expand(8, -1).clone()
        env.sim.set_state(torch.arange(8), pose, torch.zeros(8, 29))
        env.tick[:], env.age[:] = 250, 60
        hold = ((env.ref_qpos[0, 7:] - env.default) / env.scale).expand(8, -1)
        out = [env.step(hold) for _ in range(steps)]
        return (
            torch.stack([d for _, d, _ in out]),
            torch.stack([r for r, _, _ in out]),
            [t for _, _, t in out],
        )

    done, _, _ = stand(0, 2)
    assert done.any(0).all()
    done, free, terms = stand(6, 8)
    assert not done[:6].any() and done.any(0).all()
    assert all(
        float(t["foot_up"].sum()) == 0 and float(t["in_lift"].sum()) == 8 for t in terms[1:5]
    )
    assert free[2:5].max() < 1.9  # score and shaping only: the three bonuses could add up to 3


def test_push_level_sets_the_share_and_the_ramp(motion):
    env = DanceEnv(EnvConfig(envs=512, pool=4, threads=2, push_level=0.13, push_share=0.5), motion)
    env.difficulty = 1.0
    env.reset(torch.arange(512))
    full = env.push.squeeze(-1).isclose(torch.tensor(0.13))
    assert 0.4 < full.float().mean() < 0.6 and env.push.max() <= 0.1301
    env.difficulty = 0.5
    env.reset(torch.arange(512))
    assert env.push.max().isclose(torch.tensor(0.065))


def test_upright_bonus_pays_for_the_guides_lean_only(motion):
    """Full pay at the guide's lean whatever the heading; about half the linear part at 7.5 deg off; nothing outside the window."""
    env = DanceEnv(
        EnvConfig(envs=4, pool=2, threads=2, lean=True, lean_entry=40, upright_bonus=1.0), motion
    )
    none = DanceEnv(EnvConfig(envs=4, pool=2, threads=2, lean=True, lean_entry=40), motion)

    def pay(deg, yaw, tick):
        q = env.ref_qpos[tick].expand(4, -1).clone()
        a, y = math.radians(deg) / 2, math.radians(yaw) / 2

        def mul(p, o):
            w, v, b, c = p
            W, X, Y, Z = o.unbind(-1)
            return torch.stack(
                [
                    w * W - v * X - b * Y - c * Z,
                    w * X + v * W + b * Z - c * Y,
                    w * Y - v * Z + b * W + c * X,
                    w * Z + v * Y - b * X + c * W,
                ],
                -1,
            )

        q[:, 3:7] = mul(
            (math.cos(y), 0, 0, math.sin(y)), mul((math.cos(a), math.sin(a), 0, 0), q[:, 3:7])
        )
        out = []
        for e in (env, none):
            e.tick[:] = tick
            e.age[:] = 60
            up = torch.zeros(4, 3)
            up[:, 2] = 1
            out.append(e._reward(q, torch.zeros(4, 29), up, e.prev)[1])
        return float((out[0] - out[1]).mean())

    assert abs(pay(0, 0, 300) - 1) < 2e-2 and abs(pay(0, 90, 300) - 1) < 2e-2
    assert (
        abs(pay(7.5, 0, 300) - (0.25 + 0.5 * math.exp(-((7.5 / 4) ** 2)))) < 2e-2
        and abs(pay(0, 0, 200)) < 1e-4
    )
