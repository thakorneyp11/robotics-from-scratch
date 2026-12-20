"""--soft-bonus: pays for small command changes of the policy's mean output and for slow joints, inside its window only."""

import pytest
import torch

from g1dance import kit
from g1dance.env import DanceEnv, EnvConfig
from g1dance.reference import build_motion

pytestmark = pytest.mark.skipif(kit.round_id() != "R2", reason="needs G1_KIT set to the Temple kit")


def test_soft_bonus_reads_the_mean_output_inside_the_window():
    env = DanceEnv(
        EnvConfig(
            envs=64,
            pool=4,
            threads=2,
            soft_bonus=0.6,
            soft_window=(0, 2000),
            place_bonus=2.0,
            window_starts=1.0,
            place_from=470,
            place_end=1150,
        ),
        build_motion(),
    )
    env.reset(torch.arange(64))
    hold = env.table[env.tick][:, :23] / env.scale
    env.observe()
    _, done, terms = env.step(hold, hold)
    assert (env.change == 0).all() and terms[
        "in_soft"
    ].mean() == 1  # no change is counted on an episode's first tick
    going = ~done
    env.observe()
    env.step(hold + 0.5 * torch.randn_like(hold), hold)  # sampled noise alone is not a change
    going &= env.age == 2
    assert going.sum() > 30 and env.change[going].max() < 1e-5
    moved = hold.clone()
    moved[:, 15] += 0.3 / env.scale[15]  # one joint, 0.3 rad, inside its limits
    inside = going & ((env.default + env.scale * moved)[:, 15] < env.upper[15])
    env.observe()
    env.step(hold, moved)
    inside &= env.age == 3
    assert inside.any() and torch.allclose(env.change[inside], torch.tensor(0.3), atol=1e-4)


def test_soft_bonus_size_and_window():
    a, b = (
        DanceEnv(
            EnvConfig(envs=32, pool=4, threads=2, soft_bonus=w, soft_window=(440, 520)),
            build_motion(),
        )
        for w in (0.0, 0.6)
    )
    b.sim.qpos[:], b.sim.qvel[:], b.sim.sensors[:] = a.sim.qpos, a.sim.qvel, a.sim.sensors
    for tick, share in ((480, 1.0), (521, 0.0), (439, 0.0)):
        out = []
        for e in (a, b):
            e.tick[:], e.change, e.shift[:] = tick, torch.full((32,), 0.7), 0
            q, v = e.sim.qpos.float(), e.sim.qvel.float().clone()
            v[:, 6:] = 0
            v[:, [15, 16]] = 6.0
            up = torch.tensor([[0.0, 0.0, 1.0]]).expand(32, 3)
            e.prev[:] = 0
            out.append(e._reward(q, v, up, torch.zeros(32, 23))[1])
        assert torch.allclose(
            out[1] - out[0], torch.tensor(0.6 * 0.5 * share), atol=1e-4
        )  # both at our limits: half the bonus


def test_turn_bonus_counts_from_the_episode_start():
    """The whole robot turned in place pays in full; turning after the start costs."""
    import math

    env = DanceEnv(
        EnvConfig(
            envs=16,
            pool=4,
            threads=2,
            turn_bonus=0.35,
            turn_window=(0, 1359),
            place_bonus=1e-9,
            lift_weight=1e-9,
        ),
        build_motion(),
    )
    env.observe()
    env.step(
        env.table[env.tick][:, :23] / env.scale
    )  # the sole sensors are empty before the first step
    q, s, v = env.sim.qpos.float().clone(), env.sim.sensors.float().clone(), torch.zeros(16, 29)
    up = torch.tensor([[0.0, 0.0, 1.0]]).expand(16, 3)

    def turned(a):
        c, n = math.cos(a), math.sin(a)
        p = q.clone()
        w, x, y, z = q[:, 3:7].unbind(-1)
        h, g = math.cos(a / 2), math.sin(a / 2)
        p[:, 3:7] = torch.stack([h * w - g * z, h * x - g * y, h * y + g * x, h * z + g * w], -1)
        r = s.clone()
        pts = s[:, env.sole]
        r[:, env.sole] = torch.stack(
            [c * pts[..., 0] - n * pts[..., 1], n * pts[..., 0] + c * pts[..., 1], pts[..., 2]], -1
        )
        return p, r

    env.tick[:] = 600
    paid = {}
    for start in (0.0, 2.0):
        for later in (0.0, 0.35):
            for age, a in ((0, start), (1, start + later)):
                env.age[:] = age
                p, r = turned(a)
                env.sim.sensors[:] = r
                terms, reward = env._reward(p, v, up, torch.zeros(16, 23))
                paid[start, later] = reward
            assert (
                torch.allclose(terms["foot_turn"], torch.tensor(later), atol=2e-3)
                and torch.allclose(terms["body_turn"], torch.tensor(later), atol=2e-3)
                and torch.allclose(terms["torso_turn"], torch.tensor(later), atol=2e-3)
            )
        assert torch.allclose(
            paid[start, 0.0] - paid[start, 0.35], torch.tensor(0.35 * (1 - math.exp(-1))), atol=2e-3
        )
    import mujoco  # the torso's heading against the model's own kinematics

    from g1dance import kit
    from g1dance.reference import build_motion as motion

    m = (
        kit.model()
        if hasattr(kit, "model")
        else kit.runner().scene(
            kit.asset(), kit.runner().read(kit.kit_dir() / "practice.json")["scenarios"][0]
        )
    )
    d = mujoco.MjData(m)
    body = m.body("torso_link").id
    for k in (100, 434, 500, 900):
        d.qpos[:] = motion().qpos[k]
        mujoco.mj_kinematics(m, d)
        assert (
            abs(
                math.remainder(
                    float(env.ref_turn[k, 2]) - math.atan2(d.xmat[body][3], d.xmat[body][0]),
                    2 * math.pi,
                )
            )
            < 1e-3
        )

    import dataclasses

    env.cfg = dataclasses.replace(env.cfg, turn_joints=True)
    p, r = turned(1.0)
    p[:, 7:] = env.ref_qpos[600, 7:]
    p[:, 7 + env.waist] += 0.35
    p[:, 9] -= 0.2
    env.sim.sensors[:] = r
    terms = env._reward(p, v, up, torch.zeros(16, 23))[0]
    assert torch.allclose(terms["torso_turn"], torch.tensor(0.35), atol=1e-4) and torch.allclose(
        terms["body_turn"], torch.tensor(0.2), atol=1e-4
    )
    env.cfg = dataclasses.replace(env.cfg, turn_weights=(0.1, 0.2, 0.3, 0.2, 0.2))
    env.turn_share = torch.tensor(env.cfg.turn_weights)
    p[:, 13] += 0.1
    p[:, 16] -= 0.4
    terms = env._reward(p, v, up, torch.zeros(16, 23))[0]
    assert torch.allclose(terms["raised_hip"], torch.tensor(0.1), atol=1e-4) and torch.allclose(
        terms["raised_knee"], torch.tensor(0.4), atol=1e-4
    )


def test_toe_out_is_the_angle_between_the_feet():
    import math

    env = DanceEnv(
        EnvConfig(
            envs=16,
            pool=4,
            threads=2,
            turn_bonus=0.6,
            turn_weights=(0.3, 0.2, 0.1, 0.4),
            place_bonus=1e-9,
            lift_weight=1e-9,
        ),
        build_motion(),
    )
    assert all(
        abs(math.degrees(float(env.ref_toe[k])) + 60) < 4 for k in (436, 450, 479, 520, 900)
    )  # 60 degrees out to the right
    env.sim.sensors[:, env.sole.reshape(-1)] = env.place_points[900].reshape(-1).double()
    env.tick[:] = 900
    env.age[:] = 0
    up = torch.tensor([[0.0, 0.0, 1.0]]).expand(16, 3)
    terms = env._reward(
        env.ref_qpos[900].expand(16, -1).clone(), torch.zeros(16, 29), up, torch.zeros(16, 23)
    )[0]
    assert terms["toe_out"].max() < 0.01


def test_ease_bonus_pays_less_the_faster_the_right_foot_comes_down():
    motion, up = build_motion(), torch.tensor([[0.0, 0.0, 1.0]]).expand(16, 3)
    paid = {}
    for w in (0.0, 0.3):
        env = DanceEnv(
            EnvConfig(envs=16, pool=4, threads=2, ease_bonus=w, soft_window=(436, 475)), motion
        )
        env.age[:] = 0
        for k in (435, 445):
            env.tick[:] = k
            for v in (0.0, 0.3, 0.6, -1.0):
                env.sim.sensors[:, env.vel] = 0.0
                env.sim.sensors[:, env.vel[1].reshape(-1, 3)[:, 2]] = -v
                paid[w, k, v] = env._reward(
                    env.ref_qpos[k].expand(16, -1).clone(),
                    torch.zeros(16, 29),
                    up,
                    torch.zeros(16, 23),
                )[1]
    gain = lambda k, v: paid[0.3, k, v] - paid[0.0, k, v]
    for v, want in ((0.0, 0.3), (0.3, 0.3), (0.6, 0.15), (-1.0, 0.3)):
        assert torch.allclose(gain(445, v), torch.tensor(want), atol=1e-4)
    assert gain(435, 0.0).abs().max() < 1e-6
