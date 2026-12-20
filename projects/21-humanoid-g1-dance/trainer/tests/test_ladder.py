"""--ladder-fraction: the levels are ladder.py's, episodes get the whole rung, the other episodes stay as without it."""

from pathlib import Path

import numpy as np
import pytest
import torch

from g1dance import kit
from g1dance.env import DanceEnv, EnvConfig
from g1dance.model import ladder_scenario
from g1dance.reference import build_motion

pytestmark = pytest.mark.skipif(kit.round_id() != "R2", reason="needs G1_KIT set to the Temple kit")
BASE = dict(pool=4, threads=2, lag_fraction=0.25, bias_fraction=0.5, delay_fraction=0.5)


@pytest.fixture(scope="module")
def motion():
    return build_motion()


def test_levels_match_the_scoring_ladder():
    import sys

    folder = Path(__file__).resolve().parents[2]
    if not (folder / "ladder.py").exists():
        pytest.skip("scoring script not next to this checkout")
    sys.path.insert(0, str(folder))
    import ladder

    for level, name in ((1, "hard"), (2, "severe/sensor"), (3, "extreme/sensor")):
        ours, (knobs, delay, bias, _) = ladder_scenario(level, 0), ladder.LEVELS[name]
        assert all(abs(ours[k] - v) < 1e-5 for k, v in knobs.items()), name
        assert ours["sensor_lag"] == delay and ours["gyro_bias"] == bias


def test_ladder_episodes_get_their_rung_and_plain_ones_their_own_world(motion):
    env = DanceEnv(EnvConfig(envs=400, ladder_fraction=0.6, ladder_pool=30, **BASE), motion)
    env.difficulty = 1.0
    for top in (1.0, 3.0):
        env.ladder_top = top
        env.reset(torch.arange(400))
        on = env.on_ladder
        assert 0.5 < on.float().mean() < 0.7
        assert (
            (env.delay[on] == 0).all()
            and (env.bias[on][:, 3:] == 0).all()
            and not env.fresh[on].any()
        )
        b = env.bias_scale[on, :1]
        torch.testing.assert_close(env.bias[on, :3].abs(), b.expand(-1, 3))
        torch.testing.assert_close(env.push[on], env.world_push[on])
        assert env.push[on].max() <= (0.2601 if top == 1 else 0.44) and env.lag[on].max() == (
            0 if top == 1 else 2
        )
        for i in range(0, 400, 7):  # the model really stepped is the one the bookkeeping says
            m = env.sim.models[i]
            friction = m.geom_friction[m.geom("pilot_floor").id, 0]
            assert abs(friction - float(env.domain[i, 0])) < 1e-5
            assert (
                abs(m.actuator_gainprm[0, 0] / kit.interface()["kp"][0] - float(env.domain[i, 1]))
                < 1e-5
            )
            if not on[i]:
                assert m is env.sim._bank[i % 4]


def test_two_tick_lag_returns_the_packet_from_two_ticks_ago(motion):
    env = DanceEnv(EnvConfig(envs=8, ladder_fraction=0.5, ladder_pool=6, **BASE), motion)
    env.noise.zero_()
    env.bias.zero_()
    env.push.zero_()
    env.lag[:] = 2
    raw, got = [], []
    for _ in range(4):
        obs, _ = env.observe()
        raw.append(env.seen.clone())
        got.append(torch.cat([obs[:, :6], obs[:, 11:57]], -1))
        env.step(env.table[env.tick][:, :23] / env.scale)
    kept = env.age == 4
    assert kept.any()
    for k, source in enumerate((0, 0, 0, 1)):
        torch.testing.assert_close(got[k][kept], raw[source][kept])


def test_off_by_default_changes_nothing(motion):
    env = DanceEnv(EnvConfig(envs=8, **BASE), motion)
    assert not env.on_ladder.any() and env.lagged.shape[1] == 1 and env.lag.max() <= 1


def test_ladder_zero_moves_only_ladder_episodes_to_the_standing_start(motion):
    env = DanceEnv(
        EnvConfig(envs=64, ladder_fraction=0.6, ladder_pool=6, ladder_zero=0.25, **BASE), motion
    )
    stand, pose, total = np.zeros(2), np.zeros(2), np.zeros(2)
    for _ in range(150):
        env.reset(torch.arange(64))
        for on in (0, 1):
            t = env.tick[env.on_ladder == bool(on)]
            stand[on] += int((t == 0).sum())
            total[on] += len(t)
            pose[on] += int(torch.isin(t, env.starts[1:]).sum())
    share, poses = stand / total, pose / total
    assert abs(share[1] - 0.25) < 0.03 and abs(share[0] - 0.0875) < 0.03
    assert abs(poses[0] - 0.2625) < 0.03 and abs(poses[1] - 0.2625) < 0.03


def test_band_and_short_drills(motion):
    from g1dance.env import SHORT_END

    env = DanceEnv(
        EnvConfig(
            envs=200,
            ladder_fraction=0.6,
            ladder_pool=10,
            ladder_zero=0.5,
            ladder_band=(1.0, 2.0),
            ladder_short=0.5,
            **BASE,
        ),
        motion,
    )
    env.difficulty = 1.0
    env.reset(torch.arange(200))
    on = env.on_ladder
    assert env.push[on].min() >= 0.2599 and env.push[on].max() <= 0.3401 and env.lag[on].max() <= 2
    assert (env.tick[env.short] == 0).all() and env.short.any() and not env.short[~on].any()
    stand = on & (env.tick == 0)
    assert 0.3 < env.short[stand].float().mean() < 0.7
    ids, others = env.short.nonzero().squeeze(-1), (stand & ~env.short).nonzero().squeeze(-1)
    env.tick[stand], env.age[:] = SHORT_END - 1, 50
    last = int((~stand).nonzero()[0])
    env.tick[last] = env.length - 1  # one world ends the dance on the tick another's drill is cut
    env.observe()
    _, done, terms = env.step(torch.zeros(200, 23))
    assert (
        (env.cut[ids] | (terms["fell"][ids] > 0)).all() and env.cut[ids].any() and done[ids].all()
    )
    assert (
        not env.cut[others].any()
        and env.cut_truth.shape[0] == 200
        and done[last]
        and (env.cut_tick[env.cut] == SHORT_END).all()
    )


def test_short_cut_is_bootstrapped(motion):
    from g1dance import train

    env = DanceEnv(
        EnvConfig(
            envs=16,
            ladder_fraction=1.0,
            ladder_pool=6,
            ladder_zero=1.0,
            ladder_band=(1.0, 2.0),
            ladder_short=1.0,
            **BASE,
        ),
        motion,
    )
    net = train.ActorCritic(env.table, env.scale, env.observe()[1].shape[1])
    cfg = train.PPOConfig(horizon=1)
    net.value = lambda truth, row: torch.full((len(truth),), 7.0)
    env.tick[:], env.age[:] = 199, 50
    data, _ = train.collect(env, net, cfg)
    assert env.cut.any()
    torch.testing.assert_close(
        (data["ret"] - data["reward"])[env.cut], torch.full((int(env.cut.sum()),), 0.99 * 7.0)
    )


def test_calm_plain_leaves_the_other_episodes_undisturbed(motion):
    env = DanceEnv(
        EnvConfig(
            envs=200, ladder_fraction=0.5, ladder_pool=6, calm_plain=True, kick_fraction=0.5, **BASE
        ),
        motion,
    )
    env.difficulty = 1.0
    env.reset(torch.arange(200))
    on = env.on_ladder
    for x in (env.noise, env.push, env.bias, env.bias_scale, env.delay, env.lag, env.kick):
        assert (x[~on] == 0).all()
    assert env.push[on].max() > 0 and env.bias[on].abs().max() > 0
