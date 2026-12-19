"""--place-window and --window-starts: the bonus for the heel-to-toe stance (ticks 450 to 1207) and starts from the dance's poses in it."""

import pytest
import torch

from g1dance import kit
from g1dance.env import DanceEnv, EnvConfig
from g1dance.reference import build_motion

pytestmark = pytest.mark.skipif(kit.round_id() != "R2", reason="needs G1_KIT set to the Temple kit")


def make(**kw):
    return DanceEnv(
        EnvConfig(
            envs=300,
            pool=4,
            threads=2,
            lag_fraction=0.25,
            bias_fraction=0.5,
            delay_fraction=0.5,
            place_bonus=2.0,
            place_from=450,
            place_end=1207,
            **kw,
        ),
        build_motion(),
    )


def test_starts_bonus_and_lift():
    env = make(window_starts=0.75)
    env.reset(torch.arange(300))
    inside = ((env.tick >= 450) & (env.tick <= 1207)).float().mean()
    assert inside > 0.75
    env = make(window_starts=1.0)
    env.reset(torch.arange(300))
    assert env.tick.min() >= 450 and env.tick.max() <= 1207 and env.tick.float().std() > 150
    env._placed(env.sim.qpos.float(), env.sim.sensors.float(), env.tick)
    env.observe()
    _, _, terms = env.step(env.table[env.tick][:, :23] / env.scale)
    assert (
        terms["placed"].mean() > 0.75 and terms["in_window"].mean() > 0.95
    )  # right place at the start
    assert (env.start_lift[450:1208] <= 0.015).all() and env.start_lift[640] > 0


def test_outside_the_window_nothing_is_paid():
    env = make()
    q, s = env.sim.qpos.float(), env.sim.sensors.float()
    assert (env._placed(q, s, torch.full((300,), 449)) == 0).all() and (
        env._placed(q, s, torch.full((300,), 1208)) == 0
    ).all()


def test_landing_starts():
    env = make(window_starts=1.0, land_starts=1.0)
    env.reset(torch.arange(300))
    assert env.tick.min() >= 440 and env.tick.max() <= 524
    off = (env.sim.qpos.float()[:, 7:] - env.land_pose[env.tick, 7:30]).abs()
    assert off.max() < 0.06
    env._placed(env.sim.qpos.float(), env.sim.sensors.float(), env.tick)

    from g1dance.model import feet_place, sole_points

    d = (
        feet_place(
            env.land_pose[464:525, 3:7],
            torch.as_tensor(sole_points(env.land_pose[464:525, :30].numpy()), dtype=torch.float32),
        )
        - env.ref_place[464:525]
    )
    print("landing guide against the dance's place, m:", d.norm(dim=-1).max())
    assert d.norm(dim=-1).max() < 0.10


def test_calm_episodes_end_when_the_feet_leave_their_place():
    env = make(window_starts=0.75, calm_starts=0.5, leave_end=0.10)
    env.difficulty = 1.0
    env.reset(torch.arange(300))
    c = env.calm.clone()  # step() resets the ended ones
    assert 0.2 < c.float().mean() < 0.55 and (env.tick[c] >= 450).all()
    for x in (env.noise, env.push, env.bias, env.bias_scale, env.delay, env.lag):
        assert not x[c].any() and x[~c].any()
    env.ref_place = env.ref_place + 0.2  # every foot is now far from its place
    env.tick[:] = 700
    env.observe()
    _, done, terms = env.step(env.table[env.tick][:, :23] / env.scale)
    assert (done == (c | (terms["fell"] > 0))).all() and (
        terms["left"][c] + terms["fell"][c] > 0
    ).all()
