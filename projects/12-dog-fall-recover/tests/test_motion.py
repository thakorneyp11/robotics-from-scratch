"""The slow motions: smooth whatever the poses, and the same on both sides."""

import common  # noqa: F401  (before mujoco)

import numpy as np
import pytest
from experiments.bench.arena import reversals
from experiments.motion import plan
from experiments.motion.ease import FASTEST, Ease, mirror
from rfs11.control.leveller import Leveller

STANCE = Leveller().pose


def test_ease_starts_and_ends_at_rest_and_never_asks_for_more_than_fastest():
    rng = np.random.default_rng(0)
    for _ in range(50):
        a, b = rng.uniform(-2, 2, (2, 15))
        ease = Ease(a, b, rng.uniform(0, 1))
        path = np.array([ease.at(0.02 * k) for k in range(int(ease.seconds / 0.02) + 2)])
        np.testing.assert_allclose(path[0], a)
        np.testing.assert_allclose(path[-1], b)
        assert np.abs(np.diff(path, axis=0)).max() <= FASTEST * 0.02 + 1e-9


def test_mirror_twice_is_the_same_pose():
    pose = np.random.default_rng(0).normal(size=15)
    np.testing.assert_allclose(mirror(mirror(pose)), pose)
    assert not np.allclose(mirror(pose), pose)


@pytest.mark.parametrize("way", range(len(plan.WAYS)))
def test_every_plan_is_slow_and_ends_in_the_stance(way):
    got = plan.plans(STANCE)[way]
    np.testing.assert_allclose(got[-1], STANCE)
    np.testing.assert_allclose(got[0], plan.FOLD, atol=0.05)
    assert np.degrees(np.abs(np.diff(got, axis=0)).max()) < 5
    assert 1 < len(got) * plan.STEP < 8


def test_which_way_it_lies():
    assert plan.lying(np.array([0, 0, -1.0])) == ("belly", False)
    assert plan.lying(np.array([0, 0.1, 0.99]))[0] == "back"
    left, right = (plan.lying(np.array([0.0, y, 0.0])) for y in (1.0, -1.0))
    assert {left, right} == {("side", False), ("side", True)}


def test_reversals_counts_turns_and_not_noise():
    t = np.arange(0, 2, 0.02)
    assert reversals(np.tile(t[:, None], 15)) == 0
    assert reversals(0.3 * np.sin(2 * np.pi * t)[:, None] + t[:, None] * 0) == 4
    noise = np.random.default_rng(0).uniform(-0.01, 0.01, (100, 15))
    assert reversals(np.tile(t[:, None], 15) + noise) == 0
