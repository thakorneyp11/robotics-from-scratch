"""The stages as a whole: a real fall, a real get-up, and balance left alone."""

import common  # noqa: F401  (before mujoco)

import numpy as np
import pytest
from experiments.bench import score, world
from experiments.bench.arena import Arena
from experiments.control.getup import Slowly
from rfs11.bench import world as balance_world


@pytest.fixture(scope="module")
def arena():
    return Arena()


def test_every_contestant_meets_the_same_worlds():
    for name, draw in score.tests().items():
        assert draw(3, "tune") == draw(3, "tune") != draw(3, "test"), name
    assert set(score.CHANGES) < set(score.tests())


def test_a_dog_on_the_floor_stands_up_calmly(arena):
    run = arena.run(score.contestant("slow"), world.draw(world.FLOOR, 1, "tune"), 12.0)
    assert run.down and run.seconds is not None
    assert run.jump < 5 and run.reversals < 1
    assert [p for _, p in run.phases] == ["settle", "get up", "balance"]


def test_balance_alone_stays_down(arena):
    falls = [world.draw(world.FLOOR, n, "tune") for n in range(6)]
    assert sum(arena.run(score.contestant("balance"), w, 5.0).stood for w in falls) <= 2


def test_a_shove_it_can_take_is_left_to_balancing(arena):
    calm = balance_world.draw("shove", 0, 3, "tune")
    dog = score.contestant("recover")
    run = arena.run(dog, world.Fall(shoves=calm.shoves[:1], noise=1), 4.0)
    assert [p for _, p in run.phases] == ["balance"]
    assert not run.down


class Askew(Slowly):
    """Ends away from the stance, as a trained get-up does."""

    def act(self, reading):
        command, verdict = super().act(reading)
        return command + 0.1, verdict


def test_up_again_hands_over_without_a_jump(arena):
    dog = score.contestant("slow")
    dog.getup = Askew(dog.pose)
    run = arena.run(dog, world.draw(world.FLOOR, 1, "tune"), 12.0)
    k = round(next(t for t, p in run.phases if p == "balance") / 0.02)
    step = np.abs(np.diff(run.sent[k - 5 : k + 60], axis=0)).max()
    assert np.degrees(step) < 5
