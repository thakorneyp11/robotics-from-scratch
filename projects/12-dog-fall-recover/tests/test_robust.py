"""The errors the real dog may add, and the dog link's gate in the simulator."""

import dataclasses

import common  # noqa: F401  (before mujoco)

import numpy as np
import pytest
from rfs10.link import client
from rfs12.bench import arena as arena_module
from rfs12.bench import robust, score, world
from rfs12.bench.arena import Arena, Estimate, Gate


@pytest.fixture(scope="module")
def arena():
    return Arena()


def test_each_error_changes_only_its_own_part_of_the_plain_twin():
    plain = world.draw("2.5", 4, "test")
    fields = {f.name for f in dataclasses.fields(world.Fall)}
    for name, draw in robust.tests().items():
        w = draw(4, "test")
        changed = {f for f in fields if getattr(w, f) != getattr(plain, f)}
        if name.endswith("2.5 N·s"):
            assert changed and changed <= {"gyro_bias", "gyro_dead", "lost", "play", "estimate",
                                           "bumps", "link"}, name  # fmt: skip
        assert draw(4, "test") == w != draw(4, "tune"), name
    assert set(robust.tests()).isdisjoint(score.tests())


def test_the_firmware_filter_settles_on_the_truth_at_rest():
    down = np.array([0.3, -0.4, -0.866])
    down = 9.81 * down / np.linalg.norm(down)
    e = Estimate(np.array([0.0, 0.0, -9.81]))  # calibrated level, then tilted and held still
    for _ in range(2000):
        e.update(down, np.zeros(3), arena_module.DT)
    assert e.gravity() == pytest.approx(down / 9.81, abs=1e-3)


def test_the_gate_keeps_the_links_rules():
    big, zero = np.radians(np.full(15, 60.0)), np.zeros(15)
    g = Gate("RECOVERY")
    first = g(big, zero, 0.0, "catch")  # no fast window in RECOVERY, even when catching
    assert np.degrees(first).max() == pytest.approx(client.RECOVERY.step_deg)
    g = Gate("WITH_CATCH")
    low = g(-big, zero, 0.0, "catch")  # opens the window
    assert np.all(low >= g.lo) and np.allclose(low, np.maximum(-big, g.lo))
    high = g(big, zero, 0.5, "catch")  # still open
    assert np.allclose(high, np.minimum(big, g.hi))
    late = g(-big, zero, client.WITH_CATCH.fast_s + 0.01, "catch")  # closed
    assert np.degrees(np.abs(late - high)).max() == pytest.approx(client.WITH_CATCH.step_deg)
    assert np.degrees(np.abs(g(big, zero, 1.0, "balance") - late)).max() == pytest.approx(5.0)


def test_a_dog_on_the_floor_gets_up_through_the_links_gate(arena):
    w = dataclasses.replace(world.draw(world.FLOOR, 1, "tune"), link="RECOVERY")
    run = arena.run(score.contestant("slow"), w, 12.0)
    assert run.down and run.seconds is not None
    assert np.degrees(np.abs(np.diff(run.sent, axis=0))).max() <= client.RECOVERY.step_deg + 1e-6


def test_the_filter_copy_follows_a_tumble_on_the_gyro_alone(arena, monkeypatch):
    """With no pull towards the accelerometer, only the turn rates move the estimate: if their
    frame or sign were wrong, it would lose the dog as it rolls over."""
    monkeypatch.setattr(arena_module, "TILT_TAU", 1e9)
    w = dataclasses.replace(world.draw("4.0", 0, "tune"), estimate=True)
    run = arena.run(score.contestant("balance"), w, 3.0)
    true = -arena.data.xmat[arena.base].reshape(3, 3)[2]
    assert run.toppled and true[2] > 0.5  # upside down
    assert np.degrees(np.arccos(np.clip(true @ arena.estimate.gravity(), -1, 1))) < 3
