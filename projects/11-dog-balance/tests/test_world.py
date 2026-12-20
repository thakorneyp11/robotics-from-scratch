"""The test's worlds: the same for everybody, never shared between splits, as hard as they say."""

import numpy as np
import pytest
from rfs11.bench import world
from rfs11.bench.arena import Arena
from rfs11.control.hold import Hold
from rfs11.core import plant


def test_worlds_repeat_and_splits_do_not_share():
    assert world.draw("both", 2, 7) == world.draw("both", 2, 7)
    seen = {world.draw("both", 2, n, s).friction for s in world.SPLITS for n in range(50)}
    assert len(seen) == 150


@pytest.mark.parametrize("level", range(6))
def test_the_board_leans_as_far_as_the_rung_says(level):
    w = world.draw("tilt", level, 3)
    lean = np.degrees(np.linalg.norm(world.tilt(w, np.arange(0, 10, 0.01)), axis=-1))
    assert lean.max() == pytest.approx(world.LADDERS["tilt"][level][0], rel=1e-6)
    assert lean[0] == 0


def test_hinge_angles_give_the_lean_they_were_asked_for():
    rng = np.random.default_rng(0)
    for tx, ty in rng.uniform(-0.6, 0.6, (50, 2)):
        normal = plant.board_normal(*plant.board_angles(tx, ty))
        lean = np.hypot(tx, ty)
        np.testing.assert_allclose(
            normal, [np.sin(lean) * tx / lean, np.sin(lean) * ty / lean, np.cos(lean)], atol=1e-6
        )


def test_an_attempt_is_repeatable():
    w = world.draw("both", 1, 0, "tune")
    a = Arena(True)
    first = a.run(Hold(), w)
    a.run(Hold(), world.changed("soft ground", 1, "tune"))  # must leave nothing behind
    again = a.run(Hold(), w)
    assert (first.seconds, first.tilt_rms_deg) == (again.seconds, again.tilt_rms_deg)


def test_a_shove_pushes_the_dog_the_way_it_points():
    w = world.World(on_board=False, shoves=((1.0, 0.6, 0.0, 0.0),), friction=0.3)
    run = Arena(False).run(Hold(), w, record=0.05)
    x = [q[0] for t, q, _ in run.poses if t < 1.3]
    assert x[-1] - x[0] > 0.02


def test_every_change_changes_something():
    """Each number of a World must reach the physics (the trunk's frame has no mass of its own, so
    a shift of its centre of mass once did nothing)."""
    a, plain = Arena(True), world.World(peak_deg=20, waves=world.hand_waves(
        np.random.default_rng(0), 20.0))  # fmt: skip
    base = a.run(Hold(), plain).tilt_rms_deg
    for change in ({"friction": 0.3}, {"wheel_hold": 0.005}, {"soft": True}, {"mass": 1.1},
                   {"payload": 0.2}, {"com": (0.01, 0, 0)}, {"kp": 0.8}, {"drag": 1.5},
                   {"torque": 0.3}, {"stiction": 0.05}, {"zero": (0.03,) * 15}):  # fmt: skip
        assert a.run(Hold(), world.replace(plain, **change)).tilt_rms_deg != base, change
