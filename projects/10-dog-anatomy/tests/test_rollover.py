"""The committed get-up motions, replayed. Needs vendor/, and skips without it."""

import json

import numpy as np
import pytest
from rfs10.core import dog, vendor
from rfs10.core.paths import RESULTS
from rfs10.rollover import audit, motion

pytestmark = pytest.mark.skipif(not vendor.MJCF.exists(), reason="vendor/ not fetched")


@pytest.fixture(scope="module")
def arena():
    return motion.Arena()


@pytest.fixture(scope="module")
def rows():
    return json.loads((RESULTS / "rollover_free.json").read_text())["rows"]


@pytest.mark.parametrize("start", motion.STARTS)
def test_the_rated_torque_motion_still_stands_the_dog_up(arena, rows, start):
    r = audit.best(rows, start, dog.RATED_TORQUE)
    run = arena.run(start, np.array(r["x"]), motion.World(torque=r["torque"]))
    assert run.success
    assert run.peak_torque <= r["torque"] + 1e-6
    assert arena.crossing_share(run.poses, every=5)[0] == 0.0  # no part through another


@pytest.mark.parametrize("start", motion.STARTS)
def test_holding_the_standing_pose_does_not_get_it_up(arena, start):
    """The control: without the motion the dog stays down, so the score means something."""
    span = arena.hi - arena.lo
    still = np.r_[
        np.tile(2 * (arena.stand - arena.lo) / span - 1, motion.KEYS), -np.ones(motion.KEYS)
    ]
    assert not arena.run(start, still, motion.World()).success
