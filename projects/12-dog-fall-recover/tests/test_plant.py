"""The solid dog: its stand-in shapes against 10's test on the real surfaces."""

import common  # noqa: F401  (before mujoco)

import mujoco
import numpy as np
import pytest
from experiments.core import plant as solid
from rfs10.rollover.clearance import Clearance
from rfs11.core import plant


@pytest.fixture(scope="module")
def dog():
    m = solid.dog_spec().compile()
    adr = [m.jnt_qposadr[m.joint(j).id] for j in plant.JOINTS]
    return m, mujoco.MjData(m), adr


def posed(dog, pose):
    m, d, adr = dog
    mujoco.mj_resetData(m, d)
    d.qpos[adr] = pose
    mujoco.mj_forward(m, d)
    return d


def part(m, g: int) -> str:
    name = m.geom(g).name
    return "base" if name in solid.TRUNK else name.removesuffix("_collision")


def test_standing_dogs_do_not_touch_themselves(dog):
    for pose in (plant.STAND, plant.BRACED):
        assert posed(dog, pose).ncon == 0


def test_stand_in_shapes_meet_where_the_surfaces_do(dog):
    m = dog[0]
    exact, rng = Clearance(m), np.random.default_rng(0)
    ids = [m.joint(j).id for j in plant.JOINTS]
    real, found = 0, 0
    for _ in range(150):  # joints anywhere at all, far messier than any get-up
        d = posed(dog, rng.uniform(*m.jnt_range[ids].T))
        want = {tuple(sorted(pair)) for pair in exact.crossings(d)}
        got = {tuple(sorted((part(m, a), part(m, b))))
               for (a, b), gap in zip(d.contact.geom[: d.ncon], d.contact.dist[: d.ncon],
                                      strict=True) if gap < 0}  # fmt: skip
        real, found = real + len(want), found + len(want & got)
    assert real > 200
    assert found / real > 0.9
