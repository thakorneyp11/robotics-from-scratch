"""The contestants' geometry, against the MuJoCo model, and the signs of their feedback."""

import common  # noqa: F401  (before mujoco)

import mujoco
import numpy as np
import pytest
from rfs11.bench.arena import Arena, Reading
from rfs11.bench.world import World
from rfs11.control import factory, legs
from rfs11.control.leveller import NUMBERS, Leveller
from rfs11.core import plant

DEFAULT = {k: v[0] for k, v in NUMBERS.items()}


@pytest.fixture(scope="module")
def board():
    return Arena(on_board=True)


def test_feet_land_where_the_geometry_says():
    m = plant.dog_spec().compile()
    d = mujoco.MjData(m)
    rng = np.random.default_rng(0)
    qadr = [m.joint(j).qposadr[0] for j in plant.JOINTS[:12]]
    for _ in range(50):
        q = rng.uniform([-0.4, 0.2, -0.5] * 4, [0.4, 1.4, 0.5] * 4)
        mujoco.mj_resetData(m, d)
        d.qpos[qadr] = q
        mujoco.mj_kinematics(m, d)
        feet = np.array([d.body(f"{leg}_wheel").xpos for leg in plant.LEGS]) - d.body("base").xpos
        assert np.abs(legs.forward(q) - feet).max() < 0.005
        np.testing.assert_allclose(legs.inverse(legs.forward(q)), q, atol=1e-6)


def test_rotation_turns_level_into_the_reading():
    rng = np.random.default_rng(1)
    for _ in range(20):
        g = np.array([*rng.uniform(-0.6, 0.6, 2), -1.0])
        g /= np.linalg.norm(g)
        # rotation(g): trunk axes as columns in the level frame, so it sees down as R^T (0,0,-1)
        r = legs.rotation(g)
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(r.T @ [0, 0, -1], g, atol=1e-12)


def lean_after(board, controller, roll, pitch, seconds=4.0):
    """Trunk lean from level in degrees on a board held at a fixed angle."""
    m, d = board.model, board.data
    board.become(World(wheel_hold=0.3))
    board.stand(controller.pose)
    controller.reset()
    rng = np.random.default_rng(0)
    ids = [m.actuator(f"board/{n}").id for n in ("board_roll", "board_pitch")]
    every = round(controller.period / board.dt)
    for i in range(round(seconds / board.dt)):
        if i % every == 0:
            d.ctrl[board.act] = controller.act(board.reading(World(), rng))
        s = min(i * board.dt, 1.0)
        d.ctrl[ids] = np.radians([roll * s, pitch * s])
        mujoco.mj_step(m, d)
    return float(np.degrees(np.arccos(d.xmat[board.base][8])))


@pytest.mark.parametrize("roll,pitch", [(10, 0), (-10, 0), (0, 10), (0, -10)])
def test_both_levellers_level(board, roll, pitch):
    """The signs: on a board leaning 10 degrees, feedback leaves the body much closer to level."""
    still = lean_after(board, factory.FactoryMode(on=False), roll, pitch)
    assert still > 9
    assert lean_after(board, factory.FactoryMode(), roll, pitch) < 5
    hand = Leveller({**DEFAULT, "level": 1.0, "smooth": 0.0})
    assert lean_after(board, hand, roll, pitch) < 5


def test_factory_stops_at_its_limit():
    s = factory.FactoryMode()
    s.reset()
    down = np.array([np.sin(0.6), 0, -np.cos(0.6)])  # nose down by 34 degrees
    for _ in range(2000):
        s.act(Reading(0, down, np.zeros(3), s.pose))
    assert s.body[1] == -factory.LIMIT and s.body[0] == 0
