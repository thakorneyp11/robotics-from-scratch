"""The films' looks (world.build(..., look=...)) are visual only: the detail parts add no mass,
no inertia and no contact, every racer geom gets a material, and a rollout with a look is
bit-identical to one without."""

import sys
from pathlib import Path

import common  # noqa: F401  (headless GL setup; import before mujoco)

import mujoco
import numpy as np
import pytest

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.append(str(HERE))

from rfs91.core import objects, world  # noqa: E402

CASES = [[n] for n in objects.ORDER] + [list(objects.ORDER)]
IDS = [*objects.ORDER, "five_lanes"]


def colliding(m: mujoco.MjModel) -> list[str]:
    return [m.geom(g).name for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]


@pytest.mark.parametrize("look", world.LOOKS)
@pytest.mark.parametrize("names", CASES, ids=IDS)
def test_look_leaves_physics_alone(names, look):
    a = world.build(names)
    b = world.build(names, look=look)
    for f in ("nq", "nv", "nu", "nbody", "njnt"):
        assert getattr(a, f) == getattr(b, f), f
    for f in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "body_subtreemass"):
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f), err_msg=f)
    assert colliding(a) == colliding(b)
    n_parts = sum(len(objects.DETAILS[n]) for n in names)
    assert b.ngeom - a.ngeom == n_parts
    old = {a.geom(i).name for i in range(a.ngeom)}
    extra = [g for g in range(b.ngeom) if b.geom(g).name not in old]
    for g in extra:
        assert b.geom_contype[g] == 0 and b.geom_conaffinity[g] == 0, b.geom(g).name


@pytest.mark.parametrize("look", world.LOOKS)
def test_every_racer_geom_gets_a_material(look):
    names = list(objects.ORDER)
    m = world.build(names, look=look)
    m.geom_matid[:] = -1
    world.paint(m, look=look, names=names)
    racer = [g for g in range(m.ngeom) if m.geom(g).name.startswith("r")]
    assert racer and all(m.geom_matid[g] >= 0 for g in racer)


def test_rollout_is_bit_identical():
    names = list(objects.ORDER)
    runs = []
    for look in (None, "material"):
        m = world.build(names, look=look)
        d = mujoco.MjData(m)
        world.reset(m, d, names)
        rng = np.random.default_rng(0)
        for i in range(300):
            if i % 10 == 0:
                lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
                d.ctrl[:] = lo + (hi - lo) * rng.random(m.nu)
            mujoco.mj_step(m, d)
        runs.append((d.qpos.copy(), d.qvel.copy()))
    np.testing.assert_array_equal(runs[0][0], runs[1][0])
    np.testing.assert_array_equal(runs[0][1], runs[1][1])
