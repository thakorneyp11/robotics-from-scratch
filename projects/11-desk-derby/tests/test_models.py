"""The racers' MJCF: the committed files match the generator, each model compiles with the
documented mass and actuators, and each rests stably in a 2 s drop test (CPU MuJoCo).

11's code is the `experiments` package in its folder, imported here as `rfs11` (the alias in
rfs11/__init__.py), so it cannot collide with another project's `experiments`."""

import json
import sys
from pathlib import Path

import common  # noqa: F401  (headless GL setup; import before mujoco)

import mujoco
import numpy as np
import pytest

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.append(str(HERE))

from rfs11.core import objects, world  # noqa: E402

MASS = {"laptop": 1.4, "office_chair": 12.25, "stapler": 0.35, "filing_cabinet": 30.5,
        "cardboard_box": 0.61}  # fmt: skip


def test_committed_mjcf_matches_generator(tmp_path):
    objects.write(tmp_path)
    for name in objects.ORDER:
        for ext in ("xml", "json"):
            assert (tmp_path / f"{name}.{ext}").read_text() == (
                objects.MJCF / f"{name}.{ext}"
            ).read_text(), f"assets/mjcf/{name}.{ext} is stale: python -m experiments.core.objects"


@pytest.mark.parametrize("name", objects.ORDER)
def test_model_inputs(name):
    m = mujoco.MjModel.from_xml_path(str(objects.MJCF / f"{name}.xml"))
    meta = json.loads((objects.MJCF / f"{name}.json").read_text())
    assert m.body_subtreemass[1] == pytest.approx(MASS[name], abs=1e-6)
    assert m.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE  # the root: no motor on it
    assert [m.actuator(i).name for i in range(m.nu)] == [j["name"] for j in meta["joints"]]
    for i, j in enumerate(meta["joints"]):
        assert m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT
        assert m.actuator_trnid[i, 0] != 0  # never the freejoint
        assert m.actuator_forcerange[i].tolist() == pytest.approx([-j["effort"], j["effort"]])
    gtypes = {int(t) for t in m.geom_type}
    assert gtypes <= {mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CAPSULE,
                      mujoco.mjtGeom.mjGEOM_SPHERE}  # fmt: skip


@pytest.mark.parametrize("name", objects.ORDER)
def test_drop_is_stable(name):
    m = world.build([name])
    d = mujoco.MjData(m)
    world.reset(m, d, [name])
    b = world.root_ids(m, 1)[0]
    p0 = d.xpos[b].copy()
    for _ in range(1000):
        mujoco.mj_step(m, d)
    assert np.isfinite(d.qpos).all()
    assert np.linalg.norm(d.xpos[b] - p0) < 0.005
    assert world.up(d, b) > 0.999
    assert np.abs(d.qvel).max() < 0.01


def test_lanes_do_not_touch():
    """Five racers spawned on top of each other: lane filtering leaves only floor and
    self contacts."""
    names = list(objects.ORDER)
    m = world.build(names, positions=[(0.0, 0.0)] * 5)
    d = mujoco.MjData(m)
    world.reset(m, d, names)
    for _ in range(50):
        mujoco.mj_step(m, d)
    racer = [m.body(m.geom_bodyid[g]).name.split("_")[0] for g in range(m.ngeom)]
    for c in d.contact[: d.ncon]:
        a, b = racer[c.geom1], racer[c.geom2]
        assert a == b or "world" in (a, b), (m.geom(c.geom1).name, m.geom(c.geom2).name)
