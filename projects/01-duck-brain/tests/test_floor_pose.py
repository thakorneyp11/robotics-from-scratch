"""floor_pose.py: the Duck Lab Puppet's floor default. With the policy off, MicroduckSim falls from
HOME on the floor, and stands STAND_S seconds at floor_targets(), as do the neck pitches half a
degree either side (so the pick is not a knife edge the TS sim could step off). The web side is
checked by web/tests/puppetFloor.test.ts. Needs the Microduck's vendor files, else it skips.
"""

import importlib.util
from pathlib import Path

import pytest

fv = pytest.importorskip("fetch_vendor", reason="rfs-01-duck-brain is not installed")
if not (fv.MICRO_RL.exists() and fv.MICRO_HW.exists()):
    pytest.skip("Microduck vendor files missing (fetch_vendor.py --duck micro)",
                allow_module_level=True)  # fmt: skip

from ducks import microduck as md  # noqa: E402

# by path: the project folder is not on sys.path from the repo root
_spec = importlib.util.spec_from_file_location(
    "floor_pose", Path(__file__).resolve().parents[1] / "floor_pose.py"
)
fp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fp)


def test_home_falls_on_the_floor():
    r = fp.hold(md.HOME)
    assert not r["stood"], r


def test_floor_targets_are_home_but_for_the_neck():
    q = fp.floor_targets()
    changed = [md.JOINTS[i] for i in range(len(md.JOINTS)) if abs(q[i] - md.HOME[i]) > 1e-6]
    assert changed == ["neck_pitch"]


def test_floor_targets_stand():
    r = fp.hold(fp.floor_targets())
    assert r["stood"], r
    assert r["tilt_max"] < fp.RECOVERED_TILT


@pytest.mark.parametrize("d_deg", [-0.5, 0.5])
def test_floor_targets_neighbours_stand(d_deg):
    assert fp.hold(fp.pose(fp.NECK_PITCH_DEG + d_deg))["stood"], d_deg
