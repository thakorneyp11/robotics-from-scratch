"""Race reward and observation helpers (pure torch, CPU), run in microduck_rl's venv (it has
no pytest of its own; --no-sync keeps the editable task installs):

  cd projects/01-duck-brain/vendor/microduck_rl
  uv run --no-sync --with pytest python -m pytest ../../../11-desk-derby/rfs_office_tasks/tests -q

Outside the workspace's testpaths; skipped where mjlab is not installed.
"""

import math

import pytest
import torch

mdp = pytest.importorskip("rfs_office_tasks.tasks.mdp_race")


def total_pay(ps) -> float:
    best, total = torch.zeros(1), 0.0
    for p in ps:
        gain, best = mdp.record_gain(best, torch.tensor([p]))
        total += float(gain)
    return total


def test_rocking_earns_nothing():
    rock = [0.05 * math.sin(0.3 * i) for i in range(500)]  # back and forth, +/-5 cm
    assert total_pay(rock) == pytest.approx(0.05, abs=1e-3)  # only the first reach pays
    assert total_pay([0.0, -0.3, 0.0, -0.3, 0.0]) == 0.0  # backwards and back: nothing


def test_new_ground_pays_once():
    assert total_pay([0.1 * i for i in range(11)]) == pytest.approx(1.0)
    assert total_pay([0.0, 0.5, 0.2, 0.5, 0.7, 0.1, 0.7]) == pytest.approx(0.7)


def test_nan_pays_nothing():
    assert total_pay([0.2, float("nan"), float("inf"), 0.3]) == pytest.approx(0.3)


def test_lane_direction_in_body_frame():
    ident = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    assert mdp.lane_dir_body(ident).tolist() == [[1.0, 0.0, 0.0]]
    yaw90 = torch.tensor([[math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)]])
    # body turned +90 deg about z: world +x is the body's -y
    assert mdp.lane_dir_body(yaw90)[0].tolist() == pytest.approx([0.0, -1.0, 0.0], abs=1e-6)
    flip = torch.tensor([[0.0, 1.0, 0.0, 0.0]])  # upside down about x: +x unchanged
    assert mdp.lane_dir_body(flip)[0].tolist() == pytest.approx([1.0, 0.0, 0.0], abs=1e-6)
