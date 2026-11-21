"""replay.summarise_episode: eval_jumps' definitions on synthetic episodes (no sim)."""

import numpy as np
import pytest
import replay as rp


def episode(T=150, flight=(20, 25), rise=0.01, fall_at=None):
    com = np.full(T, 0.14)
    a, b = flight
    com[a - 3 : a] = 0.15  # push: legs extend before take-off (+1 cm, not flight)
    u = np.linspace(0, 1, b - a)
    com[a:b] = 0.15 + 4 * rise * u * (1 - u)
    air = np.zeros(T, bool)
    air[a:b] = True
    feet = np.ones((T, 2), bool)
    feet[a:b] = False
    tilt = np.full(T, 2.0)
    last = T if fall_at is None else fall_at
    return com, com - 0.02, com - 0.13, air, tilt, np.ones(T), last, T, feet


def test_rise_above_takeoff_excludes_leg_extension():
    com, trunk, foot, air, tilt, qd, last, T, feet = episode(rise=0.01)
    s = rp.summarise_episode(com, trunk, foot, air, tilt, qd, last, T, 0.02, feet=feet)
    assert s["survived"]
    assert s["flight_ms"] == pytest.approx(100.0)
    assert s["com_rise_to_cm"] == pytest.approx(100 * com[20:25].max() - 15.0, abs=1e-9)
    # eval_jumps' com_rise is above standing: it also counts the 1 cm of leg extension
    assert s["com_rise_cm"] > s["com_rise_to_cm"] + 0.9


def test_fall_ends_the_episode():
    com, trunk, foot, air, tilt, qd, last, T, feet = episode(fall_at=60)
    s = rp.summarise_episode(com, trunk, foot, air, tilt, qd, last, T, 0.02, feet=feet)
    assert not s["survived"] and s["steps"] == 60


def test_one_foot_hold_counts_after_the_flight():
    com, trunk, foot, air, tilt, qd, last, T, feet = episode()
    feet[30:80, 1] = False  # left foot alone for 50 steps after landing
    s = rp.summarise_episode(com, trunk, foot, air, tilt, qd, last, T, 0.02, feet=feet)
    assert s["onefoot_s"] == pytest.approx(1.0)


def test_commands_match_the_tasks():
    spec = rp.ReplaySpec(onnx="x.onnx", task="onefoot", foot=-1.0)
    c = rp.command(spec)
    assert c.shape == (13,) and c[1] == -1.0 and np.count_nonzero(c) == 1
    assert not rp.command(rp.ReplaySpec(onnx="x.onnx")).any()
