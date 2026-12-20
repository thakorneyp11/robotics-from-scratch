"""The numbers the factory-software trace rests on."""

import pytest
from rfs10.brain import trace


def test_stop_and_walk_frames():
    assert trace.main()["stop"]["frame"] == "55 00 09 00 3E FF B9 00 AA"
    assert trace.motion("vx", 0)["byte"] == 127  # the library's zero is one step off 0x80 ...
    assert trace.motion("vx", 0)["firmware_value"] == 0.0  # ... and the deadband hides it


def test_a_quarter_turn_is_commanded_short():
    left, right = trace.turn(90, "left"), trace.turn(90, "right")
    assert left["commanded_turn_deg"] == pytest.approx(63.5, abs=0.1)
    assert right["commanded_turn_deg"] == pytest.approx(-66.4, abs=0.1)


def test_library_and_firmware_scale_servo_angles_differently():
    assert trace.servo(12, 60)["firmware_deg"] == pytest.approx(80.5, abs=0.1)
    assert trace.worst_servo_error()["thigh"]["off_by_deg"] == pytest.approx(27.0, abs=0.1)
