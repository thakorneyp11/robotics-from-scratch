"""What one spoken command becomes by the time it reaches the servos, in numbers.

The factory software (luwu_os v2.1.0) turns speech into text, asks a language model which function
to call, and that function calls Luwu's Python library, which sends one byte per command to the
ESP32. This repeats the last part, from function call to what the firmware does with the byte:

    uv run --no-sync python -m experiments.brain.trace

Nothing of Luwu's is executed: the three small formulas are rewritten here with their source
lines, at the commits pinned in core/vendor.py. The result is a prediction to check on the dog.
"""

import json

from ..core.dog import BY_ID, SERVOS
from ..core.paths import RESULTS
from ..link import protocol as p

# xgolib_dog.py:159-161 (what the library believes full scale is) and the firmware's
# real range for the wheel-legged Mini (api_en.md section 2.3)
LIBRARY_LIMIT = {"vx": 25, "vy": 18, "yaw": 100}
FIRMWARE_RANGE = {"vx": (-20, 25), "vy": (-20, 20), "yaw": (-0.6, 0.6)}
REGISTER = {"vx": 0x30, "vy": 0x31, "yaw": 0x32}
DEADBAND = {"vx": 2.5, "vy": 2.0, "yaw": 0.1}  # motion/commands.cpp:56-65
STEPS_PER_S = 200  # yaw speed is degrees per nominal 5 ms control step
LIBRARY_MOTOR = {"calf": (-73, 57), "thigh": (-66, 93), "hip": (-31, 31)}  # xgolib_dog.py:155


def library_byte(value: float, lo: float, hi: float) -> int:
    """xgolib_dog.py:87-102 conver2u8."""
    if value >= hi:
        return 255
    if value <= lo:
        return 0
    return int(255 / (hi - lo) * (value - lo))


def firmware_motion(axis: str, byte: int) -> float:
    """protocol/registers.cpp decodeBodyField, then the deadband of ApplyMotion."""
    lo, hi = FIRMWARE_RANGE[axis]
    if axis == "vx":  # zero sits exactly on 0x80, with a segment on each side
        d = byte - 128
        value = -lo * d / 128 if d < 0 else hi * d / 127
    else:
        value = p.scaled(byte, lo, hi)
    return 0.0 if abs(value) < DEADBAND[axis] else value


def motion(axis: str, asked: float) -> dict:
    limit = LIBRARY_LIMIT[axis]
    byte = library_byte(asked, -limit, limit)
    return {
        "asked": asked,
        "byte": byte,
        "frame": p.frame(0x00, REGISTER[axis], bytes([byte])).hex(" ").upper(),
        "firmware_value": round(firmware_motion(axis, byte), 4),
    }


def turn(degrees: float, side: str = "left") -> dict:
    """robot_tools.py:1263-1266: turn(+-18), sleep(degrees / 30), reset()."""
    out = motion("yaw", 18 if side == "left" else -18)
    rate = out["firmware_value"] * STEPS_PER_S
    seconds = degrees / 30
    return out | {"deg_per_s": round(rate, 1), "seconds": seconds,
                  "asked_turn_deg": degrees,
                  "commanded_turn_deg": round(rate * seconds, 1)}  # fmt: skip


def servo(servo_id: int, degrees: float) -> dict:
    """xgo_motor: the library scales with its own limits, the firmware with its own."""
    joint = BY_ID[servo_id].joint
    part = joint.split("_")[1]
    byte = library_byte(degrees, *LIBRARY_MOTOR[part])
    got = p.scaled(byte, *BY_ID[servo_id].firmware_deg)
    return {"servo": servo_id, "joint": joint, "asked_deg": degrees, "byte": byte,
            "firmware_deg": round(got, 1), "off_by_deg": round(got - degrees, 1)}  # fmt: skip


def worst_servo_error() -> dict:
    out = {}
    for s in SERVOS[:3]:
        part = s.joint.split("_")[1]
        lo, hi = LIBRARY_MOTOR[part]
        rows = [servo(s.id, d) for d in range(lo, hi + 1)]
        out[part] = max(rows, key=lambda r: abs(r["off_by_deg"]))
    return out


def main() -> dict:
    report = {
        "walk forward": motion("vx", 15) | {"seconds": 3},
        "step left": motion("vy", 10) | {"seconds": 3},
        "turn left 90": turn(90, "left"),
        "turn right 90": turn(90, "right"),
        "stop": {"frame": p.frame(0x00, 0x3E, b"\xff").hex(" ").upper()},
        "thigh 12 to 60": servo(12, 60),
        "worst servo error": worst_servo_error(),
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "factory_brain.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
