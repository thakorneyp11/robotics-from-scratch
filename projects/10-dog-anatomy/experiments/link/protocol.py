"""The bytes between a host and the dog's ESP32, written from Luwu's protocol document
(xgodog_firmware docs/api_en.md). Pure functions and one stream parser: no port, no state.

Two kinds of frame arrive on the same wire, and both begin with 55 00:

    reply      55 00 LEN CMD ADDR DATA.. CHECKSUM 00 AA     CMD is 0x12 or 0x14
    telemetry  55 00 PAYLOAD[250] 00 AA                     no length, no command, no checksum

Telemetry's first payload byte is the battery, sitting exactly where a reply keeps its length, so
the header alone cannot tell them apart. The byte after it can: a telemetry frame has three
reserved zeros there, a reply has its command.
"""

import struct
from dataclasses import dataclass

import numpy as np

from ..core.dog import FEEDBACK_IDS, WHEEL_IDS

HEAD, TAIL = b"\x55\x00", b"\x00\xaa"
WRITE, READ, WRITE_MAIN, READ_MAIN = 0x01, 0x02, 0x03, 0x04
REPLY, REPLY_MAIN = 0x12, 0x14
TELEMETRY_SIZE = 254
BAUDS = (115200, 500000, 921600, 1000000, 1500000, 2000000)  # by baud index
SHUTDOWN = bytes.fromhex("55 00 09 12 00 FF E5 00 AA")


def checksum(body: bytes) -> int:
    return ~sum(body) & 0xFF


def frame(cmd: int, addr: int, data: bytes = b"") -> bytes:
    if len(data) > 247:
        raise ValueError("a frame carries at most 247 data bytes")
    body = bytes([8 + len(data), cmd, addr]) + data
    return HEAD + body + bytes([checksum(body)]) + TAIL


def floats(values: dict[int, float]) -> bytes:
    """{sub-address: value} -> the float item format of the main/sub-address protocol."""
    if not all(np.isfinite(list(values.values()))):
        raise ValueError(f"not finite: {values}")
    return b"".join(struct.pack("<Bf", k, v) for k, v in values.items())


# --- requests -----------------------------------------------------------------------------
def read_version() -> bytes:
    return frame(READ, 0x07, bytes([10]))


def set_baud(index: int) -> bytes:
    if not 0 <= index < len(BAUDS):
        raise ValueError(f"baud index {index}")
    return frame(WRITE, 0x02, bytes([index]))


def stream(on: bool) -> bytes:
    return frame(WRITE, 0x08, bytes([int(on)]))


def read_joints() -> bytes:
    return frame(READ_MAIN, 40, b"\xff")


def read_imu(*subs: int) -> bytes:
    return frame(READ_MAIN, 60, bytes(subs or range(1, 10)))


def write_joints(degrees: dict[int, float]) -> bytes:
    """Servo ID -> target angle. Puts the robot in direct joint control."""
    return frame(WRITE_MAIN, 40, floats(degrees))


def joint_speed(limit: int) -> bytes:
    """Leg servo speed 1..255 (0 would remove the limit, so it is refused here)."""
    if not 1 <= limit <= 255:
        raise ValueError("speed limit must be 1..255")
    return frame(WRITE_MAIN, 43, bytes([1, limit]))


def arm_speed(limit: int) -> bytes:
    if not 1 <= limit <= 255:
        raise ValueError("speed limit must be 1..255")
    return frame(WRITE_MAIN, 56, bytes([1, limit]))


def torque_all(on: bool) -> bytes:
    """Enable or release every servo (legacy 0x20, whose byte is inverted: 01 releases)."""
    return frame(WRITE, 0x20, bytes([0 if on else 1]))


def motion_zero() -> bytes:
    """vx = vy = yaw speed = 0. Also the way back from joint control to whole-body control."""
    return frame(WRITE_MAIN, 20, floats({1: 0.0, 2: 0.0, 3: 0.0}))


def wheels_stop() -> bytes:
    return frame(WRITE, 0xB1, b"\x80" * 4)


# --- what comes back ------------------------------------------------------------------------
@dataclass(frozen=True)
class Reply:
    cmd: int
    addr: int
    data: bytes


@dataclass(frozen=True)
class Telemetry:
    battery: int
    rpy_deg: np.ndarray
    acc: np.ndarray  # m/s^2, gravity included, in the IMU driver's axes
    gyro_dps: np.ndarray
    angle_deg: dict[int, float]  # servo ID -> measured angle
    speed: dict[int, float]  # servo ID -> firmware velocity field (units differ by servo family)
    wheel_mps: dict[int, float]
    wheel_counts: dict[int, int]


def decode_telemetry(raw: bytes) -> Telemetry | None:
    """One 254-byte frame, or None if it cannot be one. There is no checksum, so the fixed zeros,
    the tail and the plausibility of every float are all the protection there is."""
    p = raw[2:252]
    if len(raw) != TELEMETRY_SIZE or raw[:2] != HEAD or raw[252:] != TAIL:
        return None
    if any(p[1:4]) or any(p[12:20]) or any(p[216:]) or p[0] > 100:
        return None
    f = np.frombuffer(p, "<f4", 45, 20).astype(float)  # rpy 3, acc 3, gyro 3, angle 16, vel 16, ..
    if not np.isfinite(f).all():
        return None
    rpy, acc, gyro, angle, vel, wheel = np.split(f, [3, 6, 9, 25, 41])
    if max(abs(rpy[:2])) > 181 or max(abs(angle)) > 200 or max(abs(acc)) > 400 \
            or max(abs(gyro)) > 4000:  # fmt: skip
        return None
    counts = struct.unpack_from("<4i", p, 200)
    return Telemetry(
        p[0], rpy, acc, gyro,
        dict(zip(FEEDBACK_IDS, angle.tolist(), strict=True)),
        dict(zip(FEEDBACK_IDS, vel.tolist(), strict=True)),
        dict(zip(WHEEL_IDS, wheel.tolist(), strict=True)),
        dict(zip(WHEEL_IDS, counts, strict=True)),
    )  # fmt: skip


def encode_telemetry(battery: int, rpy, acc, gyro, angles, speeds, wheel_mps, counts) -> bytes:
    """The fake dog's half. Sequences are in FEEDBACK_IDS / WHEEL_IDS order."""
    p = bytearray(250)
    p[0] = battery
    struct.pack_into("<45f", p, 20, *rpy, *acc, *gyro, *angles, *speeds, *wheel_mps)
    struct.pack_into("<4i", p, 200, *counts)
    return HEAD + bytes(p) + TAIL


class Parser:
    """Bytes in, whole frames out, whatever the chunking. A bad frame costs only itself: the
    search for the next header restarts one byte later, not after the bad frame's claimed end."""

    def __init__(self):
        self.buf = bytearray()
        self.skipped = 0  # bytes thrown away, a measure of line noise

    def feed(self, data: bytes) -> list[Reply | Telemetry]:
        self.buf += data
        out: list[Reply | Telemetry] = []
        while True:
            start = self.buf.find(HEAD)
            if start < 0:  # keep a last 55: its 00 may be in the next chunk
                keep = 1 if self.buf[-1:] == HEAD[:1] else 0
                self._skip(len(self.buf) - keep)
                return out
            self._skip(start)
            got = self._at_header()
            if got is None:
                return out  # need more bytes
            size, item = got
            if item is None:
                self._skip(1)
            else:
                out.append(item)
                del self.buf[:size]

    def _skip(self, n: int) -> None:
        self.skipped += n
        del self.buf[:n]

    def _at_header(self) -> tuple[int, Reply | Telemetry | None] | None:
        """None: wait for more. (size, None): not a frame. (size, item): a frame."""
        b = self.buf
        if len(b) < 4:
            return None
        if b[3] in (REPLY, REPLY_MAIN):
            size = b[2]
            if size < 8:
                return 1, None
            if len(b) < size:
                return None
            ok = b[size - 2 : size] == TAIL and b[size - 3] == checksum(b[2 : size - 3])
            return size, Reply(b[3], b[4], bytes(b[5 : size - 3])) if ok else None
        if b[3] != 0 or any(b[3:6]):
            return 1, None
        if len(b) < TELEMETRY_SIZE:
            return None
        return TELEMETRY_SIZE, decode_telemetry(bytes(b[:TELEMETRY_SIZE]))


def joints_from_reply(data: bytes) -> dict[int, float]:
    if len(data) % 5:
        raise ValueError("joint reply is not a list of (id, float)")
    return {k: v for k, v in struct.iter_unpack("<Bf", data)}


# --- the legacy byte scaling, as xgolib (the phone app's and voice AI's library) uses it ------
def scaled(byte: int, lo: float, hi: float) -> float:
    return byte / 255 * (hi - lo) + lo
