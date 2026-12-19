"""A stand-in for the dog's ESP32 on a pseudo-terminal, so the client can be tested with no robot.

It answers the frames our client sends the way Luwu's document and firmware source say the real
one does, including the awkward parts: writes get no reply, telemetry has no checksum and shares
its header with replies, and a wheel command outlives its sender. One thing is deliberately worse
than the firmware we read: enabling a servo sends it to its last target, however old. It is not a
physics model: servos move at a fixed speed, and the body tilts only when a test says so.

    uv run --no-sync python -m experiments.link.fake_dog      prints a path to connect to
"""

import os
import select
import struct
import threading
import time
import tty

from . import protocol as p

SERVO_DEG_S = 200.0  # made up: the real one is for the first session with the dog to measure
PERIOD = 0.02


class FakeDog:
    def __init__(self, version: bytes = b"MW-FAKE", seed_angles: dict[int, float] | None = None):
        self.master, slave = os.openpty()
        tty.setraw(slave)
        self.path = os.ttyname(slave)
        self._slave = slave  # held open, so the pty survives a client closing it
        self.version = version.ljust(10, b"\0")
        self.mode = "body"
        self.angle = {i: 0.0 for i in p.FEEDBACK_IDS} | (seed_angles or {})
        self.goal = dict(self.angle)
        self.enabled = {i: True for i in p.FEEDBACK_IDS}
        self.wheels = [0.0] * 4  # drive command, -1..1
        self.motion = [0.0] * 3
        self.rpy = [0.0, 0.0, 0.0]
        self.battery = 87
        self.baud = p.BAUDS[0]
        self.streaming = False
        self.stream_blocked = False  # a test's way to make the dog go silent
        self.noise = b""  # bytes to put on the wire before the next frame
        self.received: list[tuple[float, bytes]] = []
        self._buf = bytearray()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        os.close(self.master)
        os.close(self._slave)

    # --- the loop -----------------------------------------------------------------------------
    def _run(self) -> None:
        last = next_frame = time.monotonic()
        while not self._stop.is_set():
            if select.select([self.master], [], [], 0.002)[0]:
                self._buf += os.read(self.master, 4096)
                self._take_frames()
            now = time.monotonic()
            self._servos(now - last)
            last = now
            if self.streaming and not self.stream_blocked and now >= next_frame:
                self._send(self._telemetry())
                # the wire is busy for this long: at 115200 that is longer than the period
                next_frame = now + max(PERIOD, p.TELEMETRY_SIZE * 10 / self.baud)

    def _send(self, data: bytes) -> None:
        os.write(self.master, self.noise + data)
        self.noise = b""

    def _servos(self, dt: float) -> None:
        for i, goal in self.goal.items():
            if self.enabled[i]:
                step = SERVO_DEG_S * dt
                self.angle[i] += max(-step, min(step, goal - self.angle[i]))

    def _telemetry(self) -> bytes:
        return p.encode_telemetry(
            self.battery, self.rpy, (0.0, 0.0, 9.81), (0.0, 0.0, 0.0),
            [self.angle[i] for i in p.FEEDBACK_IDS], [0.0] * 16,
            [0.0] * 4, [0] * 4,
        )  # fmt: skip

    def _take_frames(self) -> None:
        """The firmware's byte-by-byte parser, as a search: bad checksum or tail, frame dropped."""
        while (s := self._buf.find(p.HEAD)) >= 0:
            del self._buf[:s]
            if len(self._buf) < 3 or len(self._buf) < max(8, self._buf[2]):
                return
            n = self._buf[2]
            f = bytes(self._buf[:n])
            if n < 8 or f[-2:] != p.TAIL or f[-3] != p.checksum(f[2:-3]):
                del self._buf[:1]
                continue
            del self._buf[:n]
            self.received.append((time.monotonic(), f))
            self._handle(f[3], f[4], f[5:-3])

    # --- the registers our client uses ----------------------------------------------------------
    def _handle(self, cmd: int, addr: int, data: bytes) -> None:
        if cmd in (0x00, p.WRITE):
            self._legacy(addr, data)
        elif cmd == p.WRITE_MAIN:
            self._main(addr, data)
        elif cmd == p.READ and addr == 0x07:
            self._send(p.frame(p.REPLY, addr, self.version))
        elif cmd == p.READ and addr == 0x01:
            self._send(p.frame(p.REPLY, addr, bytes([self.battery])))
        elif cmd == p.READ_MAIN and addr == 40 and data == b"\xff":
            self._send(p.frame(p.REPLY_MAIN, addr, p.floats(self.angle)))
        elif cmd == p.READ_MAIN and addr == 60:
            values = [*self.rpy, 0.0, 0.0, 9.81, 0.0, 0.0, 0.0]
            subs = {k: values[k - 1] for k in data if 1 <= k <= 9}
            if subs:
                self._send(p.frame(p.REPLY_MAIN, addr, p.floats(subs)))

    def _legacy(self, addr: int, data: bytes) -> None:
        if addr == 0x02 and data[0] < len(p.BAUDS):
            self.baud = p.BAUDS[data[0]]
        elif addr == 0x08:
            self.streaming = data[0] == 1
        elif addr == 0x20 and data in (b"\x00", b"\x01"):
            self.mode = "joint"
            self.enabled = dict.fromkeys(self.enabled, data == b"\x00")
        elif addr in (0x30, 0x31, 0x32):
            lo, hi = ((-20, 25), (-20, 20), (-0.6, 0.6))[addr - 0x30]
            self.motion[addr - 0x30] = p.scaled(data[0], lo, hi)
            self.mode = "body"
        elif addr == 0xB1 and len(data) >= 4:
            self.wheels = [(b - 128) / (127 if b > 128 else 128) for b in data[:4]]

    def _main(self, addr: int, data: bytes) -> None:
        if addr == 40 and len(data) % 5 == 0:
            for i, deg in struct.iter_unpack("<Bf", data):
                if i in self.goal:
                    self.goal[i] = deg
            self.mode = "joint"
        elif addr == 20 and len(data) % 5 == 0:
            for k, v in struct.iter_unpack("<Bf", data):
                self.motion[k - 1] = v
            self.mode = "body"


if __name__ == "__main__":
    with FakeDog() as fake:
        print(f"fake dog on {fake.path} (Ctrl-C to stop)", flush=True)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
