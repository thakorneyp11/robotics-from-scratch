"""Our own connection to the dog: read everything, and move joints only through one narrow gate.

Two classes, so that code which only looks cannot move anything:

    Watcher   version, joint angles, IMU, the 50 Hz stream. It can send exactly four kinds of
              frame, none of which moves a servo.
    Mover     a Watcher that may also command joints, with every rule below always on.

The rules, and the line of Luwu's document or firmware behind each:

1. Wheels first. A wheel command keeps running after the sender goes away, and in direct joint
   control the firmware no longer refreshes it. So motion and wheels are zeroed before joint
   control starts.
2. No jump at the start. Joint control starts from the last targets whole-body control left
   behind, so the targets are first set to the angles just measured. (The firmware we read also
   makes a released servo's target follow the servo; an older one on the dog may not.)
3. No surprise target: inside both the firmware's and the simulator's range (minus a margin), and
   never further than ``step_deg`` from the last target.
4. Stop when blind or tipped: no fresh measurement for ``stale_s``, or more than ``tilt_deg`` of
   tilt, releases every servo. Nothing else is sent until a new ``begin``.
5. Leaving the ``with`` block, for any reason, releases every servo.

Nothing here has been run against the real dog yet: the tests run it against fake_dog.py.
"""

import os
import select
import time
from collections.abc import Callable

import numpy as np

from ..core import dog
from . import protocol as p


class LinkError(RuntimeError):
    """The dog did not answer, or answered nonsense."""


class Stopped(RuntimeError):
    """A safety rule fired: the servos were released."""


class SerialPort:
    """A real UART (pyserial) or the fake dog's pseudo-terminal: anything with a path."""

    def __init__(self, path: str, baud: int = 115200):
        import serial

        self._s = serial.Serial(path, baud, timeout=0, write_timeout=0.5, exclusive=True)

    def read(self, timeout: float) -> bytes:
        if not select.select([self._s.fileno()], [], [], max(0.0, timeout))[0]:
            return b""
        return os.read(self._s.fileno(), 4096)

    def write(self, data: bytes) -> None:
        self._s.write(data)

    def set_baud(self, baud: int) -> None:
        self._s.flush()  # the baud request itself must leave at the old rate
        self._s.baudrate = baud

    def close(self) -> None:
        self._s.close()


class Watcher:
    """Read-only. ``clock`` is injectable for tests."""

    def __init__(self, port, clock: Callable[[], float] = time.monotonic):
        self.port, self.clock = port, clock
        self.parser = p.Parser()
        self.latest: p.Telemetry | None = None
        self.latest_at = -np.inf
        self.frames = 0
        self.shutting_down = False

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        try:
            self.port.write(p.stream(False))
        finally:
            self.port.close()

    def poll(self, timeout: float = 0.0) -> list[p.Reply]:
        """Take in whatever has arrived; returns the replies, keeps the newest telemetry."""
        replies = []
        for item in self.parser.feed(self.port.read(timeout)):
            if isinstance(item, p.Telemetry):
                self.latest, self.latest_at = item, self.clock()
                self.frames += 1
            elif item.cmd == p.REPLY and item.addr == 0 and item.data == b"\xff":
                self.shutting_down = True  # power button or flat battery
            else:
                replies.append(item)
        return replies

    def ask(self, request: bytes, cmd: int, addr: int, timeout: float = 0.5, tries: int = 3):
        """Send a read and wait for its reply. Reads change nothing, so they may be repeated."""
        for _ in range(tries):
            self.port.write(request)
            end = self.clock() + timeout
            while (left := end - self.clock()) > 0:
                for r in self.poll(left):
                    if (r.cmd, r.addr) == (cmd, addr):
                        return r.data
        raise LinkError(f"no reply to {request.hex(' ')}")

    def version(self) -> str:
        return self.ask(p.read_version(), p.REPLY, 0x07).rstrip(b"\0").decode("ascii", "replace")

    def joints(self) -> dict[int, float]:
        """Every servo's measured angle in degrees, by ID."""
        angles = p.joints_from_reply(self.ask(p.read_joints(), p.REPLY_MAIN, 40))
        if set(angles) != set(p.FEEDBACK_IDS) or not np.isfinite(list(angles.values())).all():
            raise LinkError(f"incomplete joint reply: {angles}")
        return angles

    def fast(self, index: int = 1) -> None:
        """Raise the baud rate. At the default 115200 one telemetry frame takes 22 ms to send, so
        the advertised 50 Hz does not fit. The rate resets when the dog reboots."""
        self.port.write(p.set_baud(index))
        self.port.set_baud(p.BAUDS[index])

    def start_stream(self, timeout: float = 1.0) -> None:
        before = self.frames
        self.port.write(p.stream(True))
        end = self.clock() + timeout
        while self.frames == before:
            if self.clock() > end:
                raise LinkError("the stream did not start")
            self.poll(0.05)

    @property
    def age(self) -> float:
        return self.clock() - self.latest_at

    @staticmethod
    def tilt_deg(t: p.Telemetry) -> float:
        roll, pitch = np.radians(t.rpy_deg[:2])
        return float(np.degrees(np.arccos(np.clip(np.cos(roll) * np.cos(pitch), -1, 1))))


class Mover(Watcher):
    """Joint control behind the rules above. Use as ``with Mover(port) as d: d.begin()``."""

    def __init__(self, port, clock=time.monotonic, *, speed: int = 20, step_deg: float = 3.0,
                 margin_deg: float = 3.0, stale_s: float = 0.15, tilt_deg: float = 45.0,
                 limits: dict[int, tuple[float, float]] | None = None):  # fmt: skip
        super().__init__(port, clock)
        self.speed, self.step_deg = speed, step_deg
        self.stale_s, self.max_tilt = stale_s, tilt_deg
        self.limits = {
            i: (lo + margin_deg, hi - margin_deg)
            for i, (lo, hi) in (limits or safe_limits()).items()
        }
        self.target: dict[int, float] | None = None  # None: not in joint control

    def begin(self) -> dict[int, float]:
        """Take joint control without moving anything."""
        if self.latest is None or self.age > self.stale_s:
            self.start_stream()
        self._check()
        self.port.write(p.motion_zero())
        self.port.write(p.wheels_stop())
        self.port.write(p.joint_speed(self.speed))
        self.port.write(p.arm_speed(self.speed))
        measured = self.joints()
        self.port.write(p.write_joints(measured))
        self.port.write(p.torque_all(True))
        self.target = dict(measured)
        return measured

    def move(self, degrees: dict[int, float]) -> None:
        """New targets for some servos; the others keep theirs."""
        if self.target is None:
            raise Stopped("not in joint control: call begin() first")
        self.poll()
        self._check()
        for i, deg in degrees.items():
            if i not in self.limits:
                raise ValueError(f"servo {i} is not one we command")
            lo, hi = self.limits[i]
            if not lo <= deg <= hi:
                raise ValueError(f"servo {i}: {deg:.1f} deg is outside {lo:.0f}..{hi:.0f}")
            if abs(deg - self.target[i]) > self.step_deg + 1e-6:
                raise ValueError(
                    f"servo {i}: {deg:.1f} deg is {abs(deg - self.target[i]):.1f} from the last "
                    f"target, more than one step ({self.step_deg})"
                )
        self.port.write(p.write_joints(degrees))
        self.target.update(degrees)

    def release(self) -> None:
        """Every servo limp. Sent three times, because writes get no acknowledgement."""
        self.target = None
        for _ in range(3):
            self.port.write(p.torque_all(False))

    def _check(self) -> None:
        why = None
        if self.shutting_down:
            why = "the dog says it is shutting down"
        elif self.latest is None or self.age > self.stale_s:
            why = f"no measurement for {self.age:.2f} s"
        elif (tilt := self.tilt_deg(self.latest)) > self.max_tilt:
            why = f"tilted {tilt:.0f} degrees"
        if why:
            self.release()
            raise Stopped(why)

    def close(self) -> None:
        try:
            self.release()
        finally:
            super().close()


# the simulator's joint ranges in degrees (mini2sw.xml), rounded inwards
SIM_LIMITS = {"hip": (-34.3, 34.3), "thigh": (-69.9, 109.4), "calf": (-64.9, 59.9),
              "arm_yaw_joint": (-179.9, 179.9), "arm_thigh_joint": (-93.5, 74.4),
              "arm_calf_joint": (-54.4, 89.9)}  # fmt: skip


def safe_limits() -> dict[int, tuple[float, float]]:
    """Per servo, the overlap of the firmware's range and the simulator's. Not the gripper."""
    out = {}
    for s in dog.SERVOS:
        if s.joint:
            sim = SIM_LIMITS.get(s.joint) or SIM_LIMITS[s.joint.split("_")[1]]
            out[s.id] = (max(sim[0], s.firmware_deg[0]), min(sim[1], s.firmware_deg[1]))
    return out
