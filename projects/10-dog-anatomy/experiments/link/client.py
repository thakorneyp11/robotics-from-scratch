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

How strict rules 3 and 4 are is one ``Limits``, and there are three sets of them:

    FIRST       the first tests: 3 degree steps, released past 45 degrees of tilt, and a target
                outside the rules is refused.
    RECOVERY    getting up (12-dog-fall-recover): no tilt cut, since a lying dog is the point; 5
                degree steps, enough for the get-up's 4; a target outside the rules is cut short
                to the nearest one allowed instead of stopping the program halfway up.
    WITH_CATCH  RECOVERY, plus the catch's large steps inside one short window, asked for with
                ``move(..., fast=True)``. Only when the owner has said so.

Rules 1, 2 and 5, and a stop when blind or when the dog shuts down, hold in all three.

Nothing here has been run against the real dog yet: the tests run it against fake_dog.py.
"""

import os
import select
import time
from collections.abc import Callable
from dataclasses import dataclass, replace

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


@dataclass(frozen=True)
class Limits:
    """How far the Mover lets a program go (rules 3 and 4)."""

    step_deg: float = 3.0  # largest change of one target from the last
    tilt_deg: float | None = 45.0  # more tilt than this releases every servo; None: no tilt cut
    clip: bool = (
        False  # a target the rules forbid: refuse it, or cut it short to the nearest allowed
    )
    fast_deg: float = 0.0  # largest step inside a fast window (the catch); 0: no fast windows
    fast_s: float = 0.7  # how long a fast window stays open (12's catch lasts 0.63 s)
    fast_gap_s: float = 2.0  # least time from the start of one fast window to the next


FIRST = Limits()
RECOVERY = Limits(step_deg=5.0, tilt_deg=None, clip=True)
WITH_CATCH = replace(RECOVERY, fast_deg=150.0)  # the catch's largest step in 12 was 141 degrees
MARGIN_DEG = 3.0  # kept clear of each end of a servo's range


class Window:
    """The fast window of a set of Limits, on any clock (the Mover's, or a simulator's)."""

    def __init__(self, rules: Limits):
        self.rules, self.opened = rules, -np.inf

    def step(self, now: float, fast: bool) -> float:
        """The largest step allowed at ``now``, opening a window if one is asked for and allowed."""
        r = self.rules
        if fast and r.fast_deg > 0:
            if now - self.opened >= r.fast_gap_s:
                self.opened = now
            if now - self.opened < r.fast_s:
                return r.fast_deg
        return r.step_deg


def cut_short(target, last, lo, hi, step):
    """What ``clip`` sends: into the range first, then at most one step from the last target.
    Numbers or arrays, in any one unit."""
    return np.clip(np.clip(target, lo, hi), np.subtract(last, step), np.add(last, step))


class Mover(Watcher):
    """Joint control behind the rules above. Use as ``with Mover(port) as d: d.begin()``.
    ``rules``: FIRST, RECOVERY or WITH_CATCH (or ``replace`` one of them)."""

    def __init__(self, port, clock=time.monotonic, *, rules: Limits = FIRST, speed: int = 20,
                 margin_deg: float = MARGIN_DEG, stale_s: float = 0.15,
                 limits: dict[int, tuple[float, float]] | None = None):  # fmt: skip
        super().__init__(port, clock)
        self.rules, self.speed, self.stale_s = rules, speed, stale_s
        self.window = Window(rules)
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

    def move(self, degrees: dict[int, float], fast: bool = False) -> dict[int, float]:
        """New targets for some servos; the others keep theirs. Returns what was sent, which with
        ``clip`` may be short of what was asked. ``fast``: inside a fast window if the rules have
        one and the last window opened at least ``fast_gap_s`` ago; otherwise an ordinary step."""
        if self.target is None:
            raise Stopped("not in joint control: call begin() first")
        self.poll()
        self._check()
        step = self.window.step(self.clock(), fast)
        out = {}
        for i, deg in degrees.items():
            if i not in self.limits:
                raise ValueError(f"servo {i} is not one we command")
            if not np.isfinite(deg):
                raise ValueError(f"servo {i}: {deg} is not an angle")
            lo, hi = self.limits[i]
            last = self.target[i]
            if self.rules.clip:  # into the range, then at most one step from the last target
                deg = float(cut_short(deg, last, lo, hi, step))
            elif not lo <= deg <= hi:
                raise ValueError(f"servo {i}: {deg:.1f} deg is outside {lo:.0f}..{hi:.0f}")
            elif abs(deg - last) > step + 1e-6:
                raise ValueError(
                    f"servo {i}: {deg:.1f} deg is {abs(deg - last):.1f} from the last "
                    f"target, more than one step ({step})"
                )
            out[i] = deg
        self.port.write(p.write_joints(out))
        self.target.update(out)
        return out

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
        elif self.rules.tilt_deg is not None and (
            (tilt := self.tilt_deg(self.latest)) > self.rules.tilt_deg
        ):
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
