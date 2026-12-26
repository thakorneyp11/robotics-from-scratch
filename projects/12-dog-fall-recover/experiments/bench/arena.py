"""One attempt: a controller and a fall, from the shove to standing again.

Same dog, servos, sensors and delays as 11's arena, but falling over does not end it. The run is
recorded 50 times a second and judged afterwards:

- **toppled**: the trunk leaned more than 60 degrees at some point after the shove.
- **down**: a part other than a lower leg or a wheel touched the floor, or it toppled.
- **stood**: standing (within 14 degrees of level, only wheels on the floor) for the last second
  before the nudge and for the last second of the run.
- **calm** is measured on what the controller sends, from the moment the fall is over
  (``FALLING_S`` after the shove) until the dog stands:
  - ``reversals``: how often a servo's command changes direction, per joint and second, counting
    only swings above 2 degrees, so sensor noise does not count;
  - ``jump``: the largest change of any command from one 20 ms step to the next, degrees;
  - ``speed``: the fastest any joint really turned, rad/s.
"""

from collections import deque
from dataclasses import dataclass, field

import common  # noqa: F401  (headless GL; import before mujoco)

import mujoco
import numpy as np
from rfs10.core import dog
from rfs10.link import client
from rfs11.bench import arena as balance
from rfs11.core.plant import JOINTS

from ..core import plant as solid
from .world import NUDGE_AT, SECONDS, Fall

DT, STEP = 0.002, 0.02  # s: physics, control
FALLING_S = 0.6  # s after the shove that belong to the fall and the catch, not to the get-up
UPRIGHT = np.cos(np.radians(14))
TOPPLED = np.cos(np.radians(60))
SWING = np.radians(2.0)
SETTLE_S = 2.0  # s a dropped dog lies before the controller gets it
# what can still be wrong on the real dog (bench/robust.py)
LOST_BURST = 0.06  # s: lost messages come in runs this long on average
BUMPS_HALF, BUMPS_CELL, BUMPS_WIDE = 3.0, 0.025, 0.05  # m: the uneven floor, its grid, its bumps
TILT_TAU = 0.003 * 0.98 / 0.02  # s: the firmware's tilt filter on an ICM42670 (see Estimate)
ACC_NOISE = 0.05  # m/s²


@dataclass
class Attempt:
    toppled: bool
    down: bool
    stood: bool
    seconds: float | None  # from the end of the shove until it stood for good (None: never)
    reversals: float
    jump: float  # degrees in 20 ms
    speed: float  # rad/s
    hit: float  # m/s, the trunk's speed when a part other than a wheel first touched the floor
    phases: tuple = ()  # (time, what the controller says it is doing)
    poses: np.ndarray = field(default=None, repr=False)  # qpos, 50 a second
    sent: np.ndarray = field(default=None, repr=False)  # servo commands, 50 a second


def reversals(sent: np.ndarray, swing: float = SWING) -> float:
    """Mean number of direction changes per joint. A change counts once the command has come back by
    more than ``swing`` from its furthest point."""
    count = 0
    for track in sent.T:
        way, far = 0, track[0]
        for v in track:
            if way >= 0 and v > far or way <= 0 and v < far:
                if way == 0 and abs(v - far) <= swing:
                    continue
                way, far = way or (1 if v > far else -1), v
            elif abs(v - far) > swing:
                way, far, count = -way or (1 if v > far else -1), v, count + 1
    return count / sent.shape[1]


class Arena(balance.Arena):
    def __init__(self, make_dog=solid.dog_spec):
        super().__init__(on_board=False, dt=DT, make_dog=make_dog, dress=uneven)
        m = self.model
        self.plane, self.bumps = m.geom("floor").id, m.geom("bumps").id
        self.cells = m.hfield_nrow[0]
        self.acc = m.sensor_adr[m.sensor("dog/imu_accel").id]
        own = [g for g in range(m.ngeom) if self.dog_bodies[m.geom_bodyid[g]]]
        self.others = np.array([g for g in own if g not in set(self.wheels)])
        self.shins = {m.geom(f"dog/{leg}_calf_collision").id for leg in solid.plant.LEGS}
        self.lower = self.shins | set(self.wheels.tolist())
        # two surfaces rub with the larger of their frictions: leave it to the dog's
        for g in (self.plane, self.bumps):
            m.geom_friction[g, 0] = self._plain["geom_friction"][g, 0] = 0.01
        self.estimate = None

    def become(self, w: Fall) -> None:
        super().become(w)
        m = self.model
        m.geom_friction[self.others, 0] = w.body_friction
        # one floor at a time: the flat one, or one with bumps
        self.floor = self.bumps if w.bumps else self.plane
        for g in (self.plane, self.bumps):
            m.geom_contype[g], m.geom_conaffinity[g] = (2, 1) if g == self.floor else (0, 0)
        if w.bumps:
            m.hfield_data[:] = bumps(w, self.cells).ravel()

    def under(self, xy: np.ndarray) -> float:
        """How high the floor is around a point, at most."""
        i, j = np.round((np.asarray(xy) + BUMPS_HALF) / BUMPS_CELL).astype(int)
        field = self.model.hfield_data.reshape(self.cells, self.cells)
        return float(field[max(j - 1, 0) : j + 2, max(i - 1, 0) : i + 2].max())

    def stand(self, pose: np.ndarray, zero=0.0) -> None:
        super().stand(pose, zero)
        if self.floor == self.bumps:  # on the highest bump under a wheel
            m, d = self.model, self.data
            d.qpos[self.rq + 2] += max(self.under(d.geom_xpos[g][:2]) for g in self.wheels)
            mujoco.mj_forward(m, d)

    def reading(self, w: Fall, rng) -> balance.Reading:
        r = super().reading(w, rng)
        gyro = r.gyro + w.gyro_bias
        gyro[np.abs(gyro) < w.gyro_dead] = 0.0
        down = self.estimate.gravity() if self.estimate else r.gravity
        return balance.Reading(r.t, down, gyro, r.joints)

    def servos(self, target: np.ndarray, play: float) -> np.ndarray:
        """What the servos work towards: with play in the gears, nothing until the gap is taken."""
        if not play:
            return target
        q = self.data.qpos[self.qadr]
        off = target - q
        return q + np.sign(off) * np.maximum(np.abs(off) - play / 2, 0.0)

    def felt(self, w: Fall, rng) -> tuple[np.ndarray, np.ndarray]:
        """The IMU's raw acceleration (the firmware's sign: gravity, m/s²) and turn rate (rad/s), in
        the trunk's frame. The model's IMU site is turned half round, so x and y change sign."""
        d = self.data
        f = d.sensordata[self.acc : self.acc + 3] * (-1, -1, 1)
        gyro = d.qvel[self.rv + 3 : self.rv + 6] + w.gyro_bias
        return -f + ACC_NOISE * rng.normal(size=3), gyro

    def lie(self, w: Fall) -> np.ndarray:
        """Drop the dog and let it come to rest, its servos holding the pose it fell with."""
        m, d = self.model, self.data
        quat, joints = w.lying
        mujoco.mj_resetData(m, d)
        joints = np.clip(joints, m.jnt_range[self.jnt, 0], m.jnt_range[self.jnt, 1])
        d.qpos[self.rq : self.rq + 7] = (0, 0, 0.25, *quat)
        d.qpos[self.qadr] = d.ctrl[self.act] = joints
        for _ in range(round(SETTLE_S / self.dt)):
            mujoco.mj_step(m, d)
        d.time = 0.0
        return joints

    def on_floor(self) -> set:
        """The dog's geoms that touch the floor."""
        g = self.data.contact.geom[: self.data.ncon]
        return set(np.where(g[:, 0] == self.floor, g[:, 1], g[:, 0])[(g == self.floor).any(1)])

    def run(self, controller, w: Fall, seconds: float = SECONDS) -> Attempt:
        m, d, dt = self.model, self.data, self.dt
        self.become(w)
        zero = np.asarray(w.zero)
        if w.lying:
            first = self.lie(w)
        else:
            self.stand(controller.pose, zero)
            first = np.asarray(controller.pose)
        controller.reset()
        rng = np.random.default_rng(w.noise)
        other = np.random.default_rng([w.noise, 12])  # the errors' own: the rest stay as they were
        lost_in, lost_out = Losses(w.lost, other), Losses(w.lost, other)
        self.estimate = None
        if w.estimate:
            self.estimate = Estimate(-9.81 * d.xmat[self.base].reshape(3, 3)[2])
        applied = d.ctrl[self.act].copy()
        gate = Gate(w.link) if w.link else None
        every, steps = round(STEP / dt), round(seconds / dt)
        seen, pending = deque(maxlen=w.sensor_lag + 1), deque()
        delay = round(w.command_lag / dt)
        n = steps // every
        poses, sent = np.empty((n, m.nq)), np.empty((n, 15))
        up, only_wheels, body = np.empty(n), np.empty(n, bool), np.zeros(n, bool)
        fast, moving = np.zeros(n), np.zeros(n)
        phases, hit, target = [], None, first
        for i in range(steps):
            k = i // every
            if i % every == 0:
                new = self.reading(w, rng)
                seen.append(seen[-1] if lost_in() and seen else new)
                target = np.clip(controller.act(seen[0]), self.lo, self.hi)
                if gate:
                    target = gate(target, seen[0].joints, i * dt, getattr(controller, "doing", ""))
                if not lost_out():
                    pending.append((i + delay, target - zero))
                sent[k], poses[k] = target, d.qpos
                doing = getattr(controller, "doing", "")
                if not phases or phases[-1][1] != doing:
                    phases.append((i * dt, doing))
            while pending and pending[0][0] <= i:
                applied = pending.popleft()[1]
            d.ctrl[self.act] = self.servos(applied, w.play)
            self.shove(w, i * dt)
            moving[k] = np.linalg.norm(d.qvel[self.rv : self.rv + 3])
            mujoco.mj_step(m, d)
            if self.estimate:
                self.estimate.update(*self.felt(w, other), dt)
            fast[k] = max(fast[k], np.abs(d.qvel[self.vadr]).max())
            if i % every == every - 1:
                floor = self.on_floor()
                up[k] = d.xmat[self.base][8]
                only_wheels[k] = floor <= set(self.wheels)
                body[k] = not floor <= self.lower
                if hit is None and not only_wheels[k] and i * dt >= w.knocked_at:
                    hit = moving[k]
        return self.judge(w, up, only_wheels, body, fast, sent, poses, hit, tuple(phases))

    def shove(self, w: Fall, t: float) -> None:
        d = self.data
        d.xfrc_applied[self.base] = 0
        for at, jx, jy, z in w.shoves:
            if at <= t < at + balance.SHOVE_S:
                f = np.array([jx, jy, 0.0]) / balance.SHOVE_S
                d.xfrc_applied[self.base, :3] = f
                arm = d.xmat[self.base].reshape(3, 3) @ [-0.03, 0.0, z]
                arm = arm + d.xpos[self.base] - d.xipos[self.base]
                d.xfrc_applied[self.base, 3:] = np.cross(arm, f)

    def judge(self, w, up, only_wheels, body, fast, sent, poses, hit, phases) -> Attempt:
        hz = round(1 / STEP)
        start, nudge = round(w.knocked_at * hz), min(round(NUDGE_AT * hz), len(up))
        standing = (up > UPRIGHT) & only_wheels
        before = standing[:nudge]
        stood = bool(before[-hz:].all() and standing[-hz:].all())
        off = np.flatnonzero(~before[start:])
        back = start + (off[-1] + 1 if len(off) else 0)  # standing for good from here
        got_up = bool(before[-hz:].all())
        begin = start + (0 if w.lying else round(FALLING_S * hz))
        end = max(back, begin + hz) if got_up else nudge  # at least a second to count over
        window = sent[begin:end]
        toppled = bool((up[start:nudge] < TOPPLED).any())
        return Attempt(
            toppled=toppled,
            down=toppled or bool(body[start:nudge].any()),
            stood=stood,
            seconds=(back - start) / hz if got_up else None,
            reversals=reversals(window) / (len(window) / hz),
            jump=float(np.degrees(np.abs(np.diff(window, axis=0)).max())),
            speed=float(fast[begin:end].max()),
            hit=float(hit or 0.0),
            phases=phases, poses=poses, sent=sent,
        )  # fmt: skip


def uneven(spec: mujoco.MjSpec) -> None:
    """A second floor, with bumps, for ``Fall.bumps``. Off until a world asks for it."""
    n = round(2 * BUMPS_HALF / BUMPS_CELL) + 1
    spec.add_hfield(name="bumps", size=[BUMPS_HALF, BUMPS_HALF, 1.0, 0.05], nrow=n, ncol=n,
                    userdata=[0.0] * (n * n - 1) + [1.0])  # fmt: skip
    # compiled to touch the dog, so it can be switched on later (``Arena.become``)
    spec.worldbody.add_geom(name="bumps", type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="bumps",
                            contype=2, conaffinity=1)  # fmt: skip


def bumps(w: Fall, n: int) -> np.ndarray:
    """Heights in m: smooth random bumps about ``BUMPS_WIDE`` across, from 0 to ``w.bumps``."""
    rng = np.random.default_rng([w.noise, 13])
    raw = rng.normal(size=(n, n))
    reach = round(3 * BUMPS_WIDE / BUMPS_CELL)
    bell = np.exp(-0.5 * (np.arange(-reach, reach + 1) * BUMPS_CELL / BUMPS_WIDE) ** 2)
    for axis in (0, 1):
        raw = np.apply_along_axis(np.convolve, axis, raw, bell, "same")
    raw -= raw.min()
    return w.bumps * raw / raw.max()


class Gate:
    """The dog link's gate (rfs10 ``client.Mover`` with ``clip``), on the simulator's clock: each
    command is cut into the servo's range and to one step from the last; a step is large only
    inside a fast window, asked for while the controller is catching."""

    def __init__(self, rules: str):
        self.window = client.Window(getattr(client, rules))
        safe, margin = client.safe_limits(), client.MARGIN_DEG
        ids = [dog.BY_JOINT[j].id for j in JOINTS]
        self.lo = np.radians([safe[i][0] + margin for i in ids])
        self.hi = np.radians([safe[i][1] - margin for i in ids])
        self.last = None

    def __call__(self, target, measured, now: float, doing: str) -> np.ndarray:
        if self.last is None:  # begin(): the targets start where the joints are
            self.last = np.asarray(measured, float).copy()
        step = np.radians(self.window.step(now, doing == "catch"))
        self.last = client.cut_short(target, self.last, self.lo, self.hi, step)
        return self.last


class Losses:
    """Which messages are lost: a share of them, in runs (a two-state Markov chain, 50 a second)."""

    def __init__(self, share: float, rng):
        self.end = STEP / LOST_BURST
        self.start = share * self.end / (1 - share) if share else 0.0
        self.rng, self.now = rng, False

    def __call__(self) -> bool:
        if self.start:
            self.now = self.rng.random() < (1 - self.end if self.now else self.start)
        return self.now


class Estimate:
    """Roll and pitch the way the dog's own firmware works them out, which is what it reports.

    Ported from xgodog_firmware ``src/sensor/attitude.cpp`` (``ImuEstimator::update``, ICM42670):
    roll and pitch are turned on by the gyro, then pulled towards the angles the accelerometer
    gives, which are wrong whenever the dog accelerates. The angles are Euler angles, mixed as
    plain numbers, so near 180 degrees of roll two estimates average to nonsense, as on the dog.
    It starts settled, as after the firmware's calibration at rest.
    """

    def __init__(self, acc: np.ndarray):
        self.roll, self.pitch = self.from_gravity(acc)

    @staticmethod
    def from_gravity(acc: np.ndarray) -> tuple[float, float]:
        ax, ay, az = acc
        return np.arctan2(-ay, -az), np.arctan2(ax, np.hypot(ay, az))

    def update(self, acc: np.ndarray, gyro: np.ndarray, dt: float) -> None:
        gx, gy, gz = gyro
        sr, cr, cp = np.sin(self.roll), np.cos(self.roll), np.cos(self.pitch)
        roll_rate = pitch_rate = 0.0
        if abs(cp) >= 0.05:  # near straight up or down the firmware stops turning the angles
            yaw_rate = (gy * sr + gz * cr) / cp
            roll_rate = gx + np.sin(self.pitch) * yaw_rate
            pitch_rate = gy * cr - gz * sr
        roll, pitch = self.roll + roll_rate * dt, self.pitch + pitch_rate * dt
        pull = dt / (TILT_TAU + dt)
        if np.dot(acc, acc) > 1e-6:
            seen = self.from_gravity(acc)
            roll, pitch = (1 - pull) * roll + pull * seen[0], (1 - pull) * pitch + pull * seen[1]
        self.roll, self.pitch = roll, pitch

    def gravity(self) -> np.ndarray:
        """Which way is down in the trunk's frame, as these angles say."""
        sr, cr = np.sin(self.roll), np.cos(self.roll)
        return np.array([np.sin(self.pitch), -sr, -cr]) * (
            1,
            np.cos(self.pitch),
            np.cos(self.pitch),
        )
