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
from rfs11.bench import arena as balance

from ..core import plant as solid
from .world import NUDGE_AT, SECONDS, Fall

DT, STEP = 0.002, 0.02  # s: physics, control
FALLING_S = 0.6  # s after the shove that belong to the fall and the catch, not to the get-up
UPRIGHT = np.cos(np.radians(14))
TOPPLED = np.cos(np.radians(60))
SWING = np.radians(2.0)
SETTLE_S = 2.0  # s a dropped dog lies before the controller gets it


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
        super().__init__(on_board=False, dt=DT, make_dog=make_dog)
        m = self.model
        own = [g for g in range(m.ngeom) if self.dog_bodies[m.geom_bodyid[g]]]
        self.others = np.array([g for g in own if g not in set(self.wheels)])
        self.shins = {m.geom(f"dog/{leg}_calf_collision").id for leg in solid.plant.LEGS}
        self.lower = self.shins | set(self.wheels.tolist())
        # two surfaces rub with the larger of their frictions: leave it to the dog's
        m.geom_friction[self.floor, 0] = self._plain["geom_friction"][self.floor, 0] = 0.01

    def become(self, w: Fall) -> None:
        super().become(w)
        self.model.geom_friction[self.others, 0] = w.body_friction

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
                seen.append(self.reading(w, rng))
                target = np.clip(controller.act(seen[0]), self.lo, self.hi)
                pending.append((i + delay, target - zero))
                sent[k], poses[k] = target, d.qpos
                doing = getattr(controller, "doing", "")
                if not phases or phases[-1][1] != doing:
                    phases.append((i * dt, doing))
            while pending and pending[0][0] <= i:
                d.ctrl[self.act] = pending.popleft()[1]
            self.shove(w, i * dt)
            moving[k] = np.linalg.norm(d.qvel[self.rv : self.rv + 3])
            mujoco.mj_step(m, d)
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
