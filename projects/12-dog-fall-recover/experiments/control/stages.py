"""Balance, catch, settle, get up, balance again: one controller made of stages.

``Recover`` decides which stage it is in from what the dog can feel (which way is down, how fast it
turns, its joint angles) and lets that stage answer:

- **balance**: 11's hand-written controller, until the trunk is about to lean too far.
- **catch**: one move, decided once (``catch.Catch``). The only fast part.
- **settle**: hold still until the dog has stopped moving.
- **get up**: slowly, from however it lies (``getup.Slowly``, the trained policy, or the community
  policy). If that does not leave it standing, it settles and tries again.
"""

import numpy as np
from rfs11.control.leveller import Leveller

from ..motion.ease import Ease

STEP = 0.02
GONE = np.cos(np.radians(50))  # past this lean it is a fall, caught or not
OFF = 0.6  # rad between a joint and its command that says the dog is not standing on its feet
OFF_S, STILL_S, WAIT_S, BLEND_S = 0.3, 0.2, 2.0, 1.0
STILL = 0.35  # rad/s
BALANCE, CATCH, SETTLE, GET_UP = "balance", "catch", "settle", "get up"


class Recover:
    period, onboard = STEP, False

    def __init__(self, getup=None, catch=None, balance=None):
        """``getup`` None: it catches itself but stays down. ``catch`` None: it just falls."""
        self.balance, self.catch, self.getup = balance or Leveller(), catch, getup
        self.pose = self.balance.pose
        self.answer = {BALANCE: self.balancing, CATCH: self.catching, SETTLE: self.settling,
                       GET_UP: self.rising}  # fmt: skip

    def reset(self) -> None:
        self.balance.reset()
        self.last, self.blend = None, False
        self.go(BALANCE)

    def go(self, stage: str) -> None:
        self.doing, self.steps, self.count = stage, 0, 0

    def act(self, reading) -> np.ndarray:
        if self.last is None:  # is it standing at all?
            self.last = self.pose
            if np.abs(reading.joints - self.pose).max() > OFF or -reading.gravity[2] < GONE:
                self.last = reading.joints.copy()
                self.go(SETTLE)
        stage = self.doing
        self.last = self.answer[stage](reading)
        self.steps += self.doing == stage
        return self.last

    # Every stage answers with the 15 servo targets and may hand over to another one.

    def balancing(self, reading) -> np.ndarray:
        if self.catch and not self.blend and self.catch.needed(reading):
            self.catch.start(reading)
            self.go(CATCH)
            return self.catching(reading)
        lost = np.abs(reading.joints - self.last).max() > OFF
        self.count = self.count + 1 if lost else 0
        if -reading.gravity[2] < GONE or self.count * STEP > OFF_S:
            self.go(SETTLE)
            return self.last
        target = self.balance.act(reading)
        if self.blend:  # just got up: from its last command into live balancing, without a jump
            u = min(self.steps * STEP / BLEND_S, 1.0)
            self.blend = u < 1.0
            target = (1 - u) * self.landed + u * target
        return target

    def catching(self, reading) -> np.ndarray:
        if self.steps * STEP >= self.catch.seconds:
            self.go(SETTLE)
            return self.last
        return self.catch.act(reading)

    def settling(self, reading) -> np.ndarray:
        self.count = self.count + 1 if np.linalg.norm(reading.gyro) < STILL else 0
        if self.getup and (self.count * STEP >= STILL_S or self.steps * STEP >= WAIT_S):
            self.getup.start(reading, self.last)
            self.go(GET_UP)
        return self.last

    def rising(self, reading) -> np.ndarray:
        target, verdict = self.getup.act(reading)
        if verdict == "up":
            self.balance.reset()
            self.blend, self.landed = True, target
            self.go(BALANCE)
        elif verdict == "failed":
            self.go(SETTLE)
        return target


class Landing:
    """Wraps a get-up that only knows how to move (a policy): says when it is up, then eases its
    last pose into the stance."""

    LEVEL, STEADY_S, GIVE_UP_S = np.cos(np.radians(10)), 0.4, 8.0

    def __init__(self, mover, pose: np.ndarray):
        self.mover, self.pose = mover, pose

    def start(self, reading, last) -> None:
        self.mover.start(reading, last)
        self.ease, self.steps, self.count = None, 0, 0

    def act(self, reading) -> tuple[np.ndarray, str]:
        self.steps += 1
        if self.ease is not None:
            t = (self.steps - self.eased) * STEP
            return self.ease.at(t), "up" if t >= self.ease.seconds else ""
        target = self.mover.act(reading)
        steady = -reading.gravity[2] > self.LEVEL and np.linalg.norm(reading.gyro) < 1.0
        self.count = self.count + 1 if steady else 0
        if self.count * STEP >= self.STEADY_S:
            self.ease, self.eased = Ease(target, self.pose, 0.6), self.steps
        return target, "failed" if self.steps * STEP > self.GIVE_UP_S else ""
