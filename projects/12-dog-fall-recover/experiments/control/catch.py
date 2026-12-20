"""The catch: when the trunk is about to lean too far, one move that brings the dog down low.

There is no time for more. From 25 degrees of lean to the first hard contact it takes a tenth to a
quarter of a second. So the move is decided once, from the way the dog is falling, and then held:
the legs on the falling side go to one shape and the legs on the far side to another.

The servos are kept soft while it happens. The dog's joints only take positions, so "soft" is made
of positions: each command is only part of the way from where the joint is now to where it should
go, which a servo answers with that part of its force.

Its numbers are found by search (control/tune.py) and stored in results/catch.json.
"""

import json

import numpy as np

from ..core.paths import RESULTS

ARM = np.array([0.0, -1.57, 1.35])  # folded, as in the stance
FORE, LEFT = np.array([1.0, 1.0, -1.0, -1.0]), np.array([1.0, -1.0, -1.0, 1.0])  # fl, fr, br, bl
# name: (start value, spread of the first search, lowest, highest). The start is what a first search
# found, when falling sideways still shared its numbers with falling forwards and backwards.
NUMBERS = {
    "lean": (21.3, 4.0, 12.0, 45.0),  # degrees, predicted, at which it gives up balancing
    "ahead": (0.095, 0.03, 0.0, 0.25),  # s the gyro is trusted to predict the lean
    "soft": (0.72, 0.2, 0.05, 1.0),  # share of the way to the pose each command asks for
    "seconds": (0.62, 0.1, 0.3, 1.0),
    "hip": (-0.5, 0.15, -0.6, 0.6),  # the middle shape, rad: minus spreads the legs
    "thigh": (1.58, 0.25, -1.2, 1.9),
    "calf": (-0.59, 0.25, -1.1, 1.0),
    # added on the end it falls onto and taken off at the other: falling forwards or backwards
    "hip_end": (-0.35, 0.15, -0.6, 0.6),
    "thigh_end": (0.15, 0.25, -1.5, 1.5),
    "calf_end": (-0.84, 0.25, -1.1, 1.1),
    # the same for falling onto a side
    "hip_side": (-0.35, 0.25, -0.6, 0.6),
    "thigh_side": (0.15, 0.5, -1.5, 1.5),
    "calf_side": (-0.84, 0.5, -1.1, 1.1),
}
PARTS = ("hip", "thigh", "calf")


class Catch:
    def __init__(self, numbers: dict | None = None):
        self.n = numbers or json.loads((RESULTS / "catch.json").read_text())["numbers"]
        self.seconds = self.n["seconds"]

    def soon(self, reading) -> np.ndarray:
        """Which way is up a moment from now, seen from the trunk."""
        up = -reading.gravity
        up = up - self.n["ahead"] * np.cross(reading.gyro, up)
        return up / np.linalg.norm(up)

    def needed(self, reading) -> bool:
        return self.soon(reading)[2] < np.cos(np.radians(self.n["lean"]))

    def start(self, reading) -> None:
        up = self.soon(reading)
        # it falls towards the side that goes down: the one "up" points away from
        way = -up[:2] / max(np.hypot(*up[:2]), 1e-6)
        middle, end, side = ([self.n[p + what] for p in PARTS] for what in ("", "_end", "_side"))
        legs = np.array(middle) + np.outer(way[0] * FORE, end) + np.outer(way[1] * LEFT, side)
        self.target = np.r_[np.ravel(legs), ARM]

    def act(self, reading) -> np.ndarray:
        return reading.joints + self.n["soft"] * (self.target - reading.joints)
