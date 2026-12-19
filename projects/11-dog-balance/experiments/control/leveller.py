"""A leveller written by hand: work out how the board leans, keep the body level over it and the
weight between the feet. No learning; its nine numbers are tuned by search (tune.py).

Every 20 ms, from the same readings the policy gets:
1. The joint angles say where the four feet are, seen from the trunk. A plane through them is the
   board. With the direction of gravity, that gives the board's lean.
2. Choose where the trunk should be over the planted feet: turned back towards level by a share of
   the lean, and moved uphill so the centre of mass stays over the middle of the feet. Both react
   early, using the gyro as a look-ahead.
3. Inverse kinematics turns that into servo targets.
It never lifts a foot, so a shove that needs a step beats it. That is the policy's opening.
"""

import json

import numpy as np

from ..core import plant
from ..core.paths import RESULTS
from . import legs

# name: (start value, spread of the first search, lowest, highest)
NUMBERS = {
    "height": (0.100, 0.015, 0.06, 0.125),  # m, hip axis above the axles
    "width": (0.0, 0.01, -0.02, 0.03),  # m, feet further out than straight below the hips
    "length": (0.0, 0.01, -0.02, 0.03),  # m, front and rear feet further apart
    "forward": (0.0, 0.01, -0.04, 0.04),  # m, trunk ahead of the middle of the feet
    "level": (0.7, 0.3, 0.0, 1.2),  # share of the board's lean taken out of the trunk
    "shift": (0.7, 0.3, 0.0, 1.5),  # share of the uphill move that centres the weight
    "ahead": (0.05, 0.05, 0.0, 0.3),  # s the gyro is trusted to predict the lean
    "brace": (0.0, 0.02, -0.1, 0.1),  # m of trunk shift per rad/s of turning
    "smooth": (0.3, 0.2, 0.0, 0.9),  # how much of the last command is kept
}


class Leveller:
    period, onboard = 0.02, False

    def __init__(self, numbers: dict | None = None, *, feedback: bool = True):
        """``feedback=False``: the same stance, held still (what the stance alone is worth)."""
        if numbers is None:
            numbers = json.loads((RESULTS / "leveller.json").read_text())["numbers"]
        self.n, self.feedback = numbers, feedback
        self.feet = legs.HIP.copy()
        self.feet[:, 1] += legs.SIDE * (legs.LATERAL + legs.OUTSIDE + self.n["width"])
        self.feet[:, 0] += np.sign(legs.HIP[:, 0]) * self.n["length"]
        self.feet -= self.feet.mean(0)
        self.feet[:, 2] = 0.0
        self.middle = np.array([legs.HIP[:, 0].mean() + self.n["forward"], 0.0, legs.HIP[0, 2]])
        self.pose = self._solve(np.eye(3), np.zeros(2))

    def _solve(self, turn: np.ndarray, shift: np.ndarray) -> np.ndarray:
        """Targets for a trunk turned by ``turn`` and shifted, both relative to the board."""
        origin = np.array([shift[0], shift[1], self.n["height"]]) - turn @ self.middle
        seen = (self.feet - origin) @ turn  # the feet in the trunk's frame
        return np.r_[legs.inverse(seen), plant.STAND[12:]]

    def reset(self) -> None:
        self.last = self.pose

    def act(self, reading) -> np.ndarray:
        if not self.feedback:
            return self.pose
        feet = legs.forward(reading.joints[:12])
        _, _, v = np.linalg.svd(feet - feet.mean(0))
        normal = v[2] * np.sign(v[2][2])  # the board's normal, in the trunk's frame
        up = -reading.gravity
        up = up - self.n["ahead"] * np.cross(reading.gyro, up)  # a moment from now
        up /= np.linalg.norm(up)
        # in the board's frame (heading of the trunk): where up is
        to_board = legs.rotation(-normal).T  # turns board axes into trunk axes
        lean = to_board.T @ up
        lean = lean / np.linalg.norm(lean)
        part = self.n["level"]
        want = np.array([part * lean[0], part * lean[1], 1.0])
        turn = legs.rotation(-want / np.linalg.norm(want)).T
        # the weight hangs along gravity: move the trunk uphill by height times the lean
        tall = self.n["height"] + 0.02
        shift = self.n["shift"] * tall * lean[:2] / max(lean[2], 0.3)
        shift = shift + self.n["brace"] * np.array([-reading.gyro[1], reading.gyro[0]])
        target = self._solve(turn, np.clip(shift, -0.07, 0.07))
        self.last = self.n["smooth"] * self.last + (1 - self.n["smooth"]) * target
        return self.last
