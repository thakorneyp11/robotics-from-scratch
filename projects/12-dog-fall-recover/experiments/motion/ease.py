"""Slow by construction: every servo command outside the catch comes out of ``Ease``.

It goes from the last command to a pose along half a cosine, starting and ending at rest, and takes
however long it must so that no servo is ever asked to turn faster than ``FASTEST``. So a motion
made of poses cannot flicker, whatever the poses are: each servo changes direction at most once
per pose, and no command is further than ``FASTEST`` × 20 ms from the one before.
"""

import numpy as np

FASTEST = 3.5  # rad/s, which is 4 degrees per 20 ms command


class Ease:
    def __init__(self, start: np.ndarray, pose: np.ndarray, seconds: float = 0.0,
                 fastest: float = FASTEST):  # fmt: skip
        self.start, self.way = np.asarray(start, float), np.asarray(pose, float) - start
        self.seconds = max(seconds, np.pi / 2 * float(np.abs(self.way).max()) / fastest, 0.02)

    def at(self, t: float) -> np.ndarray:
        u = min(max(t / self.seconds, 0.0), 1.0)
        return self.start + (0.5 - 0.5 * np.cos(np.pi * u)) * self.way


# joint order: fl, fr, br, bl (hip, thigh, calf each), then the arm (turn, shoulder, elbow)
_SWAP = np.array([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8, 12, 13, 14])
_SIGN = np.array([1.0] * 12 + [-1.0, 1.0, 1.0])


def mirror(pose: np.ndarray) -> np.ndarray:
    """The same pose with left and right swapped (the hips already turn the other way on the
    other side, so only the arm's turn changes sign)."""
    return np.asarray(pose)[..., _SWAP] * _SIGN
