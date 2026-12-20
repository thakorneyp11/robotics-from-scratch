"""The get-up written by hand: feel how it lies, play the slow motion for that, check, repeat.

1. Fold the legs, which leaves the dog on a side, on its back or on its belly.
2. Gravity says which. Play the motion the search found for it (motion/search.py), mirrored if it
   lies the other way round; on its belly it only has to push up.
3. It ends in the stance of the balance controller. See whether the dog stands.
"""

import numpy as np

from ..motion import plan

LEVEL = np.cos(np.radians(14))


class Slowly:
    def __init__(self, stance: np.ndarray, found: dict | None = None):
        self.plans = plan.plans(stance, found)

    def start(self, reading, last) -> None:
        self.todo, self.k, self.way = plan.fold(last), 0, None

    def decide(self, reading) -> None:
        """Once the legs are folded it is clear how the dog lies, and so what to play."""
        if self.k == len(self.todo) and self.way is None:
            self.way = plan.WAYS.index(plan.lying(reading.gravity))
            self.todo, self.k = self.plans[self.way], 0

    def act(self, reading) -> tuple[np.ndarray, str]:
        self.decide(reading)
        command = self.todo[self.k]
        self.k += 1
        if self.way is None or self.k < len(self.todo):
            return command, ""
        return command, "up" if -reading.gravity[2] > LEVEL else "failed"
