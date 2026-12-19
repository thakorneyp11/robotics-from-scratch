"""Do nothing: hold one pose and let the servos' stiffness do the rest."""

import numpy as np

from ..core import plant


class Hold:
    period, onboard = 0.02, False

    def __init__(self, pose: np.ndarray = plant.STAND):
        self.pose = np.asarray(pose, float)

    def reset(self) -> None:
        pass

    def act(self, reading) -> np.ndarray:
        return self.pose
