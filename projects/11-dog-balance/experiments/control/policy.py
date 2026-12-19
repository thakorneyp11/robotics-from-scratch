"""The trained policy: a small network from the last readings and answers to 12 leg targets.

It must feed the network exactly what training did (trainer/rfs_dog_tasks/balance.py): the last
five readings of 18 numbers, oldest first, then its last three answers, oldest first.
"""

from pathlib import Path

import numpy as np
import onnxruntime as ort

from ..core import plant
from ..core.paths import POLICIES

BEST = POLICIES / "balance.onnx"
ACTION_SCALE, READINGS, ANSWERS = 0.3, 5, 3


class Policy:
    period, onboard = 0.02, False
    pose = plant.STAND

    def __init__(self, path: str | Path | None = None):
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.net = ort.InferenceSession(
            str(path or BEST), options, providers=["CPUExecutionProvider"]
        )

    def reset(self) -> None:
        self.readings: np.ndarray | None = None
        self.answers = np.zeros((ANSWERS, 12), np.float32)

    def see(self, reading) -> np.ndarray:
        """The network's input after this reading."""
        now = np.r_[reading.gravity, reading.gyro, reading.joints[:12]].astype(np.float32)
        if self.readings is None:
            self.readings = np.tile(now, (READINGS, 1))
        else:
            self.readings = np.r_[self.readings[1:], now[None]]
        return np.r_[self.readings.ravel(), self.answers.ravel()]

    def act(self, reading) -> np.ndarray:
        answer = self.net.run(None, {"obs": self.see(reading)[None]})[0][0]
        self.answers = np.r_[self.answers[1:], answer[None]]
        return np.r_[plant.STAND[:12] + ACTION_SCALE * answer, plant.STAND[12:]]
