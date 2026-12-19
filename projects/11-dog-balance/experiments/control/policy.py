"""The trained policy: a small network from the last readings and answers to 12 leg targets.

It must feed the network exactly what training did (trainer/rfs_dog_tasks/balance.py): the last
five readings of 18 numbers, oldest first, then its last three answers, oldest first.
"""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from ..core import plant
from ..core.paths import POLICIES

BEST = POLICIES / "balance.onnx"
READINGS, ANSWERS = 5, 3


class Policy:
    period, onboard = 0.02, False

    def __init__(self, path: str | Path | None = None):
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.net = ort.InferenceSession(
            str(path or BEST), options, providers=["CPUExecutionProvider"]
        )
        about = self.net.get_modelmeta().custom_metadata_map  # written by trainer's run.py
        self.pose = np.array(json.loads(about["pose"])) if "pose" in about else plant.STAND
        self.scale = float(about.get("action_scale", 0.3))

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
        return np.r_[self.pose[:12] + self.scale * answer, self.pose[12:]]
