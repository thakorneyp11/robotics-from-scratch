"""The trained get-up: the slow motion, corrected 50 times a second by a small network.

It must feed the network exactly what training did (trainer/rfs_dog_getup): the last five readings
of 21 numbers, oldest first; the slow motion's next command, the one 0.3 s later and the correction
so far; then its last two answers. The correction is held to ``REACH`` and follows
the answers slowly (``GENTLE``, ``SLEW``), so whatever the network answers, the servos get smooth
commands.
"""

import numpy as np
import onnxruntime as ort

from ..core.paths import POLICIES
from .getup import Slowly

BEST = POLICIES / "getup.onnx"
READINGS, ANSWERS, AHEAD = 5, 2, 15
REACH, GENTLE, SLEW = 0.4, 0.08, 0.015  # rad, share and rad per command


class Policy(Slowly):
    def __init__(self, stance: np.ndarray, path=None):
        super().__init__(stance)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.net = ort.InferenceSession(
            str(path or BEST), options, providers=["CPUExecutionProvider"]
        )

    def start(self, reading, last) -> None:
        super().start(reading, last)
        self.readings = None
        self.answers = np.zeros((ANSWERS, 15), np.float32)
        self.extra = np.zeros(15)

    def act(self, reading) -> tuple[np.ndarray, str]:
        self.decide(reading)
        now = np.r_[reading.gravity, reading.gyro, reading.joints].astype(np.float32)
        full = self.readings is None
        self.readings = np.tile(now, (READINGS, 1)) if full else np.r_[self.readings[1:], now[None]]
        soon = self.todo[min(self.k + AHEAD, len(self.todo) - 1)]  # while folding: no further
        see = np.r_[self.readings.ravel(), self.todo[self.k], soon, self.extra,
                    self.answers.ravel()]  # fmt: skip
        answer = self.net.run(None, {"obs": see.astype(np.float32)[None]})[0][0]
        self.answers = np.r_[self.answers[1:], answer[None]]
        want = REACH * np.clip(answer, -1, 1)
        self.extra = self.extra + np.clip(GENTLE * (want - self.extra), -SLEW, SLEW)
        command, verdict = super().act(reading)
        return command + self.extra, verdict
