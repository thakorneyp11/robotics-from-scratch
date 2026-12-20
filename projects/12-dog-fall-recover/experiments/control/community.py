"""The get-up policy somebody in the community trained with the maker's own recipe, as an opponent.

robomotic/XGO on Hugging Face (Apache-2.0), task ``Mini2SW-Turn-Flat`` of Luwu's luwu_mjlab. It was
trained on an earlier version of the maker's model, in which the dog's parts pass through each
other, with servo commands up to the joint limits and nothing slow asked of it. By its own README it
has never run on a real dog. It is not part of the factory software.

It does nothing but get up, so ``stages.Recover`` runs it between a fall and 11's balance
controller, exactly as it runs ours.
"""

import numpy as np
import onnxruntime as ort
from rfs11.core import plant

from ..core.paths import POLICIES

NET = POLICIES / "community_getup.onnx"
SCALE = 0.25  # rad per unit of output, around STAND


class Community:
    def __init__(self, path=NET):
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.net = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def start(self, reading, last) -> None:
        self.answer = np.zeros(15, np.float32)
        self.joints = reading.joints

    def act(self, reading) -> np.ndarray:
        speed, self.joints = (reading.joints - self.joints) / 0.02, reading.joints
        # its gyro is the model's IMU, which sits back to front: x and y point the other way
        gyro = reading.gyro * [-1, -1, 1]
        see = np.r_[gyro, reading.gravity, np.zeros(5), reading.joints - plant.STAND, speed,
                    self.answer]  # fmt: skip
        self.answer = self.net.run(None, {"obs": see.astype(np.float32)[None]})[0][0]
        return plant.STAND + SCALE * self.answer
