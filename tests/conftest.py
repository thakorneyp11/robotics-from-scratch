import common  # noqa: F401  (headless GL + ffmpeg setup before mujoco is imported)
from common import scene

import mujoco
import numpy as np
import pytest


@pytest.fixture
def ball_model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(
        scene.themed(
            '<body pos="0 0 0.3"><freejoint/>'
            '<geom type="sphere" size="0.1" material="accent"/></body>'
        )
    )


def clip(n: int, h: int, w: int, value: int = 128) -> list[np.ndarray]:
    return [np.full((h, w, 3), value, np.uint8) for _ in range(n)]


def ramp(n: int, h: int = 16, w: int = 16) -> list[np.ndarray]:
    """Frames whose pixel value equals the frame index (easy to check blends)."""
    return [np.full((h, w, 3), i, np.uint8) for i in range(n)]
