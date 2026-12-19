"""Drop the dog at random orientations, servos holding the standing pose: how does it end up?

    uv run --no-sync python -m experiments.rollover.drop

Uniformly random orientations from 0.25 m up, 3 s to settle. The answer says which starts a
get-up motion has to handle (results/drop.json).
"""

import json
from collections import Counter

import common  # noqa: F401  (before mujoco)

import mujoco
import numpy as np

from ..core import dog
from ..core.paths import RESULTS
from .motion import TIMESTEP

DROPS, HEIGHT, SETTLE_S = 200, 0.25, 3.0


def resting(up_in_body: np.ndarray) -> str:
    """Which part of the body faces up, from world-up in the body's axes (x nose, y left)."""
    x, y, z = up_in_body
    if z > 0.97:
        return "on its wheels"
    if z < -0.7:
        return "on its back"
    if abs(y) > 0.7:
        return "on its left side" if y < 0 else "on its right side"
    return "other"


def main() -> dict:
    model = dog.load(timestep=TIMESTEP)
    data = mujoco.MjData(model)
    rng = np.random.default_rng(0)
    ends, fastest = Counter(), 0.0
    for _ in range(DROPS):
        quat = rng.normal(size=4)
        dog.set_pose(model, data, dog.STAND, HEIGHT, quat / np.linalg.norm(quat))
        for _ in range(round(SETTLE_S / TIMESTEP)):
            mujoco.mj_step(model, data)
        ends[resting(data.body("base").xmat.reshape(3, 3)[2])] += 1
        fastest = max(fastest, float(np.abs(data.qvel[:6]).max()))
    report = {"drops": DROPS, "ends": dict(ends.most_common()),
              "fastest_body_speed_at_the_end": round(fastest, 3)}  # fmt: skip
    (RESULTS / "drop.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
