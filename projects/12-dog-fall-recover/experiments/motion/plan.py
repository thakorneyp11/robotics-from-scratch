"""The slow get-up as a list of servo commands, 50 a second: what the hand-written get-up plays and
what the trained policy starts from and corrects.

First the dog folds its legs from wherever they are (``Fold``). How it then lies picks one of five
plans, each ending in the stance of the balance controller. Only numpy is needed, so the trainer
builds the same plans from the same file.
"""

import json

import numpy as np

from ..core.paths import RESULTS
from .ease import Ease, mirror

STEP = 0.02
SIDE, BACK, BELLY = "side", "back", "belly"
WAYS = ((SIDE, False), (SIDE, True), (BACK, False), (BACK, True), (BELLY, False))
FOLD = np.array([0.0, 1.8, -1.1] * 4 + [0.0, -1.57, 1.35])
FOLD_S, SETTLED_S = 0.5, 0.5  # s for folding at least, and then waiting
RISE_S, CHECK_S = 1.2, 0.3  # into the stance, and standing there before it is judged


def lying(gravity: np.ndarray) -> tuple[str, bool]:
    """(which way the dog lies, whether that is the mirror image of the searched side)."""
    x, y, z = -np.asarray(gravity)  # up, seen from the trunk
    if z > 0.8:
        return BELLY, False
    if z < -0.7:
        return BACK, bool(y > 0)
    return SIDE, bool(y > 0)


def motions(path=RESULTS / "getups.json") -> dict[str, list]:
    """The best motion found for each way of lying: [(pose, seconds), ...]."""
    out = {BELLY: []}
    for how, row in json.loads(path.read_text()).items():
        clean = [r for r in row["tries"] if r["poses_crossed"] < 0.01] or row["tries"]
        best = max(clean, key=lambda r: (r["stood"], r["score"]))
        out[how] = [(np.array(p), s) for p, s in zip(best["poses"], best["seconds"], strict=True)]
    return out


def commands(start: np.ndarray, poses: list[tuple[np.ndarray, float]]) -> np.ndarray:
    out = []
    for pose, seconds in poses:
        ease = Ease(start, pose, seconds)
        out += [ease.at(STEP * (k + 1)) for k in range(int(np.ceil(ease.seconds / STEP - 1e-9)))]
        start = out[-1]
    return np.array(out)


def fold(start: np.ndarray) -> np.ndarray:
    moving = commands(np.asarray(start), [(FOLD, FOLD_S)])
    return np.r_[moving, np.tile(FOLD, (round(SETTLED_S / STEP), 1))]


def plans(stance: np.ndarray, found: dict | None = None) -> list[np.ndarray]:
    """For each of ``WAYS``: the commands from folded legs to the stance."""
    found, out = found or motions(), []
    for how, flipped in WAYS:
        poses = [(mirror(p) if flipped else p, s) for p, s in found[how]]
        rise = commands(FOLD, [*poses, (stance, RISE_S)])
        out.append(np.r_[rise, np.tile(stance, (round(CHECK_S / STEP), 1))])
    return out
