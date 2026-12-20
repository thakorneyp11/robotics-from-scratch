"""What the trainer takes from the projects themselves, so both sides play the same motion on the
same dog: 11's and 12's code under their unique names (they are not installed in this environment,
and the parts used here need only numpy and mujoco)."""

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT), str(PROJECT.parent / "11-dog-balance"), str(PROJECT.parents[1])]

from rfs11.control.leveller import Leveller  # noqa: E402
from rfs11.core import plant  # noqa: E402
from rfs12.motion import ease, plan  # noqa: E402

STANCE = Leveller().pose
BANK = PROJECT / "data/bank.npz"
__all__ = ["BANK", "PROJECT", "STANCE", "ease", "plan", "plant"]
