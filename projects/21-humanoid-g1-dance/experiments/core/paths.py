"""21's project folder. Every data/, results/ and media/ path here is relative to HERE."""

import os
import sys
from pathlib import Path

HERE = PROJECT = Path(__file__).resolve().parents[2]
DATA = HERE / "data"  # gitignored: saved policies, recorded runs
POLICIES = DATA / "policies"
RESULTS = HERE / "results"  # committed: what the measure scripts print, as JSON
TRAINER = HERE / "trainer"
KITS = {"street": HERE / "vendor" / "kit-R1", "temple": HERE / "vendor" / "kit-R2"}


def use_kit(routine: str) -> None:
    """Point g1dance at one routine's kit. One process, one routine: g1dance caches the kit."""
    os.environ["G1_KIT"] = str(KITS[routine])
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    if str(TRAINER) not in sys.path:
        sys.path.insert(0, str(TRAINER))
