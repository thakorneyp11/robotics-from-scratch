"""12's project folder. Every path in experiments/ is relative to HERE."""

from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
DATA = HERE / "data"  # regenerable outputs, training runs (gitignored)
RESULTS = HERE / "results"  # small measured results, committed: the README quotes these
POLICIES = HERE / "policies"  # the trained policies the README describes, committed
MEDIA = HERE / "media"
