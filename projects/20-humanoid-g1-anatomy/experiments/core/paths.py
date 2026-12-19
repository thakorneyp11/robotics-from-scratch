"""20's project folder. Every path in experiments/ is relative to HERE."""

from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
VENDOR = HERE / "vendor"  # the robot model and the sources we read, pinned (gitignored): vendor.py
DATA = HERE / "data"  # regenerable outputs (gitignored)
RESULTS = HERE / "results"  # small measured results, committed: the README quotes these
MEDIA = HERE / "media"
