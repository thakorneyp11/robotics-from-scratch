"""10's project folder. Every path in experiments/ is relative to HERE."""

from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
ASSETS = HERE / "assets"  # Luwu's robot model, unmodified (Apache-2.0, committed)
VENDOR = HERE / "vendor"  # outside sources to read, pinned (gitignored): vendor.py
DATA = HERE / "data"  # regenerable outputs (gitignored)
RESULTS = HERE / "results"  # small measured results, committed: the README quotes these
MEDIA = HERE / "media"
