"""11's project folder. Every data/, media/ and assets/ path in experiments/ is relative to HERE.
Stdlib only: the GPU venv imports it too."""

from pathlib import Path

HERE = PROJECT = Path(__file__).resolve().parents[2]
MJCF = HERE / "assets" / "mjcf"
DATA = HERE / "data"
MEDIA = HERE / "media"
REVIEW = HERE / "review_clips"  # checkpoint clips: committed only on review/11-desk-derby-clips
