"""03's project folder. Every data/ and media/ path in experiments/ is relative to HERE.
Stdlib only: the GPU venv imports it too."""

from pathlib import Path

HERE = PROJECT = Path(__file__).resolve().parents[2]
