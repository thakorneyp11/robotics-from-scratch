"""02's scripts (replay.py, gap_geometry.py, ...) are top-level modules in the project folder,
not a package: put the folder on sys.path so `make test` from the repo root imports them."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
