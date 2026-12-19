"""The dog and the board, loaded from experiments/core/plant.py: the one file both sides build
their world from (the test runs in the workspace's environment, which has no torch or mjlab)."""

import importlib.util
from pathlib import Path

FILE = Path(__file__).resolve().parents[2] / "experiments/core/plant.py"
_spec = importlib.util.spec_from_file_location("rfs11_plant", FILE)
plant = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(plant)
