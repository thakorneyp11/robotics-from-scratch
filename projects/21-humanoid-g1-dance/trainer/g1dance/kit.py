"""Access to the organizer's kit. The evaluator is imported, never copied or edited."""

from __future__ import annotations

import importlib.util
import os
import sys
from functools import lru_cache
from pathlib import Path
from types import ModuleType

DEFAULT_KIT = Path(__file__).resolve().parents[2] / "vendor" / "kit-R1"


def kit_dir() -> Path:
    """Kit folder (vendor/kit-R1 = Street); set G1_KIT=vendor/kit-R2 for Temple."""
    path = Path(os.environ.get("G1_KIT", DEFAULT_KIT)).expanduser().resolve()
    if not (path / "runner.py").is_file():
        raise FileNotFoundError(f"No runner.py in {path}. Set G1_KIT to the starter kit folder.")
    return path


@lru_cache(maxsize=1)
def runner() -> ModuleType:
    spec = importlib.util.spec_from_file_location("kit_runner", kit_dir() / "runner.py")
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load the kit's runner.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["kit_runner"] = module
    spec.loader.exec_module(module)
    return module


def round_id() -> str:
    return "R1" if (kit_dir() / "reference-R1.json").is_file() else "R2"


def reference() -> dict:
    return runner().read(kit_dir() / f"reference-{round_id()}.json")


def interface() -> dict:
    return runner().verify_feature_contract(runner().read(kit_dir() / "interface.json"))


def asset() -> Path:
    return kit_dir() / "assets" / "unitree" / "g1_23dof.xml"
