"""The saved policies every number comes from, by name and sha256.

The ONNX files are not in the repo: each one carries the organizers' dance as a table of target
poses (see README, "What is not here"). Put your own copies in data/policies/<name>.onnx.
"""

import hashlib
import json
from pathlib import Path

from .paths import HERE, POLICIES

MANIFEST = HERE / "policies.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def path_of(name: str) -> Path:
    """The policy's file, checked against the manifest so a result can't come from another file."""
    entry = json.loads(MANIFEST.read_text())[name]
    path = POLICIES / f"{name}.onnx"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing (README, 'What is not here')")
    if sha256(path) != entry["sha256"]:
        raise ValueError(f"{path} is not the file the results were measured on")
    return path
