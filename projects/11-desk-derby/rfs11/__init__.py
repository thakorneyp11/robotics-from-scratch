"""11's code under its unique name (`from rfs11.core import objects`): an alias whose package
path is experiments/, whose imports are all relative (the pattern of 03's rfs03)."""

from pathlib import Path

__path__ = [str(Path(__file__).resolve().parent.parent / "experiments")]
