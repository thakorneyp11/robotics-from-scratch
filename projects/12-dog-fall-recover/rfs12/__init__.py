"""12's code under its unique name (`from rfs12.control import stages`): an alias whose package
path is experiments/, whose imports are all relative (the pattern of 03's rfs03)."""

from pathlib import Path

__path__ = [str(Path(__file__).resolve().parent.parent / "experiments")]
