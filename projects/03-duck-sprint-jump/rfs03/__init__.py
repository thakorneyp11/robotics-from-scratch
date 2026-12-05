"""03's code under its unique install name (`from rfs03.core import chain`): an alias whose
package path is experiments/, whose imports are all relative."""

from pathlib import Path

__path__ = [str(Path(__file__).resolve().parent.parent / "experiments")]
