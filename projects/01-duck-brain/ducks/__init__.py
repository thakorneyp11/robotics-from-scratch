"""The ducks this project can trace, behind one interface (`ducks.base.Duck`).

  open    Open Duck Mini v2 (apirrone), ducks/open_duck.py
  micro   Pollen Robotics Microduck, ducks/microduck.py (port of microduck_rl infer_policy.py)

Every script takes `--duck {open,micro}` (default open) and reads/writes data/<duck>/ and
media/<duck>/. Adapters are imported lazily, so this module stays stdlib-only and
`add_duck_arg` works in the vendor venvs too.
"""

import argparse
import importlib

from ducks.base import Duck, data_dir, media_dir

DUCKS = ("open", "micro")
DEFAULT = "open"
_ADAPTERS = {"open": "ducks.open_duck", "micro": "ducks.microduck"}

__all__ = ["DEFAULT", "DUCKS", "Duck", "add_duck_arg", "data_dir", "get_duck", "media_dir"]


def get_duck(name: str = DEFAULT) -> Duck:
    if name not in _ADAPTERS:
        raise ValueError(f"unknown duck {name!r}; choose from {DUCKS}")
    return importlib.import_module(_ADAPTERS[name]).DUCK


def add_duck_arg(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--duck",
        choices=DUCKS,
        default=DEFAULT,
        help="which robot: open = Open Duck Mini v2, micro = Pollen Microduck (default: open)",
    )
    return parser
