"""The walk schedule trace.py records and viz.py replays.

It lives in the installed `ducks` package, not in trace.py, so viz.py also imports from other
projects (there `import trace` is the standard library's module).
"""

import numpy as np

SECONDS = 16.0


def walk_command(t: float, n: int = 7) -> np.ndarray:
    """Stand 2 s, walk forward at 0.15 m/s for 10 s, then turn on the spot (n-D command)."""
    c = np.zeros(n)
    if 2.0 <= t < 12.0:
        c[0] = 0.15
    elif t >= 12.0:
        c[2] = 0.6
    return c
