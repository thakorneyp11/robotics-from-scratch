"""Which falls to film: lists falls of the test split that both dogs toppled in, and how each of the
two ways up ended. The choice is written by hand into results/shots.json.

    uv run --no-sync python -m experiments.review.pick_shots community recover
"""

import multiprocessing as mp
import sys

from ..bench import world
from ..bench.score import attempt
from ..motion.search import WORKERS

TESTS, NUMBERS = ("2.5", "3.2", "4.0"), range(40)


def main() -> None:
    falls = [(test, n) for test in TESTS for n in NUMBERS]
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        runs = {name: pool.map(attempt, [(name, world.draw(*f)) for f in falls])
                for name in sys.argv[1:]}  # fmt: skip
    for i, fall in enumerate(falls):
        got = [runs[name][i] for name in runs]
        if all(r.toppled for r in got):
            side = world.draw(*fall).shoves[0]
            print(*fall, f"pushed ({side[1]:+.1f}, {side[2]:+.1f})", "  ".join(
                f"{name}: {f'up after {r.seconds:.1f} s' if r.seconds else 'stays down'}, "
                f"{r.reversals:.1f} turns, {r.jump:.0f}°"
                for name, r in zip(runs, got, strict=True)))  # fmt: skip


if __name__ == "__main__":
    main()
