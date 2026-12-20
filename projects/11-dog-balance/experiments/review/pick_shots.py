"""Look for worlds worth filming: where the contestants part ways. Prints who survives what.

uv run --no-sync python -m experiments.review.pick_shots both 2 policy factory hold leveller
"""

import multiprocessing as mp
import sys

from ..bench import score, world


def main() -> None:
    test, level, names = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    worlds = [world.draw(test, level, n, "pick") for n in range(40)]
    with mp.get_context("spawn").Pool(score.WORKERS) as pool:
        for name in names:
            runs = pool.map(score.attempt, [(name, w) for w in worlds])
            print(f"{name:10s}", " ".join("  ok" if r.survived else f"{r.seconds:4.1f}"
                                          for r in runs), flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
