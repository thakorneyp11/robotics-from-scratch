"""Which checkpoint of a training run to keep: of those that stay calm, the one that stands most.

    uv run --no-sync python -m experiments.bench.score slow trained:<file> ... --split pick
    uv run --no-sync python -m experiments.bench.pick

Calm is the limit set before building: in every test, nine get-ups out of ten with at most one
direction change per joint and second, and no command further than 5 degrees from the last.
"""

import json

from ..core.paths import RESULTS

REVERSALS, JUMP = 1.0, 5.0


def row(tests: dict) -> tuple[bool, int, float, float]:
    """(calm, stood over all tests, the worst test's reversals and jump, 90th percentile)"""
    worst = [max(t[k][1] for t in tests.values() if t[k]) for k in ("reversals", "jump_deg")]
    calm = worst[0] <= REVERSALS and worst[1] <= JUMP
    return calm, sum(t["stood"] for t in tests.values()), *worst


def best(scores: dict) -> str:
    rows = {name: row(tests) for name, tests in scores.items() if name.startswith("trained:")}
    return max((n for n in rows if rows[n][0]), key=lambda n: rows[n][1])


if __name__ == "__main__":
    scores = json.loads((RESULTS / "pick.json").read_text())["scores"]
    for name, tests in scores.items():
        print(name, "calm {} stood {} reversals {} jump {}".format(*row(tests)))
    print("keep", best(scores))
