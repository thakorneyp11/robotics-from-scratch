"""The scoreboard: every contestant through the same worlds.

    uv run --no-sync python -m experiments.bench.score hold factory leveller        the test split
    ... --split pick --worlds 60 policy:data/training/<run>/iter_0500.onnx        choose a policy

Writes results/score.json (test split) or results/pick.json (pick split, only who survived, with
the total a checkpoint is chosen by). "survived" is out of ``worlds`` ten-second attempts.
"""

import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np

from ..core.paths import RESULTS
from . import world
from .arena import Arena, Attempt

WORKERS = int(os.environ.get("RFS_WORKERS", min(20, os.cpu_count() or 1)))
WORLDS, PICK_WORLDS = 200, 60
_arenas: dict = {}
_made: dict = {}


def contestant(name: str):
    """One of hold, factory, leveller, policy, policy:<file>, or a stance held still with no
    feedback: "stance" (the leveller's) and "factory pose" (the factory mode's)."""
    from ..control.factory import FactoryMode
    from ..control.hold import Hold
    from ..control.leveller import Leveller

    if name.startswith("policy"):
        from ..control.policy import Policy

        return Policy(name.partition(":")[2] or None)
    return {
        "hold": Hold,
        "factory": FactoryMode,
        "factory pose": lambda: FactoryMode(on=False),
        "leveller": Leveller,
        "stance": lambda: Leveller(feedback=False),
    }[name]()


def arena(on_board: bool) -> Arena:
    if on_board not in _arenas:
        _arenas[on_board] = Arena(on_board)
    return _arenas[on_board]


def attempt(job) -> Attempt:
    name, w = job
    if name not in _made:
        _made[name] = contestant(name)
    return arena(w.on_board).run(_made[name], w)


def cells() -> list[tuple[str, str, object]]:
    """(test, rung, how to draw world n of a split) for the whole programme."""
    out = []
    for test, ladder in world.LADDERS.items():
        for level, (deg, push) in enumerate(ladder):
            label = " + ".join([f"{deg}°"] * bool(deg) + [f"{push} N·s"] * bool(push))
            out.append((test, label, lambda n, s, t=test, k=level: world.draw(t, k, n, s)))
    for name in world.CHANGES:
        out.append(("changes", name, lambda n, s, c=name: world.changed(c, n, s)))
    return out


def summary(runs: list[Attempt]) -> dict:
    why: dict[str, int] = {}
    for r in runs:
        if r.why:
            why[r.why] = why.get(r.why, 0) + 1
    alive = [r for r in runs if r.survived]

    def mean(what: str, digits: int):
        return round(float(np.mean([getattr(r, what) for r in alive])), digits) if alive else None

    return {
        "survived": len(alive),
        "seconds": round(float(np.mean([r.seconds for r in runs])), 2),
        "lost_to": why,
        # over the attempts that lasted: how level the trunk stayed, next to the board's own lean
        "tilt_rms_deg": mean("tilt_rms_deg", 2),
        "board_rms_deg": mean("board_rms_deg", 2),
        "torque_share": mean("torque_share", 3),
    }


def score(pool, names: list[str], split: str, worlds: int, only: str | None = None) -> dict:
    board: dict = {}
    for name in names:
        t0 = time.time()
        todo = [c for c in cells() if only is None or c[0] == only]
        jobs = [(name, draw(n, split)) for _, _, draw in todo for n in range(worlds)]
        runs = pool.map(attempt, jobs, chunksize=8)
        rows: dict = {}
        for i, (test, label, _) in enumerate(todo):
            rows.setdefault(test, {})[label] = summary(runs[i * worlds : (i + 1) * worlds])
        board[name] = rows
        print(f"{name} ({split}, {worlds} worlds a rung, {time.time() - t0:.0f} s)")
        for test, cols in rows.items():
            print(f"  {test:8s}", "  ".join(f"{k}: {v['survived']}" for k, v in cols.items()),
                  flush=True)  # fmt: skip
    return board


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("names", nargs="+")
    p.add_argument("--split", choices=world.SPLITS, default="test")
    p.add_argument("--worlds", type=int, default=WORLDS)
    args = p.parse_args()
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        board = score(pool, args.names, args.split, args.worlds)
    if args.split == "test" and args.worlds == WORLDS:
        path = RESULTS / "score.json"
        old = json.loads(path.read_text())["scores"] if path.exists() else {}
        path.write_text(json.dumps({"worlds": WORLDS, "scores": old | board}, indent=1) + "\n")
    if args.split == "pick" and args.worlds == PICK_WORLDS:
        path = RESULTS / "pick.json"
        rows = json.loads(path.read_text())["survived"] if path.exists() else {}
        for name, tests in board.items():
            row = {t: [c["survived"] for c in cols.values()] for t, cols in tests.items()}
            rows[name] = {"total": sum(sum(v) for v in row.values()), **row}
        lines = ",\n".join(f"  {json.dumps(k)}: {json.dumps(rows[k])}" for k in sorted(rows))
        path.write_text(f'{{"worlds": {PICK_WORLDS}, "survived": {{\n{lines}\n}}}}\n')


if __name__ == "__main__":
    main()
