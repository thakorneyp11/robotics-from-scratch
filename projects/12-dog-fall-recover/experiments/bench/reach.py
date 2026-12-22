"""How far past the firmware's joint ranges the controllers ask the servos to go, before the dog
link's gate cuts them short: on the scoreboard's dropped and 2.5 N·s rows (test split).

    uv run --no-sync python -m experiments.bench.reach               writes results/reach.json

The simulator's servos take commands up to ±90° (the model's ctrlrange) and the joint then stops
at its own range; the firmware clamps a target to its range (rfs10 ``dog.SERVOS``) instead.
"""

import json
import multiprocessing as mp

import numpy as np
from rfs10.core import dog
from rfs11.core.plant import JOINTS

from ..core.paths import RESULTS
from ..motion.search import WORKERS
from . import world
from .robust import FALLS
from .score import _here, contestant

NAMES = ("recover", "policy")  # each get-up with the catch before it
KINDS = ("hip", "thigh", "calf", "arm")


def past(job) -> dict:
    """The largest command beyond the firmware's range, degrees, for each kind of joint."""
    name, w = job
    if "arena" not in _here:
        from .arena import Arena

        _here["arena"] = Arena()
    sent = np.degrees(_here["arena"].run(contestant(name), w).sent)
    out = dict.fromkeys(KINDS, 0.0)
    for c, joint in enumerate(JOINTS):
        lo, hi = dog.BY_JOINT[joint].firmware_deg
        kind = next(k for k in KINDS if k in joint)
        over = max(lo - sent[:, c].min(), sent[:, c].max() - hi, 0.0)
        out[kind] = max(out[kind], float(over))
    return out


def main(worlds: int = 200) -> None:
    board = {}
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        for name in NAMES:
            for fall, test in FALLS.items():
                jobs = [(name, world.draw(test, n, "test")) for n in range(worlds)]
                runs = pool.map(past, jobs, chunksize=4)
                board.setdefault(name, {})[fall] = {
                    k: {"largest": round(max(r[k] for r in runs), 1),
                        "worlds_past": sum(r[k] > 0 for r in runs)}
                    for k in KINDS
                }  # fmt: skip
                print(name, fall, board[name][fall], flush=True)
    doc = {"worlds": worlds, "unit": "degrees past the firmware's range", "scores": board}
    (RESULTS / "reach.json").write_text(json.dumps(doc, indent=1) + "\n")


if __name__ == "__main__":
    main()
