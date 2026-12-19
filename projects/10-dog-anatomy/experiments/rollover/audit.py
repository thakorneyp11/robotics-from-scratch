"""Do the found motions depend on details of the simulator we cannot vouch for?

    uv run --no-sync python -m experiments.rollover.audit

Takes the best motion per start at the rated torque and at the lowest torque where one was found,
and replays it, unchanged, in 200 perturbed worlds of each variant below. A variant that breaks
them names something to measure on the real dog before trusting an open-loop get-up.
"""

import json
import multiprocessing as mp

import numpy as np

from ..core.paths import RESULTS
from . import motion
from .search import TESTS, WORKERS, _get, found, path

ARM_STILL = "arm kept folded"  # not a simulator setting: the motion without its arm


def _run(job) -> bool:
    variant, start, x, world = job
    if variant == ARM_STILL:
        arena = _get(motion.PUBLISHED)
        return arena.run(start, arena.arm_still(np.array(x)), world).success
    return _get(variant).run(start, x, world).success


def best(rows: list[dict], start: str, torque: float) -> dict | None:
    good = [r for r in rows if r["start"] == start and r["torque"] == torque and found(r)]
    return max(good, key=lambda r: r["clean"], default=None)


def lowest_found(rows: list[dict], start: str) -> dict:
    levels = {r["torque"] for r in rows if r["start"] == start and found(r)}
    return best(rows, start, min(levels))


def main() -> None:
    rows = json.loads(path(motion.PUBLISHED).read_text())["rows"]
    out = []
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        for start in motion.STARTS:
            picks = [best(rows, start, motion.dog.RATED_TORQUE), lowest_found(rows, start)]
            for r in picks:
                # fresh worlds: neither the search nor its final score used this seed
                rng = np.random.default_rng(777)
                nominal = motion.World(torque=r["torque"])
                worlds = [motion.perturbed(rng, nominal) for _ in range(TESTS)]
                for name in (*motion.VARIANTS, ARM_STILL):
                    ok = pool.map(_run, [(name, start, r["x"], w) for w in worlds], chunksize=4)
                    out.append({"start": start, "torque": r["torque"], "seed": r["seed"],
                                "variant": name, "stood": int(sum(ok)),
                                "tests": TESTS})  # fmt: skip
                    print(out[-1], flush=True)
    (RESULTS / "rollover_audit.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
