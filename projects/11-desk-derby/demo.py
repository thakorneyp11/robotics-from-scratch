"""11 · desk-derby: five office objects, their own motors, one PPO recipe: which one races fastest?

Writes into media/:
  hero.gif   the race film at 960x540: a fixed wide shot over a follow-cam tile per racer,
             until the fourth racer is home (and a 1 s hold)
  run_*.gif  one per racer: its race checkpoint alone on its lane for 10 s
  long.mp4   title, the full race (wide shot + a follow-cam tile per racer), the chart, end card
  chart.png  the learning ladder: each racer's 20 s distance at every checkpoint

Every frame is a CPU replay of the racers' best checkpoints and every number is measured by
that replay or read from data/eval. demo.py renders only: it needs the training exports
(experiments/race/train_race.py) and the CPU evals (experiments/race/cpu_eval.py) first.

Run:  make demo P=11-desk-derby     (or: uv run --no-sync python demo.py [--quick])
"""

import argparse
import time

import common  # noqa: F401  (headless GL + ffmpeg setup; import before mujoco)
from common import paths

from experiments.core import objects
from experiments.core.paths import DATA
from experiments.race import media, race

REQUIRED = (*paths.REQUIRED_MEDIA, *(f"run_{nm}.gif" for nm in objects.ORDER))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="4 s clips, for iterating")
    a = ap.parse_args()
    for nm in objects.ORDER:
        kind, seed = race.RACE_RUNS.get(nm, ("full", 42))
        best = DATA / "eval" / f"race_{nm}_{kind}_s{seed}" / "best.json"
        if not best.exists():
            raise SystemExit(f"missing {best}: train the racer and run cpu_eval first")
    t0 = time.time()
    media.main(quick=a.quick)
    missing = [n for n in REQUIRED if not (media.MEDIA / n).exists()]
    if missing:
        raise SystemExit(f"demo.py did not write: {', '.join(missing)}")
    print(f"demo: {', '.join(REQUIRED)} in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
