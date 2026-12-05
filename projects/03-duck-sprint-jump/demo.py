"""03 · duck-sprint-jump: how fast can a 0.74 kg robot duck run on 1.0 A servos?

Writes into media/:
  hero.gif   the best 1.0 A sprint from standing, real time, then its top speed in slow motion
             (camera tracking the duck, < 5 MB)
  long.mp4   30-60 s: title, the question, the walk vs the three sprints racing side by side,
             slow motion, what caps the speed (torque vs the servo limit), chart, numbers
  chart.png  top speed: the walk we had vs the trained sprints, GPU and both CPU sims

Every frame is a replay in 01's CPU BAM sim; every number comes from data/results.json
(sprint_results.py) or from the replay on screen. demo.py renders only: it needs the training
exports, the GPU evals and sprint_results.py's collection first.

Run:  make demo P=03-duck-sprint-jump     (or: uv run --no-sync python demo.py [--quick])
      --deliverables also renders training, skills, explainer, how-it-works, stack and sensor
      maps (several minutes)
Before it:  uv run --no-sync python -m experiments.sprint.sprint_results --gpu
"""

import argparse
import time

import common  # noqa: F401  (headless GL + ffmpeg setup; import before mujoco)
from common import paths

from experiments.sprint import sprint_results as rs

REQUIRED = paths.REQUIRED_MEDIA


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="short clips, for iterating")
    ap.add_argument("--deliverables", action="store_true", help="then the other films (slow)")
    a = ap.parse_args()
    if not rs.OUT_JSON.exists():
        raise SystemExit(f"missing {rs.OUT_JSON}: run sprint_results.py (--gpu) first")
    from experiments.sprint import sprint_media as sm

    t0 = time.time()
    sm.main(quick=a.quick, only="chart,hero,long")
    missing = [n for n in REQUIRED if not (sm.MEDIA / n).exists()]
    if missing:
        raise SystemExit(f"demo.py did not write: {', '.join(missing)}")
    print(f"demo: {', '.join(REQUIRED)} in {time.time() - t0:.0f} s", flush=True)
    if a.deliverables:
        sm.main(quick=a.quick, only="training,skills")
        from experiments.sprint import sprint_films

        sprint_films.main(quick=a.quick)


if __name__ == "__main__":
    main()
