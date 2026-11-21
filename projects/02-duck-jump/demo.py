"""02 · duck-jump: how high and how far can a 0.74 kg robot duck jump?

Writes into media/:
  hero.gif   6-15 s loop: the best high jump's take-off in slow motion, then a gap jump into
             the pit (fixed cameras, < 5 MB)
  long.mp4   30-60 s: title, step-0 ceiling, training checkpoints, slow-motion take-off and
             landing, the v1 reward's dive, one foot, GPU vs CPU numbers, the gap chapter (ToF
             rays, estimated vs true edges, planned vs actual arc, a fall), chart, end card
  chart.png  "RL vs physical limit"

Every frame is a replay in 01's CPU BAM sim; every number comes from data/results.json
(results.py) or from the replay on screen. demo.py renders only: it needs the training
exports, the GPU evals and results.py's collection first, and says which are missing.

Run:  make demo P=02-duck-jump          (or: uv run --no-sync python demo.py [--quick])
      --deliverables also renders deliverables.py's media (stack and sensor maps, skills,
      training, explainer, how-it-works; several minutes, CPU sims + EGL)
Before it:  uv run --no-sync python results.py --gpu
"""

import argparse
import time

import common  # noqa: F401  (headless GL + ffmpeg setup; import before mujoco)
from common import paths

import media

REQUIRED = paths.REQUIRED_MEDIA


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="short clips, for iterating")
    ap.add_argument(
        "--deliverables",
        action="store_true",
        help="then render deliverables.py's explainer media (slow)",
    )
    a = ap.parse_args()
    media.require_inputs()  # fails here, naming what is missing, before any rendering
    t0 = time.time()
    media.main(quick=a.quick)
    missing = [n for n in REQUIRED if not (media.MEDIA / n).exists()]
    if missing:
        raise SystemExit(f"demo.py did not write: {', '.join(missing)}")
    print(f"demo: {', '.join(REQUIRED)} in {time.time() - t0:.0f} s", flush=True)
    if a.deliverables:
        import deliverables

        deliverables.run(quick=a.quick)


if __name__ == "__main__":
    main()
