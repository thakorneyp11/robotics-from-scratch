"""02's explainer media beyond the demo contract, in priority order (each script runs alone too):

  stack_map.png       stack_map.py       the jump stack on one image
  sensor_map.png      sensor_map.py      the ToF's 8x8 zones over a real gap trial
  skills.mp4/.gif     skills.py          each trick in turn, best checkpoints
  training.mp4/.gif   training_video.py  every final run's checkpoints + training_chart.png
  explainer.mp4       explainer.py       one gap attempt, stage by stage
  how_it_works.mp4    how_it_works.py    nine chapters, the deeper walkthrough

Renders only (CPU sims + EGL): needs results.py's outputs and the training exports, like
demo.py. Heavy: run under a memory cap.

  systemd-run --user --collect -p MemoryMax=10G --same-dir --wait --pipe \\
      $(which uv) run --no-sync python deliverables.py [--only NAME ...] [--quick]
  uv run --no-sync python demo.py --deliverables    (the demo contract, then all of these)
"""

from __future__ import annotations

import argparse
import time

import common  # noqa: F401  (headless GL setup; import before mujoco)

NAMES = ("stack_map", "sensor_map", "skills", "training", "explainer", "how_it_works")


def run(only: list[str] | None = None, quick: bool = False) -> dict:
    import story as st

    st.res()  # fails early, naming what is missing
    out = {}
    for name in only or NAMES:
        t0 = time.time()
        print(f"deliverables: {name}", flush=True)
        if name == "stack_map":
            import stack_map

            stack_map.draw()
            out[name] = str(stack_map.OUT)
        elif name == "sensor_map":
            import sensor_map

            out[name] = sensor_map.draw()
        elif name == "skills":
            import skills

            out[name] = skills.make(quick)
        elif name == "training":
            import training_video as tv

            tv.chart()
            out[name] = tv.make_video(quick)
        elif name == "explainer":
            import explainer

            out[name] = explainer.make()
        elif name == "how_it_works":
            import how_it_works

            out[name] = how_it_works.make()
        print(f"deliverables: {name} done in {time.time() - t0:.0f} s", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=NAMES)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    import story as st

    print(st.dump(run(a.only, a.quick)))
