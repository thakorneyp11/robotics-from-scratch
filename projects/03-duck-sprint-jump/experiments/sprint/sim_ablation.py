"""Which "as trained" sim setting makes the sprint fast on the CPU?

The two CPU sim settings disagree on the sprint (sprint_results.py): the reference setting
(Euler integrator, default solver, no command delay, fresh joint velocity) vs "as trained"
(implicitfast, solver 30/50 iterations, BAM command delay 3-6 physics steps, joint velocity
lagged one control step, as mjlab trains). This turns the four on one at a time from the
reference setting, and off one at a time from "as trained", on one checkpoint, 3 seeds each.

  uv run --no-sync python -m experiments.sprint.sim_ablation --run sprint_any_1a0 --iter 700
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import sprint_replay as sr
from . import sprint_results as rs

AS_TRAINED = dict(integrator="implicitfast", solver_iterations=(30, 50), cmd_delay=(3, 6),
                  joint_vel_lag=1)  # fmt: skip
REFERENCE = dict(integrator="euler", solver_iterations=None, cmd_delay=(0, 0), joint_vel_lag=0)


def _run(job):
    onnx, amps, seed, kw = job
    spec = sr.Spec(onnx, amps, seed, False)
    cfg = sr._config(spec)
    for k, v in kw.items():
        setattr(cfg, k, v)
    orig = sr._config
    sr._config = lambda s: cfg  # noqa: E731
    try:
        out = sr.run(spec)
    finally:
        sr._config = orig
    return out["summary"]["top_speed"]


def settings() -> list[tuple[str, dict]]:
    rows = [("reference", REFERENCE), ("as_trained", AS_TRAINED)]
    for k in AS_TRAINED:
        rows.append((f"reference + {k}", {**REFERENCE, k: AS_TRAINED[k]}))
    for k in AS_TRAINED:
        rows.append((f"as_trained - {k}", {**AS_TRAINED, k: REFERENCE[k]}))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run", default="sprint_any_1a0")
    ap.add_argument("--iter", type=int, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    onnx, amps = rs.onnx(a.run, a.iter), rs.RUNS[a.run]["amps"]
    rows = settings()
    jobs = [(onnx, amps, s, kw) for _, kw in rows for s in a.seeds]
    with ProcessPoolExecutor(6) as ex:
        tops = list(ex.map(_run, jobs))
    n = len(a.seeds)
    print(f"{a.run} iteration {a.iter}, {amps:g} A, top speed (m/s) over seeds {a.seeds}:")
    for i, (name, _) in enumerate(rows):
        t = tops[i * n : (i + 1) * n]
        print(f"  {name:34s} median {np.median(t):.3f}  [{', '.join(f'{x:.3f}' for x in t)}]")


if __name__ == "__main__":
    main()
