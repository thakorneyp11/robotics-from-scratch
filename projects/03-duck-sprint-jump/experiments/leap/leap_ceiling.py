"""How far can the duck reach at all off a sprint? An open-loop ceiling, no RL (CPU).

02's ceiling.py idea applied to the chain: from real sprint states (standing at R, the frozen
sprint up to the switch at D_SWITCH), the leap is the SAME sprint plus an open-loop residual
(chain.residual_table: start step, two phase lengths, then per phase hip_pitch / knee / ankle of
both legs, mirrored, and neck_pitch; 11 params). CMA-ES maximises the contact-free reach (COM x
past the take-off edge while the COM is still REACH_Z above the platform tops: chain's
summarise) over a 50 cm gap, mean of SEEDS. The best program is then replayed on fresh seeds and
at the widths around its reach for crossed / stayed.

Reach of the residual-free sprint (x0 = 0) is evaluated first, so the gain is explicit.

  uv run --no-sync python -m experiments.leap.leap_ceiling --sprint upright_1a0 [--gens 40 --pop 16]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp

import cma
import numpy as np

from ..core import chain
from ..core.paths import HERE
from . import leap_geometry as lg

OUT = HERE / "data/leap"
SPRINTS = {
    "upright_1a0": ("data/training/sprint_upright_1a0/iter_0800.onnx", 1.0),
    "any_1a0": ("data/training/sprint_any_1a0/iter_0700.onnx", 1.0),
    "any_1a75": ("data/training/sprint_any_1a75/iter_1499.onnx", 1.75),
}
SEEDS = (0, 1)
CHECK_SEEDS = (300, 301, 302, 303, 304)
NPARAM = 11
W_PROBE = 0.50


def _reach(job) -> float:
    params, sprint, amps, seed, w = job
    t = chain.Trial(w, 1.2, sprint, None, "stand", amps, seed,
                    residual=tuple(float(x) for x in params))  # fmt: skip
    s = chain.run(t)["summary"]
    return float(s.get("reach", 0.0))


def _trial(job) -> dict:
    params, sprint, amps, seed, w = job
    t = chain.Trial(w, 1.2, sprint, None, "stand", amps, seed,
                    residual=tuple(float(x) for x in params))  # fmt: skip
    return {"width": w, "seed": seed, **chain.run(t)["summary"]}


def search(name: str, gens: int, pop: int, procs: int) -> dict:
    sprint, amps = SPRINTS[name]
    pool = mp.get_context("fork").Pool(procs)
    base = np.mean(pool.map(_reach, [(np.zeros(NPARAM), sprint, amps, s, W_PROBE) for s in SEEDS]))
    print(f"{name}: sprint alone (x0 = 0) reach {base * 100:.1f} cm", flush=True)
    es = cma.CMAEvolutionStrategy(
        np.zeros(NPARAM), 0.4, {"popsize": pop, "bounds": [-1, 1], "seed": 1, "verbose": -9}
    )
    best = (base, np.zeros(NPARAM))
    hist = []
    for g in range(gens):
        xs = es.ask()
        jobs = [(x, sprint, amps, s, W_PROBE) for x in xs for s in SEEDS]
        r = np.array(pool.map(_reach, jobs)).reshape(len(xs), len(SEEDS)).mean(1)
        es.tell(xs, list(-r))
        i = int(r.argmax())
        if r[i] > best[0]:
            best = (float(r[i]), np.asarray(xs[i]))
        hist.append(float(r.max()))
        print(f"  gen {g:2d}: best this gen {r.max() * 100:5.1f} cm, overall {best[0] * 100:5.1f}",
              flush=True)  # fmt: skip
    # replay the best on fresh seeds at the widths around its reach
    reach = best[0]
    widths = sorted({w for w in lg.W_GRID if abs(w - reach) <= 0.11} | {0.10, 0.15})
    rows = pool.map(_trial, [(best[1], sprint, amps, s, w) for w in widths for s in CHECK_SEEDS])
    pool.close()
    out = dict(
        sprint=name,
        amps=amps,
        base_reach=float(base),
        best_reach=reach,
        params=best[1].tolist(),
        hist=hist,
        check=rows,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"ceiling_{name}.json").write_text(json.dumps(out, indent=1, default=float))
    for w in widths:
        rr = [r for r in rows if r["width"] == w]
        print(f"  check {int(w * 100)} cm: crossed {sum(r['crossed'] for r in rr)}/{len(rr)}, "
              f"stayed {sum(r['stayed'] for r in rr)}, reach median "
              f"{np.median([r.get('reach', 0) for r in rr]) * 100:.1f} cm")  # fmt: skip
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--sprint", required=True, choices=sorted(SPRINTS))
    ap.add_argument("--gens", type=int, default=40)
    ap.add_argument("--pop", type=int, default=16)
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    search(a.sprint, a.gens, a.pop, a.procs)


if __name__ == "__main__":
    main()
