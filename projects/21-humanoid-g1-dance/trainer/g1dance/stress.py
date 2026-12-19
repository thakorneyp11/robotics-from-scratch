"""Fall rate and score over many unseen seeds, using the organizer's unmodified evaluator in parallel processes.

The 12 public runs cannot tell a 2% fall rate from a 10% one. This can. Seeds here are never used for training.
    python -m g1dance.stress runs/street-01/policy-01300.onnx --seeds 24
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import kit

# Beyond Practice B on every axis: shows how much margin a policy has left.
HARDER = {
    "friction": 0.58,
    "gain": 0.84,
    "mass": 1.10,
    "noise_rad": 0.021,
    "push": 0.27,
    "roughness": 0.019,
}


def suites(seeds: int, first: int = 50_000) -> list[dict]:
    public = {
        s["label"]: s for s in kit.runner().read(kit.kit_dir() / "practice.json")["scenarios"]
    }
    a, b = (
        public["Practice A"],
        public["Practice B"],
    )  # Temple's practice file also has three new environments
    return [
        {
            **s,
            "terrain_seed": first + 10 * i + j,
            "domain_seed": first + 5_000_000 + 1000 * i + j,
            "label": s["label"],
        }
        for i in range(seeds)
        for j, s in enumerate((a, b, {**b, **HARDER, "label": "Harder than B"}))
    ]


def one(job: tuple[str, dict]) -> tuple[str, list[dict]]:
    onnx, scenario = job
    runner, contract = kit.runner(), kit.interface()
    infer = runner.preflight(Path(onnx), contract)
    rows = []
    for ref in runner.start_refs(kit.reference()):
        r, _, _, raw = runner.rollout(kit.asset(), contract, ref, scenario, infer)
        start = ref.get("offset", 0)
        sole = [
            [d["routine_tick"], d["right_sole_height_m"]] for d in raw if "right_sole_height_m" in d
        ]  # Temple only
        rows.append(
            {
                "start": start,
                "fell": r["stop_reason"] != "clip_complete",
                "end_tick": start + r["completed_frames"],
                "technical": r["technical"],
                **r["metrics"],
                **({"right_sole": sole} if sole else {}),
            }
        )
    return scenario["label"], rows


def stress(onnx: Path, seeds: int, workers: int = 7, first: int = 50_000) -> dict:
    jobs = [(str(onnx), s) for s in suites(seeds, first)]
    with ProcessPoolExecutor(workers) as pool:
        done = list(pool.map(one, jobs))
    report = {}
    for label in dict.fromkeys(l for l, _ in done):
        rows = [r for l, rs in done if l == label for r in rs]
        mean = lambda rs, k: round(sum(r[k] for r in rs) / len(rs), 2)
        starts = sorted({r["start"] for r in rows})
        by = {s: [r for r in rows if r["start"] == s] for s in starts}
        report[label] = {
            "technical": mean(rows, "technical"),
            "falls": f"{sum(r['fell'] for r in rows)}/{len(rows)}",
            "falls_by_start": {
                f"{s / 40:.1f}s": f"{sum(r['fell'] for r in by[s])}/{len(by[s])}" for s in starts
            },
            "score_by_start": {f"{s / 40:.1f}s": mean(by[s], "technical") for s in starts},
            "metrics_by_start": {
                f"{s / 40:.1f}s": {
                    k: mean(by[s], k) for k in ("joint", "continuity", "tilt", "contact", "slip")
                }
                for s in starts
            },
            "fall_times_s": sorted(round(r["end_tick"] / 40, 1) for r in rows if r["fell"]),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", type=Path, nargs="+")
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument(
        "--first",
        type=int,
        default=50_000,
        help="first seed; use a new range to confirm a final pick",
    )
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    for path in args.onnx:
        for label, r in stress(path, args.seeds, args.workers, args.first).items():
            if not args.full:
                r.pop("metrics_by_start")
            print(path.parent.name, path.stem, label, json.dumps(r), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
