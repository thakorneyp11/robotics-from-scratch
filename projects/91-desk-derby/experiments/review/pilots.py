"""Checkpoint 2 review: each racer's pilot (or any run kind), its latest checkpoint replayed on
the CPU for 10 s with the follow camera and stats, plus the training curve numbers.

  cd projects/91-desk-derby
  uv run --no-sync python -m experiments.review.pilots [--kind pilot] [--out review_clips/2-pilots]

Writes <out>/<racer>_<kind>_last.mp4 and <out>/summary.json: per racer, the CPU replay's
distance along the lane after 10 s for iteration 0 and the last checkpoint, and the logged
Episode_Reward/race_progress at the first and last iteration.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import common  # noqa: F401  (headless GL; import before mujoco)
from common import video

from ..core import objects
from ..core.paths import DATA, HERE, REVIEW
from ..race import films


def run_dir(racer: str, kind: str, seed: int = 42) -> Path:
    return DATA / "training" / f"race_{racer}_{kind}_s{seed}"


def metrics(run: Path) -> list[dict]:
    return [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines()]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--kind", default="pilot")
    p.add_argument("--out", default=str(REVIEW / "2-pilots"))
    p.add_argument("--racers", nargs="*", default=list(objects.ORDER))
    p.add_argument("--seconds", type=float, default=10.0)
    a = p.parse_args()
    out = Path(a.out) if a.out.startswith("/") else HERE / a.out
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    if (out / "summary.json").exists():
        summary = json.loads((out / "summary.json").read_text())
    for racer in a.racers:
        run = run_dir(racer, a.kind)
        if not (run / "exports.jsonl").exists():
            print(f"{racer}: no export in {run}")
            continue
        rows = [json.loads(x) for x in (run / "exports.jsonl").read_text().splitlines()]
        first, last = run / rows[0]["onnx"], run / rows[-1]["onnx"]
        _, t0, _ = films.solo(racer, first, a.seconds)
        frames, t1, info = films.solo(racer, last, a.seconds)
        video.write_mp4(out / f"{racer}_{a.kind}_last.mp4", frames, fps=films.FPS, crf=23)
        mt = metrics(run)
        key = "Episode_Reward/race_progress"
        summary[racer] = {
            "run": run.name, "last_iteration": rows[-1]["iteration"],
            "env_steps": rows[-1]["env_steps"],
            "cpu_dist_10s_iter0_m": round(t0.dist[-1], 3),
            "cpu_dist_10s_last_m": round(t1.dist[-1], 3),
            "cpu_up_end_last": round(t1.up[-1], 2),
            "race_progress_first": round(mt[0].get(key, float("nan")), 3),
            "race_progress_last": round(mt[-1].get(key, float("nan")), 3),
            "train_wall_s": mt[-1]["wall_s"],
        }  # fmt: skip
        print(racer, json.dumps(summary[racer]), flush=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
