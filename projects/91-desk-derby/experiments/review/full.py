"""Checkpoint 3 review: one racer's full run, CPU-evaluated at every checkpoint, the best one
filmed alone and next to iteration 0. CPU only, so it runs while the next racer trains.

  cd projects/91-desk-derby
  uv run --no-sync python -m experiments.review.full --racer laptop

Writes review_clips/3-full/<racer>_best.mp4, <racer>_before_after.mp4 and adds the racer to
review_clips/3-full/summary.json (the eval itself is data/eval/<run>/cpu.jsonl and best.json).
"""

from __future__ import annotations

import argparse
import json

import common  # noqa: F401  (headless GL; import before mujoco)
from common import video

from ..core import objects
from ..core.paths import REVIEW
from ..race import cpu_eval, films
from .pilots import run_dir


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--racer", required=True, choices=objects.ORDER)
    p.add_argument("--kind", default="full")
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    out = REVIEW / "3-full"
    out.mkdir(parents=True, exist_ok=True)
    run = run_dir(a.racer, a.kind, a.seed)
    rows = cpu_eval.evaluate(run)
    best = max(rows, key=lambda r: r["dist_mean"])
    first, top = run / rows[0]["onnx"], run / best["onnx"]
    frames, tr, _ = films.solo(a.racer, top, a.seconds)
    video.write_mp4(out / f"{a.racer}_best.mp4", frames, fps=films.FPS, crf=23)
    frames, (tb, ta), _ = films.before_after(a.racer, first, top, a.seconds)
    video.write_mp4(out / f"{a.racer}_before_after.mp4", frames, fps=films.FPS, crf=23)
    sp = out / "summary.json"
    summary = json.loads(sp.read_text()) if sp.exists() else {}
    summary[a.racer] = {
        "run": run.name, "best_iteration": best["iteration"], "best_env_steps": best["env_steps"],
        "eval_seconds": best["seconds"], "eval_yaws": list(cpu_eval.YAWS),
        "best_dist10_mean": best["dist10_mean"], "best_dist_mean": best["dist_mean"],
        "best_upright_share": best["upright_share"],
        "last_iteration": rows[-1]["iteration"], "last_dist_mean": rows[-1]["dist_mean"],
        "film_before_dist": tb.dist[-1], "film_after_dist": ta.dist[-1],
        "ladder": [(r["iteration"], round(r["dist10_mean"], 3)) for r in rows],
    }  # fmt: skip
    sp.write_text(json.dumps(summary, indent=1) + "\n")
    s = summary[a.racer]
    print(f"{a.racer}: best iter {s['best_iteration']} -> {s['best_dist10_mean']:+.3f} m at 10 s,"
          f" film {s['film_before_dist']:+.3f} -> {s['film_after_dist']:+.3f}")  # fmt: skip


if __name__ == "__main__":
    main()
