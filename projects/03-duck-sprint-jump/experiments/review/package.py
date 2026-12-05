"""The demo package: themed zips of 03's media and data, each under 30 MB (the chat upload
limit), written to data/package/.

  rfs-03-duck-sprint-jump-artifacts.zip     hero.gif, long.mp4, chart.png, limits.png, stills,
                                            results.json / results.parquet, the printed report
  rfs-03-duck-sprint-jump-training.zip      training.mp4/.gif, training_chart.png, per-checkpoint
                                            eval summaries and metrics.jsonl of every run
  rfs-03-duck-sprint-jump-how-it-works.zip  how_it_works.mp4, sensor_map.png
  rfs-03-duck-sprint-jump-explainer.zip     explainer.mp4
  rfs-03-duck-sprint-jump-skills.zip        skills.mp4/.gif, stack_map.png

  uv run --no-sync python -m experiments.review.package
"""

from __future__ import annotations

import contextlib
import io
import json
import zipfile
from pathlib import Path

from ..core.paths import HERE
from ..sprint import sprint_results as rs

MEDIA, DATA = HERE / "media", HERE / "data"
OUT = DATA / "package"
SLUG = "rfs-03-duck-sprint-jump"
MAX_MB = 30.0


def report_text() -> str:
    import pandas as pd

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rs.report(pd.read_parquet(rs.OUT_PARQUET), json.loads(rs.OUT_JSON.read_text()))
    return buf.getvalue()


def themes() -> dict[str, list[tuple[Path | str, str]]]:
    """theme -> [(source file or text, name in the zip)]."""
    train = []
    for k in rs.RUNS:
        for f in ("metrics.jsonl", "exports.jsonl"):
            p = rs.TRAIN / k / f
            if p.exists():
                train.append((p, f"data/training/{k}/{f}"))
        p = rs.EVAL / k / "summary.jsonl"
        if p.exists():
            train.append((p, f"data/eval/{k}/summary.jsonl"))
    stills = sorted((MEDIA / "stills").glob("*.png")) if (MEDIA / "stills").exists() else []
    return {
        "artifacts": [(MEDIA / n, n) for n in ("hero.gif", "long.mp4", "chart.png", "limits.png")]
        + [(p, f"stills/{p.name}") for p in stills]
        + [
            (rs.OUT_JSON, "data/results.json"),
            (rs.OUT_PARQUET, "data/results.parquet"),
            (DATA / "sprint.parquet", "data/sprint.parquet"),
            (DATA / "momentum.parquet", "data/momentum.parquet"),
            (report_text(), "report.txt"),
        ],  # fmt: skip
        "training": [(MEDIA / n, n) for n in ("training.mp4", "training.gif", "training_chart.png")]
        + train,
        "how-it-works": [(MEDIA / n, n) for n in ("how_it_works.mp4", "sensor_map.png")],
        "explainer": [(MEDIA / "explainer.mp4", "explainer.mp4")],
        "skills": [(MEDIA / n, n) for n in ("skills.mp4", "skills.gif", "stack_map.png")],
    }


def main() -> list[Path]:
    OUT.mkdir(parents=True, exist_ok=True)
    out = []
    for theme, items in themes().items():
        path = OUT / f"{SLUG}-{theme}.zip"
        missing = [n for src, n in items if isinstance(src, Path) and not src.exists()]
        if missing:
            raise SystemExit(f"{path.name}: missing {', '.join(missing)}")
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for src, name in items:
                if isinstance(src, Path):
                    z.write(src, f"{SLUG}/{name}")
                else:
                    z.writestr(f"{SLUG}/{name}", src)
        mb = path.stat().st_size / 1e6
        print(f"{path.name}: {mb:.1f} MB, {len(items)} files", flush=True)
        if mb > MAX_MB:
            raise SystemExit(f"{path.name} is {mb:.1f} MB (> {MAX_MB} MB)")
        out.append(path)
    return out


if __name__ == "__main__":
    main()
