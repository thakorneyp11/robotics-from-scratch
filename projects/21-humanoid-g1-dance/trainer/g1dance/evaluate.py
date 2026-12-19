"""Score an ONNX with the organizer's unmodified evaluator, on public and unseen seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import kit


def held_out_suite(seeds: int, first: int = 9000) -> list[dict]:
    """Practice A and B settings with terrain and noise seeds we never train or tune on."""
    public = kit.runner().read(kit.kit_dir() / "practice.json")["scenarios"][1:]
    return [
        {
            **s,
            "terrain_seed": first + 10 * i + j,
            "domain_seed": first + 500 + 10 * i + j,
            "label": f"{s['label']} seed{i}",
        }
        for i in range(seeds)
        for j, s in enumerate(public)
    ]


def score(onnx: Path, scenarios: list[dict], workers: int = 3) -> dict:
    runner, contract = kit.runner(), kit.interface()
    infer = runner.preflight(onnx, contract)
    entries, _ = runner.run_environments(
        kit.asset(), contract, kit.reference(), scenarios, infer, workers
    )
    rows = [{"label": s["label"], **e[0]} for s, e in zip(scenarios, entries)]
    starts = [x for r in rows for x in r["starts"]]
    return {
        "technical": sum(r["technical"] for r in rows) / len(rows),
        "falls": sum(x["stop_reason"] != "clip_complete" for x in starts),
        "runs": len(starts),
        "rows": rows,
    }


def summary(result: dict) -> dict:
    return {
        "technical": round(result["technical"], 2),
        "falls": f"{result['falls']}/{result['runs']}",
        "by_env": {
            r["label"]: [round(x["technical"], 1) for x in r["starts"]] for r in result["rows"]
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("--seeds", type=int, default=4, help="unseen seeds for Practice A and B")
    args = parser.parse_args()
    public = kit.runner().read(kit.kit_dir() / "practice.json")["scenarios"]
    print(
        json.dumps(
            {
                "public": summary(score(args.onnx, public)),
                "held_out": summary(score(args.onnx, held_out_suite(args.seeds))),
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
