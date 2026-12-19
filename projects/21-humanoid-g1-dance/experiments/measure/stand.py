"""Temple's one-leg stand: how often the dance gets from its start to tick 430 on the left leg.

A run counts only if the right foot never carries more than 5 N between ticks 202 and 430. The
evaluator's contact score alone would also pay a policy that keeps tapping the foot down.

    uv run --no-sync python -m experiments.measure.stand
"""

from pathlib import Path

from ..core.paths import use_kit
from ..core.policies import path_of
from ..core.runs import parallel, rollout, save, scenarios

POLICIES = ["temple-lagb-r2900", "wide-r1000", "hold-4-r200", "pair7"]
RUNS, HELD = 48, 430


def one(job: tuple) -> dict:
    path, scenario = job
    run = rollout(Path(path), scenario, ticks=HELD + 1)
    loaded = [r["frame"] for r in run["log"] if r["normal_force_n"][1] > 5]
    touched = any(202 <= f < HELD for f in loaded)
    return {"setting": run["setting"], "held": run["end"] >= HELD and not touched}


def main() -> None:
    use_kit("temple")
    out = {}  # Baseline has nothing random in it: one world
    for name in POLICIES:
        path = str(path_of(name))
        jobs = [
            (path, {**s, "domain_seed": 71000 + 1000 * k + i, "terrain_seed": 81000 + 1000 * k + i})
            for k, s in enumerate(scenarios())
            for i in range(1 if s["label"] == "Baseline" else RUNS)
        ]
        rows = parallel(one, jobs)
        out[name] = {
            s["label"]: [
                sum(r["held"] for r in rows if r["setting"] == s["label"]),
                sum(r["setting"] == s["label"] for r in rows),
            ]
            for s in scenarios()
        }
        print(name, out[name], flush=True)
    save("stand", out)


if __name__ == "__main__":
    main()
