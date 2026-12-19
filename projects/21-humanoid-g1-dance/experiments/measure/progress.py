"""How each dance got better over training: the same worlds for every saved round.

Street: falls in our "Harder than B" setting, the worlds and starts of measure/street.py.
Temple: standing starts in the kit's six settings; how many finish, and how many also hold the
one-leg stand. Temple's network starts from Street's, so the rounds carry on.

    uv run --no-sync python -m experiments.measure.progress street    # then: temple
"""

import json
import sys
from pathlib import Path

from ..core.paths import RESULTS, use_kit
from ..core.policies import path_of
from ..core.runs import foot_up_ticks, parallel, rollout, save, scenarios

# policy -> rounds of training behind it, counted from the start of its dance
ROUNDS = {
    "street": {
        "street-00-untrained": 0,
        "street-01-r100": 100,
        "street-01-r300": 300,
        "street-01-r1600": 1600,
        "street-02-r300": 1900,
        "street-04-r1000": 3200,  # 1,600 + 300 (2a) + 300 (2b) + 1,000 (2c)
    },
    "temple": {
        "temple-lagb-r0": 0,
        "temple-lagb-r100": 100,
        "temple-lagb-r1000": 1000,
        "temple-lagb-r2900": 2900,
        "hold-4-r200": 5700,  # 2,900 + the four one-leg drills: 1,000 + 1,000 + 600 + 200
        "pair7": None,  # four trained policies joined
    },
}
FIRST, RUNS = 271_000, 40  # Temple's seeds, used only here


def one(job: tuple) -> tuple[bool, bool]:
    run = rollout(Path(job[0]), job[1])
    return not run["fell"], foot_up_ticks(run) >= 230


def street() -> dict:
    from g1dance import stress

    worlds = stress.suites(24, 50_000)[2::3]  # every third one is Harder than B
    out = {}
    for name in ROUNDS["street"]:
        rows = [r for _, rs in parallel(stress.one, [(str(path_of(name)), w) for w in worlds])
                for r in rs]  # fmt: skip
        out[name] = {"falls": [sum(r["fell"] for r in rows), len(rows)]}
        print(name, out[name], flush=True)
    return out


def temple() -> dict:
    worlds = [
        {**s, "domain_seed": FIRST + 1000 * j + i, "terrain_seed": FIRST + 500 + 1000 * j + i}
        for j, s in enumerate(scenarios())
        for i in range(1 if s["label"] == "Baseline" else RUNS)
    ]
    out = {}
    for name in ROUNDS["temple"]:
        rows = parallel(one, [(str(path_of(name)), w) for w in worlds])
        out[name] = {
            "finished": [sum(done for done, _ in rows), len(rows)],
            "held_the_stand": [sum(up for _, up in rows), len(rows)],
        }
        print(name, out[name], flush=True)
    return out


if __name__ == "__main__":
    routine = sys.argv[1]
    use_kit(routine)
    kept = RESULTS / "progress.json"
    result = json.loads(kept.read_text()) if kept.exists() else {}
    result[routine] = {"street": street, "temple": temple}[routine]()
    save("progress", result)
