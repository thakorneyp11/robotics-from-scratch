"""Temple: full dances from the four official starts, in the kit's six settings and our Hard one.

The seeds (261000+) were opened once, after the joined file was frozen. Every policy gets the same
worlds. A standing start counts as "danced" when the robot finishes, keeps its right foot up for
230 of the 233 one-leg ticks, and holds the crossed stance for 80% of it.

    uv run --no-sync python -m experiments.measure.temple
"""

from pathlib import Path

import numpy as np

from ..core.paths import use_kit
from ..core.policies import path_of
from ..core.runs import foot_up_ticks, hard, parallel, rollout, save, scenarios

POLICIES = ["temple-lagb-r2900", "wide-r1000", "pair5", "pair7"]
STARTS = (0, 332, 680, 1028)
FIRST, RUNS = 261_000, 40


def one(job: tuple) -> dict:
    from ..core.feet import crossed_share

    path, scenario, start = job
    run = rollout(Path(path), scenario, start)
    danced = False
    if start == 0 and not run["fell"]:
        danced = foot_up_ticks(run) >= 230 and crossed_share(run) >= 0.8
    keep = ("setting", "start", "seed", "fell", "technical")
    return {**{k: run[k] for k in keep}, "danced": danced}


def worlds() -> list[dict]:
    """Baseline has nothing random in it, so one world is enough."""
    return [
        {**s, "domain_seed": FIRST + 1000 * j + i, "terrain_seed": FIRST + 500 + 1000 * j + i}
        for j, s in enumerate([*scenarios(), hard()])
        for i in range(1 if s["label"] == "Baseline" else RUNS)
    ]


def summary(rows: list[dict]) -> dict:
    pick = lambda setting, start=None: [  # noqa: E731
        r for r in rows if r["setting"] == setting and start in (None, r["start"])
    ]
    six = [s["label"] for s in scenarios()]
    cells = [np.mean([r["technical"] for r in pick(s, t)]) for s in six for t in STARTS]
    kit = [r for r in rows if r["setting"] != "Hard"]
    return {
        "technical": round(float(np.mean(cells)), 2),
        "finished": [sum(not r["fell"] for r in kit), len(kit)],
        "hard_finished": [sum(not r["fell"] for r in pick("Hard")), len(pick("Hard"))],
        "by_setting": {
            s: {
                "finished": [sum(not r["fell"] for r in pick(s)), len(pick(s))],
                "technical": round(float(np.mean([r["technical"] for r in pick(s)])), 2),
                "danced": [sum(r["danced"] for r in pick(s, 0)), len(pick(s, 0))],
            }
            for s in [*six, "Hard"]
        },
    }


def main() -> None:
    use_kit("temple")
    out = {"seeds": [FIRST, RUNS]}
    for name in POLICIES:
        jobs = [(str(path_of(name)), w, start) for w in worlds() for start in STARTS]
        out[name] = summary(parallel(one, jobs))
        print(name, out[name], flush=True)
    save("temple", out)


if __name__ == "__main__":
    main()
