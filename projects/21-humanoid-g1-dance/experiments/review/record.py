"""Record the runs the film shows into data/runs/, one .npz each.

    uv run --no-sync python -m experiments.review.record street    # then: temple

One routine per process (g1dance caches the kit).
"""

import sys

import numpy as np

from ..core.paths import use_kit
from ..core.policies import path_of
from ..core.runs import foot_up_ticks, rollout, scenarios
from .film import RUNS


def keep(name: str, policy: str, scenario: dict, run: dict) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        RUNS / f"{name}.npz",
        states=run["states"],
        right_force=[r["normal_force_n"][1] for r in run["log"]],
        fell=run["fell"],
        technical=run["technical"],
        foot_up=foot_up_ticks(run),
        policy=policy,
        roughness=scenario["roughness"],
        terrain_seed=scenario["terrain_seed"],
    )
    print(f"{name}: {policy}, seed {scenario['domain_seed']}, fell {run['fell']} at tick "
          f"{run['end']}, technical {run['technical']:.2f}", flush=True)  # fmt: skip


def street() -> None:
    """The first world of the comparison seeds where experiment 1 falls from a standing start and
    experiment 2 does not."""
    from g1dance import stress

    before, after = "street-01-r1600", "street-04-r1000"
    for world in stress.suites(24, 50_000)[2::3]:  # every third one is Harder than B
        old = rollout(path_of(before), world)
        new = rollout(path_of(after), world)
        if old["fell"] and not new["fell"]:
            keep("street-before", before, world, old)
            keep("street-after", after, world, new)
            return
    raise SystemExit("no such world")


def temple() -> None:
    """Baseline has nothing random in it, so there is only one run to show per policy."""
    world = scenarios()[0]
    for name, policy in (("temple-two-feet", "temple-lagb-r2900"), ("temple-joined", "pair7")):
        keep(name, policy, world, rollout(path_of(policy), world))


if __name__ == "__main__":
    use_kit(sys.argv[1])
    {"street": street, "temple": temple}[sys.argv[1]]()
