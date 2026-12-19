"""Record the runs the films show into data/runs/, one .npz each.

    uv run --no-sync python -m experiments.review.record street    # then: temple

Two sets per dance: the final policy in every test setting, and the rounds of training in one
world. One dance per process (g1dance caches the kit).
"""

import json
import sys

import common  # noqa: F401  (headless GL; import before mujoco)

import numpy as np

from ..core.feet import dance, sole_centres
from ..core.paths import RESULTS, use_kit
from ..core.policies import path_of
from ..core.runs import foot_up_ticks, kicks, parallel, rollout, scenarios
from ..measure.progress import ROUNDS
from .film import RUNS

FINAL = {"street": "street-04-r1000", "temple": "pair7"}


def slug(label: str) -> str:
    return label.lower().replace(" ", "-")


def tiles(scenario: dict) -> np.ndarray:
    """[n, 6]: centre and half size of the raised floor tiles of this world."""
    from g1dance import kit

    scene = kit.runner().scene(kit.asset(), scenario)
    patch = [i for i in range(scene.ngeom) if scene.geom(i).name.startswith("patch_")]
    return np.c_[scene.geom_pos[patch], scene.geom_size[patch]]


def check_kicks(run: dict, given: list) -> None:
    """The shoves drawn in the film must be the ones in the recorded speeds. The evaluator kicks
    just before we record the tick; 1/40 s of dancing is mixed in, hence the slack."""
    speed = run["states"][:, 30:32]  # after the 30 positions
    for k, *dv in given:
        if k % 100 == 10 and k < len(speed):
            jump = speed[k] - speed[k - 1]
            assert np.linalg.norm(jump - dv) < 0.12, (k, jump, dv)


def play(job: tuple) -> tuple[dict, dict]:
    policy, scenario = job
    return scenario, rollout(path_of(policy), scenario)


def keep(name: str, policy: str, scenario: dict, run: dict) -> None:
    given = kicks(scenario, 0, len(run["states"]))
    check_kicks(run, given)
    np.savez_compressed(
        RUNS / f"{name}.npz",
        states=run["states"],
        soles=sole_centres(run["states"]),
        force=[r["normal_force_n"] for r in run["log"]],
        slip=[r["mean_contact_point_speed_m_s"] for r in run["log"]],
        kicks=np.array(given).reshape(-1, 3),
        tiles=tiles(scenario),
        scenario=json.dumps(scenario),
        fell=run["fell"],
        technical=run["technical"],
        foot_up=foot_up_ticks(run),
        policy=policy,
    )
    print(f"{name}: {policy}, {scenario['label']}, seed {scenario['domain_seed']}, "
          f"fell {run['fell']} at tick {run['end']}, technical {run['technical']:.2f}, "
          f"right foot up {foot_up_ticks(run)} ticks", flush=True)  # fmt: skip


def street_world() -> dict:
    """Where to show training: the first Harder than B world of the comparison seeds in which, from
    a standing start, every round does what it did in most of its 96 runs (fall or finish)."""
    from g1dance import stress

    falls = json.loads((RESULTS / "progress.json").read_text())["street"]
    usual = [falls[name]["falls"][0] * 2 > falls[name]["falls"][1] for name in ROUNDS["street"]]
    for world in stress.suites(24, 50_000)[2::3]:  # every third one is Harder than B
        runs = parallel(play, [(name, world) for name in ROUNDS["street"]])
        if [run["fell"] for _, run in runs] == usual:
            return world
    raise SystemExit("no such world")


def settings(routine: str) -> list[dict]:
    """The kit's practice settings with its own seeds, and for Street our harder one."""
    if routine == "temple":
        return scenarios()
    from g1dance import stress

    return [
        *scenarios(),
        next(w for w in stress.suites(1, 50_000) if w["label"] == "Harder than B"),
    ]


def main(routine: str) -> None:
    use_kit(routine)
    RUNS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RUNS / f"{routine}-dance.npz", states=dance().qpos)
    tests = [(FINAL[routine], world) for world in settings(routine)]
    for world, run in parallel(play, tests):
        keep(f"{routine}-test-{slug(world['label'])}", FINAL[routine], world, run)
    # Temple's Baseline has nothing random in it, so there is only one run to show per policy
    world = street_world() if routine == "street" else scenarios()[0]
    for name, (_, run) in zip(
        ROUNDS[routine], parallel(play, [(n, world) for n in ROUNDS[routine]]), strict=True
    ):
        keep(f"train-{name}", name, world, run)


if __name__ == "__main__":
    main(sys.argv[1])
