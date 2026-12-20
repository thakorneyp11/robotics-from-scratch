"""Temple's tilt points depend on which way the robot faces.

The evaluator compares the pelvis's up axis with the dance's in world directions, so a robot that
leans exactly as the dance does, but faces another way, loses tilt points. Measured here: which
way the kit's own poses and the rebuilt path face, and the tilt points of one real run of each
policy (Baseline, standing start) as it was run, with its lean turned to the dance's heading at
every tick, and with its lean turned by one constant angle. Nothing else about the run changes.

    uv run --no-sync python -m experiments.measure.heading
"""

import numpy as np

from ..core.paths import use_kit
from ..core.policies import path_of
from ..core.runs import rollout, save, scenarios

POLICIES = ["temple-noturn-r2700", "temple-lagb-r2900", "wide-r1000", "pair7"]
TURNS = range(-180, 181, 5)


def tilt_points(up: np.ndarray, wanted: np.ndarray, qscore) -> np.ndarray:
    """Per tick, as the kit scores them: 15 within 5 degrees, none past 25."""
    n = min(len(up), len(wanted))
    angle = np.degrees(np.arccos(np.clip((up[:n] * wanted[:n]).sum(1), -1, 1)))
    return 15 * np.array([qscore(a, 5.0, 25.0) for a in angle])


def turned(up: np.ndarray, degrees) -> np.ndarray:
    """The up axes turned about the vertical, by one angle or one per tick."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.stack([c * up[:, 0] - s * up[:, 1], s * up[:, 0] + c * up[:, 1], up[:, 2]], 1)


def main() -> None:
    use_kit("temple")
    from g1dance import kit

    from ..core.feet import dance, up_vector, yaw

    ref, qscore = kit.reference(), kit.runner().qscore
    wanted, path = np.array(ref["base_up"]), yaw(dance().qpos[:, 3:7])
    reset = [kit.interface()["reset"]["base_quaternion_wxyz"]]
    out = {
        "standing_start_deg": round(float(yaw(reset)[0]), 1),
        "pose_starts_deg": {
            p["tick"]: round(float(yaw([p["qpos"][3:7]])[0]), 1) for p in ref["pose_starts"]
        },
        "rebuilt_path_deg": {t: round(float(path[t]), 1) for t in (0, 332, 680, 1028, 1359)},
        "policies": {},
    }
    print(out, flush=True)
    for name in POLICIES:
        run = rollout(path_of(name), scenarios()[0])
        quat = run["states"][:, 3:7]
        up = up_vector(quat)[1:]  # tick k is scored on the state after its step
        curve = [float(tilt_points(turned(up, a), wanted, qscore).mean()) for a in TURNS]
        facing = path[: len(up)] - yaw(quat)[1:]
        out["policies"][name] = {
            "fell": run["fell"],
            "tilt_in_kit": round(run["metrics"]["tilt"], 2),
            "tilt_as_run": round(curve[list(TURNS).index(0)], 2),
            "tilt_facing_the_dance": round(
                float(tilt_points(turned(up, facing), wanted, qscore).mean()), 2
            ),
            "heading_at_tick": {t: round(float(yaw(quat)[t]), 1) for t in (0, 200, 600, 1300)},
            "curve": {"turn_deg": list(TURNS), "tilt": [round(c, 3) for c in curve]},
        }
        print(name, {k: v for k, v in out["policies"][name].items() if k != "curve"}, flush=True)
    save("heading", out)


if __name__ == "__main__":
    main()
