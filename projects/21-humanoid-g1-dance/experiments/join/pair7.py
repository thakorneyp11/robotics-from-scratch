"""Rebuild the joined Temple policy from its four parts, and check it against the saved file.

| ticks | part | leads while |
|---|---|---|
| 140-434 | lift: the one-leg stand | the robot is near the lift's own states |
| 434-1360 | cross: the heel-to-toe stance | near its own states, or landing after a lift |
| 332-530 | start83: the start at 8.3 s | the run began there, and near its own states |
| the rest | wide: two feet, wide settings | always |

The inputs (the parts and the fitted means, spreads and tests) go in data/join/. They hold the
organizers' dance, so they are not in the repo.

    uv run --no-sync python -m experiments.join.pair7
"""

import numpy as np

from ..core.paths import DATA, use_kit
from ..core.policies import path_of
from ..core.runs import policy, rollout, scenarios
from .graph import Linear, Near, Part, join

INPUTS = DATA / "join"
TICKS, FADE = 1360, 4
LIFT, CROSS = 140, 434  # the ticks they take over
LANDED = 500
START83, START83_END = 332, 530


def fade_in(at: int) -> np.ndarray:
    return np.clip((np.arange(TICKS) - at + FADE + 1) / (FADE + 1), 0, 1)


def spread_over(ticks: np.ndarray, rows: np.ndarray, fill: float = 0.0) -> np.ndarray:
    out = np.full((TICKS, *rows.shape[1:]), fill, np.float32)
    out[ticks] = rows
    return out


def lift() -> Part:
    z = np.load(INPUTS / "lift-gate.npz")
    ticks = int(z["t0"]) + np.arange(len(z["mu"]))
    segment = np.full(TICKS, -1)
    segment[ticks] = (ticks - ticks[0]) // int(z["seg"])
    limit = np.full(TICKS, 3.5)
    limit[:200], limit[420:] = 2.1, 5.0  # strict until the foot leaves, loose at the landing
    near = Near(z["ix"], spread_over(ticks, z["mu"]), z["L"], limit, segment)
    schedule = np.minimum(fade_in(LIFT), 1 - fade_in(CROSS))
    return Part(INPUTS / "lift.onnx", schedule, [near])


def linear(name: str) -> Linear:
    z = np.load(INPUTS / f"{name}.npz")
    return Linear(
        z["ix"], spread_over(z["ticks"], z["a"]), spread_over(z["ticks"], z["b"], fill=1e4)
    )


def cross(fit) -> Part:
    edge = 1.1 * fit["edgec"]  # how far cross's own good runs stray, per tick, and a tenth more
    limit = np.clip(edge, 2.5, 4.0)
    landing = slice(CROSS - FADE, LANDED)
    limit[landing] = np.maximum(limit[landing], np.minimum(edge[landing], 7.0))
    limit[520:] = np.minimum(limit[520:], 0.75 * fit["nearc"][520:])  # clear of others' runs
    near = Near(fit["ix"], fit["muc"], fit["Lc"][None], limit)
    tests = [near, linear("led-test")]
    return Part(INPUTS / "cross.onnx", fade_in(CROSS), tests, either=True)


def start83(fit) -> Part:
    ticks = np.arange(TICKS)
    schedule = np.where(ticks >= START83, np.clip((START83_END - ticks) / 10, 0, 1), 0)
    began_here = linear("start-test")
    began_here.bias[445:512] -= 5  # holds on more easily through the second push and the landing
    limit = np.full(TICKS, 3.3)
    limit[START83 : START83 + 2], limit[440:] = 99.0, 5.0
    near = Near(fit["ix"], fit["mur"], fit["Lr"][None], limit)
    return Part(INPUTS / "start83.onnx", schedule, [began_here, near], of_rest=True)


def main() -> None:
    use_kit("temple")
    fit = np.load(INPUTS / "fit.npz")
    out = DATA / "rebuilt-pair7.onnx"
    nodes = join([lift(), cross(fit), start83(fit)], INPUTS / "wide.onnx", out)
    saved, rebuilt = policy(str(path_of("pair7"))), policy(str(out))  # both pass the kit's check
    print(f"{out.name}: {nodes} nodes, {out.stat().st_size / 1e6:.1f} MB")
    from g1dance import kit

    runner, worst, seen = kit.runner(), 0.0, 0
    plain = runner.observation

    def compare(*args, **kwargs):
        nonlocal worst, seen
        obs = plain(*args, **kwargs)
        worst, seen = max(worst, float(np.abs(saved(obs) - rebuilt(obs)).max())), seen + 1
        return obs

    runner.observation = compare
    for scenario in scenarios():
        for start in (0, 332, 680, 1028):
            rollout(path_of("pair7"), scenario, start)
    print(f"largest action difference from the saved file over {seen} ticks: {worst:.1e}")


if __name__ == "__main__":
    main()
