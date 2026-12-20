"""What can go wrong, drawn at random: the worlds every controller is scored in.

A ``World`` is everything about one attempt except the controller: how the board moves, when and
how hard the dog is shoved, and what its body, servos and sensors are really like. It depends only
on (test, level, number, split), so every controller meets exactly the same ones.

Three splits that never share a world: ``tune`` (the hand-written leveller's gains), ``pick``
(which training checkpoint to keep) and ``test`` (the published score, nothing chosen on it).
"""

from dataclasses import dataclass, replace

import numpy as np

from ..core import plant

SECONDS = 10.0  # one attempt
SETTLE = 0.5  # standing still before anything happens
SPLITS = {"tune": 1, "pick": 2, "test": 3}

# Each test is a ladder: rungs of (peak board tilt in degrees, strength of a shove in N·s)
LADDERS = {
    "tilt": [(a, 0.0) for a in (10, 15, 20, 25, 30, 35)],
    "shove": [(0, j) for j in (0.4, 0.7, 1.0, 1.3, 1.6, 1.9)],
    "both": [(10, 0.4), (14, 0.6), (18, 0.8), (22, 1.0), (26, 1.2), (30, 1.4)],
}
BOTH_MIDDLE = 2  # the rung of "both" the one-change-at-a-time tests use: 18 degrees, 0.8 N·s


@dataclass(frozen=True)
class World:
    on_board: bool = True
    half: float = plant.BOARD_HALF
    # the board: the tilt vector is a sum of sines, (freq Hz, phase, weight x, weight y)
    peak_deg: float = 0.0
    waves: tuple = ()
    shoves: tuple = ()  # (time s, impulse x, y in N·s, height on the trunk in m)
    # the dog
    friction: float = 0.8
    wheel_hold: float = plant.WHEEL_HELD
    soft: bool = False
    mass: float = 1.0
    payload: float = 0.0  # kg
    com: tuple = (0.0, 0.0, 0.0)  # m, the trunk's centre of mass, off from the model's
    # the servos, as multiples of the model's
    kp: float = 1.0
    drag: float = 1.0
    torque: float = 1.0
    stiction: float = 0.001  # N·m
    zero: tuple = (0.0,) * 15  # rad, where each servo thinks zero is, off from the truth
    # the wires and sensors
    sensor_lag: int = 0  # control steps (20 ms) by which readings are old
    command_lag: float = 0.01  # s from a command to the servo acting on it
    tilt_bias: tuple = (0.0, 0.0)  # rad
    noise: int = 0  # seed of the sensor noise


def tilt(world: World, t) -> np.ndarray:
    """The board's tilt vector in radians at times ``t`` (see plant.board_angles): (..., 2)."""
    t = np.asarray(t, float)
    out = np.zeros((*t.shape, 2))
    for f, phase, wx, wy in world.waves:
        out += (np.sin(2 * np.pi * f * t + phase))[..., None] * np.array([wx, wy])
    ramp = np.clip((t - SETTLE) / 1.0, 0, 1)
    return out * (ramp * ramp * (3 - 2 * ramp))[..., None]


def hand_waves(rng, peak_deg: float) -> tuple:
    """A board in somebody's hands: three slow sines a direction, 0.1 to 0.6 Hz, scaled so the
    largest lean over the attempt is ``peak_deg``."""
    raw = tuple(
        (rng.uniform(0.1, 0.6), rng.uniform(0, 2 * np.pi), *rng.normal(size=2)) for _ in range(3)
    )
    t = np.arange(0, SECONDS, 0.01)
    peak = np.linalg.norm(tilt(World(waves=raw), t), axis=-1).max()
    k = np.radians(peak_deg) / peak
    return tuple((f, p, wx * k, wy * k) for f, p, wx, wy in raw)


def draw(test: str, level: int, number: int, split: str = "test") -> World:
    """World ``number`` of one rung of a ladder."""
    peak, impulse = LADDERS[test][level]
    seed = [SPLITS[split], list(LADDERS).index(test), level, number]
    rng = np.random.default_rng(seed)
    shoves = []
    if impulse:
        for k in range(4):  # one every 2.2 s, from any side
            a = rng.uniform(0, 2 * np.pi)
            at = 1.2 + 2.2 * k + rng.uniform(0, 0.8)
            shoves.append((at, impulse * np.cos(a), impulse * np.sin(a), rng.uniform(-0.02, 0.03)))
    return World(
        on_board=test != "shove",
        peak_deg=peak,
        waves=hand_waves(rng, peak) if peak else (),
        shoves=tuple(shoves),
        friction=rng.uniform(0.6, 1.0),
        mass=rng.uniform(0.9, 1.1),
        com=tuple(rng.uniform(-1, 1, 3) * (0.01, 0.005, 0.005)),
        kp=rng.uniform(0.8, 1.2),
        drag=rng.uniform(0.8, 1.3),
        torque=rng.uniform(0.8, 1.1),
        stiction=rng.uniform(0.0, 0.02),
        zero=tuple(np.radians(rng.uniform(-1.5, 1.5, 15))),
        sensor_lag=int(rng.integers(0, 2)),
        command_lag=rng.uniform(0.004, 0.02),
        tilt_bias=tuple(np.radians(rng.uniform(-1, 1, 2))),
        noise=int(rng.integers(2**31)),
    )


# One change at a time, on the middle rung of "both". The leveller was tuned without them;
# the policy trains in worlds whose ranges cover them (trainer/rfs_dog_tasks/balance.py).
CHANGES = {
    "as it is": {},
    "slippery": {"friction": 0.35},
    "300 g on its back": {"payload": 0.3},
    "soft ground": {"soft": True},
    "weak, sticky, late servos": {
        "kp": 0.5, "stiction": 0.05, "drag": 1.5, "sensor_lag": 2, "command_lag": 0.03,
    },
    "wheels that roll": {"wheel_hold": plant.WHEEL_COASTING},
}  # fmt: skip


def changed(name: str, number: int, split: str = "test") -> World:
    return replace(draw("both", BOTH_MIDDLE, number, split), **CHANGES[name])
