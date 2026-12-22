"""The falls, drawn at random. Two tests, and every contestant meets exactly the same ones.

- **shove**: the dog stands and balances on flat ground, then gets one shove, from any side, harder
  than 11's balance controller can always take.
- **floor**: the dog already lies somewhere, however it landed: dropped at a random angle with its
  joints anywhere. This is where the get-up is tested on its own.

Both end the same way: at ``NUDGE_AT`` a small shove checks that the dog has not only stood up but
is balancing again. Splits as in 11: ``tune`` for the hand-written numbers, ``pick`` to choose a
checkpoint, ``test`` for the published score, with nothing chosen on it.
"""

from dataclasses import dataclass

import numpy as np
from rfs11.bench.world import SPLITS, World
from rfs11.core import plant

SECONDS = 20.0  # one attempt
NUDGE_AT, NUDGE = 17.0, 0.7  # s, N·s: a shove 11's controller always takes (200 of 200)
SHOVES = (1.6, 1.9, 2.5, 3.2, 4.0)  # N·s
FLOOR = "floor"


@dataclass(frozen=True)
class Fall(World):
    on_board: bool = False
    lying: tuple = ()  # (quaternion, joint angles) it is dropped with; () = standing
    body_friction: float = 0.5  # everything but the wheels, on the floor
    # what can still be wrong on the real dog (bench/robust.py). None of it by default.
    gyro_bias: tuple = (0.0, 0.0, 0.0)  # rad/s left over after the firmware's calibration
    gyro_dead: float = 0.0  # rad/s: the firmware reports a slower turn as none at all
    lost: float = 0.0  # share of the messages lost each way, in bursts (arena.LOST_BURST)
    play: float = 0.0  # rad of free play in each joint's gears, from one side to the other
    estimate: bool = False  # tilt from the firmware's own filter, not the truth
    bumps: float = 0.0  # m: the floor's highest bump (0: flat)
    link: str = ""  # commands pass the dog link's gate: "RECOVERY" or "WITH_CATCH" (rfs10)

    @property
    def knocked_at(self) -> float:
        """When the shove that matters ends, s (a dropped dog is the controller's from 0)."""
        return 0.0 if self.lying else self.shoves[0][0] + 0.1


def anywhere(rng) -> tuple:
    quat = rng.normal(size=4)
    joints = plant.STAND + rng.uniform(-1, 1, 15) * np.array([0.5, 0.9, 0.9] * 4 + [1.5, 0.9, 0.9])
    return tuple(quat / np.linalg.norm(quat)), tuple(joints)


def draw(test: str, number: int, split: str = "test") -> Fall:
    """``test``: "floor" or the strength of a shove."""
    key = 99 if test == FLOOR else round(1000 * float(test))
    rng = np.random.default_rng([SPLITS[split], 12, key, number])
    a, b = rng.uniform(0, 2 * np.pi, 2)
    nudge = (NUDGE_AT, NUDGE * np.cos(b), NUDGE * np.sin(b), 0.0)
    first = ()
    if test != FLOOR:
        j = float(test)
        first = ((rng.uniform(1.0, 1.6), j * np.cos(a), j * np.sin(a), rng.uniform(-0.02, 0.03)),)
    lying = anywhere(rng) if test == FLOOR else ()
    return Fall(
        shoves=(*first, nudge),
        lying=lying,
        body_friction=rng.uniform(0.3, 0.8),
        # the rest as 11 draws it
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
