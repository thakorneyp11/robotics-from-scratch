"""How hard each joint works in a motion: the sums every table and chart is drawn from."""

import numpy as np

from . import g1

SETTLE_S = 0.5  # the robot is set down on the floor at the start; that landing isn't the motion
SETS = ("model", "urdf", "motor")  # what the torque is divided by


def shares(torque, speed, joints=g1.JOINTS) -> dict[str, np.ndarray]:
    """[steps, 29] for each set of limits: torque as a share of the most there is. "motor" uses
    the motors' measured curves at that speed, and the two motors behind an ankle or the waist."""
    torque = np.asarray(torque, float)
    return {
        "model": np.abs(torque) / [j.limit for j in joints],
        "urdf": np.abs(torque) / [j.urdf_limit for j in joints],
        "motor": g1.motor_share(torque, speed, joints),
    }


def by_part(values: np.ndarray) -> dict[str, float]:
    """The busier of left and right, for each kind of joint the robot has."""
    out = {}
    for part in g1.PARTS:
        both = [values[j.index] for j in g1.JOINTS if j.part == part]
        if not np.isnan(both).any():
            out[part] = round(float(max(both)), 4)
    return out


def table(torque, speed, dt: float | None = None, joints=g1.JOINTS) -> dict:
    """``p99``: the level a joint is above for 1 % of the time. Single-step spikes when a foot
    lands depend on how the simulator models contact, so ranking uses this and not the maximum.
    ``dt`` None: poses, not a motion; nothing is cut off the start.
    ``joints``: whose limits to compare with."""
    skip = 0 if dt is None else round(SETTLE_S / dt)
    torque, speed = np.atleast_2d(torque)[skip:], np.atleast_2d(speed)[skip:]
    size = np.abs(torque)
    out = {
        "newton_metres": {
            "p99": by_part(np.percentile(size, 99, axis=0)),
            "max": by_part(size.max(0)),
            "rms": by_part(np.sqrt((size**2).mean(0))),
        },
        "speed_p99": by_part(np.percentile(np.abs(speed), 99, axis=0)),
    }
    for name, share in shares(torque, speed, joints).items():
        out[name] = {
            "p99": by_part(np.percentile(share, 99, axis=0)),
            "max": by_part(share.max(0)),
            "time_over": by_part((share > 1).mean(0)),
        }
    return out


def busiest(shares_by_part: dict[str, float], how_many: int = 3) -> list[str]:
    return sorted(shares_by_part, key=shares_by_part.get, reverse=True)[:how_many]
