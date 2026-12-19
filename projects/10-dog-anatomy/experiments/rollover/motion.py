"""One attempt at getting up: a short list of keyframes played open loop in the simulator.

A motion is ``KEYS`` poses (15 servo targets each) with a duration for each, then a return to the
standing pose. The targets are blended smoothly and sent as position commands, exactly what the
real robot's joint interface takes. No feedback: the motion does not know how it is going.
"""

from dataclasses import dataclass, replace

import common  # noqa: F401  (before mujoco)

import mujoco
import numpy as np

from ..core import dog
from .clearance import Clearance

KEYS = 4
JOINTS = dog.POSITION_JOINTS
N = KEYS * len(JOINTS) + KEYS  # parameters: every target in [-1, 1] of its range, then durations
SHORTEST, LONGEST = 0.15, 0.80  # s per keyframe
RETURN_S, HOLD_S = 0.6, 1.4  # back to standing, then hold it
JUDGED_S = 1.0  # success is judged over this last stretch, every step of it
TIMESTEP = 0.002  # what Luwu's recovery task trains with
UPRIGHT = 0.97  # cos of the tilt: within 14 degrees
STARTS = {"side": 90.0, "back": 180.0}  # roll the robot is laid down at, degrees (+ = left down)


@dataclass(frozen=True)
class World:
    """What the attempt runs in. The defaults are Luwu's model as published."""

    torque: float = dog.RATED_TORQUE
    friction: float = 1.0
    mass: float = 1.0  # scale on every body
    roll: float = 0.0  # degrees added to the start
    joint: tuple = ()  # rad added to the start pose, per joint


def perturbed(rng: np.random.Generator, world: World) -> World:
    """The same torque in a slightly different world: floor, weight and how the dog lies."""
    return replace(
        world,
        friction=rng.uniform(0.5, 1.2),
        mass=rng.uniform(0.9, 1.1),
        roll=rng.uniform(-15, 15),
        joint=tuple(rng.uniform(-0.1, 0.1, len(JOINTS))),
    )


@dataclass
class Outcome:
    success: bool
    score: float
    up_end: float  # +1 upright .. -1 on its back, the worst moment of the judged stretch
    height: float
    peak_torque: float
    saturated: float  # share of servo-steps at the torque limit while moving
    peak_speed: float  # rad/s
    poses: np.ndarray  # qpos every POSE_S, for the clearance check and the films


POSE_S = 0.02  # poses are kept this often

# Details of the simulator we cannot vouch for, each changed on its own
PUBLISHED = "as published"
VARIANTS = {
    PUBLISHED: {},
    "1 ms physics step": {"dt": 0.001},
    "wheels locked": {"wheels": "held"},
    "servo drag x2": {"damping": 2.0},
    "servo stiffness x0.5": {"kp": 0.5},
    "servo stiffness x2": {"kp": 2.0},
}


class Arena:
    """A compiled model that can be re-run with different torque, friction and mass."""

    def __init__(self, wheels: str = "free", dt: float = TIMESTEP, kp: float = 1.0,
                 damping: float = 1.0):  # fmt: skip
        """``kp`` / ``damping`` scale the servos' stiffness and drag (audit.py)."""
        self.model = m = dog.load(wheels=wheels, timestep=dt)
        self.dt, self.pose_every = dt, round(POSE_S / dt)
        self.data = mujoco.MjData(m)
        self.clearance = Clearance(m)
        self.act = np.array([m.actuator(j).id for j in JOINTS])
        self.jnt = np.array([m.joint(j).id for j in JOINTS])
        self.qadr, self.vadr = m.jnt_qposadr[self.jnt], m.jnt_dofadr[self.jnt]
        m.actuator_gainprm[self.act, 0] *= kp
        m.actuator_biasprm[self.act, 1] *= kp
        m.dof_damping[self.vadr] *= damping
        # a target must be inside both the joint's range and the actuator's command range
        rng = m.jnt_range[self.jnt], m.actuator_ctrlrange[self.act]
        self.lo = np.maximum(rng[0][:, 0], rng[1][:, 0])
        self.hi = np.minimum(rng[0][:, 1], rng[1][:, 1])
        self.stand = np.array([dog.STAND.get(j, 0.0) for j in JOINTS])
        self._mass, self._inertia = m.body_mass.copy(), m.body_inertia.copy()
        self.floor = m.geom("floor").id
        self.wheel_geoms = np.array([m.geom(f"{leg}_wheel_collision").id for leg in dog.LEGS])

    def unpack(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Parameters -> (targets (KEYS, 15) rad, durations (KEYS,) s)."""
        x = np.clip(x, -1, 1)
        u = (x[: KEYS * len(JOINTS)].reshape(KEYS, -1) + 1) / 2
        return self.lo + u * (self.hi - self.lo), SHORTEST + (x[-KEYS:] + 1) / 2 * (
            LONGEST - SHORTEST
        )

    def arm_still(self, x: np.ndarray) -> np.ndarray:
        """The same motion with the arm folded as in the standing pose throughout."""
        still = 2 * (self.stand - self.lo) / (self.hi - self.lo) - 1
        arm = np.array([j.startswith("arm") for j in JOINTS])
        keys = np.where(arm, still, np.reshape(x[:-KEYS], (KEYS, -1)))
        return np.r_[keys.ravel(), x[-KEYS:]]

    def commands(self, targets: np.ndarray, durations: np.ndarray) -> np.ndarray:
        """The servo targets at every physics step: (steps, 15)."""
        out, prev = [], self.stand
        for goal, seconds in [*zip(targets, durations, strict=True), (self.stand, RETURN_S)]:
            n = round(seconds / self.dt)
            s = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, n + 1) / n)
            out.append(prev + s[:, None] * (goal - prev))
            prev = goal
        out.append(np.repeat(self.stand[None], round(HOLD_S / self.dt), 0))
        return np.concatenate(out)

    def lay_down(self, start: str, world: World) -> None:
        """Let the dog fall onto its side or back, servos holding the standing pose, and settle."""
        m, d = self.model, self.data
        m.actuator_forcerange[self.act] = m.jnt_actfrcrange[self.jnt] = (
            -world.torque,
            world.torque,
        )
        m.geom_friction[:, 0] = world.friction
        m.body_mass[:], m.body_inertia[:] = self._mass * world.mass, self._inertia * world.mass
        mujoco.mj_setConst(m, d)
        roll = np.radians(STARTS[start] + world.roll)
        # the robot faces +x; negative roll about x puts its left (+y) side down
        dog.set_pose(m, d, dog.STAND, 0.12, (np.cos(roll / 2), -np.sin(roll / 2), 0, 0))
        if world.joint:
            d.qpos[self.qadr] += world.joint
        for _ in range(round(1.5 / self.dt)):
            mujoco.mj_step(m, d)

    def run(self, start: str, x: np.ndarray, world: World) -> Outcome:
        m, d = self.model, self.data
        self.lay_down(start, world)
        cmd = self.commands(*self.unpack(x))
        moving, judged = len(cmd) - round(HOLD_S / self.dt), len(cmd) - round(JUDGED_S / self.dt)
        poses, ups = [d.qpos.copy()], []
        peak_tau = peak_vel = saturated = 0.0
        ok, worst_up, low = True, 1.0, 1.0
        for i, c in enumerate(cmd):
            d.ctrl[self.act] = c
            mujoco.mj_step(m, d)
            u = dog.up(d)
            if i < moving:
                tau = np.abs(d.actuator_force[self.act])
                peak_tau = max(peak_tau, float(tau.max()))
                saturated += float((tau > 0.99 * world.torque).mean())
                peak_vel = max(peak_vel, float(np.abs(d.qvel[self.vadr]).max()))
                ups.append(u)
            if i >= judged:
                worst_up, low = min(worst_up, u), min(low, float(d.qpos[2]))
                touching = {g for con in d.contact.geom[: d.ncon] for g in con} - {self.floor}
                ok = ok and u > UPRIGHT and touching <= set(self.wheel_geoms.tolist())
            if (i + 1) % self.pose_every == 0:
                poses.append(d.qpos.copy())
        score = worst_up + 0.5 * float(np.mean(ups[len(ups) // 2 :])) + (2.0 if ok else 0.0)
        return Outcome(ok, score, worst_up, low, peak_tau, saturated / moving, peak_vel,
                       np.array(poses))  # fmt: skip

    def crossing_share(self, poses: np.ndarray, every: int = 1, first_only=False) -> tuple:
        """Share of ``poses`` where two parts of the robot pass through each other, and which
        (``first_only``: faster, names one pair per pose)."""
        hits, names = 0, set()
        picked = poses[::every]
        for q in picked:
            self.data.qpos[:] = q
            mujoco.mj_kinematics(self.model, self.data)
            found = self.clearance.crossings(self.data, first_only)
            hits += bool(found)
            names.update(found)
        return hits / len(picked), names
