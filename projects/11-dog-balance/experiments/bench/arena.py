"""One attempt: a controller, a world, ten seconds.

The controller sees only what the real dog can report (``Reading``): which way is down, how fast
the trunk turns, and its joint angles, all a little late, noisy and off. It answers with 15 servo
targets. It never sees the board, the floor or the shoves.

An attempt is over, and lost, when any part but a wheel touches something, when a wheel leaves the
board for the floor, or when the trunk leans more than 60 degrees from level.
"""

from collections import deque
from dataclasses import dataclass, field

import common  # noqa: F401  (headless GL; import before mujoco)

import mujoco
import numpy as np

from ..core import plant
from .world import SECONDS, World, tilt

DT = 0.002  # s, physics step
FLOOR_BELOW = 0.25  # m from the board's surface (level) down to the floor
SHOVE_S = 0.1  # s a shove lasts
LOST_TILT = np.cos(np.radians(60))
GYRO_NOISE, TILT_NOISE, JOINT_NOISE = 0.03, np.radians(0.3), np.radians(0.3)


@dataclass(frozen=True)
class Reading:
    t: float
    gravity: np.ndarray  # unit vector pointing down, in the trunk's frame
    gyro: np.ndarray  # rad/s, in the trunk's frame
    joints: np.ndarray  # rad, plant.JOINTS


@dataclass
class Attempt:
    survived: bool
    seconds: float  # how long it lasted
    why: str  # "" or what ended it
    tilt_rms_deg: float  # the trunk's lean from level, over the time it lasted
    board_rms_deg: float  # the same for the board
    drift_m: float  # furthest the trunk got from where it started, along the surface
    torque_share: float  # mean servo torque as a share of the limit
    poses: list = field(default_factory=list, repr=False)  # (t, qpos, shove) if recorded


class Arena:
    """Compiled models, reused for every world."""

    def __init__(self, on_board: bool, half: float = plant.BOARD_HALF, dt: float = DT,
                 make_dog=plant.dog_spec, dress=None):  # fmt: skip
        """``make_dog``: another spec of the same dog (12's, whose parts cannot cross).
        ``dress``: changes the whole scene's spec before it is compiled (12's uneven floor)."""
        spec = mujoco.MjSpec()
        spec.option.timestep = dt
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        spec.worldbody.add_geom(
            name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05],
            pos=[0, 0, -FLOOR_BELOW if on_board else 0.0], contype=2, conaffinity=1,
        )  # fmt: skip
        if on_board:
            frame = spec.worldbody.add_frame(pos=[0, 0, -plant.BOARD_PIVOT])
            board = plant.board_spec(half)
            board.option.timestep = dt
            spec.attach(board, frame=frame, prefix="board/")
        dog = make_dog()
        dog.option.timestep = dt
        spec.attach(dog, frame=spec.worldbody.add_frame(), prefix="dog/")
        if dress:
            dress(spec)
        self.model = m = spec.compile()
        self.data = mujoco.MjData(m)
        self.on_board, self.dt = on_board, dt
        self.act = np.array([m.actuator(f"dog/{j}").id for j in plant.JOINTS])
        jnt = np.array([m.joint(f"dog/{j}").id for j in plant.JOINTS])
        self.qadr, self.vadr = m.jnt_qposadr[jnt], m.jnt_dofadr[jnt]
        self.jnt = jnt
        root = m.joint("dog/floating_base").id
        self.rq, self.rv = m.jnt_qposadr[root], m.jnt_dofadr[root]
        wheel = np.array([m.joint(f"dog/{leg}_wheel_joint").id for leg in plant.LEGS])
        self.wheel_dof = m.jnt_dofadr[wheel]
        self.base, self.payload = m.body("dog/base").id, m.body("dog/payload").id
        self.trunk = m.body(f"dog/{plant.TRUNK}").id
        self.wheels = np.array([m.geom(f"dog/{g}").id for g in plant.WHEELS])
        self.floor = m.geom("floor").id
        self.dog_bodies = np.array([m.body(b).name.startswith("dog/") for b in range(m.nbody)])
        self.lo, self.hi = m.actuator_ctrlrange[self.act].T
        self._plain = {
            k: getattr(m, k).copy()
            for k in (
                "body_mass", "body_inertia", "body_ipos", "actuator_gainprm", "actuator_biasprm",
                "actuator_forcerange", "jnt_actfrcrange", "dof_damping", "dof_frictionloss",
                "geom_friction", "geom_solref", "geom_solimp",
            )
        }  # fmt: skip

    def become(self, w: World) -> None:
        """Set the model's dog, servos and surface to this world's."""
        m = self.model
        for k, v in self._plain.items():
            getattr(m, k)[:] = v
        m.body_mass[self.dog_bodies] *= w.mass
        m.body_inertia[self.dog_bodies] *= w.mass
        m.body_ipos[self.trunk] += w.com
        if w.payload:
            m.body_mass[self.payload] = w.payload
            m.body_inertia[self.payload] = w.payload * np.array([0.04**2, 0.06**2, 0.06**2]) / 3
        a, v = self.act, self.vadr
        m.actuator_gainprm[a, 0] *= w.kp
        m.actuator_biasprm[a, 1] *= w.kp
        m.actuator_forcerange[a] *= w.torque
        m.jnt_actfrcrange[self.jnt] *= w.torque
        m.dof_damping[v] *= w.drag
        m.dof_frictionloss[v] = w.stiction
        m.dof_frictionloss[self.wheel_dof] = w.wheel_hold
        m.geom_friction[self.wheels, 0] = w.friction
        ref, imp = plant.SOFT if w.soft else plant.FIRM
        m.geom_solref[self.wheels], m.geom_solimp[self.wheels] = ref, imp
        mujoco.mj_setConst(m, self.data)

    def stand(self, pose: np.ndarray, zero=0.0) -> None:
        """Standing in ``pose`` on the level surface, at rest."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[self.qadr] = pose
        d.qpos[self.rq : self.rq + 7] = (0, 0, 1, 1, 0, 0, 0)
        mujoco.mj_kinematics(m, d)
        lowest = min(d.geom_xpos[g][2] for g in self.wheels) - m.geom_size[self.wheels[0]][0]
        d.qpos[self.rq + 2] -= lowest - 0.0005
        d.ctrl[self.act] = np.asarray(pose) - zero
        mujoco.mj_forward(m, d)

    def reading(self, w: World, rng) -> Reading:
        d = self.data
        rot = d.xmat[self.base].reshape(3, 3)
        g = -rot[2]
        lean = w.tilt_bias + TILT_NOISE * rng.normal(size=2)
        g = g + np.cross([lean[0], lean[1], 0.0], g)
        # a free joint's angular velocity is already in the trunk's own frame. The real dog's IMU
        # may have its axes turned (10: the model's IMU site is back to front): that mapping
        # belongs in the code that reads the robot, so everything past it uses this frame.
        gyro = d.qvel[self.rv + 3 : self.rv + 6] + GYRO_NOISE * rng.normal(size=3)
        q = d.qpos[self.qadr] + w.zero + JOINT_NOISE * rng.normal(size=15)
        return Reading(d.time, g / np.linalg.norm(g), gyro, q)

    def lost(self) -> str:
        d, m = self.data, self.model
        if d.xmat[self.base][8] < LOST_TILT:
            return "tipped over"
        for a, b in d.contact.geom[: d.ncon]:
            dog = a if self.dog_bodies[m.geom_bodyid[a]] else b
            other = b if dog == a else a
            if dog not in self.wheels:
                return "body touched"
            if self.on_board and other == self.floor:
                return "left the board"
        return ""

    def run(self, controller, w: World, record: float = 0.0, after: float = 0.0) -> Attempt:
        """``record``: keep a pose every this many seconds. ``after``: keep simulating this long
        after it is lost (for films)."""
        m, d, dt = self.model, self.data, self.dt
        self.become(w)
        self.stand(controller.pose, w.zero)
        controller.reset()
        rng = np.random.default_rng(w.noise)
        every = round(controller.period / dt)
        own = controller.onboard  # runs inside the dog: no wire between it and the servos
        lag = 0 if own else w.sensor_lag
        delay = round((0.004 if own else w.command_lag) / dt)
        steps = round(SECONDS / dt)
        seen = deque(maxlen=lag + 1)
        pending = deque()
        if self.on_board:
            angles = np.stack(plant.board_angles(*tilt(w, np.arange(steps + 1) * dt).T), -1)
            board = [m.actuator(f"board/{n}").id for n in ("board_roll", "board_pitch")]
        poses, up, board_up, tau = [], [], [], []
        why, drift, end = "", 0.0, None
        zero = np.asarray(w.zero)
        for i in range(steps + round(after / dt)):
            if end is not None and i > end + round(after / dt) or i >= steps and end is None:
                break
            if i % every == 0:
                seen.append(self.reading(w, rng))
                target = np.clip(controller.act(seen[0]), self.lo, self.hi)
                pending.append((i + delay, target - zero))
            while pending and pending[0][0] <= i:
                d.ctrl[self.act] = pending.popleft()[1]
            if self.on_board:
                d.ctrl[board] = angles[min(i + 1, steps)]
            d.xfrc_applied[self.base] = 0
            push = None
            for at, jx, jy, z in w.shoves:
                if at <= i * dt < at + SHOVE_S:
                    f = np.array([jx, jy, 0.0]) / SHOVE_S
                    d.xfrc_applied[self.base, :3] = f
                    arm = d.xmat[self.base].reshape(3, 3) @ [-0.03, 0.0, z]
                    arm = arm + d.xpos[self.base] - d.xipos[self.base]
                    d.xfrc_applied[self.base, 3:] = np.cross(arm, f)
                    push = (jx, jy)
            mujoco.mj_step(m, d)
            if record and i % round(record / dt) == 0:
                poses.append((i * dt, d.qpos.copy(), push))
            if end is None and i % 5 == 0:
                up.append(d.xmat[self.base][8])
                board_up.append(np.prod(np.cos(d.qpos[:2])) if self.on_board else 1.0)
                tau.append(np.abs(d.actuator_force[self.act[:12]]).mean())
                drift = max(drift, float(np.hypot(*d.qpos[self.rq : self.rq + 2])))
                why = self.lost()
                if why:
                    end = i
                    if not after:
                        break
        rms = [float(np.degrees(np.sqrt(np.mean(np.arccos(np.clip(u, -1, 1)) ** 2))))
               for u in (up, board_up)]  # fmt: skip
        limit = m.actuator_forcerange[self.act[0], 1]
        return Attempt(not why, (steps if end is None else end) * dt, why, rms[0], rms[1], drift,
                       float(np.mean(tau) / limit), poses)  # fmt: skip
