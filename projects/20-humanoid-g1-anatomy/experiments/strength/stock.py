"""Unitree's own published controllers for the 29-joint G1, run in MuJoCo.

unitree_rl_lab (Apache-2.0) ships the files its example loads onto the real robot: a walking policy
and two dances, each with its gains and the layout of its inputs. This follows that example
(deploy/robots/g1_29dof), with the simulator in place of the robot.
"""

from dataclasses import dataclass
from functools import cached_property

import common  # noqa: F401  (before mujoco)

import mujoco
import numpy as np
import yaml

from ..core import g1, vendor
from ..core.paths import VENDOR

POLICIES = VENDOR / "unitree_rl_lab/deploy/robots/g1_29dof/config/policy"
STEP_S = 0.02  # the policies run at 50 Hz
CSV_FPS = 60
# name: (folder, csv, start s, end s), the times from the example's config.yaml
DANCES = {
    "Dance 102": ("mimic/dance_102", "G1_Take_102.bvh_60hz.csv", 2.8, 24.0),
    "Gangnam Style": ("mimic/gangnam_style", "G1_gangnam_style_V01.bvh_60hz.csv", 5.2, 25.5),
}


@dataclass(frozen=True)
class Policy:
    folder: str

    @cached_property
    def config(self) -> dict:
        vendor.fetch("unitree_rl_lab")
        return yaml.safe_load((POLICIES / self.folder / "params/deploy.yaml").read_text())

    @cached_property
    def session(self):
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        path = POLICIES / self.folder / "exported/policy.onnx"
        return onnxruntime.InferenceSession(str(path), options, ["CPUExecutionProvider"])

    @cached_property
    def order(self) -> np.ndarray:
        """Motor number of each of the policy's joints: it was trained in another order."""
        return np.array(self.config["joint_ids_map"])

    @cached_property
    def home(self) -> np.ndarray:
        return np.array(self.config["default_joint_pos"])

    def gains(self) -> dict:
        return {"kp": self.config["stiffness"], "kd": self.config["damping"]}

    def act(self, obs: np.ndarray) -> np.ndarray:
        return self.session.run(None, {"obs": obs[None].astype(np.float32)})[0][0]

    def target(self, action: np.ndarray) -> np.ndarray:
        """29 target angles in the robot's motor order."""
        cfg = self.config["actions"]["JointPositionAction"]
        out = np.empty(29)
        out[self.order] = np.array(cfg["scale"]) * action + np.array(cfg["offset"])
        return out


class Motion:
    """One of the dances: pelvis pose and 29 angles, 60 times a second."""

    def __init__(self, folder: str, csv: str, start: float, end: float):
        vendor.fetch("unitree_rl_lab")
        rows = np.loadtxt(POLICIES / folder / "params" / csv, delimiter=",")
        self.root, self.joints = rows[:, :7][:, [0, 1, 2, 6, 3, 4, 5]], rows[:, 7:]
        speed = np.diff(self.joints, axis=0) * CSV_FPS
        self.speeds = np.vstack([speed, speed[-1:]])
        self.start, self.end = start, end

    def at(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(pelvis pose, angles, speeds) t seconds into the part that is danced."""
        f = min((self.start + t) * CSV_FPS, len(self.joints) - 1)
        a, part = int(f), f % 1
        b = min(a + 1, len(self.joints) - 1)
        root = (1 - part) * self.root[a] + part * self.root[b] * np.sign(
            self.root[a, 3:] @ self.root[b, 3:]
        )
        root[:3] = (1 - part) * self.root[a, :3] + part * self.root[b, :3]
        root[3:] /= np.linalg.norm(root[3:])
        return root, *((1 - part) * x[a] + part * x[b] for x in (self.joints, self.speeds))


def _matrix(quat) -> np.ndarray:
    out = np.empty(9)
    mujoco.mju_quat2Mat(out, quat)
    return out.reshape(3, 3)


def _chest(root_quat, joints) -> np.ndarray:
    """Orientation of the torso: the pelvis, then the waist's yaw, roll and pitch."""
    yaw, roll, pitch = joints[12:15]
    (cy, sy), (cr, sr), (cp, sp) = ((np.cos(a), np.sin(a)) for a in (yaw, roll, pitch))
    z = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    x = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    y = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    return _matrix(root_quat) @ z @ x @ y


def _heading(matrix) -> np.ndarray:
    angle = np.arctan2(matrix[1, 0], matrix[0, 0])
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class Walker:
    """The walking policy: five ticks of history, one block per kind of input, oldest first."""

    def __init__(self, command):
        self.policy = Policy("velocity/v0")
        self.command = np.asarray(command, float)
        self.start = np.empty(29)
        self.start[self.policy.order] = self.policy.home
        self.past: list[list[np.ndarray]] = []
        self.last = np.zeros(29)

    def target(self, data, t: float) -> np.ndarray:
        p = self.policy
        now = [
            0.2 * data.qvel[3:6],
            _matrix(data.qpos[3:7]).T @ [0, 0, -1],
            self.command * min(1.0, t / 1.0),  # eased in over a second
            data.qpos[7:][p.order] - p.home,
            0.05 * data.qvel[6:][p.order],
            self.last,
        ]
        self.past = [*(self.past or [now] * 4), now][-5:]
        self.last = p.act(np.concatenate([np.concatenate(term) for term in zip(*self.past)]))  # noqa: B905
        return p.target(self.last)


class Dancer:
    """A dance policy: it sees where the motion should be now, and where the robot is."""

    def __init__(self, name: str):
        folder, *clip = DANCES[name]
        self.policy, self.motion = Policy(folder), Motion(folder, *clip)
        self.last = np.zeros(29)
        self.turn = None
        _, self.start, _ = self.motion.at(0)
        self.seconds = self.motion.end - self.motion.start

    def target(self, data, t: float) -> np.ndarray:
        p = self.policy
        root, joints, speeds = self.motion.at(t)
        want, have = _chest(root[3:], joints), _chest(data.qpos[3:7], data.qpos[7:])
        if self.turn is None:  # the dance goes whichever way the robot faces at the start
            self.turn = _heading(have) @ _heading(want).T
        tilt = (self.turn @ want).T @ have
        obs = np.concatenate([
            joints[p.order], speeds[p.order], tilt.T[:, :2].ravel(), data.qvel[3:6],
            data.qpos[7:][p.order] - p.home, data.qvel[6:][p.order], self.last,
        ])  # fmt: skip
        self.last = p.act(obs)
        return p.target(self.last)


def fell(data) -> bool:
    """Unitree's example gives up at a lean of 1 rad; a pelvis below 0.4 m is also down."""
    up = _matrix(data.qpos[3:7])[2, 2]
    return bool(up < np.cos(1.0) or data.qpos[2] < 0.4)


def run(who, seconds: float, *, seed: int | None = None, after_fall_s: float = 0, **world) -> dict:
    """Let a controller drive the robot. Torque and speed are kept at every physics step.
    ``seed``: start with every joint up to 0.05 rad off. ``after_fall_s``: how long to go on
    once it has fallen. ``world``: see ``g1.load``."""
    model = g1.load(**who.policy.gains(), **world)
    data = mujoco.MjData(model)
    off = np.random.default_rng(seed).uniform(-0.05, 0.05, 29) if seed is not None else 0
    g1.place(model, data, who.start + off)
    steps = round(STEP_S / model.opt.timestep)
    torque, speed, states = [], [], []
    down = None  # the tick at which it fell
    for k in range(round(seconds / STEP_S)):
        data.ctrl[:] = who.target(data, k * STEP_S)
        states.append(np.r_[data.qpos, data.qvel])
        for _ in range(steps):
            velocity = data.qvel[6:].copy()
            mujoco.mj_step(model, data)
            torque.append(data.actuator_force.copy())
            speed.append(velocity)
        if down is None and fell(data):
            down = k
        if down is not None and k - down >= round(after_fall_s / STEP_S):
            break
    return {
        "torque": np.array(torque, np.float32),
        "speed": np.array(speed, np.float32),
        "states": np.array(states, np.float32),
        "dt": model.opt.timestep,
        "fell": down is not None,
        "fell_at": None if down is None else (down + 1) * STEP_S,
        "seconds": len(states) * STEP_S,
    }
