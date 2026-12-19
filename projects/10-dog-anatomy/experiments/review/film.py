"""The shots: one joint at a time, and the get-ups. demo.py puts them together."""

import common  # noqa: F401  (before mujoco)
from common import compose, render, theme

import mujoco
import numpy as np

from ..core import dog
from ..rollover import motion

FPS = 30

# (joint, what it is called on screen); the leg nearest the camera stands for all four
TOUR = (
    ("fr_hip_joint", "hip"),
    ("fr_thigh_joint", "thigh"),
    ("fr_calf_joint", "calf"),
    ("fr_wheel_joint", "wheel"),
    ("arm_yaw_joint", "arm turn"),
    ("arm_thigh_joint", "arm shoulder"),
    ("arm_calf_joint", "arm elbow"),
)


def no_sites() -> mujoco.MjvOption:
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 0
    return opt


def visual_geoms(model, body: int) -> list[int]:
    """The body's visible geoms and those of everything fixed to it without a joint."""
    bodies = [body] + [
        b for b in range(body + 1, model.nbody)
        if model.body_parentid[b] == body and model.body_jntnum[b] == 0
    ]  # fmt: skip
    return [g for g in range(model.ngeom)
            if model.geom_bodyid[g] in bodies and model.geom_group[g] == 2]  # fmt: skip


def tour(size, seconds_each: float = 2.2, fps: int = FPS) -> list[np.ndarray]:
    """Every kind of joint swept over the range it has in the model, its own part lit."""
    model = dog.load(themed=True, floor=False)
    data = mujoco.MjData(model)
    camera = render.free_camera((0.01, 0.0, 0.325), 0.50, 125, -14)
    base, frames, n = model.geom_rgba.copy(), [], round(seconds_each * fps)
    with render.Renderer(model, size, camera, no_sites()) as r:
        for joint, title in TOUR:
            j = model.joint(joint)
            wheel = joint in dog.WHEEL_JOINTS
            servo = (
                dog.WHEEL_IDS[dog.WHEEL_JOINTS.index(joint)] if wheel else dog.BY_JOINT[joint].id
            )
            model.geom_rgba[:] = base
            model.geom_rgba[visual_geoms(model, j.bodyid[0])] = theme.rgba01(theme.ACCENT)
            rest = dog.STAND.get(joint, 0.0)
            lo, hi = (0.0, 2 * np.pi) if wheel else j.range
            for i in range(n):
                dog.set_pose(model, data, dog.STAND, height=0.32)
                u = i / n
                if wheel:
                    q = hi * u
                else:  # rest -> low -> high -> rest
                    q = np.interp(u, (0, 0.25, 0.75, 1), (rest, lo, hi, rest))
                data.joint(joint).qpos[0] = q
                mujoco.mj_forward(model, data)
                f = r.render(data)
                f = compose.label(f, f"servo {servo}  {title}", "tl", caps=True)
                span = "spins freely" if wheel else (
                    f"{np.degrees(q):+6.1f} deg   "
                    f"range {np.degrees(lo):.0f} to {np.degrees(hi):.0f}"
                )  # fmt: skip
                frames.append(compose.label(f, span, "bl", mono=True, color=theme.MUTED))
    return frames


def get_up(start: str, x, torque: float, size, fps: int = FPS, lead: float = 0.6,
           camera=None, title: str | None = None) -> list[np.ndarray]:  # fmt: skip
    """One motion, replayed from the recorded poses. ``lead``: seconds lying still first."""
    arena = motion.Arena()
    run = arena.run(start, np.asarray(x), motion.World(torque=torque))
    poses = run.poses
    model = dog.load(themed=True)
    data = mujoco.MjData(model)
    if camera is None:  # fixed, aimed at the middle of the path and far enough back to hold it
        lo, hi = poses[:, :2].min(0), poses[:, :2].max(0)
        camera = render.free_camera(
            (*(lo + hi) / 2, 0.085), 0.52 + 0.8 * np.ptp([lo, hi], 0).max(), 130, -16
        )
    dt = motion.POSE_S
    steps = np.arange(0, (len(poses) - 1) * dt, 1 / fps)
    frames = []
    with render.Renderer(model, size, camera, no_sites()) as r:
        for t in np.r_[np.zeros(round(lead * fps)), steps]:
            data.qpos[:] = poses[min(round(t / dt), len(poses) - 1)]
            mujoco.mj_forward(model, data)
            f = r.render(data)
            if title:
                f = compose.label(f, title, "tl", caps=True)
            tilt = np.degrees(np.arccos(np.clip(dog.up(data), -1, 1)))
            frames.append(
                compose.label(
                    f, f"{t:4.1f} s   tilt {tilt:3.0f} deg", "bl", mono=True, color=theme.MUTED
                )  # fmt: skip
            )
    return frames
