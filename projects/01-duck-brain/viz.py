"""Shared visuals for demo.py and explainer.py: a fine-grained replay of the traced walk,
and duck renders with overlays (IMU arrow, joint markers, contact forces, target ghost).

Everything here is visual. Frames are re-rendered from recorded state, so overlays never
touch the physics.
"""

import trace
from dataclasses import dataclass

import common  # noqa: F401
from common import render, theme

import mujoco
import numpy as np
from duck import JOINTS, SIM_DT, Config, DuckSim, load_model, to_frame


@dataclass
class FineRun:
    """The trace walk, with state at every 2 ms physics step as well as every control step."""

    model: mujoco.MjModel
    df: object  # pandas DataFrame, one row per control step (same as data/<duck>/trace.parquet)
    t: np.ndarray  # (n,) physics-step times
    qpos: np.ndarray  # (n, nq)
    qvel: np.ndarray  # (n, nv)
    ctrl: np.ndarray  # (n, nu) the ctrl in force during that step
    k: np.ndarray  # (n,) index of the latest control step at or before t (-1 before the first)
    counter: np.ndarray  # (n,) the vendor loop's physics-step counter (t is offset by one step)

    def at(self, t: float) -> int:
        """Physics-step index nearest to time t."""
        return int(np.clip(np.searchsorted(self.t, t), 0, len(self.t) - 1))


def fine_run() -> FineRun:
    model = load_model(themed=True)
    sim = DuckSim(Config(command=trace.walk_command), model=model)
    t, qpos, qvel, ctrl, k, counter = [], [], [], [], [], []

    def grab(s: DuckSim) -> None:
        t.append(s.data.time)
        qpos.append(s.data.qpos.copy())
        qvel.append(s.data.qvel.copy())
        ctrl.append(s.data.ctrl.copy())
        k.append(s.k - 1)
        counter.append(s.counter)

    records = sim.run(trace.SECONDS, on_physics=grab)
    return FineRun(model, to_frame(records), np.array(t), np.array(qpos), np.array(qvel),
                   np.array(ctrl), np.array(k), np.array(counter))  # fmt: skip


@dataclass
class Overlay:
    imu: bool = False  # IMU site marker + measured acceleration arrow
    joints: bool = False  # a dot on each of the 14 actuated joints
    contacts: bool = False  # MuJoCo contact points
    forces: bool = False  # contact-force arrows
    ghost: bool = False  # translucent duck posed at the motor targets (ctrl)
    xray: bool = False  # make the duck itself translucent so markers inside show


class DuckRenderer:
    """Renders FineRun states with optional overlays."""

    def __init__(self, run: FineRun, size, cam: dict):
        self.run, self.m = run, run.model
        self.d = mujoco.MjData(self.m)
        self.ghost = mujoco.MjData(self.m)
        self.opt = mujoco.MjvOption()
        self.r = render.Renderer(self.m, size, camera=render.free_camera(**cam),
                                 scene_option=self.opt)  # fmt: skip
        self.jnt_ids = [self.m.joint(j).id for j in JOINTS]
        self.qadr = np.array([self.m.joint(j).qposadr[0] for j in JOINTS])
        self.imu = self.m.site("imu").id
        self.acc_adr = self.m.sensor_adr[self.m.sensor("accelerometer").id]
        # contact visuals (scaled by the model's mean size, so set generously)
        self.m.vis.map.force = 0.006
        self.m.vis.scale.contactwidth = 0.25
        self.m.vis.scale.contactheight = 0.05
        self.m.vis.scale.forcewidth = 0.05
        self.m.vis.rgba.contactpoint[:] = theme.rgba01(theme.ACCENT_2, 1.0)
        self.m.vis.rgba.contactforce[:] = theme.rgba01(theme.ACCENT, 1.0)

    def close(self) -> None:
        self.r.close()

    def frame(self, i: int, ov: Overlay | None = None, cam: dict | None = None,
              extra=None) -> np.ndarray:  # fmt: skip
        """Render physics step i. `extra(scn, d)` may append its own geoms after the
        overlays (d is the posed MjData)."""
        ov = ov or Overlay()
        run, m, d = self.run, self.m, self.d
        d.qpos[:], d.qvel[:], d.ctrl[:] = run.qpos[i], run.qvel[i], run.ctrl[i]
        mujoco.mj_forward(m, d)
        flags = mujoco.mjtVisFlag
        self.opt.flags[flags.mjVIS_CONTACTPOINT] = ov.contacts
        self.opt.flags[flags.mjVIS_CONTACTFORCE] = ov.forces
        self.r.update(d, camera=render.free_camera(**cam) if cam else None)
        scn = self.r.scene
        geom_t = mujoco.mjtObj.mjOBJ_GEOM
        if ov.xray:
            for j in range(scn.ngeom):
                gj = scn.geoms[j]
                if gj.objtype == geom_t and m.geom_bodyid[gj.objid] != 0:  # not the floor
                    gj.rgba[3] = 0.28
        if ov.ghost:
            g = self.ghost
            g.qpos[:] = d.qpos
            g.qpos[self.qadr] = run.ctrl[i]
            mujoco.mj_kinematics(m, g)
            actual = {scn.geoms[j].objid: np.array(scn.geoms[j].pos) for j in range(scn.ngeom)
                      if scn.geoms[j].objtype == geom_t}  # fmt: skip
            n0 = scn.ngeom
            mujoco.mjv_addGeoms(m, g, self.opt, mujoco.MjvPerturb(),
                                mujoco.mjtCatBit.mjCAT_DYNAMIC, scn)  # fmt: skip
            for j in range(n0, scn.ngeom):
                gj = scn.geoms[j]
                moved = np.linalg.norm(np.array(gj.pos) - actual.get(gj.objid, np.inf)) > 0.002
                gj.rgba[:] = theme.rgba01(theme.ACCENT, 0.45 if moved else 0.0)
                gj.matid = -1
        if ov.joints:
            for jid in self.jnt_ids:
                _sphere(scn, d.xanchor[jid], 0.011, theme.rgba01(theme.ACCENT, 1.0))
        if ov.imu:
            p = d.site_xpos[self.imu]
            R = d.site_xmat[self.imu].reshape(3, 3)
            acc = R @ d.sensordata[self.acc_adr : self.acc_adr + 3]  # world frame
            _sphere(scn, p, 0.016, theme.rgba01(theme.ACCENT_2, 1.0))
            _arrow(scn, p, p + acc * 0.03, 0.012, theme.rgba01(theme.ACCENT, 1.0))
        if extra is not None:
            extra(scn, d)
        return self.r.render()

    def project(self, pts) -> np.ndarray:
        """World points (n, 3) -> pixel coordinates (n, 2), x right and y down, for the
        camera of the last rendered frame. The scene holds a stereo pair (left and right
        eye); a mono render uses their average, so the projection does too."""
        scn = self.r.scene
        cam = mujoco.mjv_averageCamera(scn.camera[0], scn.camera[1])
        pos, fwd, up = (np.array(v, float) for v in (cam.pos, cam.forward, cam.up))
        right = np.cross(fwd, up)
        v = np.atleast_2d(np.asarray(pts, float)) - pos
        z = v @ fwd
        xn, yn = (v @ right) * cam.frustum_near / z, (v @ up) * cam.frustum_near / z
        h, w = self.r.size
        top, bottom = cam.frustum_top, cam.frustum_bottom
        half = cam.frustum_width or (top - bottom) / 2 * w / h  # 0 = fit to the aspect
        left = cam.frustum_center - half
        return np.stack([(xn - left) / (2 * half) * w, (top - yn) / (top - bottom) * h], 1)


def _add(scn) -> mujoco.MjvGeom:
    if scn.ngeom >= scn.maxgeom:
        raise RuntimeError("scene geom buffer full")
    g = scn.geoms[scn.ngeom]
    scn.ngeom += 1
    return g


def _sphere(scn, pos, r: float, rgba) -> None:
    size, rgba = np.array([r, r, r]), np.asarray(rgba, np.float32)
    mujoco.mjv_initGeom(_add(scn), mujoco.mjtGeom.mjGEOM_SPHERE, size, np.asarray(pos, float),
                        np.eye(3).ravel(), rgba)  # fmt: skip


def _arrow(scn, a, b, width: float, rgba) -> None:
    g = _add(scn)
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3),
                        np.eye(3).ravel(), np.asarray(rgba, np.float32))  # fmt: skip
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, width, np.asarray(a, float),
                         np.asarray(b, float))  # fmt: skip


def physics_steps_per_frame(fps: float, speed: float) -> float:
    """How many 2 ms physics steps one video frame advances at a playback speed."""
    return speed / (fps * SIM_DT)
