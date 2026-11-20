"""Shared visuals for demo.py, explainer.py and how_it_works.py: a fine-grained replay of a
traced walk, and duck renders with overlays (IMU arrow, joint markers, contact forces, target
ghost). Works for both ducks: `fine_run("open")` (2 ms physics) or `fine_run("micro")` (5 ms).

Everything here is visual. Frames are re-rendered from recorded state, so overlays never
touch the physics.
"""

import trace
from dataclasses import dataclass, field

import common  # noqa: F401
from common import compose, render, theme

import mujoco
import numpy as np
from ducks import get_duck

# The Microduck meshes are CC BY-NC-SA 4.0: every Microduck render carries this line.
ATTRIBUTION = "Microduck © Pollen Robotics · meshes CC BY-NC-SA 4.0"
OPEN_DT = 0.002  # Open Duck's physics step (ducks/open_duck.py SIM_DT)
# The world-down arrow drawn at the Microduck's IMU. Not exactly -z: mjv_connector's frame
# for an arrow anti-parallel to its own z axis is degenerate and the arrow is not drawn.
# Its length: the shaft shows below the trunk, and the head stays clear of the feet in stance.
GRAVITY_ARROW = np.array([1e-4, 0.0, -0.13])

# The Microduck videos walk at 0.3 m/s: velstand does not step at the trace's 0.15 m/s from a
# standstill (experiments.py --duck micro: reference speed 0.0001 m/s at 0.15, 0.0985 at 0.3).
MICRO_VX = 0.3


@dataclass
class FineRun:
    """A walk, with state at every physics step as well as every control step."""

    model: mujoco.MjModel
    df: object  # pandas DataFrame, one row per control step (same columns as the trace)
    t: np.ndarray  # (n,) physics-step times
    qpos: np.ndarray  # (n, nq)
    qvel: np.ndarray  # (n, nv)
    ctrl: np.ndarray  # (n, nu) the joint position TARGET in force during that step
    k: np.ndarray  # (n,) index of the latest control step at or before t (-1 before the first)
    counter: np.ndarray  # (n,) the loop's physics-step counter
    duck: str = "open"
    dt: float = OPEN_DT
    # Microduck only (BAM actuators): data.ctrl is a motor torque, so it is kept apart from
    # the position target; plus per-step records the chapters read (see _fine_run_micro)
    torque: np.ndarray | None = None
    extra: dict = field(default_factory=dict)

    def at(self, t: float) -> int:
        """Physics-step index nearest to time t."""
        return int(np.clip(np.searchsorted(self.t, t), 0, len(self.t) - 1))


def fine_run(duck: str = "open", **kw) -> FineRun:
    """The walk the videos replay. Open Duck: the trace walk (trace.walk_command). Microduck:
    the same schedule at MICRO_VX (see _fine_run_micro for its options)."""
    if duck == "micro":
        return _fine_run_micro(**kw)
    from duck import Config, DuckSim, load_model, to_frame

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


def micro_command(t: float) -> np.ndarray:
    """trace.walk_command's schedule (stand 2 s, walk 10 s, turn 0.6 rad/s) at MICRO_VX."""
    c = trace.walk_command(t, 13)
    c[0] *= MICRO_VX / 0.15
    return c


def _fine_run_micro(mode: str = "reference", seconds: float = trace.SECONDS,
                    ort_threads: int = 1) -> FineRun:  # fmt: skip
    """MicroduckSim (infer_policy.py in "reference" mode) with every physics step recorded.

    Besides state: the BAM firmware target (ctrl), the motor torque it wrote (torque = data.ctrl),
    and in `extra`: the inputs and outputs of BAM's friction model per step (motor torque,
    external torque, joint speed -> frictionloss, damping), each foot's contact normal force,
    and in a backlash mode the backlash hinge angles. Only records; the sim is untouched."""
    from ducks import microduck as md

    model = md.load_model(themed=True, collisions=md.MODES[mode]["collisions"],
                          backlash=md.MODES[mode]["backlash"])  # fmt: skip
    sim = md.MicroduckSim(md.Config(mode=mode, command=micro_command, ort_threads=ort_threads),
                          model=model)  # fmt: skip
    bam = sim.bam_ctrl.model
    fric: list = []
    compute = bam.compute_frictions

    def record_frictions(motor, external, dq):
        out = compute(motor, external, dq)
        fric.append((np.array(motor, float), np.array(external, float), np.array(dq, float),
                     np.array(out[0], float), float(out[1])))  # fmt: skip
        return out

    bam.compute_frictions = record_frictions
    m = sim.model
    feet = [m.geom(n).id for n in md.FOOT_GEOMS]
    rows: dict = {k: [] for k in ("t", "qpos", "qvel", "ctrl", "torque", "k", "counter",
                                  "force", "backlash", "accel")}  # fmt: skip
    f6 = np.zeros(6)
    acc = m.sensor_adr[m.sensor("imu_accel").id]

    def grab(s) -> None:
        d = s.data
        rows["t"].append(d.time)
        rows["qpos"].append(d.qpos.copy())
        rows["qvel"].append(d.qvel.copy())
        rows["ctrl"].append(s.bam_ctrl.q_target.copy())
        rows["torque"].append(d.ctrl.copy())
        rows["k"].append(s.k - 1)
        rows["counter"].append(s.counter)
        tot = [0.0, 0.0]
        for c in range(d.ncon):
            g = {d.contact[c].geom1, d.contact[c].geom2}
            for side, fg in enumerate(feet):
                if fg in g:
                    mujoco.mj_contactForce(m, d, c, f6)
                    tot[side] += f6[0]
        rows["force"].append(tot)
        # the model's accelerometer (imu_accel), evaluated in this step's mj_forward, i.e. at
        # the state before it; the walking policy never reads it
        rows["accel"].append(d.sensordata[acc : acc + 3].copy())
        if s.bl_qpos is not None:
            rows["backlash"].append(d.qpos[s.bl_qpos].copy())

    records = sim.run(seconds, on_physics=grab)
    a = {k: np.array(v) for k, v in rows.items()}
    extra = {
        "mode": mode,
        "foot_force": a["force"],
        "accel": a["accel"],
        "fric_motor": np.array([f[0] for f in fric]),
        "fric_external": np.array([f[1] for f in fric]),
        "fric_dq": np.array([f[2] for f in fric]),
        "frictionloss": np.array([f[3] for f in fric]),
        "damping": np.array([f[4] for f in fric]),
        "bam": bam,
        "sim_model": m,
    }
    if len(a["backlash"]):
        extra["backlash"] = a["backlash"]
        extra["backlash_range"] = m.jnt_range[m.joint("passive_left_knee_backlash").id].copy()
    return FineRun(model, md.to_frame(records), a["t"], a["qpos"], a["qvel"], a["ctrl"], a["k"],
                   a["counter"], duck="micro", dt=md.SIM_DT, torque=a["torque"],
                   extra=extra)  # fmt: skip


def attribute(frame: np.ndarray, pos: str = "tr") -> np.ndarray:
    """The Microduck meshes' licence line (skills.py's, at a free corner)."""
    size = 13 if frame.shape[1] >= 560 else 11
    return compose.label(frame, ATTRIBUTION, pos=pos, size=size, color=theme.FG,
                         weight="regular", pill_alpha=0.7, margin=8)  # fmt: skip


@dataclass
class Overlay:
    imu: bool = False  # IMU site marker + measured acceleration (Microduck: gravity) arrow
    joints: bool = False  # a dot on each of the 14 actuated joints
    contacts: bool = False  # MuJoCo contact points
    forces: bool = False  # contact-force arrows
    ghost: bool = False  # translucent duck posed at the motor targets (ctrl)
    xray: bool = False  # make the duck itself translucent so markers inside show


def linear_track(run: FineRun, idx, z: float):
    """A camera target that glides along a straight-line fit of the trunk's x, y over the
    physics steps idx (no jitter, no lag): i -> (x, y, z)."""
    t = run.t[np.asarray(idx)]
    fx, fy = (np.polyfit(t, run.qpos[idx, c], 1) for c in (0, 1))
    return lambda i: (float(np.polyval(fx, run.t[i])), float(np.polyval(fy, run.t[i])), z)


class DuckRenderer:
    """Renders FineRun states with optional overlays. Microduck renders carry the meshes'
    attribution (top right) unless attribution=False (the caller then stamps it itself).
    track(i) -> lookat, if given, moves the camera target per frame (see linear_track)."""

    def __init__(self, run: FineRun, size, cam: dict, attribution: bool = True, track=None):
        self.run, self.m = run, run.model
        self.cam0, self.track = cam, track
        self.micro = run.duck == "micro"
        self.attribution = attribution and self.micro
        joints = get_duck(run.duck).joints
        self.d = mujoco.MjData(self.m)
        self.ghost = mujoco.MjData(self.m)
        self.opt = mujoco.MjvOption()
        self.r = render.Renderer(self.m, size, camera=render.free_camera(**cam),
                                 scene_option=self.opt)  # fmt: skip
        self.jnt_ids = [self.m.joint(j).id for j in joints]
        self.qadr = np.array([self.m.joint(j).qposadr[0] for j in joints])
        self.imu = self.m.site("imu").id
        names = {self.m.sensor(i).name for i in range(self.m.nsensor)}
        self.acc_adr = (self.m.sensor_adr[self.m.sensor("accelerometer").id]
                        if "accelerometer" in names else None)  # fmt: skip
        # contact visuals (scaled by the model's mean size, so set generously)
        # arrow length = map.force x force / meanmass: Microduck 0.002 x 3.3 N / 0.049 kg
        # = 0.13 m per sole contact in single stance, below the trunk
        self.m.vis.map.force = 0.006 if not self.micro else 0.002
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
        if cam is None and self.track is not None:
            cam = dict(self.cam0, lookat=self.track(i))
        d.qpos[:], d.qvel[:] = run.qpos[i], run.qvel[i]
        d.ctrl[:] = run.torque[i] if run.torque is not None else run.ctrl[i]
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
                    if self.micro:  # drawn after the opaque markers, so small ones inside show
                        gj.transparent = 1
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
                _sphere(scn, d.xanchor[jid], 0.011 if not self.micro else 0.007,
                        theme.rgba01(theme.ACCENT, 1.0))  # fmt: skip
        if ov.imu:
            p = d.site_xpos[self.imu]
            if self.acc_adr is not None:
                R = d.site_xmat[self.imu].reshape(3, 3)
                acc = R @ d.sensordata[self.acc_adr : self.acc_adr + 3]  # world frame
                _sphere(scn, p, 0.016, theme.rgba01(theme.ACCENT_2, 1.0))
                _arrow(scn, p, p + acc * 0.03, 0.012, theme.rgba01(theme.ACCENT, 1.0))
            else:  # what the Microduck's policy reads: the direction of gravity
                _sphere(scn, p, 0.009, theme.rgba01(theme.ACCENT_2, 1.0))
                _arrow(scn, p, p + GRAVITY_ARROW, 0.009, theme.rgba01(theme.ACCENT, 1.0))
        if extra is not None:
            extra(scn, d)
        img = self.r.render()
        return attribute(img) if self.attribution else img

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


def physics_steps_per_frame(fps: float, speed: float, dt: float = OPEN_DT) -> float:
    """How many physics steps (dt each) one video frame advances at a playback speed."""
    return speed / (fps * dt)
