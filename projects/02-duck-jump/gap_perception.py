"""Sense -> estimate -> plan for the gap jump, on the CPU, without the gap policy.

Five parts, each usable alone (gap_trial.py wires them into a closed loop):

(a) `ToF`: the VL53L5CX on the head's `tof` site, with the geometry and noise model of the
    vendor's `mjlab_microduck/sim/tof.py` (8x8 zones over a 45 deg square FOV along the site's
    +x, row 0 = top, column 0 = the sensor's left; 4 m range; sigma = 3 mm + 20 mm * d / 4 m;
    millimetre truncation). Unlike tof.py, rays only see the scene geoms (group 0), never the
    robot. Added on top: per-zone dropouts (status STATUS_FAILED = no information, distinct
    from tof.py's STATUS_NO_TARGET = nothing within range) and an optional mounting error, a
    pitch/yaw offset of the real sensor that only the simulator knows about.

(b) `EdgeMap`: zone distances -> 3D points in the odometry frame, using the ESTIMATED pose
    (IMU roll/pitch + integrated gyro yaw, `ImuAttitude`; leg-kinematic position,
    `LegOdometry`; head kinematics from the measured joint encoders, `Kinematics`). No ground
    truth base pose is used anywhere in the estimator. The map is a 1-D evidence grid along
    the odometry x axis (the edges are assumed perpendicular to the initial heading):
      * a return on the platform plane (|z| < tol(range)) is evidence "platform here";
      * a return below it (z < -tol(range)) means the ray crossed z = 0 at x_c and kept
        going down to x_hit unobstructed, so [x_c, x_hit] is evidence "no platform".
    The near edge lies between the last platform bin and the first empty bin; the far
    platform starts at the first platform bin after the empty run. The bracket widths give
    the confidence. A far platform never seen leaves the width unknown, with a lower bound.

(c) Memory: the grid IS the memory. It lives in the odometry frame, so when the edge leaves
    the field of view the estimate d_hat = x_edge - toe_x keeps updating from odometry alone.
    Odometry = stance-foot anchoring on leg kinematics (the lower sole, picked kinematically:
    the robot has no foot switches) + IMU yaw. No sim base velocity is used.

(d) Look-down: `head_pitch_command` steers the head_pitch slot of the 13-D command (slot 4;
    the layout is twist 3, head (neck_pitch, head_pitch, head_yaw, head_roll) 4, body 6) so the
    sensor's boresight follows the near edge, from the MEASURED sensor pitch (feedback, not a
    calibration table). Neck pitch is left at 0: positive neck pitch tilted the sensor up.

(e) `Planner`: walk with the shipped walk policy (velstand.onnx via 01's scheduler, vx 0.3:
    from a standstill it does not step at lower commands, 01's README) and stop when
    d_hat <= d_target; settle; then check feasibility against a JSON table (width -> success
    rate) with a margin, and trigger the gap skill with (w_hat, d_hat) or refuse.

Frames: "world" = MuJoCo's; "odom" = the estimator's, fixed at the first update (origin at
the initial base position, x along the initial heading, z = 0 on the take-off platform plane,
because the stance sole is anchored there).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

# --- (a) the ToF sensor: tof.py's geometry and noise model --------------------------------------
ROWS = COLS = 8
ZONES = ROWS * COLS
FOV_DEG = 45.0
MAX_RANGE = 4.0
STATUS_VALID = 5  # tof.py
STATUS_NO_TARGET = 255  # tof.py: nothing within MAX_RANGE ("empty space")
STATUS_FAILED = 0  # ours: a dropout, the zone could not measure ("no information")
SIGMA_0, SIGMA_SLOPE = 0.003, 0.02  # tof.py: sigma = 0.003 + 0.02 * (d / MAX_RANGE)


def zone_directions() -> np.ndarray:
    """(64, 3) unit rays in the sensor frame (+x forward, +y left, +z up), tof.py's layout."""
    half = np.radians(FOV_DEG) / 2.0
    edges = np.linspace(-half, half, COLS + 1)
    centres = (edges[:-1] + edges[1:]) / 2.0
    out = np.zeros((ZONES, 3))
    for row in range(ROWS):
        el = -centres[row]
        for col in range(COLS):
            az = -centres[col]
            out[row * COLS + col] = [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]
    return out


def sigma(distance: np.ndarray | float) -> np.ndarray | float:
    """tof.py's range noise standard deviation (m) at a true distance (m)."""
    return SIGMA_0 + SIGMA_SLOPE * (np.asarray(distance) / MAX_RANGE)


def _rot(axis: str, a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


@dataclass
class ToFFrame:
    distance: np.ndarray  # (64,) measured range (m), NaN where status != STATUS_VALID
    status: np.ndarray  # (64,) uint8: STATUS_VALID / STATUS_NO_TARGET / STATUS_FAILED
    origin: np.ndarray  # (3,) ray origin, world (the site)
    directions: np.ndarray  # (64, 3) the rays actually cast, world (mounting error included)
    true_distance: np.ndarray  # (64,) noise-free hit distance (m), NaN = no hit in range
    geom: np.ndarray  # (64,) geom id hit, -1 none

    @property
    def valid(self) -> np.ndarray:
        return self.status == STATUS_VALID


class ToF:
    """8x8 ToF zones from the `tof` site, cast with mj_ray against the scene geoms only.

    noise:        tof.py's Gaussian range noise (and its clamp at 0 and mm truncation)
    dropout:      probability that a zone with a target reports STATUS_FAILED instead
    mount_pitch_deg / mount_yaw_deg: the real sensor's rotation relative to the nominal
                  mount (pitch > 0 = tilted down, yaw > 0 = turned left). Only the simulator
                  applies it; an estimator assumes the nominal mount.
    mount_error_deg: if set, pitch and yaw are drawn uniformly in +/- this from the seed
                  (the randomisation option); explicit pitch/yaw are added on top.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        site: str = "tof",
        *,
        seed: int = 0,
        noise: bool = True,
        dropout: float = 0.0,
        quantize_mm: bool = True,
        mount_pitch_deg: float = 0.0,
        mount_yaw_deg: float = 0.0,
        mount_error_deg: float | None = None,
        groups: tuple[int, ...] = (0,),
    ):
        self.model = model
        self.site = model.site(site).id
        self.rng = np.random.default_rng(seed)
        self.noise, self.dropout, self.quantize_mm = noise, float(dropout), quantize_mm
        if mount_error_deg:
            mount_pitch_deg += float(self.rng.uniform(-mount_error_deg, mount_error_deg))
            mount_yaw_deg += float(self.rng.uniform(-mount_error_deg, mount_error_deg))
        self.mount_pitch_deg, self.mount_yaw_deg = mount_pitch_deg, mount_yaw_deg
        self.nominal = zone_directions()
        r_mount = _rot("z", math.radians(mount_yaw_deg)) @ _rot("y", math.radians(mount_pitch_deg))
        self.actual = self.nominal @ r_mount.T  # sensor-frame rays of the mounted sensor
        self.geomgroup = np.zeros(6, dtype=np.uint8)
        self.geomgroup[list(groups)] = 1

    def frame(self, data: mujoco.MjData) -> ToFFrame:
        origin = data.site_xpos[self.site].copy()
        rot = data.site_xmat[self.site].reshape(3, 3)
        world = self.actual @ rot.T
        true = np.full(ZONES, np.nan)
        geom = np.full(ZONES, -1, dtype=np.int32)
        gid = np.zeros(1, dtype=np.int32)
        if np.isfinite(world).all() and np.linalg.norm(world) > 1e-9:  # tof.py's guard
            for z in range(ZONES):
                hit = mujoco.mj_ray(self.model, data, origin, np.ascontiguousarray(world[z]),
                                    self.geomgroup, 1, -1, gid)  # fmt: skip
                if 0 <= hit <= MAX_RANGE:
                    true[z], geom[z] = hit, gid[0]
        has = np.isfinite(true)
        meas = true.copy()
        if self.noise:
            meas[has] = np.maximum(0.0, true[has] + self.rng.normal(0.0, sigma(true[has])))
        if self.quantize_mm:
            meas[has] = np.floor(meas[has] * 1000.0) / 1000.0  # tof.py: int(measured * 1000)
        status = np.where(has, STATUS_VALID, STATUS_NO_TARGET).astype(np.uint8)
        if self.dropout > 0:
            drop = has & (self.rng.random(ZONES) < self.dropout)
            status[drop] = STATUS_FAILED
        meas[status != STATUS_VALID] = np.nan
        return ToFFrame(meas, status, origin, world, true, geom)


# --- (b, c) the estimated pose ----------------------------------------------------------------
class Kinematics:
    """A kinematics-only copy of the robot: base at the origin with identity orientation, the
    actuated joints set to the MEASURED encoder positions. Gives the tof site and the soles in
    the base (trunk_base) frame. Never reads the simulation's MjData."""

    def __init__(self, model: mujoco.MjModel, foot_geoms, sole_verts, joints_qpos, site="tof"):
        self.model = model
        self.data = mujoco.MjData(model)
        fj = model.joint("trunk_base_freejoint")
        self.base_q = int(fj.qposadr[0])
        self.data.qpos[self.base_q : self.base_q + 7] = 0, 0, 0, 1, 0, 0, 0
        self.qpos_idx = np.asarray(joints_qpos, dtype=int)
        self.site = model.site(site).id
        self.foot_geoms = list(foot_geoms)
        self.sole_verts = [np.asarray(v) for v in sole_verts]

    def update(self, q_encoders: np.ndarray) -> None:
        self.data.qpos[self.qpos_idx] = q_encoders
        mujoco.mj_kinematics(self.model, self.data)

    def tof_pose(self) -> tuple[np.ndarray, np.ndarray]:
        d = self.data
        return d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3).copy()

    def soles(self) -> list[np.ndarray]:
        d = self.data
        return [d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T
                for g, v in zip(self.foot_geoms, self.sole_verts, strict=True)]  # fmt: skip

    def foot_centres(self) -> list[np.ndarray]:
        return [self.data.geom_xpos[g].copy() for g in self.foot_geoms]


class ImuAttitude:
    """Base orientation from the IMU: roll and pitch from its gravity vector (projected gravity
    in the base frame, what the policy observes; 01's sim models it exactly), yaw by
    integrating the gyro (ZYX Euler rate), optionally with a constant bias (rad/s) and white
    noise, since a real gyro's yaw drifts."""

    def __init__(self, gyro_bias: float = 0.0, gyro_noise: float = 0.0, seed: int = 0):
        self.yaw = 0.0
        self.roll = self.pitch = 0.0
        self.bias, self.noise = gyro_bias, gyro_noise
        self.rng = np.random.default_rng(seed + 7919)

    def set_gravity(self, g_b: np.ndarray) -> None:
        g = np.asarray(g_b, dtype=float)
        g = g / max(np.linalg.norm(g), 1e-9)
        self.pitch = math.asin(float(np.clip(g[0], -1, 1)))
        self.roll = math.atan2(-g[1], -g[2])

    def integrate_gyro(self, omega_b: np.ndarray, dt: float) -> None:
        w = np.asarray(omega_b, dtype=float)
        wz_bias = self.bias + (self.rng.normal(0, self.noise) if self.noise else 0.0)
        r, p = self.roll, self.pitch
        rate = (math.sin(r) * w[1] + math.cos(r) * (w[2] + wz_bias)) / max(math.cos(p), 1e-3)
        self.yaw += rate * dt

    @property
    def R(self) -> np.ndarray:
        return _rot("z", self.yaw) @ _rot("y", self.pitch) @ _rot("x", self.roll)


class LegOdometry:
    """Base position in the odometry frame from leg kinematics, assuming the feet on the
    ground do not slip (stance-foot anchoring, done incrementally).

    Each step, each foot's contact patch (its sole vertices within `patch_m` of its lowest
    one, in the levelled base frame: kinematics + IMU attitude) is assumed fixed in the world
    if that foot is on the ground, so the base moved by minus the patch's displacement relative
    to the base. The feet are blended by a soft stance weight on their lowest-point heights
    (softmax of -h / `sigma_m`): no foot switches exist on the robot, so contact is picked
    kinematically. The patch is chosen at the previous step and evaluated at both steps, so a
    foot rolling onto its toe is anchored at the toe. z: the stance sole's lowest point is on
    the platform plane z = 0.

    `mode="switch"` is the plain alternative (hold the lower foot's geom centre fixed, switch
    with `switch_m` hysteresis); the old foot has already started to roll when the switch
    fires, so it loses a little at every step, which is why it is not the default. Neither
    sees foot slip: in the BAM sim the feet slide a little while loaded, so both under-count
    (gap_trial.py logs odom_err_x, the eval-only odometry x error, per trial)."""

    def __init__(self, kin: Kinematics, mode: str = "blend", sigma_m: float = 0.001,
                 patch_m: float = 0.001, switch_m: float = 0.003):  # fmt: skip
        self.kin, self.mode = kin, mode
        self.sigma_m, self.patch_m, self.switch_m = sigma_m, patch_m, switch_m
        self.p = np.zeros(3)
        self.travel = 0.0  # horizontal path length so far (m)
        self.switches = 0
        self.stance: int | None = None
        self.anchor = np.zeros(3)
        self._prev: list[np.ndarray] | None = None
        self.weights = np.array([0.5, 0.5])

    def _w(self, low) -> np.ndarray:
        a = -np.asarray(low) / self.sigma_m
        a = np.exp(a - a.max())
        return a / a.sum()

    def update(self, R: np.ndarray) -> np.ndarray:
        soles = [s @ R.T for s in self.kin.soles()]  # base-relative, levelled
        low = [float(s[:, 2].min()) for s in soles]
        if self.mode == "switch":
            p = self._update_switch(R, low)
        else:
            w = self._w(low)
            if self._prev is None:
                p = np.array([0.0, 0.0, 0.0])
            else:
                step = np.zeros(3)
                for i, (now, before) in enumerate(zip(soles, self._prev, strict=True)):
                    m = before[:, 2] <= before[:, 2].min() + self.patch_m
                    step -= self.weights[i] * (now[m].mean(0) - before[m].mean(0))
                p = self.p + step
            p[2] = -float(w @ low)
            self.weights = w
            self._prev = soles
        self.travel += float(np.linalg.norm((p - self.p)[:2]))
        self.p = p
        return p.copy()

    def _update_switch(self, R, low) -> np.ndarray:
        centres = [R @ c for c in self.kin.foot_centres()]
        if self.stance is None:
            self.stance = int(np.argmin(low))
            self.anchor = centres[self.stance].copy()
            self.anchor[2] = 0.0
        s = self.stance
        p = self.anchor - centres[s]
        p[2] = -low[s]
        if low[1 - s] < low[s] - self.switch_m:
            self.stance = 1 - s
            self.anchor = p + centres[1 - s]
            self.anchor[2] = 0.0
            self.switches += 1
        return p

    def toe_x(self, R: np.ndarray) -> float:
        """Odom x of the front of the feet."""
        return float(max((self.p + s @ R.T)[:, 0].max() for s in self.kin.soles()))


@dataclass
class PoseEstimate:
    R: np.ndarray  # base orientation, odom frame
    p: np.ndarray  # base position, odom frame
    toe_x: float
    tof_origin: np.ndarray  # odom
    tof_R: np.ndarray  # sensor frame -> odom
    tof_pitch_deg: float  # boresight angle below horizontal (estimated)


class StateEstimator:
    """IMU attitude + leg odometry + head kinematics: the robot's own idea of where its
    sensor is. Inputs per control step: projected gravity, joint encoders; per physics step:
    the gyro."""

    def __init__(self, model, foot_geoms, sole_verts, joints_qpos, *, gyro_bias=0.0,
                 gyro_noise=0.0, seed=0):  # fmt: skip
        self.kin = Kinematics(model, foot_geoms, sole_verts, joints_qpos)
        self.imu = ImuAttitude(gyro_bias, gyro_noise, seed)
        self.odo = LegOdometry(self.kin)
        self.pose: PoseEstimate | None = None

    def on_gyro(self, omega_b: np.ndarray, dt: float) -> None:
        self.imu.integrate_gyro(omega_b, dt)

    def update(self, gravity_b: np.ndarray, q_encoders: np.ndarray) -> PoseEstimate:
        self.imu.set_gravity(gravity_b)
        self.kin.update(q_encoders)
        R = self.imu.R
        p = self.odo.update(R)
        o_b, r_b = self.kin.tof_pose()
        tof_R = R @ r_b
        bore = tof_R[:, 0]
        self.pose = PoseEstimate(
            R=R, p=p, toe_x=self.odo.toe_x(R), tof_origin=p + R @ o_b, tof_R=tof_R,
            tof_pitch_deg=math.degrees(math.asin(float(np.clip(-bore[2], -1, 1)))),
        )  # fmt: skip
        return self.pose


# --- (b, c) the edge map --------------------------------------------------------------------
# |z| < tol = a platform-plane return, z < -tol = from below the plane (m). It grows with
# range, for the angular errors (head kinematics, IMU, mounting). No dead band: a narrow pit
# seen obliquely returns from its far wall only a few centimetres down.
TOL_0, TOL_PER_M = 0.02, 0.03


def plane_tol(r: np.ndarray) -> np.ndarray:
    return TOL_0 + TOL_PER_M * np.asarray(r)


NAN = float("nan")


@dataclass
class EdgeEstimate:
    seen: bool  # a near edge has been found
    d_hat: float  # toe -> near edge (m), NaN if not seen
    w_hat: float  # gap width (m), NaN unless the far platform was seen
    w_min: float  # lower bound on the width (m), NaN if no drop seen
    dz: float  # far platform top - near platform top (m), NaN if far not seen
    conf_d: float  # 0..1
    conf_w: float  # 0..1, 0 when the far platform has not been seen
    near_lo: float  # odom x brackets
    near_hi: float
    far_lo: float
    far_hi: float
    d_min: float  # lower bound on d when the edge is not seen yet (platform seen to here)
    d_safe: float = NAN  # near_lo - toe: the closest the edge can be (what stopping uses)
    w_src: str = ""  # "frames" (drift-free, from frames that saw both edges) | "map" | ""
    w_lo: float = NAN  # width bracket behind w_hat
    w_hi: float = NAN
    near_observed: bool = False  # platform evidence lies between the toe and the drop

    def as_dict(self) -> dict:
        return dict(self.__dict__)


class EdgeMap:
    """1-D evidence grid along odom x (see the module docstring), plus per-frame width
    brackets.

    Grid: evidence is clipped to +/- `clip`, so new observations overturn old ones within a
    few frames (odometry drift, a misclassified return). The near edge lies between the last
    platform bin before the first empty bin ahead of the toe and that empty bin (with
    `max_gap` set, only a platform run without holes wider than it counts; off by default,
    because at shallow head pitch one zone row covers several centimetres of floor).

    Width: a frame that sees the near platform, the drop and the far platform brackets the
    width on its own, [far_lo - near_hi, far_hi - near_lo] in that frame. Intersecting those
    brackets over frames (robustly: the 0.9 quantile of the lower bounds, the 0.1 quantile
    of the upper ones) needs no odometry, so it is preferred ("frames"; the estimate is the
    median of per-frame point estimates, inside that bracket); the grid's width
    ("map") mixes edges last seen from different places and carries odometry drift."""

    def __init__(self, x_min=-0.5, x_max=2.5, res=0.0025, clip=8.0, thr=1.0, max_gap=None,
                 conf_scale_d=0.02, conf_scale_w=0.03, corridor=0.12):  # fmt: skip
        self.x0, self.res = x_min, res
        self.n = int(round((x_max - x_min) / res))
        self.L = np.zeros(self.n)
        self.zsum = np.zeros(self.n)
        self.zcnt = np.zeros(self.n)
        self.clip, self.thr = clip, thr
        self.gap_bins = None if max_gap is None else max(1, int(round(max_gap / res)))
        self.conf_scale_d, self.conf_scale_w = conf_scale_d, conf_scale_w
        self.frames = 0
        self.w_lo, self.w_hi = -np.inf, np.inf  # intersected per-frame width bracket
        self.w_frames = 0
        self.w_conflicts = 0
        self.noise_k = 2.0
        self.w_quantile = 0.9
        self._lo: list[float] = []
        self._hi: list[float] = []
        self._pt: list[float] = []
        self.corridor = corridor

    def _bin(self, x):
        return np.clip(np.floor((np.asarray(x) - self.x0) / self.res).astype(int), 0, self.n - 1)

    def _x(self, i):  # left edge of bin i
        return self.x0 + i * self.res

    @staticmethod
    def points(frame_dist: np.ndarray, valid: np.ndarray, origin: np.ndarray,
               tof_R: np.ndarray, nominal: np.ndarray) -> np.ndarray:  # fmt: skip
        """Zone ranges -> (64, 3) odom points (NaN where invalid), nominal mount assumed."""
        dirs = nominal @ tof_R.T
        return origin + dirs * np.where(valid, frame_dist, np.nan)[:, None]

    def add(self, pts: np.ndarray, origin: np.ndarray) -> dict:
        """Fold one frame's odom points in. Returns its classification counts."""
        ok = np.isfinite(pts).all(axis=1)
        # only the corridor in front of the duck: a far, wide ray can pass beside the
        # take-off platform and drop to the floor there, which says nothing about the edge
        ok &= np.abs(np.nan_to_num(pts[:, 1]) - origin[1]) < self.corridor
        p = pts[ok]
        tol = plane_tol(np.linalg.norm(p - origin, axis=1))
        top = np.abs(p[:, 2]) < tol
        below = p[:, 2] <= -tol
        for x, z in zip(p[top, 0], p[top, 2], strict=True):
            i = self._bin(x)
            self.L[i] = min(self.L[i] + 1.0, self.clip)
            self.zsum[i] += z
            self.zcnt[i] += 1
        oz = origin[2]
        xcs, xhs = [], []
        for q in p[below]:
            if oz <= 0:
                continue
            s = oz / (oz - q[2])  # fraction along origin -> q where the ray crosses z = 0
            xc = origin[0] + s * (q[0] - origin[0])
            xcs.append(xc)
            xhs.append(q[0])
            a, b = self._bin(min(xc, q[0])), self._bin(max(xc, q[0]))
            self.L[a : b + 1] = np.maximum(self.L[a : b + 1] - 1.0, -self.clip)
        self.frames += 1
        out = {"n_top": int(top.sum()), "n_below": int(below.sum()), "n_valid": int(ok.sum()),
               "w_frame": False}  # fmt: skip
        if xcs:  # this frame's own width bracket, if it saw both platforms around the drop
            # A return's x carries its range noise (sigma(r) * |u_x|); taking the max / min
            # of noisy x's biases a bracket inward, so each bound is moved out by
            # `noise_k` of its point's x sd. x_c needs no margin: it is the ray's direction
            # only, not its range.
            r = np.linalg.norm(p - origin, axis=1)
            sx = sigma(r) * np.abs(p[:, 0] - origin[0]) / np.maximum(r, 1e-9)
            k = self.noise_k
            near_hi = min(xcs)
            xh = p[below, 0][: len(xhs)]
            far_lo = float(np.max(xh - k * sx[below][: len(xhs)]))
            tx, ts = p[top, 0], sx[top]
            near_m = tx < near_hi
            far_m = tx > max(xhs)
            if near_m.any() and far_m.any():
                lo = far_lo - near_hi
                hi = float(np.min(tx[far_m] + k * ts[far_m])) - float(
                    np.max(tx[near_m] - k * ts[near_m])
                )
                self._lo.append(lo)
                self._hi.append(hi)
                # point estimate: the far edge at the furthest drop return (a ray that hits
                # the far wall returns exactly there), the near edge mid-bracket
                self._pt.append(max(xhs) - 0.5 * (near_hi + float(np.max(tx[near_m]))))
                # robust intersection: a hard max / min over hundreds of noisy bounds lands
                # in the noise tails, so take the q / 1-q quantiles instead
                qlo = float(np.quantile(self._lo, self.w_quantile))
                qhi = float(np.quantile(self._hi, 1 - self.w_quantile))
                if qlo > qhi:
                    self.w_conflicts += 1
                    qlo = qhi = 0.5 * (qlo + qhi)
                self.w_lo, self.w_hi = qlo, qhi
                self.w_frames += 1
                out["w_frame"] = True
        return out

    def estimate(self, toe_x: float) -> EdgeEstimate:
        i0 = int(self._bin(toe_x))
        L = self.L
        pos_ahead = np.flatnonzero(L[i0:] >= self.thr) + i0
        neg_idx = np.flatnonzero(L[i0:] <= -self.thr) + i0
        if neg_idx.size == 0:
            d_min = (self._x(pos_ahead[-1] + 1) - toe_x) if pos_ahead.size else 0.0
            return EdgeEstimate(False, NAN, NAN, NAN, NAN, 0.0, 0.0, NAN, NAN, NAN, NAN, d_min)
        j = int(neg_idx[0])
        before = pos_ahead[pos_ahead < j]
        if before.size:
            end = before[-1]
            if self.gap_bins is not None:  # the contiguous run from the first platform bin
                breaks = np.flatnonzero(np.diff(before) > self.gap_bins)
                end = before[breaks[0]] if breaks.size else end
            near_lo = self._x(end + 1)
        else:
            near_lo = toe_x
        near_hi = self._x(j)
        x_near = 0.5 * (near_lo + near_hi)
        conf_d = math.exp(-max(near_hi - near_lo - 0.005, 0.0) / self.conf_scale_d)
        after = pos_ahead[pos_ahead > j]
        dz, w_hat, conf_w, w_src, w_lo, w_hi = NAN, NAN, 0.0, "", NAN, NAN
        near_bins = np.arange(i0, j)
        if after.size:
            k = int(after[0])
            run = neg_idx[neg_idx < k]
            far_lo, far_hi = self._x(run[-1] + 1), self._x(k)
            w_lo, w_hi = far_lo - near_hi, far_hi - near_lo
            w_src = "map"
            far_bins = np.arange(k, min(k + int(0.3 / self.res), self.n))
            dz = self._zmean(far_bins) - self._zmean(near_bins)
        else:
            far_lo, far_hi = self._x(neg_idx[-1] + 1), NAN
        w_min = far_lo - near_hi
        if self.w_frames:
            w_lo, w_hi, w_src = self.w_lo, self.w_hi, "frames"
        if w_src == "frames":  # median per-frame point estimate, kept inside the bracket
            w_hat = float(np.clip(np.median(self._pt), w_lo, w_hi))
        elif w_src:
            w_hat = 0.5 * (w_lo + w_hi)
        if w_src:
            w_min = w_lo
            conf_w = math.exp(-max(w_hi - w_lo - 0.01, 0.0) / self.conf_scale_w)
        return EdgeEstimate(True, x_near - toe_x, w_hat, w_min, dz, conf_d, conf_w,
                            near_lo, near_hi, far_lo, far_hi, near_lo - toe_x,
                            near_lo - toe_x, w_src, w_lo, w_hi, bool(before.size))  # fmt: skip

    def _zmean(self, bins) -> float:
        c = self.zcnt[bins].sum()
        return float(self.zsum[bins].sum() / c) if c > 0 else NAN


# --- (d) look-down ------------------------------------------------------------------------------
HEAD_PITCH_SLOT = 4  # command[3:7] = neck_pitch, head_pitch, head_yaw, head_roll
HEAD_CAP = 1.1  # infer_policy.py: training cap of neck/head_pitch commands (rad)


@dataclass
class LookDown:
    """Head-pitch command that puts the sensor boresight on the floor at
    min(near edge, toe + aim_ahead) (the edge, but never further out than the ground the duck
    is about to walk on: a narrow pit hides between zone rows at shallow angles), integrating
    the error of the MEASURED sensor pitch. `update(..., want_deg=)` overrides the aim (the
    planner's scan). Gains are per control step."""

    aim_ahead: float = 0.20  # m ahead of the toe
    lead_deg: float = 0.0  # aim this far beyond (above) the aim point
    gain: float = 0.05
    max_step: float = 0.02  # rad per control step (1 rad/s)
    lo: float = 0.0
    hi: float = HEAD_CAP
    cmd: float = 0.0

    def update(self, pose: PoseEstimate, edge: EdgeEstimate, want_deg: float | None = None):
        if want_deg is not None:
            want = want_deg
        else:
            x = pose.toe_x + self.aim_ahead
            if edge.seen:
                x = min(x, 0.5 * (edge.near_lo + edge.near_hi))
            dx = x - pose.tof_origin[0]
            want = math.degrees(math.atan2(pose.tof_origin[2], dx)) - self.lead_deg
        err = math.radians(want - pose.tof_pitch_deg)
        step = float(np.clip(self.gain * err, -self.max_step, self.max_step))
        self.cmd = float(np.clip(self.cmd + step, self.lo, self.hi))
        return self.cmd


# --- (e) planning ---------------------------------------------------------------------------------
@dataclass
class FeasibilityTable:
    widths: np.ndarray
    success: np.ndarray
    placeholder: bool
    source: str
    path: str

    @classmethod
    def load(cls, path: str | Path) -> FeasibilityTable:
        raw = json.loads(Path(path).read_text())
        w = np.asarray(raw["widths_m"], dtype=float)
        s = np.asarray(raw["success_rate"], dtype=float)
        if w.shape != s.shape or np.any(np.diff(w) < 0):
            raise ValueError(f"{path}: widths_m must be sorted and match success_rate")
        return cls(w, s, bool(raw.get("placeholder", False)), str(raw.get("source", "")),
                   str(path))  # fmt: skip

    def rate(self, w: float) -> float:
        """Success rate at width w (linear interpolation, clamped at the table's ends)."""
        return float(np.interp(w, self.widths, self.success))

    def max_width(self, min_success: float) -> float:
        """Widest tabulated width whose rate is >= min_success (NaN if none)."""
        ok = self.widths[self.success >= min_success]
        return float(ok.max()) if ok.size else NAN


@dataclass
class PlannerConfig:
    d_target: float = 0.025  # stop when d_hat <= d_target + stop_lead (m)
    stop_lead: float = 0.0  # coast after vx -> 0 (gap_trial.py --calibrate measures it)
    vx: float = 0.3
    start_s: float = 0.5  # stand before walking
    head_delay_s: float = 1.0  # walk this long with the head level before looking down
    settle_s: float = 1.0  # stand after stopping, still sensing, before the scan
    # scan: standing still (no odometry drift), sweep the boresight up to scan_deg below
    # horizontal and back over scan_s, so the far platform is seen from where the duck
    # stands; scan_s = 0 skips it
    scan_s: float = 2.0
    scan_deg: float = 25.0
    max_walk_s: float = 20.0
    margin: float = 0.02  # width margin added before the table look-up (m)
    min_success: float = 0.8
    min_conf_w: float = 0.3
    d_lo: float | None = None  # accept d_hat in [d_lo, d_hi] (default: gap_geometry D_RANGE)
    d_hi: float | None = None
    d_tol: float = 0.01  # how far outside D_RANGE a d_hat may be (clipped into it)
    # after a jump decision: head level (command 0), standing still, this long before the gap
    # skill is triggered. Tried at 1.0 s (5 cm, 6 seeds x v0/v1, gap v2 1.0 A iteration 1200):
    # it did not help (0/12 crossed with a confirmed hold vs 2/12 without), so 0 by default
    ready_s: float = 0.0


@dataclass
class Decision:
    jump: bool
    reason: str
    w_cmd: float = NAN
    d_cmd: float = NAN
    rate: float = NAN

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def decide(est: EdgeEstimate, table: FeasibilityTable, cfg: PlannerConfig,
           d_range: tuple[float, float]) -> Decision:  # fmt: skip
    """Jump with (w_hat, d_hat), or refuse with a reason."""
    lo = cfg.d_lo if cfg.d_lo is not None else d_range[0]
    hi = cfg.d_hi if cfg.d_hi is not None else d_range[1]
    if not est.seen:
        return Decision(False, "no_edge")
    if not np.isfinite(est.w_hat):
        wmax = table.max_width(cfg.min_success)
        if np.isfinite(est.w_min) and (not np.isfinite(wmax) or est.w_min + cfg.margin > wmax):
            return Decision(False, "too_wide_lower_bound", rate=table.rate(est.w_min + cfg.margin))
        return Decision(False, "width_unknown")
    rate = table.rate(est.w_hat + cfg.margin)
    if est.conf_w < cfg.min_conf_w:
        return Decision(False, "width_low_confidence", rate=rate)
    if rate < cfg.min_success:
        return Decision(False, "infeasible", rate=rate)
    if not (lo - cfg.d_tol <= est.d_hat <= hi + cfg.d_tol):
        return Decision(False, "d_out_of_range", rate=rate)
    return Decision(True, "feasible", w_cmd=float(est.w_hat),
                    d_cmd=float(np.clip(est.d_hat, lo, hi)), rate=rate)  # fmt: skip


def gap_command(w: float, d: float) -> np.ndarray:
    """The gap skill's 13-D command, as Rfs-JumpGap trains it (gap_geometry.py): [w, d] *
    CMD_SCALE in the command slots behind actor obs CMD_WIDTH_SLOT / CMD_DIST_SLOT (the
    head_command term: neck_pitch and head_pitch), everything else zero. The one place to
    change if the task's encoding changes."""
    import gap_geometry as gg

    base = 48  # actor obs index of command[0]: gyro 3 + gravity 3 + 3 x 14 joints/actions
    c = np.zeros(13, dtype=np.float32)
    c[gg.CMD_WIDTH_SLOT - base] = w * gg.CMD_SCALE
    c[gg.CMD_DIST_SLOT - base] = d * gg.CMD_SCALE
    return c


@dataclass
class Planner:
    """The approach state machine: start -> approach -> settle -> scan -> decided (-> ready
    after cfg.ready_s with the head level, on a jump decision; `ready(t)`).

    `step(t, est)` returns the 13-D joystick command for this control step. The head pitch
    comes from LookDown; the twist is vx while approaching, 0 otherwise."""

    cfg: PlannerConfig
    table: FeasibilityTable
    d_range: tuple[float, float]
    look: LookDown = field(default_factory=LookDown)
    state: str = "start"
    t_state: float = 0.0
    decision: Decision | None = None
    stop_reason: str = ""
    _scan_from: float = 45.0

    def _go(self, state: str, t: float) -> None:
        self.state, self.t_state = state, t

    def ready(self, t: float) -> bool:
        """A jump was decided and the ready hold (head level, standing) is over."""
        return (
            self.state == "decided" and self.decision is not None and self.decision.jump
            and t - self.t_state >= self.cfg.ready_s
        )  # fmt: skip

    def step(self, t: float, pose: PoseEstimate, est: EdgeEstimate) -> np.ndarray:
        c = np.zeros(13)
        cfg = self.cfg
        if self.state == "start" and t >= cfg.start_s:
            self._go("approach", t)
        if self.state == "approach":
            # stop on the closest the edge can be, once the floor up to the drop has been
            # seen; with unobserved floor in front, only a drop already within the target
            # stops the walk (the look-down fills that floor in as the duck walks)
            near = est.d_safe if est.near_observed else est.near_hi - pose.toe_x
            if est.seen and near <= cfg.d_target + cfg.stop_lead:
                self.stop_reason = "target"
                self._go("settle", t)
            elif t - self.t_state > cfg.max_walk_s:
                self.stop_reason = "timeout"
                self._go("settle", t)
            else:
                c[0] = cfg.vx
        if self.state == "settle" and t - self.t_state >= cfg.settle_s:
            self._go("scan" if cfg.scan_s > 0 else "decided", t)
            self._scan_from = pose.tof_pitch_deg
        if self.state == "scan" and t - self.t_state >= cfg.scan_s:
            self._go("decided", t)
        if self.state == "decided" and self.decision is None:
            self.decision = decide(est, self.table, cfg, self.d_range)
        # the head only looks down once the gait is going: with the head already pitched
        # down, the walk did not start from a standstill (gap_trial.py --calibrate)
        want = None
        if self.state == "scan":  # up to scan_deg over the first 60 %, then back
            u = (t - self.t_state) / cfg.scan_s
            a = min(u / 0.6, 1.0) if u < 0.6 else max(0.0, 1.0 - (u - 0.6) / 0.4)
            want = (1 - a) * self._scan_from + a * cfg.scan_deg
        jumping = self.state == "decided" and self.decision is not None and self.decision.jump
        if jumping:
            c[HEAD_PITCH_SLOT] = 0.0  # head level for the gap skill (see PlannerConfig.ready_s)
        elif self.state != "start" and (
            self.state != "approach" or t - self.t_state >= cfg.head_delay_s
        ):
            c[HEAD_PITCH_SLOT] = self.look.update(pose, est, want_deg=want)
        return c
