"""Part 4 step 0 (CPU, no training): how the duck lands at 25 cm, whether Pollen's roulade.onnx
still rolls on 03's robot, and whether it recovers the duck when chained after the leap.

Gate (data/STATE.md, Part 4, fixed before any run), measured here once (score) and used by
every mode. Per physics step (5 ms), replayed from the recorded qpos on the trial's scene:
  rotation  the trunk's world-frame angular velocity about +y (the lateral axis of the leap,
            +x forward; forward pitch = nose down = positive), from the rotation between
            consecutive states, integrated from the accumulation start (the take-off = the last
            run-up contact before the first far touch; a standing roll: the roll start) ONLY
            while some robot geom touches a box (run-up, landing or pit floor: Pollen's support
            gate). rot = the max of that running sum (Pollen's frontier), degrees. A roll needs
            rot >= ROLL_DEG. Also stored, not gated: rot_ungated (no support gate, from the same
            start: includes the rotation in flight), rot_seeded (the signed pitch at the first
            far touch + the gated sum from it: Pollen's mid-roll seeding), rot_pollen (Pollen's
            own accumulator, mdp._update_roulade_accum: BODY-frame omega_y, support gate AND
            the sagittal flatness smoothstep on |lateral axis z|) and Pollen's head latch.
            Deviations from Pollen: world-frame axis (the task's wording; body-frame kept as
            rot_pollen), per physics step not per control step, contacts against the gap
            scene's boxes (Pollen: the terrain).
  head_top  a jaw_soft geom (Pollen's head body) touches a box TOP (contact z >= -chain.TOP_TOL,
            run-up or landing box) between the accumulation start and the step rot first
            reaches ROLL_DEG (the end of the trial if never). Pollen's stricter latch (jaw
            contact while its accumulator is in [20, 170] deg AND the head-top axis points down)
            is stored as latch_pollen, not gated.
  upright   a 1 s run of states with trunk tilt < UPRIGHT_TILT and trunk root z >= 0.9 x the
            stand height (mode stand: Pollen's velstand.onnx at zero command, as-trained, the
            mean over the last 1 s of 3 s; POST_WALK says why not chain's walk), starting at
            or after the first far touch AND after rot reached ROLL_DEG, the run's start
            within UPRIGHT_WITHIN_S of the first far touch (up_start_s; up_end_in4 says
            whether it also ends within it). upright_any: the same without the roll.
  walkon    the walk-on phase (chain post phase "walkon": the walk at vx 0.3 for 3 s), begun
            after the upright run's start, runs complete, moves the trunk root >= WALK_M in +x
            and the tilt never exceeds WALK_MAX_TILT over it.
  recovered rot >= ROLL_DEG and head_top and upright and walkon. upright_no_roll: upright_any
            without the roll (informative, never a recovery).

Modes (outputs under data/landroll/step0/, gitignored; JSONL caches append and skip rows done):
  stand      0.2: the stand height (the walk at zero for 3 s; chain's walk BASELINE_ONNX and
             Pollen's velstand.onnx), a walk-on control from standing (1 s stand, 3 s at vx 0.3),
             and roulade.onnx from standing (1 s stand, roll W s, stand 1 s, walk on 3 s) at
             1.75 A on chain's robot (backlash, BAM), both settings, W 2 and 3 s, seeds 0-4.
  touchdown  0.1 + arm A: landing_rank.json's 25 cm jumped-and-stayed rows (E3, E4) re-run as
             their report trials (landing_rank.measure's trial), reproduction checked against
             the row; the signed touchdown state; the gate on arm A (the leap keeps running).
  probe      0.3: arms B (velstand.onnx at zero from the trigger) and C (roulade then
             velstand.onnx),
             triggers apex / touch-0.1 / touch / touch+0.1 (the touch's control step from the
             arm A row: chain.Trial post_trigger "step"), windows 2 and 3 s.
  summary    the tables (stdout + summary.json).

  uv run --no-sync python -m experiments.landing.landing_roll stand [--procs 12]
  uv run --no-sync python -m experiments.landing.landing_roll touchdown [--procs 12]
  uv run --no-sync python -m experiments.landing.landing_roll probe [--keys e3 e4] [--procs 12]
  uv run --no-sync python -m experiments.landing.landing_roll summary
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import common  # noqa: F401  (MUJOCO_GL before mujoco)

import numpy as np

from ..core import chain
from ..core.paths import HERE
from ..leap import leap_research as L

OUT = HERE / "data/landroll/step0"
RANK = HERE / "data/package/landing_rank.json"
POLICIES = HERE.parent / "01-duck-brain/vendor/microduck-policies"
VELSTAND_POLLEN = str(POLICIES / "velstand.onnx")
# The post phases' stand / walk-on policy: Pollen's velstand.onnx, not chain's walk
# (BASELINE_ONNX, 01's VelStand retrain). Mode stand's walk-on control (data/landroll/step0/
# stand_height.json, 1.75 A, 3 s at vx 0.3 from standing): chain's walk covers 0.27-0.30 m
# as trained (0 of 5 reach WALK_M) and 0.007 m in the reference setting; velstand.onnx
# 0.37-0.39 m as trained (5 of 5). With chain's walk the walk-on criterion is out of reach.
POST_WALK = "pollen"
WIDTH = 0.25
SIM_DT = 0.005
DECIM = 4  # physics steps per control step (50 Hz control, 200 Hz physics)

# --- the gate (data/STATE.md Part 4) --------------------------------------------------------
ROLL_DEG = 270.0
UPRIGHT_TILT = 20.0
UPRIGHT_Z_FRAC = 0.9
UPRIGHT_WITHIN_S = 4.0
UPRIGHT_HOLD_S = 1.0
WALK_M = 0.3
WALK_S = 3.0
WALK_MAX_TILT = 45.0
# --- Pollen's roulade definitions (vendor mdp.py, roulade section) ---------------------------
HEAD_TOP_AXIS = np.array([0.882, 0.0, 0.471])  # in jaw_soft's frame
HEAD_TOP_DOWN_MIN = 0.3
HEAD_LATCH_DEG = (20.0, 170.0)
FLAT_FULL, FLAT_ZERO = 0.5, 0.866

# --- the probe ---------------------------------------------------------------------------------
TRIGGERS = ("apex", "touch-0.1", "touch", "touch+0.1")
TRIG_STEPS = {"touch-0.1": -5, "touch": 0, "touch+0.1": 5}  # control steps (20 ms)
WINDOWS = (2.0, 3.0)
ARMS = {"B": "stand", "C": "roulade"}
SERIES_PRE_S, SERIES_POST_S = 0.2, 0.5  # 0.1's time series around the first far touch
STAND_SEEDS = tuple(range(5))


# --- measurement -------------------------------------------------------------------------------
def extract(qpos: np.ndarray, scene) -> dict:
    """Per recorded state (qpos[i] = the state after physics step i + 1): trunk rotation matrix,
    world angular velocity (forward difference to the next state), whole-robot COM, trunk root
    position, contact flags (supported = any robot geom on a box; on the run-up; on the landing
    box / pit floor; jaw_soft on a box top / any box) and the head-top axis z; plus the first
    far-box contact (landing_rank.landing's test: index, kind, body, x past the far edge) and
    the take-off index (the last run-up contact before it)."""
    import mujoco

    m = scene.model
    d = mujoco.MjData(m)
    box = {scene.takeoff_geom: "takeoff", scene.landing_geom: "landing", scene.floor_geom: "pit"}
    robot = m.geom_bodyid != 0
    trunk, jaw = m.body("trunk_base").id, m.body("jaw_soft").id
    bq = int(m.joint("trunk_base_freejoint").qposadr[0])
    n = len(qpos)
    R = np.empty((n, 3, 3))
    com, base = np.empty((n, 3)), np.empty((n, 3))
    head_z = np.empty(n)
    flags = {k: np.zeros(n, bool) for k in ("sup", "to", "far", "jaw_top", "jaw_any")}
    fi, first = None, None
    for i, q in enumerate(qpos):
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        R[i] = d.xmat[trunk].reshape(3, 3)
        head_z[i] = (d.xmat[jaw].reshape(3, 3) @ HEAD_TOP_AXIS)[2]
        com[i] = d.subtree_com[trunk]
        base[i] = q[bq : bq + 3]
        for k in range(d.ncon):
            con = d.contact[k]
            for a, b in ((con.geom1, con.geom2), (con.geom2, con.geom1)):
                if a not in box or not robot[b]:
                    continue
                kind = box[a]
                top = con.pos[2] >= -chain.TOP_TOL
                flags["sup"][i] = True
                if kind == "takeoff":
                    flags["to"][i] = True
                else:
                    flags["far"][i] = True
                    if fi is None:
                        fk = "pit" if kind == "pit" else ("top" if top else "face")
                        fi = i
                        first = (fk, m.body(m.geom_bodyid[b]).name,
                                 float(con.pos[0]) - scene.far_x)  # fmt: skip
                if m.geom_bodyid[b] == jaw:
                    flags["jaw_any"][i] = True
                    if top and kind != "pit":
                        flags["jaw_top"][i] = True
    w = np.zeros((n, 3))
    if n > 1:
        rel = R[1:] @ np.transpose(R[:-1], (0, 2, 1))  # exp([omega] dt), world frame
        v = 0.5 * np.stack([rel[:, 2, 1] - rel[:, 1, 2], rel[:, 0, 2] - rel[:, 2, 0],
                            rel[:, 1, 0] - rel[:, 0, 1]], -1)  # fmt: skip
        s = np.linalg.norm(v, axis=1)
        c = (np.trace(rel, axis1=1, axis2=2) - 1.0) / 2.0
        th = np.arctan2(s, c)
        f = np.where(s > 1e-12, th / np.maximum(s, 1e-12), 1.0)
        w[:-1] = v * f[:, None] / SIM_DT
    wb = np.einsum("nji,nj->ni", R, w)  # body frame
    i_to = None
    if fi is not None:
        prior = np.nonzero(flags["to"][:fi])[0]
        i_to = int(prior[-1]) if len(prior) else None
    return dict(R=R, w=w, wb=wb, com=com, base=base, head_z=head_z, fi=fi, first=first,
                i_to=i_to, **flags)  # fmt: skip


def signed(R: np.ndarray) -> dict:
    """Signed tilt from the trunk up axis u (world): pitch = atan2(u_x, u_z) (forward lean,
    nose down = +), roll = asin(-u_y) (lean to the right, -y, = +); tilt = acos(u_z); yaw =
    the heading of the trunk x axis (left = +). Degrees."""
    u = R[..., :, 2]
    x = R[..., :, 0]
    return dict(pitch=np.degrees(np.arctan2(u[..., 0], u[..., 2])),
                roll=np.degrees(np.arcsin(np.clip(-u[..., 1], -1, 1))),
                tilt=np.degrees(np.arccos(np.clip(u[..., 2], -1, 1))),
                yaw=np.degrees(np.arctan2(x[..., 1], x[..., 0])))  # fmt: skip


def _smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def score(a: dict, i0: int, ref: int, stand_z: float, walk: tuple[int, int] | None = None,
          dt: float = SIM_DT, *, axis: str = "world") -> dict:  # fmt: skip
    """The gate on extracted arrays (extract(), or synthetic ones with keys w, wb, sup, jaw_top,
    jaw_any, head_z, R, base): accumulation from index i0, the 4 s upright window from index ref
    (the first far touch; a standing roll: the roll start), walk = (first, last) state index of
    the walk-on phase (None: no walk-on, walkon False). Pure (no sim).

    axis "world" (default, step 0's gate): roll = the world-axis gated sum `rot` >= ROLL_DEG,
    head_top = jaw_soft on a box top before it. axis "pollen" (the owner's choice after step 0:
    the duck's own frame, Pollen's way): roll = `rot_pollen` >= ROLL_DEG (body-frame omega_y,
    support gate, sagittal flatness smoothstep: mdp._update_roulade_accum), head_top =
    `latch_pollen` (Pollen's head latch); the 270-deg index that orders upright and walk-on is
    then rot_pollen's. Every other field is computed the same way under both."""
    if axis not in ("world", "pollen"):
        raise ValueError(f"axis {axis!r}: 'world' or 'pollen'")
    n = len(a["sup"])
    sg = signed(a["R"])
    tilt, z, x = sg["tilt"], a["base"][:, 2], a["base"][:, 0]
    sup = a["sup"][i0:].astype(float)
    wy = a["w"][i0:, 1] * dt
    g = np.cumsum(wy * sup)
    lat = np.abs(a["R"][i0:, 2, 1])  # world z of the trunk's lateral (y) axis
    flat = _smooth((FLAT_ZERO - lat) / (FLAT_ZERO - FLAT_FULL))
    pol = np.cumsum(a["wb"][i0:, 1] * dt * sup * flat)
    deg = math.degrees
    out = dict(rot=deg(max(0.0, float(g.max()))) if len(g) else 0.0,
               rot_ungated=deg(max(0.0, float(np.cumsum(wy).max()))) if len(g) else 0.0,
               rot_pollen=deg(max(0.0, float(pol.max()))) if len(g) else 0.0)  # fmt: skip
    gref = np.cumsum(a["w"][ref:, 1] * dt * a["sup"][ref:])
    out["rot_seeded"] = float(sg["pitch"][ref]) + (deg(max(0.0, float(gref.max())))
                                                   if len(gref) else 0.0)  # fmt: skip
    hit = np.nonzero((g if axis == "world" else pol) >= math.radians(ROLL_DEG))[0]
    i270 = i0 + int(hit[0]) if len(hit) else None
    out["roll"] = i270 is not None
    out["t_roll_s"] = (i270 - ref) * dt if i270 is not None else None
    end = i270 if i270 is not None else n - 1
    out["head_top"] = bool(a["jaw_top"][i0 : end + 1].any())
    win = (pol > math.radians(HEAD_LATCH_DEG[0])) & (pol < math.radians(HEAD_LATCH_DEG[1]))
    out["latch_pollen"] = bool((a["jaw_any"][i0:] & win & (a["head_z"][i0:] < -HEAD_TOP_DOWN_MIN))
                               .any())  # fmt: skip
    if axis == "pollen":  # (the world default adds no key: step 0's rows stay as they were)
        out["head_top_world"], out["head_top"] = out["head_top"], out["latch_pollen"]
        out["axis"] = axis
    ok = (tilt < UPRIGHT_TILT) & (z >= UPRIGHT_Z_FRAC * stand_z)
    hold = round(UPRIGHT_HOLD_S / dt)
    within = ref + round(UPRIGHT_WITHIN_S / dt)
    c = np.r_[0, np.cumsum(ok)]
    full = (c[hold:] - c[:-hold]) == hold if n >= hold else np.zeros(0, bool)
    starts = np.nonzero(full)[0]

    def first_start(lo):
        s = starts[starts >= lo]
        return int(s[0]) if len(s) else None

    s_any = first_start(ref)
    s_roll = first_start(max(ref, i270)) if i270 is not None else None
    out["upright_any"] = s_any is not None and s_any <= within
    out["up_any_start_s"] = (s_any - ref) * dt if s_any is not None else None
    out["upright"] = s_roll is not None and s_roll <= within
    out["up_start_s"] = (s_roll - ref) * dt if s_roll is not None else None
    out["up_end_in4"] = bool(out["upright"] and s_roll + hold <= within)
    out["upright_no_roll"] = bool(out["upright_any"] and not out["roll"])
    out["walkon"] = False
    out["walk_dx"] = out["walk_max_tilt"] = None
    if walk is not None:
        w0, w1 = walk
        out["walk_dx"] = float(x[w1] - x[w0])
        out["walk_max_tilt"] = float(tilt[w0 : w1 + 1].max())
        complete = (w1 - w0) >= round(WALK_S / dt) - 1
        after = s_roll is not None and s_roll <= w0
        out["walk_complete"] = bool(complete)
        out["walkon"] = bool(complete and after and out["walk_dx"] >= WALK_M
                             and out["walk_max_tilt"] <= WALK_MAX_TILT)  # fmt: skip
        out["walk_any"] = bool(complete and out["walk_dx"] >= WALK_M
                               and out["walk_max_tilt"] <= WALK_MAX_TILT)  # fmt: skip
    out["recovered"] = bool(out["roll"] and out["head_top"] and out["upright"] and out["walkon"])
    out["max_tilt_end"] = float(tilt[-1])
    return out


EXIT_HOLD_S = 0.5  # step 1b-R (STATE.md, fixed): upright this long before the swap to velstand
EXIT_CAP_S = 5.0  # ... and the roll policy's window at most this long


class PollenRun:
    """The online form of score(axis="pollen")'s roll, latch and upright tests, fed one state at a
    time (pure: no sim). add(R, sup, to, far, jaw_any, head_z, z) per recorded physics state, as
    extract() builds them; ready() is True once (1) the first far contact fi and the take-off i_to
    (the last run-up contact before it) are known, (2) the running sum from i_to of body omega_y
    x SIM_DT x support x flatness (state i's term needs state i + 1, as extract's forward
    difference) has reached ROLL_DEG, (3) the head latch has fired on that sum (jaw contact, sum
    in HEAD_LATCH_DEG, head-top axis down), and (4) a run of `hold` consecutive states, all at or
    after max(fi, the 270-deg index), has tilt < UPRIGHT_TILT and z >= z_min. Each of (1)-(4)
    reads the same arrays score() reads, so an online True implies score()'s roll and head_top
    and a 270-deg time at or before it."""

    def __init__(self, z_min: float, hold: int):
        self.z_min, self.hold = z_min, hold
        self.R, self.sup, self.to, self.jaw, self.head_z, self.ok = [], [], [], [], [], []
        self.fi = self.i_to = self.i270 = None
        self.acc, self.i_acc, self.latch, self.fired = 0.0, None, False, None
        self.lo, self.hi = (math.radians(v) for v in HEAD_LATCH_DEG)

    def add(self, R, sup, to, far, jaw_any, head_z, z) -> None:
        i = len(self.R)
        self.R.append(np.asarray(R, float))
        self.sup.append(bool(sup))
        self.to.append(bool(to))
        self.jaw.append(bool(jaw_any))
        self.head_z.append(float(head_z))
        tilt = math.degrees(math.acos(min(1.0, max(-1.0, float(R[2][2])))))
        self.ok.append(tilt < UPRIGHT_TILT and z >= self.z_min)
        if self.fi is None and far:
            self.fi = i
            prior = [j for j in range(i) if self.to[j]]
            self.i_to = prior[-1] if prior else None
            self.i_acc = self.i_to
        while self.i_acc is not None and self.i_acc + 1 < len(self.R):
            self._accumulate(self.i_acc)
            self.i_acc += 1

    def _accumulate(self, j: int) -> None:
        R0, R1 = self.R[j], self.R[j + 1]
        rel = R1 @ R0.T
        v = 0.5 * np.array([rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]])
        s = float(np.linalg.norm(v))
        th = math.atan2(s, (float(np.trace(rel)) - 1.0) / 2.0)
        w = v * (th / max(s, 1e-12) if s > 1e-12 else 1.0) / SIM_DT
        wb_y = float((R0.T @ w)[1])
        flat = float(_smooth((FLAT_ZERO - abs(R0[2, 1])) / (FLAT_ZERO - FLAT_FULL)))
        self.acc += wb_y * SIM_DT * float(self.sup[j]) * flat
        if self.i270 is None and self.acc >= math.radians(ROLL_DEG):
            self.i270 = j
        if (self.jaw[j] and self.lo < self.acc < self.hi
                and self.head_z[j] < -HEAD_TOP_DOWN_MIN):  # fmt: skip
            self.latch = True

    def ready(self) -> bool:
        if self.fired is not None:
            return True
        if self.i270 is None or not self.latch:
            return False
        s0 = max(self.fi, self.i270)
        ok = np.asarray(self.ok[s0:], bool)
        if len(ok) < self.hold:
            return False
        c = np.r_[0, np.cumsum(ok)]
        if ((c[self.hold :] - c[: -self.hold]) == self.hold).any():
            self.fired = len(self.R) - 1
            return True
        return False


class RollExit:
    """Step 1b-R's hand-off out of the roll policy (chain.Trial.post_exit = functools.partial(
    RollExit, stand_z=...)): extract()'s per-state quantities from every physics state of the
    trial (its own MjData, mj_forward on the recorded qpos, the same contact tests), fed into a
    PollenRun with z_min = UPRIGHT_Z_FRAC x stand_z and hold = hold_s / SIM_DT states."""

    def __init__(self, scene, stand_z: float, hold_s: float = EXIT_HOLD_S):
        import mujoco

        self._mj = mujoco
        m = self.m = scene.model
        self.d = mujoco.MjData(m)
        self.box = {scene.takeoff_geom: "takeoff", scene.landing_geom: "landing",
                    scene.floor_geom: "pit"}  # fmt: skip
        self.robot = m.geom_bodyid != 0
        self.trunk, self.jaw_id = m.body("trunk_base").id, m.body("jaw_soft").id
        self.bq = int(m.joint("trunk_base_freejoint").qposadr[0])
        self.run = PollenRun(UPRIGHT_Z_FRAC * stand_z, round(hold_s / SIM_DT))
        self.pending: list[np.ndarray] = []

    def physics(self, qpos) -> None:
        self.pending.append(np.array(qpos, copy=True))

    def _feed(self, q: np.ndarray) -> None:
        m, d = self.m, self.d
        d.qpos[:] = q
        self._mj.mj_forward(m, d)
        sup = to = far = jaw = False
        for k in range(d.ncon):
            con = d.contact[k]
            for a, b in ((con.geom1, con.geom2), (con.geom2, con.geom1)):
                if a not in self.box or not self.robot[b]:
                    continue
                sup = True
                if self.box[a] == "takeoff":
                    to = True
                else:
                    far = True
                if m.geom_bodyid[b] == self.jaw_id:
                    jaw = True
        R = d.xmat[self.trunk].reshape(3, 3).copy()
        head_z = (d.xmat[self.jaw_id].reshape(3, 3) @ HEAD_TOP_AXIS)[2]
        self.run.add(R, sup, to, far, jaw, head_z, float(q[self.bq + 2]))

    def done(self) -> bool:
        for q in self.pending:
            self._feed(q)
        self.pending.clear()
        return self.run.ready()


def touch_state(a: dict, scene) -> dict:
    """0.1: the signed state on arrival (the step into the first far touch fi: rates over
    fi-1 -> fi), and the time series every control step over [fi - 0.2 s, fi + 0.5 s]."""
    fi = a["fi"]
    sg = signed(a["R"])
    vel = np.zeros_like(a["com"])
    vel[1:] = np.diff(a["com"], axis=0) / SIM_DT
    u = a["R"][fi, :, 2]
    out = dict(td_pitch=float(sg["pitch"][fi]), td_roll=float(sg["roll"][fi]),
               td_tilt=float(sg["tilt"][fi]), td_yaw=float(sg["yaw"][fi]),
               td_pitch_rate=float(math.degrees(a["w"][fi - 1, 1])),
               td_roll_rate=float(math.degrees(a["w"][fi - 1, 0])),
               td_vx=float(vel[fi, 0]), td_vz=float(vel[fi, 2]),
               td_com_x_past_far=float(a["com"][fi, 0] - scene.far_x),
               td_forward=bool(abs(u[0]) > abs(u[1])))  # fmt: skip
    # the same in the trunk's heading frame (world up axis rotated by -yaw): the lean over the
    # duck's own nose (pitch_h) vs its own side (roll_h); body-frame rates (forward roll =
    # body +y, Pollen's axis; body +x = a roll to the right)
    yw = math.radians(out["td_yaw"])
    uh = (math.cos(yw) * u[0] + math.sin(yw) * u[1], -math.sin(yw) * u[0] + math.cos(yw) * u[1])
    out.update(td_pitch_h=math.degrees(math.atan2(uh[0], u[2])),
               td_roll_h=math.degrees(math.asin(max(-1.0, min(1.0, -uh[1])))),
               td_forward_h=bool(abs(uh[0]) > abs(uh[1])),
               td_pitch_rate_b=float(math.degrees(a["wb"][fi - 1, 1])),
               td_roll_rate_b=float(math.degrees(a["wb"][fi - 1, 0])),
               td_yaw_takeoff=(float(sg["yaw"][a["i_to"]]) if a["i_to"] is not None
                               else None))  # fmt: skip
    idx = np.arange(fi - round(SERIES_PRE_S / SIM_DT), fi + round(SERIES_POST_S / SIM_DT) + 1,
                    DECIM)  # fmt: skip
    idx = idx[(idx >= 1) & (idx < len(a["sup"]))]
    r1 = lambda v: [round(float(e), 2) for e in v]  # noqa: E731
    out["series"] = dict(t=r1((idx - fi) * SIM_DT), pitch=r1(sg["pitch"][idx]),
                         roll=r1(sg["roll"][idx]), yaw=r1(sg["yaw"][idx]),
                         pitch_rate=r1(np.degrees(a["w"][idx - 1, 1])),
                         roll_rate=r1(np.degrees(a["w"][idx - 1, 0])),
                         vx=r1(vel[idx, 0]), vz=r1(vel[idx, 2]))  # fmt: skip
    return out


def stand_z() -> float:
    """The gate's stand height: mode stand's as-trained value with POST_WALK's policy."""
    p = OUT / "stand_height.json"
    if not p.exists():
        raise SystemExit("run `landing_roll.py stand` first (the stand height)")
    return json.loads(p.read_text())["as_trained"][f"{POST_WALK}_walk"]["z_mean"]


def _sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.open()] if path.exists() else []


def _run_pool(fn, jobs: list[dict], path: Path, procs: int) -> list[dict]:
    """Run the jobs not yet in `path` (by "id"), appending each row as it arrives."""
    done = {r["id"] for r in _jsonl(path)}
    todo = [j for j in jobs if j["id"] not in done]
    print(f"{path.name}: {len(done)} done, {len(todo)} to run", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if todo:
        with mp.get_context("spawn").Pool(procs, maxtasksperchild=8) as pool, path.open("a") as f:
            for i, r in enumerate(pool.imap_unordered(fn, todo), 1):
                f.write(json.dumps(r, default=str) + "\n")
                f.flush()
                if i % 25 == 0 or i == len(todo):
                    print(f"  {i}/{len(todo)}  {time.time() - t0:.0f} s", flush=True)
    return _jsonl(path)


# --- 0.2: standing ------------------------------------------------------------------------------
def standing(as_trained: bool, seed: int, plan: list[tuple[str, float, str, float]],
             walk_onnx: str | None = None, *, themed: bool = False) -> dict:  # fmt: skip
    """chain's robot (backlash, BAM, 1.75 A, chain._config) standing on the run-up 1.2 m from
    the edge, run through `plan`: (phase, seconds, policy "walk" / "roulade", twist vx). The
    walk = chain's sim walk (BASELINE_ONNX) or walk_onnx; every switch a direct session swap
    with the command set each step (chain's way). Returns per-physics-step qpos, the scene and
    each phase's first control step."""
    import gap_scene as gs

    t = chain.Trial(WIDTH, 1.2, "", max_current=1.75, seed=seed, as_trained=as_trained,
                    themed=themed)  # fmt: skip
    scene = chain.scene_for(t)
    joy = np.zeros(13)
    sim = gs.make_sim(scene, chain._config(t, joy))
    sk = sim.skills
    walk = chain._session(walk_onnx) if walk_onnx else sim.sessions["walking"]
    roll = chain._session(chain.ROULADE_ONNX)
    assert float(sim.cfg.get("action_scale")) == 1.0 and sim.cfg.get("lowpass") is None
    qs: list[np.ndarray] = []
    k0 = {}
    k = 0
    for name, sec, pol, vx in plan:
        sk.session, sk.current_policy = (roll if pol == "roulade" else walk), name
        sk._last_joystick = joy.copy()
        k0[name] = k
        for _ in range(round(sec / sim.control_dt)):
            c = np.zeros(13, np.float32)
            c[0] = vx
            sk.command = c
            sim.run(sim.control_dt, on_physics=lambda s: qs.append(s.data.qpos.copy()),
                    stop_on_fall=False)  # fmt: skip
            k += 1
    return dict(qpos=np.asarray(qs), scene=scene, k0=k0)


def _stand_one(job: dict) -> dict:
    at, seed, kind = job["as_trained"], job["seed"], job["kind"]
    walk_onnx = VELSTAND_POLLEN if job.get("walk") == "pollen" else None
    if kind == "height":
        plan = [("stand", 3.0, "walk", 0.0)]
    elif kind == "walk":
        plan = [("stand", 1.0, "walk", 0.0), ("walkon", WALK_S, "walk", 0.3)]
    else:  # roll
        plan = [("stand0", 1.0, "walk", 0.0), ("post", job["w"], "roulade", 0.0),
                ("stand", 1.0, "walk", 0.0), ("walkon", WALK_S, "walk", 0.3)]  # fmt: skip
    o = standing(at, seed, plan, walk_onnx, themed=job.get("themed", False))
    qs = o["qpos"]
    row = dict(job)
    a = extract(qs, o["scene"])
    if kind == "height":  # the trunk root z (box tops at z = 0) over the last 1 s
        row["z_mean"] = float(a["base"][-round(1.0 / SIM_DT) :, 2].mean())
        row["tilt_end"] = float(signed(a["R"][-1])["tilt"])
        return row
    if kind == "walk":
        w0 = DECIM * o["k0"]["walkon"] - 1
        row.update(walk_dx=float(a["base"][-1, 0] - a["base"][w0, 0]),
                   walk_max_tilt=float(signed(a["R"][w0:])["tilt"].max()))  # fmt: skip
        return row
    i0 = DECIM * o["k0"]["post"] - 1
    w0 = DECIM * o["k0"]["walkon"] - 1
    row.update(score(a, i0, i0, job["stand_z"], (w0, len(qs) - 1)))
    return row


def stand_mode(procs: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for at in (False, True):
        for s in STAND_SEEDS:
            for walk in ("chain", "pollen"):
                jobs.append(dict(id=f"height|{at}|{s}|{walk}", kind="height", as_trained=at,
                                 seed=s, walk=walk))  # fmt: skip
                jobs.append(dict(id=f"walk|{at}|{s}|{walk}", kind="walk", as_trained=at,
                                 seed=s, walk=walk))  # fmt: skip
    rows = _run_pool(_stand_one, jobs, OUT / "stand_height.jsonl", procs)
    hz = {}
    for at in (False, True):
        key = "as_trained" if at else "reference"
        hz[key] = {}
        for walk in ("chain", "pollen"):
            g = [r for r in rows if r["kind"] == "height" and r["as_trained"] == at
                 and r["walk"] == walk]  # fmt: skip
            w = [r for r in rows if r["kind"] == "walk" and r["as_trained"] == at
                 and r["walk"] == walk]  # fmt: skip
            hz[key][f"{walk}_walk"] = dict(
                z_mean=float(np.mean([r["z_mean"] for r in g])),
                z_per_seed=[round(r["z_mean"], 5) for r in sorted(g, key=lambda r: r["seed"])],
                tilt_end_max=float(max(r["tilt_end"] for r in g)),
                walk_dx=[round(r["walk_dx"], 3) for r in sorted(w, key=lambda r: r["seed"])],
                walk_max_tilt=float(max(r["walk_max_tilt"] for r in w)))  # fmt: skip
    (OUT / "stand_height.json").write_text(json.dumps(hz, indent=1))
    print(json.dumps(hz, indent=1))
    sz = hz["as_trained"][f"{POST_WALK}_walk"]["z_mean"]
    jobs = [dict(id=f"roll|{at}|{s}|{w}|{walk}", kind="roll", as_trained=at, seed=s, w=w,
                 walk=walk, stand_z=sz)
            for walk in ("pollen", "chain") for at in (False, True) for w in WINDOWS
            for s in STAND_SEEDS]  # fmt: skip
    rows = _run_pool(_stand_one, jobs, OUT / "stand_roll.jsonl", procs)
    for walk, at, w in ((wk, at, w) for wk in ("pollen", "chain") for at in (False, True)
                        for w in WINDOWS):  # fmt: skip
        g = sorted((r for r in rows if r["as_trained"] == at and r["w"] == w
                    and r.get("walk") == walk), key=lambda r: r["seed"])  # fmt: skip
        if g:
            print(f"{walk} walk, {'as_trained' if at else 'reference'} W {w:g} s: " + "  ".join(
                f"s{r['seed']} rot {r['rot']:.0f} ({r['rot_pollen']:.0f}) head {int(r['head_top'])}"
                f" up {int(r['upright'])} walk {int(r['walkon'])} rec {int(r['recovered'])}"
                for r in g))  # fmt: skip


# --- 0.1 + arm A ----------------------------------------------------------------------------
def pool_rows(keys=("e3", "e4")) -> list[dict]:
    """landing_rank.json's 25 cm jumped-and-stayed rows (seeds 315-324: the tuning set)."""
    rows = json.loads(RANK.read_text())["rows"]
    return [r for r in rows if r["key"] in keys and abs(r["width"] - WIDTH) < 1e-9]


def base_trial(r: dict) -> chain.Trial:
    """landing_rank.measure's trial (the report trial: stand start, as trained, record+probe)."""
    cfg = {**L.CONFIGS["leap_v2_R1.2"], "runup": r["runup"], "leap": r["onnx"],
           "max_current": r["amps"]}  # fmt: skip
    return L._trial_of(cfg, r["width"], r["seed"])


def _rid(r: dict) -> str:
    return f"{r['key']}|{r['seed']}|{r['runup']}"


def _arm_a(job: dict) -> dict:
    from ..jump import landing_rank as LR

    r = job["row"]
    t = base_trial(r)
    out = chain.run(t)
    s, qs = out["summary"], out["qpos"]
    scene = chain.scene_for(t)
    lnd = LR.landing(qs, scene)
    a = extract(qs, scene)
    row = dict(id=job["id"], key=r["key"], seed=r["seed"], runup=r["runup"], amps=r["amps"],
               cls=L.classify(s)[0], first_body=lnd["first_body"],
               tilt_at_touch=lnd.get("tilt_at_touch"))  # fmt: skip
    row["repro"] = bool(row["cls"] == r["cls"] and lnd["first_body"] == r["first_body"]
                        and abs(lnd["tilt_at_touch"] - r["tilt_at_touch"]) < 1e-9)  # fmt: skip
    fi = a["fi"]
    assert fi is not None and abs(fi * SIM_DT - lnd["t_touch"]) < 1e-9, (fi, lnd["t_touch"])
    row.update(fi=fi, i_to=a["i_to"], k_touch=fi // DECIM + 1, first_kind=a["first"][0],
               first_x=a["first"][2], qpos_sha=_sha(qs), n_states=len(qs))  # fmt: skip
    kp = row["k_touch"] + TRIG_STEPS["touch-0.1"]
    row["prefix_sha"] = _sha(qs[: DECIM * kp])  # the states before the earliest step trigger
    row.update(touch_state(a, scene))
    row.update(score(a, a["i_to"], fi, job["stand_z"], None))
    if job.get("twice"):  # determinism: the same trial again
        row["deterministic"] = _sha(chain.run(base_trial(r))["qpos"]) == row["qpos_sha"]
    return row


def touchdown_mode(procs: int, keys) -> None:
    sz = stand_z()
    rows = pool_rows(keys)
    jobs = [dict(id=_rid(r), row=r, stand_z=sz, twice=i < 3) for i, r in enumerate(rows)]
    out = _run_pool(_arm_a, jobs, OUT / "arm_a.jsonl", procs)
    print_touchdown(out)


def _q(v) -> str:
    v = np.asarray([e for e in v if e is not None], float)
    if not len(v):
        return "n/a"
    q1, q2, q3 = np.percentile(v, [25, 50, 75])
    return f"{q2:+.2f} [{q1:+.2f}, {q3:+.2f}]"


def print_touchdown(rows: list[dict]) -> dict:
    out = {}
    for key in ("e3", "e4"):
        g = [r for r in rows if r["key"] == key]
        if not g:
            continue
        fwd = sum(r["td_forward"] for r in g)
        bodies = {}
        for r in g:
            bodies[r["first_body"]] = bodies.get(r["first_body"], 0) + 1
        o = dict(n=len(g), repro=sum(r["repro"] for r in g),
                 deterministic=[r["deterministic"] for r in g if "deterministic" in r],
                 forward=fwd, sideways=len(g) - fwd, first_body=bodies,
                 **{k: _q([r[k] for r in g]) for k in ("td_pitch", "td_roll", "td_tilt",
                                                      "td_pitch_rate", "td_roll_rate", "td_yaw",
                                                      "td_vx", "td_vz", "first_x",
                                                      "td_com_x_past_far", "td_pitch_h",
                                                      "td_roll_h", "td_pitch_rate_b",
                                                      "td_roll_rate_b", "td_yaw_takeoff")},
                 forward_h=sum(r["td_forward_h"] for r in g),
                 arm_a=dict(roll=sum(r["roll"] for r in g), head_top=sum(r["head_top"] for r in g),
                            upright_any=sum(r["upright_any"] for r in g),
                            rot=_q([r["rot"] for r in g]),
                            rot_ungated=_q([r["rot_ungated"] for r in g])))  # fmt: skip
        out[key] = o
        print(f"{key}: {json.dumps(o)}", flush=True)
    return out


# --- 0.3: the probe -------------------------------------------------------------------------
def _probe_one(job: dict) -> dict:
    r, A = job["row"], job["a"]
    trig = job["trigger"]
    kw = dict(post=ARMS[job["arm"]], post_w=job["w"], post_walk_onnx=VELSTAND_POLLEN)
    if trig == "apex":
        kw["post_trigger"] = "apex"
    else:
        kw.update(post_trigger="step", post_k=A["k_touch"] + TRIG_STEPS[trig])
    t = dataclasses.replace(base_trial(r), **kw)
    out = chain.run(t)
    s, qs = out["summary"], out["qpos"]
    scene = chain.scene_for(t)
    a = extract(qs, scene)
    row = dict(id=job["id"], key=r["key"], seed=r["seed"], runup=r["runup"], arm=job["arm"],
               trigger=trig, w=job["w"], cls=L.classify(s)[0], fell_in_pit=s["fell_in_pit"],
               fell_in_gap=s.get("fell_in_gap"), post_fired=s["post_fired"],
               post_k0=s["post_k0"], walkon_k0=s["walkon_k0"], fi=a["fi"], fi_a=A["fi"],
               first_body=a["first"][1] if a["first"] else None)  # fmt: skip
    if s["post_k0"] is not None:
        row["offset_s"] = (s["post_k0"] - A["k_touch"]) * SIM_DT * DECIM
        row["trig_state"] = DECIM * s["post_k0"] - 1  # the state the first post step observes
        row["apex_in_flight"] = bool(A["i_to"] < row["trig_state"] < A["fi"])
        if trig == "touch-0.1":
            row["prefix_same"] = _sha(qs[: DECIM * s["post_k0"]]) == A["prefix_sha"]
    if a["fi"] is None or a["i_to"] is None:
        row.update(recovered=False, roll=False, head_top=False, upright=False, walkon=False,
                   upright_any=False, upright_no_roll=False, no_touch=True)  # fmt: skip
        return row
    walk = (DECIM * s["walkon_k0"] - 1, len(qs) - 1) if s["walkon_k0"] is not None else None
    row.update(score(a, a["i_to"], a["fi"], job["stand_z"], walk))
    sg = signed(a["R"])
    idx = np.arange(max(a["fi"] - round(0.2 / SIM_DT), 0), len(qs), DECIM)
    g = np.cumsum(a["w"][a["i_to"] :, 1] * SIM_DT * a["sup"][a["i_to"] :])
    row["series"] = dict(t=[round(float(e), 2) for e in (idx - a["fi"]) * SIM_DT],
                         tilt=[round(float(e), 1) for e in sg["tilt"][idx]],
                         z=[round(float(e), 4) for e in a["base"][idx, 2]],
                         rot=[round(math.degrees(float(g[i - a["i_to"]])), 1)
                              if i >= a["i_to"] else 0.0 for i in idx])  # fmt: skip
    return row


def probe_mode(procs: int, keys) -> None:
    sz = stand_z()
    arm_a = {r["id"]: r for r in _jsonl(OUT / "arm_a.jsonl")}
    jobs = []
    for key in keys:  # E3 first, then E4
        for r in pool_rows((key,)):
            A = arm_a.get(_rid(r))
            if A is None:
                raise SystemExit(f"no arm A row for {_rid(r)}: run touchdown first")
            for arm in ARMS:
                for trig in TRIGGERS:
                    for w in WINDOWS:
                        jobs.append(dict(id=f"{_rid(r)}|{arm}|{trig}|{w:g}", row=r, a=A,
                                         arm=arm, trigger=trig, w=w, stand_z=sz))  # fmt: skip
    rows = _run_pool(_probe_one, jobs, OUT / "probe.jsonl", procs)
    print_probe(rows, arm_a)


CRIT = ("roll", "head_top", "upright", "walkon")


def print_probe(rows: list[dict], arm_a: dict) -> dict:
    out = {}
    for key in ("e3", "e4"):
        A = [r for r in arm_a.values() if r["key"] == key]
        if not A:
            continue
        n = len(A)
        print(
            f"\n{key}: {n} jumped-and-stayed trials (arm A: roll {sum(r['roll'] for r in A)},"
            f" head-top {sum(r['head_top'] for r in A)}, upright (truncated window) "
            f"{sum(r['upright_any'] for r in A)}, recovered 0 by construction: no walk-on)"
        )
        print(
            "  arm trigger    W   n  rot>=270 head_top upright walkon RECOVERED  upright_no_roll"
            "  pit  med_rot  most_failed"
        )
        for arm in ARMS:
            for trig in TRIGGERS:
                for w in WINDOWS:
                    g = [r for r in rows if r["key"] == key and r["arm"] == arm
                         and r["trigger"] == trig and r["w"] == w]  # fmt: skip
                    if not g:
                        continue
                    c = {k: sum(bool(r.get(k)) for r in g) for k in CRIT}
                    rec = sum(bool(r.get("recovered")) for r in g)
                    worst = min(CRIT, key=lambda k: c[k])
                    o = dict(n=len(g), **c, recovered=rec,
                             upright_no_roll=sum(bool(r.get("upright_no_roll")) for r in g),
                             pit=sum(bool(r.get("fell_in_pit")) for r in g),
                             rot_median=float(np.median([r.get("rot", 0.0) for r in g])),
                             most_failed=worst)  # fmt: skip
                    out[f"{key}|{arm}|{trig}|{w:g}"] = o
                    print(f"  {arm}   {trig:10s} {w:g} {len(g):3d}  {c['roll']:7d} "
                          f"{c['head_top']:8d} {c['upright']:7d} {c['walkon']:6d} {rec:5d}/{n:<3d}"
                          f"  {o['upright_no_roll']:10d}  {o['pit']:5d}  {o['rot_median']:6.0f}"
                          f"   {worst}")  # fmt: skip
    return out


def summary_mode() -> None:
    arm_a = {r["id"]: r for r in _jsonl(OUT / "arm_a.jsonl")}
    probe = _jsonl(OUT / "probe.jsonl")
    res = dict(stand_height=json.loads((OUT / "stand_height.json").read_text())
               if (OUT / "stand_height.json").exists() else None,
               touchdown=print_touchdown(list(arm_a.values())),
               probe=print_probe(probe, arm_a))  # fmt: skip
    checks = dict(
        repro=sum(r["repro"] for r in arm_a.values()), n_a=len(arm_a),
        deterministic=[r["deterministic"] for r in arm_a.values() if "deterministic" in r],
        prefix_same=[r["prefix_same"] for r in probe if "prefix_same" in r].count(True),
        prefix_checked=sum("prefix_same" in r for r in probe),
        apex_in_flight=sum(bool(r.get("apex_in_flight")) for r in probe
                           if r["trigger"] == "apex"),
        apex_n=sum(r["trigger"] == "apex" for r in probe),
        not_fired=sum(not r["post_fired"] for r in probe),
        rot_world_vs_pollen_disagree=sum((r.get("rot", 0) >= ROLL_DEG)
                                         != (r.get("rot_pollen", 0) >= ROLL_DEG) for r in probe),
        roll_seeded_flips=sum((r.get("rot", 0) >= ROLL_DEG) != (r.get("rot_seeded", 0) >= ROLL_DEG)
                              for r in probe),
        upright_end_in4_flips=sum(bool(r.get("upright")) and not r.get("up_end_in4")
                                  for r in probe),
    )  # fmt: skip
    res["checks"] = checks
    print(json.dumps(checks, indent=1))
    (OUT / "summary.json").write_text(json.dumps(res, indent=1, default=str))


# --- sheets ---------------------------------------------------------------------------------------
SHEET_T = (-0.2, 3.0, 0.1)  # s from the first far touch (a standing roll: the roll start)
SHEET_TILE = (270, 480)  # (h, w), as common.render
SHEET_COLS = 6


def _probe_trial(r: dict, A: dict, arm: str, trig: str, w: float, themed: bool) -> chain.Trial:
    kw = dict(post=ARMS[arm], post_w=w, post_walk_onnx=VELSTAND_POLLEN, themed=themed)
    if trig == "apex":
        kw["post_trigger"] = "apex"
    else:
        kw.update(post_trigger="step", post_k=A["k_touch"] + TRIG_STEPS[trig])
    return dataclasses.replace(base_trial(r), **kw)


def pick_sheets() -> list[dict]:
    """The rule (fixed before looking at any frame): E3, the arm C condition with the most
    recoveries (ties: the later trigger, then W 3 s): best = its recovered trial with the
    earliest upright start (none recovered: the highest rot); typical = its trial with the
    median rot among the non-recovered; arm B = the same trigger and W, the median-rot trial.
    Plus E4's best arm C condition's best trial, and the as-trained standing roll (seed 0, W 2 s,
    the positive control)."""
    probe = _jsonl(OUT / "probe.jsonl")
    out = []
    for key in ("e3", "e4"):
        g = [r for r in probe if r["key"] == key]
        conds = sorted({(r["trigger"], r["w"]) for r in g if r["arm"] == "C"},
                       key=lambda c: (TRIGGERS.index(c[0]), c[1]))  # fmt: skip
        nrec = {c: sum(r["recovered"] for r in g if r["arm"] == "C" and (r["trigger"], r["w"]) == c)
                for c in conds}  # fmt: skip
        best_c = max(conds, key=lambda c: (nrec[c], TRIGGERS.index(c[0]), c[1]))
        cg = [r for r in g if r["arm"] == "C" and (r["trigger"], r["w"]) == best_c]
        rec = [r for r in cg if r["recovered"]]
        best = (min(rec, key=lambda r: r["up_start_s"]) if rec
                else max(cg, key=lambda r: r.get("rot", 0.0)))  # fmt: skip
        out.append(dict(name=f"{key}_C_best", row=best, cond=best_c, n_rec=nrec[best_c]))
        if key == "e3":
            bad = sorted((r for r in cg if not r["recovered"]), key=lambda r: r.get("rot", 0.0))
            out.append(dict(name="e3_C_typical", row=bad[len(bad) // 2], cond=best_c))
            bg = sorted((r for r in g if r["arm"] == "B" and (r["trigger"], r["w"]) == best_c),
                        key=lambda r: r.get("rot", 0.0))  # fmt: skip
            out.append(dict(name="e3_B_typical", row=bg[len(bg) // 2], cond=best_c))
    out.append(dict(name="stand_roll", row=None, cond=("stand", 2.0)))
    return out


def sheet(name: str, film, scene: dict, a: dict, sc: dict, ref: int, phases, title: str, *,
          out: Path | None = None, t_range: tuple | None = None) -> Path:  # fmt: skip
    """Frames every SHEET_T[2] s from SHEET_T[0] to SHEET_T[1] around state index `ref`, each
    with its time from ref, the gated forward rotation accumulated so far, tilt, trunk z and
    the phase; under a title and the trial's gate verdicts. Written to <out>/sheets/ (default
    OUT, step 0's folder). t_range (step 1b-R, keyword-only): (t0, t1, dt) in place of SHEET_T."""
    from common import compose, theme, video

    from ..leap import leap_media as lm

    h, w = SHEET_TILE
    t0, t1, dt = SHEET_T if t_range is None else t_range
    ts = np.arange(t0, t1 + 1e-9, dt)
    i0 = sc["_i0"]
    g = np.degrees(np.cumsum(a["w"][i0:, 1] * SIM_DT * a["sup"][i0:]))
    sg = signed(a["R"])
    text = theme.min_text(h) + 1
    strip = round(text * 2.6)
    tiles = []
    for tt in ts:
        i = min(max(ref + round(tt / SIM_DT), 0), len(a["sup"]) - 1)
        bx = float(a["base"][i, 0])  # a side camera on the trunk (fixed z, 1.2 m of x in view)
        cam = lm.view_cam(bx - 0.6, bx + 0.6, 0.06, (h, w))
        img = next(film.frames(i * SIM_DT, i * SIM_DT + 1e-6, (h, w), cam, attrib=False))
        rot = g[i - i0] if i >= i0 else 0.0
        lab = compose.solid((strip, w))
        lab = compose.label(lab, f"t {tt:+.1f} s  {phases(i)}", pos=(10, round(text * 0.2)),
                            size=text, mono=True)  # fmt: skip
        lab = compose.label(lab, f"rot {rot:.0f}  tilt {sg['tilt'][i]:.0f}  z "
                            f"{a['base'][i, 2] * 100:.1f}", pos=(10, round(text * 1.35)),
                            size=text, mono=True, color=theme.MUTED)  # fmt: skip
        tiles.append([np.vstack([img, lab])])
    gr = compose.grid(tiles, cols=SHEET_COLS)[0]
    verdict = (
        f"rot {sc['rot']:.0f} deg (ungated {sc['rot_ungated']:.0f}, Pollen "
        f"{sc['rot_pollen']:.0f})  head_top {int(sc['head_top'])}  latch "
        f"{int(sc['latch_pollen'])}  upright {int(sc['upright'])} (any "
        f"{int(sc['upright_any'])}, start {sc['up_any_start_s']})  walkon "
        f"{int(sc['walkon'])} (dx {sc['walk_dx']})  RECOVERED {int(sc['recovered'])}"
    )
    top = compose.solid((round(text * 3.4), gr.shape[1]))
    top = compose.label(top, title, pos=(16, round(text * 0.4)), size=text)
    top = compose.label(top, verdict, pos=(16, round(text * 1.8)), size=text, mono=True,
                        color=theme.MUTED)  # fmt: skip
    img = np.vstack([top, compose.solid((1, gr.shape[1]), theme.LINE), gr])
    return video.write_png((OUT if out is None else out) / "sheets" / f"{name}.png", img)


def sheets_mode() -> None:
    from ..core.kit02 import media as m02

    sz = stand_z()
    arm_a = {r["id"]: r for r in _jsonl(OUT / "arm_a.jsonl")}
    rank = {_rid(r): r for r in pool_rows()}
    picked = pick_sheets()
    log = []
    for p in picked:
        if p["row"] is None:  # the standing roll, positive control
            plan = [("stand0", 1.0, "walk", 0.0), ("post", 2.0, "roulade", 0.0),
                    ("stand", 1.0, "walk", 0.0), ("walkon", WALK_S, "walk", 0.3)]  # fmt: skip
            o = standing(True, 0, plan, VELSTAND_POLLEN, themed=True)
            a = extract(o["qpos"], o["scene"])
            i0 = DECIM * o["k0"]["post"] - 1
            w0 = DECIM * o["k0"]["walkon"] - 1
            sc = score(a, i0, i0, sz, (w0, len(o["qpos"]) - 1))
            ks = sorted(o["k0"].items(), key=lambda kv: kv[1])
            film, ref = m02.Film(o["scene"].model, o["qpos"]), i0
            scn = dict(edge_x=o["scene"].edge_x)
            title = (
                "standing roll, as trained, 1.75 A, seed 0: stand 1 s, roulade.onnx 2 s, "
                "velstand 1 s, velstand vx 0.3 3 s (t from the roll start)"
            )
            cached = next(r for r in _jsonl(OUT / "stand_roll.jsonl")
                          if r["id"] == "roll|True|0|2.0|pollen")  # fmt: skip
        else:
            r = p["row"]
            src = rank[f"{r['key']}|{r['seed']}|{r['runup']}"]
            A = arm_a[f"{r['key']}|{r['seed']}|{r['runup']}"]
            t = _probe_trial(src, A, r["arm"], r["trigger"], r["w"], themed=True)
            o = chain.run(t)
            a = extract(o["qpos"], chain.scene_for(t))
            s = o["summary"]
            walk = ((DECIM * s["walkon_k0"] - 1, len(o["qpos"]) - 1)
                    if s["walkon_k0"] is not None else None)  # fmt: skip
            sc = score(a, a["i_to"], a["fi"], sz, walk)
            i0, ref = a["i_to"], a["fi"]
            ks = [
                (k, s[f"{k}_k0"]) for k in ("post", "stand", "walkon") if s[f"{k}_k0"] is not None
            ]
            ks = [("leap", 0)] + [(k.replace("post", ARMS[r["arm"]]), v) for k, v in ks]
            film, scn = m02.Film(o["model"], o["qpos"]), o["scene"]
            title = (
                f"{p['name']}: {r['key'].upper()} {src['amps']:g} A, 25 cm, seed {r['seed']}, "
                f"R {r['runup']} m, arm {r['arm']}, trigger {r['trigger']}, W {r['w']:g} s"
                f" (condition recovered {p.get('n_rec', '-')}); t from the first far touch"
            )
            cached = r
        sc["_i0"] = i0
        same = all(abs((sc[k] or 0) - (cached.get(k) or 0)) < 1e-6 if isinstance(sc[k], float)
                   else sc[k] == cached.get(k) for k in ("rot", "roll", "upright", "walkon",
                                                         "recovered"))  # fmt: skip

        def phases(i, ks=ks):
            k = (i + 1) // DECIM
            return next((n for n, k0 in reversed(ks) if k >= k0), ks[0][0])

        path = sheet(p["name"], film, scn, a, sc, ref, phases, title)
        log.append(dict(name=p["name"], file=str(path.relative_to(HERE)), matches_cached=same,
                        **{k: sc[k] for k in ("rot", "rot_ungated", "head_top", "upright",
                                              "upright_any", "walkon", "recovered")}))  # fmt: skip
        print(log[-1], flush=True)
    (OUT / "sheets" / "sheets.json").write_text(json.dumps(log, indent=1, default=str))


# --- 0.4: the warm-start check (runs in microduck_rl's venv: torch + rsl_rl) ---------------------
MICRO_RL = HERE.parent / "01-duck-brain/vendor/microduck_rl"
# one of our runs: its actor state dict is the template (key names, shapes, buffers) and its
# own ONNX export shows how rsl_rl bakes the normaliser (E3, iteration 1500)
TEMPLATE_PT = (MICRO_RL / "logs/rsl_rl/rfs_leapspot2_1a75/2026-12-01_19-05-21_leapspot2_1a75_s42/"
               "model_1500.pt")  # fmt: skip
TEMPLATE_ONNX = HERE / "data/training/leapspot2_1a75/iter_1500.onnx"
WARM_N = 1000
WARM_CHILD = r"""
import json, sys
import numpy as np, onnx, onnxruntime as ort, torch
from onnx import numpy_helper
from rsl_rl.models.mlp_model import MLPModel
from tensordict import TensorDict

roulade, template_pt, template_onnx, n, out = sys.argv[1:6]
EPS = 1e-2  # rsl_rl EmpiricalNormalization: (x - mean) / (std + eps)


def graph(path):
    g = onnx.load(path).graph
    init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    nodes = [(nd.op_type, list(nd.input)) for nd in g.node]
    return init, nodes


rep = {}
tsd = torch.load(template_pt, map_location="cpu", weights_only=False)["actor_state_dict"]
tinit, tnodes = graph(template_onnx)
tdiv = [i for op, ins in tnodes if op == "Div" for i in ins if i in tinit][0]
std_t = tsd["obs_normalizer._std"].numpy()
rep["template_div_minus_std_plus_eps"] = float(np.abs(tinit[tdiv] - (std_t + EPS)).max())
rep["template_div_minus_std"] = float(np.abs(tinit[tdiv] - std_t).max())
init, nodes = graph(roulade)
rep["ops"] = [op for op, _ in nodes]
rep["template_ops"] = [op for op, _ in tnodes]
div = [i for op, ins in nodes if op == "Div" for i in ins if i in init][0]
rep["shapes"] = {k: list(v.shape) for k, v in init.items()}
rep["template_shapes"] = {k: list(v.shape) for k, v in tsd.items()}
sd = {k: v.clone() for k, v in tsd.items()}
sd["obs_normalizer._mean"] = torch.from_numpy(init["obs_normalizer._mean"].copy())
std = init[div] - EPS
rep["roulade_std_min"] = float(std.min())
sd["obs_normalizer._std"] = torch.from_numpy(std.copy())
sd["obs_normalizer._var"] = torch.from_numpy((std * std).copy())
for k in [k for k in tsd if k.startswith("mlp.")]:
    sd[k] = torch.from_numpy(init[k].copy())
rep["from_onnx"] = sorted(k for k in sd if k.startswith("mlp.") or k in (
    "obs_normalizer._mean", "obs_normalizer._std", "obs_normalizer._var"))
rep["not_in_onnx"] = sorted(set(tsd) - set(rep["from_onnx"]))
obs = TensorDict({"actor": torch.zeros(1, 61)}, batch_size=[1])
model = MLPModel(obs, {"actor": ["actor"]}, "actor", 14, hidden_dims=(512, 256, 128),
                 activation="elu", obs_normalization=True,
                 distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0,
                                   "std_type": "scalar"})
res = model.load_state_dict(sd, strict=True)
rep["load_strict"] = {"missing": list(res.missing_keys), "unexpected": list(res.unexpected_keys)}
model.eval()
det = model.as_jit()  # deterministic inference: normaliser -> MLP -> distribution mean
rng = np.random.default_rng(123)
mean = init["obs_normalizer._mean"][0]
x_in = (mean + std[0] * rng.standard_normal((int(n), 61))).astype(np.float32)
x_wide = rng.uniform(-3, 3, (int(n), 61)).astype(np.float32)
sess = ort.InferenceSession(roulade, providers=["CPUExecutionProvider"])
for name, x in (("in_dist", x_in), ("uniform_pm3", x_wide)):
    with torch.no_grad():
        ref = det(torch.from_numpy(x)).numpy()
    got = np.concatenate([sess.run(None, {"obs": o[None]})[0] for o in x])
    rep[f"max_abs_diff_{name}"] = float(np.abs(got - ref).max())
    rep[f"max_abs_action_{name}"] = float(np.abs(got).max())
torch.save({"actor_state_dict": model.state_dict()}, out)
rep["state_dict_file"] = out
print(json.dumps(rep))
"""


def warmstart_mode() -> None:
    """0.4: roulade.onnx's graph into an actor of our runner's shape (rsl_rl MLPModel, the
    JumpHighRlCfg = MicroduckRouladeRlCfg actor: 512-256-128 ELU, obs normalisation, Gaussian
    scalar std), loaded strict; its deterministic output against onnxruntime on WARM_N random
    observations (in distribution: the normaliser mean + std x N(0, 1); and uniform +/-3)."""
    import subprocess

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "roulade_actor_state_dict.pt"
    py = MICRO_RL / ".venv/bin/python"
    args = [str(py), "-c", WARM_CHILD, str(chain.ROULADE_ONNX), str(TEMPLATE_PT),
            str(TEMPLATE_ONNX), str(WARM_N), str(out)]  # fmt: skip
    r = subprocess.run(args, capture_output=True, text=True, cwd=MICRO_RL)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
    if r.returncode or not line:
        raise SystemExit(r.stdout + r.stderr)
    rep = json.loads(line[-1])
    (OUT / "warmstart.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if "shapes" not in k}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument(
        "mode", choices=("stand", "touchdown", "probe", "summary", "warmstart", "sheets")
    )
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--keys", nargs="+", default=["e3", "e4"])
    a = ap.parse_args()
    if a.mode == "stand":
        stand_mode(a.procs)
    elif a.mode == "touchdown":
        touchdown_mode(a.procs, a.keys)
    elif a.mode == "probe":
        probe_mode(a.procs, a.keys)
    elif a.mode == "warmstart":
        warmstart_mode()
    elif a.mode == "sheets":
        sheets_mode()
    else:
        summary_mode()


if __name__ == "__main__":
    main()
