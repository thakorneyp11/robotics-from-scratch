"""Step 0: what can the Microduck's hardware do? Scripted (open-loop) jumps, optimised by CMA-ES.

The robot is 01's verified CPU sim (ducks.microduck.MicroduckSim, mode "reference": BAM M6
XL330 servos, scene.xml = the `groundcontact` robot, no backlash). There is no policy: a
14-number jump program writes the servos' position targets every 20 ms (50 Hz, 4 x 5 ms physics
steps, like the policies). Each objective is searched separately under three firmware current
limits: 1.0 A (the real robot), 1.75 A (Pollen's mjlab training default) and none.

Stance. The home pose does not stand open-loop (it tips forward in ~1 s; the policies balance
it). Everything starts from STANCE = home + hip pitch -0.025 + ankle 0.075 rad (left-leg
terms, mirrored on the right), which holds for 10 s under every limit (stance_check).

The jump program (JUMP_PARAMS, symmetric legs; deltas are from STANCE, left-leg convention):
  crouch   ramp to the crouch pose (hip, knee, ankle) over t_crouch, hold it t_hold
  push     step to the extension pose; knee and ankle switch d_knee / d_ankle after (or
           before) the hip. A step is a 20 ms ramp sampled at the control steps, so switch
           times act continuously, not in 20 ms quanta.
  land     t_land after the hip's push: step to the landing pose (the flight tuck too) and
           hold it to the end.
The horizontal jump uses the same 14 numbers: crouch and extension hip/ankle set the lean, and
t_hold lets the duck tip forward before it pushes.

Metrics are sampled at every 5 ms physics step. Flight = zero robot-floor contacts (any geom,
not only the feet), the first airborne run of >= 10 ms after the program starts. Apex gain
= the trunk's highest z inside that flight - the settled standing z; distance = the trunk's x
at touchdown - at takeoff (and the feet's). "Lands upright" = from touchdown, for 1.0 s only
the feet touch the floor, tilt stays < 20 deg and ends < 10 deg, and 0.5 s later tilt is still
< 20 deg (a slow topple passes a looser test).

Objectives (each x limit: SEEDS x GENERATIONS x POPSIZE rollouts): height = trunk apex gain;
rise = COM rise above its takeoff height (the ballistic jump: trunk apex rewards straight
legs as much as flight); distance = trunk x in flight. Each has an _upright twin that subtracts
a graded landing penalty and starts from its unconstrained run's best near-upright candidate.

Results are the best open-loop jumps found: lower bounds on what the hardware can do (a
closed-loop policy may beat them), not the hardware's true maximum.

Run (from this folder; resumable: finished runs are shards in data/ceiling_runs/):
  uv run --no-sync python ceiling.py               # search, re-check, render, chart, report
  uv run --no-sync python ceiling.py --selftest    # determinism + current-switch checks
"""

import argparse
import gc
import json
import math
import time
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import common  # noqa: F401  (headless GL setup; import before mujoco)
from common import compose, theme, video

import mujoco
import numpy as np
import pandas as pd
from ducks import microduck as md

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RUNS = DATA / "ceiling_runs"  # one parquet shard per CMA-ES run (resume = skip existing)
MEDIA = HERE / "media"
OUT = DATA / "ceiling.parquet"

CURRENTS: tuple[float | None, ...] = (1.0, 1.75, None)
CURRENT_LABEL = {1.0: "1.0 A (real robot)", 1.75: "1.75 A (mjlab default)", None: "no limit"}
OBJECTIVES = ("height", "height_upright", "rise", "rise_upright", "distance", "distance_upright")
BASE_OBJECTIVES = ("height", "rise", "distance")
METRIC = {"height": "apex_gain", "rise": "com_rise", "distance": "dist_trunk"}
SEEDS = (1, 2, 3, 4, 5, 6)  # pycma: seed 0 would mean "from the clock"
POPSIZE = 16
GENERATIONS = 80
SIGMA0 = 0.2  # in the [0, 1]-normalised parameter box
SIGMA_SEEDED = 0.1  # constrained runs start from the unconstrained run's best

CTRL_DT = md.SIM_DT * md.DECIMATION  # 0.02 s
G = 9.81
SETTLE_S = 0.6  # stand before the program (the sim starts 1 cm in the air)
MIN_FLIGHT_S = 0.01  # 2 physics steps
UPRIGHT_S, LATE_S = 1.0, 0.5
TILT_MAX, TILT_END, TILT_LATE = 20.0, 10.0, 20.0
FALL_STOP = 80.0  # deg: stop simulating, it is over
DQ_FLAG = 24.0  # rad/s: above ~(6 V + R I) / kt the 1.0 A limit can't hold (BAM duty clamp)

# left leg = actuators 0-4 (hip yaw, hip roll, hip pitch, knee, ankle); right = 9-13, mirrored
SIGN = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, -1, -1, -1, -1, -1], float)
L_ROLL, L_HIP, L_KNEE, L_ANKLE = 1, 2, 3, 4
R_OFF = 9
LEGS = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]


def sym(hip=0.0, knee=0.0, ankle=0.0, roll=0.0) -> np.ndarray:
    """A symmetric leg delta (left-leg convention; pose() mirrors the right leg)."""
    d = np.zeros(14)
    for o in (0, R_OFF):
        d[o + L_ROLL], d[o + L_HIP], d[o + L_KNEE], d[o + L_ANKLE] = roll, hip, knee, ankle
    return d


HOME = md.HOME.astype(np.float64)
STANCE_DELTA = sym(hip=-0.025, ankle=0.075)  # best of a 9x9 sweep held 10 s (max tilt 1.2 deg)
STANCE = HOME + SIGN * STANCE_DELTA

# (name, low, high, start): start is a hand-made squat jump (foot kept ~flat: knee = hip + ankle)
JUMP_PARAMS = [
    ("crouch_hip", -1.0, 1.2, 0.6),
    ("crouch_knee", -1.0, 1.4, 0.9),
    ("crouch_ankle", -1.0, 1.2, 0.3),
    ("t_crouch", 0.06, 0.6, 0.3),
    ("t_hold", 0.0, 0.5, 0.1),
    ("ext_hip", -1.4, 0.8, -0.5),
    ("ext_knee", -1.6, 0.8, -0.9),
    ("ext_ankle", -1.4, 0.8, -0.4),
    ("d_knee", -0.08, 0.08, 0.0),
    ("d_ankle", -0.08, 0.08, 0.0),
    ("land_hip", -1.0, 1.2, 0.2),
    ("land_knee", -1.0, 1.4, 0.3),
    ("land_ankle", -1.0, 1.2, 0.1),
    ("t_land", 0.02, 0.4, 0.12),
]
# one-foot landing (probe c): replaces the landing pose of a found jump; left = stance leg
LANDING_PARAMS = [
    ("t_land", 0.02, 0.4, 0.12),
    ("l_roll", -0.3, 0.3, 0.0), ("l_hip", -1.0, 1.2, 0.2), ("l_knee", -1.0, 1.4, 0.3),
    ("l_ankle", -1.0, 1.2, 0.1),
    ("r_roll", -0.3, 0.3, 0.0), ("r_hip", -1.0, 1.2, 0.6), ("r_knee", -1.0, 1.4, 1.0),
    ("r_ankle", -1.0, 1.2, 0.4),
]  # fmt: skip
# one-foot stance without a jump (probe c, control): shift the weight, then lift the right leg
STATIC_PARAMS = [
    ("l_roll", -0.3, 0.3, 0.1), ("l_hip", -0.6, 0.6, 0.0), ("l_knee", -0.6, 0.6, 0.0),
    ("l_ankle", -0.6, 0.6, 0.0),
    ("r_roll", -0.3, 0.3, -0.1), ("r_hip", -0.4, 1.2, 0.5), ("r_knee", -0.4, 1.4, 0.8),
    ("r_ankle", -0.4, 1.2, 0.3),
    ("t_shift", 0.1, 1.0, 0.4), ("t_lift", 0.02, 0.6, 0.2),
]  # fmt: skip


def denorm(spec, u) -> dict[str, float]:
    u = np.clip(np.asarray(u, float), 0, 1)
    return {n: lo + (hi - lo) * x for (n, lo, hi, _), x in zip(spec, u, strict=True)}


def norm(spec, p: dict) -> np.ndarray:
    return np.array([(p[n] - lo) / (hi - lo) for n, lo, hi, _ in spec])


def x0_of(spec) -> np.ndarray:
    return norm(spec, {n: s for n, _, _, s in spec})


# --- the programs ------------------------------------------------------------------------------
class Program:
    """targets(t): the 14 servo targets at program time t (t < 0: STANCE)."""

    lo = hi = None  # joint ranges, filled from the model

    @classmethod
    def pose(cls, delta: np.ndarray) -> np.ndarray:
        return np.clip(STANCE + SIGN * delta, cls.lo, cls.hi)


def _u(t: float, s) -> np.ndarray:
    """A step at time s, as a 20 ms ramp starting at s (vectorised over s)."""
    return np.clip((t - np.asarray(s)) / CTRL_DT, 0.0, 1.0)


class Jump(Program):
    def __init__(self, p: dict, landing: dict | None = None):
        self.p = p
        self.S = STANCE.copy()
        self.C = self.pose(sym(p["crouch_hip"], p["crouch_knee"], p["crouch_ankle"]))
        self.E = self.pose(sym(p["ext_hip"], p["ext_knee"], p["ext_ankle"]))
        lift = min(0.0, p["d_knee"], p["d_ankle"])
        tp = p["t_crouch"] + p["t_hold"] - lift  # the hip's push
        s = np.full(14, np.inf)
        for o in (0, R_OFF):
            s[o + L_HIP] = tp
            s[o + L_KNEE] = tp + p["d_knee"]
            s[o + L_ANKLE] = tp + p["d_ankle"]
        self.s_push, self.t_push = s, tp
        if landing is None:
            self.L = self.pose(sym(p["land_hip"], p["land_knee"], p["land_ankle"]))
            self.s_land = tp + p["t_land"]
        else:
            q = landing
            d = np.zeros(14)
            d[[L_ROLL, L_HIP, L_KNEE, L_ANKLE]] = q["l_roll"], q["l_hip"], q["l_knee"], q["l_ankle"]
            d[[R_OFF + L_ROLL, R_OFF + L_HIP, R_OFF + L_KNEE, R_OFF + L_ANKLE]] = (
                q["r_roll"], q["r_hip"], q["r_knee"], q["r_ankle"])  # fmt: skip
            self.L = self.pose(d)
            self.s_land = tp + q["t_land"]
        self.end = self.s_land + 0.3  # no flight by then: no jump

    def targets(self, t: float) -> np.ndarray:
        if t < 0:
            return self.S
        a = min(t / self.p["t_crouch"], 1.0)
        x = self.S + (self.C - self.S) * a
        before = self.s_land <= self.s_push  # landing switch comes first: skip the push
        ul = _u(t, self.s_land)
        up = np.where(
            np.isfinite(self.s_push),
            _u(t, np.where(np.isfinite(self.s_push), self.s_push, 0.0)),
            0.0,
        )
        push = x + (self.E - x) * up
        x = np.where(before, x, push)
        return x + (self.L - x) * ul


class StaticOneFoot(Program):
    def __init__(self, p: dict):
        self.p = p
        d = np.zeros(14)
        d[[L_ROLL, L_HIP, L_KNEE, L_ANKLE]] = p["l_roll"], p["l_hip"], p["l_knee"], p["l_ankle"]
        d[R_OFF + L_ROLL] = p["r_roll"]
        self.shift = self.pose(d)
        d2 = d.copy()
        d2[[R_OFF + L_HIP, R_OFF + L_KNEE, R_OFF + L_ANKLE]] = p["r_hip"], p["r_knee"], p["r_ankle"]
        self.lift = self.pose(d2)
        self.end = p["t_shift"] + p["t_lift"]

    def targets(self, t: float) -> np.ndarray:
        if t < 0:
            return STANCE
        a = min(t / self.p["t_shift"], 1.0)
        x = STANCE + (self.shift - STANCE) * a
        b = np.clip((t - self.p["t_shift"]) / self.p["t_lift"], 0.0, 1.0)
        return x + (self.lift - x) * b


# --- the one-leg hop (probe d) ------------------------------------------------------------------
# A one-foot equilibrium on the LEFT foot, taken from a closed-loop policy: 02's stage-A
# Rfs-OneFoot-Stand 1.75 A export data/training/onefoot_stand_1a75/iter_0600.onnx, replayed by
# replay.run (reference CPU sim, no backlash, foot = +1 = left, seed 0). HOP_SNAP = its qpos at
# control step 120 after the trigger (free joint xyz + quat, then the 14 joints); HOP_HOLD = the
# mean of its servo targets over steps 60-199 (std <= 0.014 rad: a static pose; targets past the
# joint ranges are clipped by Program.pose-style clipping in OneLegHop). Held open-loop from
# HOP_SNAP these targets keep the duck on its left foot at ~27 deg tilt at 1.0 A and 1.75 A
# (hop_stand_check); no open-loop ramp from STANCE to them was found (all fall), so the hop
# starts from this state, settled HOP_SETTLE_S under HOP_HOLD. The start state is the policy's.
HOP_SNAP = np.array([
    0.037015, 0.009001, 0.121226, 0.963673, -0.199344, -0.123718, 0.127634,
    -0.44385, 0.389137, -0.355452, -0.576969, -0.231608,
    0.690537, 0.026399, 1.804178, -0.216706,
    0.33335, -0.161024, -0.324357, -0.783348, -0.573974,
])  # fmt: skip
HOP_HOLD = np.array([
    -1.931258, 1.179454, -0.83059, -0.499581, -0.179832,
    0.35352, 0.107099, 1.779158, -0.22439,
    0.767092, -0.273457, -0.571766, -0.794859, -0.559984,
])  # fmt: skip
HOP_SETTLE_S = 0.6
HOP_TILT = 30.0  # the RL one-foot task's upright gate (TILT_MAX stays 20 for the jumps)
HOP_WIN = 2.5  # s of hold measured after touchdown
HOP_REACH = 0.5  # s after the push: flight must start by then
HOP_FLIGHTS = (0.02, 0.04, 0.06)  # minimum flight per objective (hop_f20, hop_f40, hop_f60)
HOP_RUNS = DATA / "ceiling_hop_runs"  # apart from RUNS: load_runs() / report.py never see them
HOP_OUT = DATA / "ceiling_hop.parquet"
# deltas on the LEFT (support) leg from HOP_HOLD; the right leg and head stay at HOP_HOLD
HOP_PARAMS = [
    ("c_roll", -0.4, 0.0, 0.0),
    ("c_hip", -0.6, 1.0, 0.1), ("c_knee", -0.6, 1.2, 0.2), ("c_ankle", -0.6, 1.0, 0.1),
    ("t_crouch", 0.06, 0.5, 0.2), ("t_hold", 0.0, 0.3, 0.05),
    ("e_roll", -0.4, 0.0, 0.0),
    ("e_hip", -1.2, 0.6, -0.1), ("e_knee", -1.4, 0.6, -0.2), ("e_ankle", -1.2, 0.6, -0.1),
    ("d_knee", -0.08, 0.08, 0.0), ("d_ankle", -0.08, 0.08, 0.0),
    ("t_land", 0.02, 0.4, 0.1),
    ("k_hip", -0.6, 1.0, 0.0), ("k_knee", -0.6, 1.2, 0.0), ("k_ankle", -0.6, 1.0, 0.0),
    ("t_tuck", 0.0, 0.2, 0.04),
    ("l_roll", -0.3, 0.0, 0.0), ("l_hip", -0.4, 0.4, 0.0), ("l_knee", -0.4, 0.6, 0.0),
    ("l_ankle", -0.4, 0.4, 0.0),
]  # fmt: skip


def hop_leg(roll=0.0, hip=0.0, knee=0.0, ankle=0.0) -> np.ndarray:
    d = np.zeros(14)
    d[[L_ROLL, L_HIP, L_KNEE, L_ANKLE]] = roll, hip, knee, ankle
    return d


class OneLegHop(Jump):
    """From the one-foot equilibrium (HOP_HOLD): crouch, push, tuck (t_land after the push)
    and land (t_tuck later) with the left leg only, on Jump's crouch / push / land timing; the
    right leg and the head stay as in HOP_HOLD."""

    def __init__(self, p: dict):
        self.p = p
        pose = lambda d: np.clip(HOP_HOLD + d, self.lo, self.hi)  # noqa: E731
        self.S = pose(np.zeros(14))
        self.C = pose(hop_leg(p["c_roll"], p["c_hip"], p["c_knee"], p["c_ankle"]))
        self.E = pose(hop_leg(p["e_roll"], p["e_hip"], p["e_knee"], p["e_ankle"]))
        self.L = pose(hop_leg(0.0, p["k_hip"], p["k_knee"], p["k_ankle"]))  # Jump's "land" = tuck
        self.L2 = pose(hop_leg(p["l_roll"], p["l_hip"], p["l_knee"], p["l_ankle"]))
        lift = min(0.0, p["d_knee"], p["d_ankle"])
        tp = p["t_crouch"] + p["t_hold"] - lift
        s = np.full(14, np.inf)
        s[L_ROLL], s[L_HIP], s[L_KNEE], s[L_ANKLE] = tp, tp, tp + p["d_knee"], tp + p["d_ankle"]
        self.s_push, self.t_push = s, tp
        self.s_land = tp + p["t_land"]
        self.s_land2 = self.s_land + p["t_tuck"]
        self.end = tp + HOP_REACH

    def targets(self, t: float) -> np.ndarray:
        if t < 0:
            return self.S
        x = super().targets(t)
        return x + (self.L2 - x) * _u(t, self.s_land2)


def hop_zero() -> dict:
    """The zero-push program: every delta 0 (it only holds HOP_HOLD)."""
    p = {n: 0.0 for n, *_ in HOP_PARAMS}
    p.update(t_crouch=0.2, t_hold=0.05, t_land=0.1)
    assert all(lo <= p[n] <= hi for n, lo, hi, _ in HOP_PARAMS)
    return p


def hop_start(b: "Bench") -> None:
    """reset() then put the duck in HOP_SNAP at rest, the servos at HOP_HOLD (clipped)."""
    sim = b.sim
    m, d = sim.model, sim.data
    reset(b)
    d.qpos[:] = HOP_SNAP
    d.qvel[:] = 0.0
    sim.bam_ctrl.reset(d.qpos)
    sim.bam_ctrl.q_target = np.clip(HOP_HOLD, Program.lo, Program.hi)
    mujoco.mj_forward(m, d)


# --- the sim -----------------------------------------------------------------------------------
@dataclass
class Bench:
    """One MicroduckSim, reused: reset() restores it bit-for-bit (selftest checks)."""

    sim: md.MicroduckSim
    fr0: np.ndarray
    dm0: np.ndarray
    legs_q: np.ndarray
    feet: list[int]
    floor: int
    robot_geoms: np.ndarray
    sole_verts: list[np.ndarray]  # each foot collision mesh's vertices, in its geom frame


def make_bench(backlash: bool = False) -> Bench:
    sim = md.MicroduckSim(md.Config(backlash=backlash, ort_threads=1))
    m = sim.model
    jr = np.array([m.jnt_range[m.actuator_trnid[i, 0]] for i in range(m.nu)])
    Program.lo, Program.hi = jr[:, 0], jr[:, 1]
    robot = np.array([m.geom_bodyid[i] != 0 for i in range(m.ngeom)])
    verts = []
    for g in sim.foot_geoms:
        mid = m.geom_dataid[g]
        a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        v = m.mesh_vert[a : a + n].astype(float)
        ga = m.mesh_graphadr[mid]  # the convex hull MuJoCo collides with: same lowest point
        if ga >= 0:
            nv = m.mesh_graph[ga]  # layout: numvert, numface, vert_edgeadr[nv], vert_globalid[nv]
            v = v[m.mesh_graph[ga + 2 + nv : ga + 2 + 2 * nv]]
        # keep the sole: vertices within 3 mm of the lowest, with the foot as it stands
        zw = sim.data.geom_xmat[g].reshape(3, 3)[2] @ v.T
        verts.append(v[zw <= zw.min() + 0.003].copy())
    return Bench(sim, m.dof_frictionloss.copy(), m.dof_damping.copy(),
                 np.array(sim.qpos_idx), list(sim.foot_geoms), sim.floor_geom, robot,
                 verts)  # fmt: skip


def set_current(b: Bench, limit: float | None) -> None:
    b.sim.bam_ctrl.model.actuator.max_current = limit
    b.sim.cfg.max_current = limit


def reset(b: Bench) -> None:
    sim = b.sim
    m, d = sim.model, sim.data
    mujoco.mj_resetData(m, d)
    m.dof_frictionloss[:] = b.fr0
    m.dof_damping[:] = b.dm0
    q = d.qpos
    q[sim.base_q : sim.base_q + 3] = 0.0, 0.0, md.TRUNK_Z0
    q[sim.base_q + 3 : sim.base_q + 7] = 1, 0, 0, 0
    q[sim.qpos_idx] = sim.default_pose
    sim.bam_ctrl.reset(d.qpos)
    sim.bam_ctrl.last_ts = 0.0
    sim.bam_ctrl.q_target = np.array(sim.default_pose, dtype=np.float64)
    sim.current = None
    mujoco.mj_forward(m, d)


def floor_contacts(b: Bench) -> tuple[int, int, int]:
    """(left foot, right foot, other robot geoms) touching the floor, this step."""
    d = b.sim.data
    if d.ncon == 0:
        return 0, 0, 0
    g = d.contact.geom[: d.ncon]
    other = np.where(g[:, 0] == b.floor, g[:, 1], np.where(g[:, 1] == b.floor, g[:, 0], -1))
    other = other[other >= 0]
    lf = int(np.any(other == b.feet[0]))
    rf = int(np.any(other == b.feet[1]))
    rest = int(np.sum((other != b.feet[0]) & (other != b.feet[1])))
    return lf, rf, rest


NAN2 = (float("nan"), float("nan"))  # sole heights are only read in flight


def sole_z(b: Bench) -> tuple[float, float]:
    """The lowest point of each sole (world z of the foot mesh's lowest vertex)."""
    d = b.sim.data
    return tuple(float((d.geom_xmat[g].reshape(3, 3)[2] @ v.T).min() + d.geom_xpos[g][2])
                 for g, v in zip(b.feet, b.sole_verts, strict=True))  # fmt: skip


def simulate(b: Bench, prog: Program, *, mode: str = "jump", record: bool = False) -> dict:
    """Settle in STANCE, run the program, stop once the outcome is decided. Per physics step:
    trunk pose, COM, foot contacts, current, torque, joint speed."""
    sim = b.sim
    d = sim.data
    if mode == "hop":
        hop_start(b)
    else:
        reset(b)
    steps = []
    rec = {"t": [], "qpos": [], "qvel": [], "torque": [], "ctrl": []} if record else None
    n_settle = round((HOP_SETTLE_S if mode == "hop" else SETTLE_S) / CTRL_DT)
    t_cap = prog.end + {"jump": 3.0, "hop": HOP_WIN}.get(mode, 2.5)
    k = -n_settle
    com_prev = d.subtree_com[sim.trunk_id].copy()
    stand = None
    flight_start = None
    flight = None  # (i_takeoff, i_touchdown) into steps
    airborne_run = 0
    t_decide = None
    while True:
        t = k * CTRL_DT
        if k == 0:
            stand = dict(z=float(d.qpos[sim.base_q + 2]), x=float(d.qpos[sim.base_q]),
                         com_z=float(d.subtree_com[sim.trunk_id][2]),
                         feet_x=float(np.mean([d.geom_xpos[g][0] for g in b.feet])),
                         sole_z=float(min(sole_z(b))))  # fmt: skip
        sim.bam_ctrl.q_target[:] = prog.targets(t)
        for j in range(md.DECIMATION):
            sim._physics_step(None)
            if k < 0:
                continue
            ts = t + (j + 1) * md.SIM_DT
            com = d.subtree_com[sim.trunk_id].copy()
            vcom = (com - com_prev) / md.SIM_DT
            com_prev = com
            lf, rf, rest = floor_contacts(b)
            steps.append((ts, d.qpos[sim.base_q], d.qpos[sim.base_q + 2], sim.tilt(), com[2],
                          vcom[0], vcom[2], lf, rf, rest,
                          d.geom_xpos[b.feet[0]][0], d.geom_xpos[b.feet[1]][0],
                          *(sole_z(b) if lf + rf + rest == 0 else NAN2)))  # fmt: skip
            steps[-1] = (*steps[-1], np.abs(sim.current), np.abs(d.actuator_force),
                         np.abs(d.qvel[sim.qvel_idx]))  # fmt: skip
            if record:
                rec["t"].append(SETTLE_S + ts)
                rec["qpos"].append(d.qpos.copy())
                rec["qvel"].append(d.qvel.copy())
                rec["torque"].append(d.ctrl.copy())
                rec["ctrl"].append(sim.bam_ctrl.q_target.copy())
            if mode == "jump" and flight is None:
                if lf + rf + rest == 0:
                    if airborne_run == 0:
                        flight_start = len(steps) - 1
                    airborne_run += 1
                else:
                    if airborne_run * md.SIM_DT >= MIN_FLIGHT_S - 1e-9:
                        flight = (flight_start, len(steps) - 1)
                        t_decide = ts + UPRIGHT_S + LATE_S
                    airborne_run = 0
        if k >= 0:
            if steps and steps[-1][3] > FALL_STOP:
                break
            if mode == "jump":
                if flight is None and t > prog.end:
                    break
                if t_decide is not None and t >= t_decide:
                    break
            if t >= t_cap:
                break
        k += 1
    out = _hop_metrics(steps, stand, prog) if mode == "hop" else _metrics(steps, stand, flight,
                                                                              mode)  # fmt: skip
    if record:
        out["record"] = {key: np.array(v) for key, v in rec.items()}
        out["stand"] = stand
    return out


def _metrics(steps, stand, flight, mode) -> dict:
    cols = list(zip(*steps, strict=True))
    (ts, x, z, tilt, comz, vx, vz, lf, rf, rest, lfx, rfx, lfz, rfz) = (np.array(c) for c in
                                                                         cols[:14])  # fmt: skip
    cur, tau, dq = (np.array(c) for c in cols[14:])
    out = {
        "z_stand": stand["z"],
        "peak_current": cur.max(0)[LEGS].max(),
        "peak_current_joint": cur.max(0),
        "peak_torque": tau.max(0)[LEGS].max(),
        "peak_torque_joint": tau.max(0),
        "max_dq": dq.max(0).max(),
        "max_dq_joint": dq.max(0),
        "max_tilt_all": float(tilt.max()),
        "sim_s": float(ts[-1]),
    }
    out["dq_flag"] = bool(out["max_dq"] > DQ_FLAG)
    if mode == "static":
        single = (lf == 1) & (rf == 0) & (rest == 0) & (tilt < TILT_MAX)
        out["one_foot_s"] = _longest(single) * md.SIM_DT
        out["one_foot_frac"] = float(single.mean())
        return out
    # ballistic shaping (before the first touchdown): what the COM velocity would buy
    i_end = flight[1] if flight else len(ts)
    up = np.maximum(vz[:i_end], 0)
    out["ballistic_gain_max"] = float((up**2 / (2 * G)).max()) if i_end else 0.0
    out["ballistic_range_max"] = float((2 * up * np.maximum(vx[:i_end], 0) / G).max()) if i_end \
        else 0.0  # fmt: skip
    out["flight"] = flight is not None
    nan = float("nan")
    keys = ("flight_time", "t_takeoff", "t_touchdown", "apex_gain", "com_apex_gain", "com_rise",
            "com_vz_takeoff", "ballistic_takeoff", "foot_clearance", "dist_trunk", "dist_feet",
            "land_feet_x", "landing_tilt", "max_tilt_after", "end_tilt", "late_tilt",
            "nonfoot_after", "one_foot_touchdown", "one_foot_s", "one_foot_frac")  # fmt: skip
    out.update(dict.fromkeys(keys, nan))
    out["upright"] = False
    if flight is None:
        return out
    a, td = flight
    fz = np.minimum(lfz, rfz)
    feet_x = (lfx + rfx) / 2
    i_up = min(td + round(UPRIGHT_S / md.SIM_DT), len(ts) - 1)
    i_late = min(td + round((UPRIGHT_S + LATE_S) / md.SIM_DT), len(ts) - 1)
    complete = i_late == td + round((UPRIGHT_S + LATE_S) / md.SIM_DT)
    win = slice(td, i_up + 1)
    vz_to = float(vz[max(a - 1, 0)])
    single = (lf[td:] == 1) & (rf[td:] == 0) & (rest[td:] == 0) & (tilt[td:] < TILT_MAX)
    out.update(
        flight_time=(td - a) * md.SIM_DT,
        t_takeoff=float(ts[a]),
        t_touchdown=float(ts[td]),
        apex_gain=float(z[a:td].max() - stand["z"]),
        com_apex_gain=float(comz[a:td].max() - stand["com_z"]),
        com_rise=float(comz[a:td].max() - comz[max(a - 1, 0)]),
        com_vz_takeoff=vz_to,
        ballistic_takeoff=max(vz_to, 0) ** 2 / (2 * G),
        foot_clearance=float(fz[a:td].max() - stand["sole_z"]),
        dist_trunk=float(x[td] - x[a]),
        dist_feet=float(feet_x[td] - feet_x[a]),
        land_feet_x=float(feet_x[td] - stand["feet_x"]),
        landing_tilt=float(tilt[td]),
        max_tilt_after=float(tilt[win].max()),
        end_tilt=float(tilt[i_up]),
        late_tilt=float(tilt[i_late]) if complete else 90.0,
        nonfoot_after=int(rest[win].sum()),
        one_foot_touchdown=bool(lf[td] + rf[td] == 1),
        one_foot_s=_longest(single) * md.SIM_DT,
        one_foot_frac=float(((lf[win] + rf[win]) == 1).mean()),
    )
    out["upright"] = bool(complete and out["nonfoot_after"] == 0
                          and out["max_tilt_after"] < TILT_MAX and out["end_tilt"] < TILT_END
                          and out["late_tilt"] < TILT_LATE)  # fmt: skip
    return out


def _hop_metrics(steps, stand, prog: OneLegHop) -> dict:
    """The one-leg hop. Flight = the longest whole-robot airborne run (>= MIN_FLIGHT_S) that
    starts between one control step before the push and prog.end (blips while the program
    shifts or crouches do not count). Hold = from touchdown, the longest run of only the left
    foot on the floor with tilt < HOP_TILT, cut at the first right-foot or non-foot contact
    after touchdown; hold_contact_s is the same without the tilt gate. stays = the hold lasts
    to the end of the HOP_WIN window."""
    cols = list(zip(*steps, strict=True))
    (ts, x, z, tilt, comz, vx, vz, lf, rf, rest, lfx, rfx, lfz, rfz) = (np.array(c) for c in
                                                                         cols[:14])  # fmt: skip
    cur, tau, dq = (np.array(c) for c in cols[14:])
    nan = float("nan")
    out = {
        "z_stand": stand["z"], "com_stand": stand["com_z"],
        "peak_current": cur.max(0)[LEGS].max(), "peak_current_joint": cur.max(0),
        "peak_torque": tau.max(0)[LEGS].max(), "max_dq": dq.max(0).max(),
        "max_tilt_all": float(tilt.max()), "sim_s": float(ts[-1]), "flight": False,
        "flight_time": 0.0, "t_takeoff": nan, "t_touchdown": nan, "com_rise": nan,
        "com_vz_takeoff": nan, "ballistic_takeoff": nan, "foot_clearance": nan,
        "rf_pre": 0, "hold_s": 0.0,
        "hold_contact_s": 0.0, "hold_start_s": nan, "stays": False, "win_s": 0.0,
        "max_tilt_after": nan, "end_tilt": nan, "rf_after": nan, "nonfoot_after": nan,
    }  # fmt: skip
    out["dq_flag"] = bool(out["max_dq"] > DQ_FLAG)
    # from the program start: time until anything but the left foot alone, upright, holds
    bad = ~((lf == 1) & (rf == 0) & (rest == 0) & (tilt < HOP_TILT)) & ((lf + rf + rest) > 0)
    out["surv_s"] = float(ts[np.argmax(bad)] if bad.any() else ts[-1])
    air = (lf + rf + rest) == 0
    t0, t1 = prog.t_push - CTRL_DT, prog.end
    runs, i = [], 0
    while i < len(ts):
        if air[i]:
            j = i
            while j < len(ts) and air[j]:
                j += 1
            # a hop: the COM moves up at take-off and rises in flight (a topple also lifts
            # the foot off the floor, with the COM going down: 100 % of a pilot's "flights")
            rise = comz[i:j].max() - comz[max(i - 1, 0)]
            long = (j - i) * md.SIM_DT >= MIN_FLIGHT_S - 1e-9
            if t0 <= ts[i] <= t1 and long and j < len(ts) and vz[max(i - 1, 0)] > 0 < rise:
                runs.append((j - i, i, j))
            i = j
        else:
            i += 1
    out["n_airborne_runs"] = len(runs)
    n, a, td = max(runs) if runs else (0, len(ts), len(ts))
    # from the push to the take-off: right-foot steps, and the COM's ballistic gain while the
    # left foot alone touches (no tilt gate), up to the first other contact
    idx = np.arange(len(ts))
    push = (ts >= t0) & (idx < a)
    out["rf_pre"] = int(rf[push].sum())
    other = push & ((rf == 1) | (rest > 0))
    i_other = int(np.argmax(other)) if other.any() else a
    up = np.maximum(vz[push & (idx < i_other) & (lf == 1)], 0)
    out["ballistic_gain_max"] = float((up**2 / (2 * G)).max()) if len(up) else 0.0
    out["vz_push_max"] = float(np.sqrt(2 * G * out["ballistic_gain_max"]))
    if not runs:
        return out
    i_win = min(td + round(HOP_WIN / md.SIM_DT), len(ts))
    w = slice(td, i_win)
    other = (rf[w] == 1) | (rest[w] > 0)
    cut = int(np.argmax(other)) if other.any() else i_win - td
    only_left = (lf[w] == 1) & ~other
    upright = only_left & (tilt[w] < HOP_TILT)
    hold = _longest(upright[:cut])
    k0 = 0
    if hold:
        run = 0
        for k, v in enumerate(upright[:cut]):
            run = run + 1 if v else 0
            if run == hold:
                k0 = k - hold + 1
                break
    vz_to = float(vz[max(a - 1, 0)])
    fz = np.minimum(lfz, rfz)
    out.update(
        flight=True, flight_time=n * md.SIM_DT, t_takeoff=float(ts[a]), t_touchdown=float(ts[td]),
        com_rise=float(comz[a:td].max() - comz[max(a - 1, 0)]), com_vz_takeoff=vz_to,
        ballistic_takeoff=max(vz_to, 0) ** 2 / (2 * G),
        foot_clearance=float(np.nanmax(fz[a:td]) - stand["sole_z"]),
        hold_s=hold * md.SIM_DT, hold_contact_s=_longest(only_left[:cut]) * md.SIM_DT,
        hold_start_s=k0 * md.SIM_DT, win_s=(i_win - td) * md.SIM_DT,
        stays=bool(hold and k0 + hold == i_win - td and i_win - td == round(HOP_WIN / md.SIM_DT)),
        max_tilt_after=float(tilt[w].max()), end_tilt=float(tilt[i_win - 1]),
        rf_after=int(rf[w].sum()), nonfoot_after=int((rest[w] > 0).sum()),
    )  # fmt: skip
    return out


def _longest(mask: np.ndarray) -> int:
    best = run = 0
    for v in mask:
        run = run + 1 if v else 0
        best = max(best, run)
    return best


def landing_penalty(r: dict) -> float:
    """Graded, in metres: 2 mm per degree over a bound, 5 mm per non-foot contact step."""
    relu = lambda v: max(0.0, v)  # noqa: E731
    if not r["flight"]:
        return 0.05 + 0.002 * relu(r["max_tilt_all"] - TILT_MAX)
    return (0.002 * (relu(r["max_tilt_after"] - TILT_MAX) + relu(r["end_tilt"] - TILT_END)
                     + relu(r["late_tilt"] - TILT_LATE))
            + 0.005 * min(r["nonfoot_after"], 20))  # fmt: skip


def fitness(objective: str, r: dict) -> float:
    """What CMA-ES maximises (the true metrics are stored apart). No flight: -5 cm plus the
    ballistic gain/range the COM velocity reached, so a near-jump beats standing still."""
    if objective.startswith("height"):
        base = r["apex_gain"] if r["flight"] else -0.05 + r["ballistic_gain_max"]
    elif objective.startswith("rise"):
        base = r["com_rise"] if r["flight"] else -0.05 + r["ballistic_gain_max"]
    elif objective.startswith("distance"):
        base = r["dist_trunk"] if r["flight"] else -0.05 + r["ballistic_range_max"]
    elif objective == "one_foot":
        if not r["flight"]:
            return -1.0 + r["ballistic_gain_max"]
        return r["one_foot_s"] + 0.2 * r["one_foot_frac"]
    elif objective == "static":
        return r["one_foot_s"] + 0.1 * r["one_foot_frac"]
    elif objective.startswith("hop_f"):
        return hop_fitness(r, int(objective[5:]) / 1000)
    elif objective == "hop_rise":  # stage 1: take-off only, the rise objective's shaping
        return float(r["com_rise"] if r["flight"] else -0.05 + r["ballistic_gain_max"])
    else:
        raise ValueError(objective)
    if objective.endswith("_upright"):
        base -= landing_penalty(r)
    return float(base)


def hop_fitness(r: dict, min_flight: float) -> float:
    """Stage 2 (hop_f20/40/60, seeded from hop_rise). Tiers, each strictly worse than the
    next: no hop (graded by the push's ballistic gain) < a hop under min_flight (graded by
    flight time) < enough flight (the hold, s, + a little for foot-only contact at any tilt).
    A take-off with the right foot down (between push and take-off) costs 0.5."""
    if not r["flight"]:
        return float(-2.0 + 0.9 * min(r["ballistic_gain_max"] / 0.005, 1.0))
    if r["flight_time"] < min_flight - 1e-9:
        f = -1.0 + 0.8 * r["flight_time"] / min_flight + 0.05 * min(r["hold_s"], 2.0)
    else:
        f = min(r["hold_s"], HOP_WIN) + 0.1 * r["stays"] + 0.1 * r["hold_contact_s"] / HOP_WIN
    return float(f - 0.5 * (r["rf_pre"] > 0))


def upright_fitness(row: pd.Series, objective: str) -> float:
    """fitness(objective + "_upright") of a stored candidate (warm starts)."""
    return fitness(f"{objective}_upright", row.to_dict())


# --- the search (one CMA-ES run per worker task) ----------------------------------------------
_BENCH: Bench | None = None


def _init_worker() -> None:
    global _BENCH
    _BENCH = make_bench()


def evaluate(b: Bench, objective: str, params: dict, limit, landing=None, record=False) -> dict:
    set_current(b, limit)
    if objective == "static":
        r = simulate(b, StaticOneFoot(params), mode="static", record=record)
    elif objective.startswith("hop"):
        r = simulate(b, OneLegHop(params), mode="hop", record=record)
    else:
        r = simulate(b, Jump(params, landing), record=record)
    r["fitness"] = fitness(objective, r)
    return r


def run_name(objective: str, limit, seed: int) -> str:
    return f"{objective}_{'none' if limit is None else f'{limit:.2f}A'}_s{seed}"


def cma_run(task: dict) -> str:
    """One CMA-ES run, every candidate a row. Writes RUNS/<name>.parquet; skips if present."""
    import cma

    name = task["name"]
    runs_dir = HOP_RUNS if task["objective"].startswith("hop") else RUNS
    path = runs_dir / f"{name}.parquet"
    if path.exists():
        return name
    b = _BENCH
    spec = {"static": STATIC_PARAMS, "one_foot": LANDING_PARAMS}.get(task["objective"], JUMP_PARAMS)
    if task["objective"].startswith("hop"):
        spec = HOP_PARAMS
    x0 = np.array(task.get("x0") if task.get("x0") is not None else x0_of(spec))
    es = cma.CMAEvolutionStrategy(
        x0, task.get("sigma0", SIGMA0),
        {"bounds": [0, 1], "popsize": task["popsize"], "seed": task["seed"],
         "maxiter": task["gens"], "verbose": -9},
    )  # fmt: skip
    rows = []
    t0 = time.perf_counter()
    gen = 0
    landing_base = task.get("base_params")
    while not es.stop() and gen < task["gens"]:
        X = es.ask()
        fs = []
        for i, u in enumerate(X):
            p = denorm(spec, u)
            if task["objective"] == "one_foot":
                r = evaluate(b, "one_foot", landing_base, task["limit"], landing=p)
            else:
                r = evaluate(b, task["objective"], p, task["limit"])
            fs.append(-r["fitness"])
            rows.append({"run": name, "objective": task["objective"],
                         "limit": np.nan if task["limit"] is None else task["limit"],
                         "seed": task["seed"], "gen": gen, "idx": i, "u": np.asarray(u),
                         "params": json.dumps(p),
                         "base_params": json.dumps(landing_base) if landing_base else None,
                         **_scalars(r)})  # fmt: skip
        es.tell(X, fs)
        gen += 1
    df = pd.DataFrame(rows)
    df["wall_s"] = time.perf_counter() - t0
    runs_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    gc.collect()
    return name


def _scalars(r: dict) -> dict:
    out = {}
    for k, v in r.items():
        if k in ("record", "stand"):
            continue
        out[k] = np.asarray(v, float) if isinstance(v, np.ndarray) else v
    return out


def search(workers: int, gens: int, seeds: tuple[int, ...], popsize: int) -> None:
    """Phase 1: unconstrained objectives; phase 2: the _upright ones, each started from the
    candidate of its unconstrained run (same limit, same seed) with the best _upright fitness;
    phase 3: one-foot probes."""
    ctx = get_context("spawn")
    with ctx.Pool(workers, initializer=_init_worker, maxtasksperchild=4) as pool:
        base = dict(popsize=popsize, gens=gens)
        t1 = [dict(base, objective=o, limit=c, seed=s, name=run_name(o, c, s))
              for o in BASE_OBJECTIVES for c in CURRENTS for s in seeds]  # fmt: skip
        for n in pool.imap_unordered(cma_run, t1):
            print("done", n, flush=True)
        t2 = []
        for o in BASE_OBJECTIVES:
            for c in CURRENTS:
                for s in seeds:
                    df = pd.read_parquet(RUNS / f"{run_name(o, c, s)}.parquet")
                    fu = df.apply(upright_fitness, axis=1, objective=o)
                    u = df.loc[fu.idxmax(), "u"]
                    t2.append(dict(base, objective=f"{o}_upright", limit=c, seed=s,
                                   x0=list(u), sigma0=SIGMA_SEEDED,
                                   name=run_name(f"{o}_upright", c, s)))  # fmt: skip
        for n in pool.imap_unordered(cma_run, t2):
            print("done", n, flush=True)
        # one-foot probes at the real robot's limit: (1) no jump, (2) landing a found jump
        t3 = [dict(popsize=popsize, gens=40, objective="static", limit=1.0, seed=s,
                   name=run_name("static", 1.0, s)) for s in seeds[:2]]  # fmt: skip
        jump = one_foot_base(load_runs())
        if jump is not None:
            t3 += [dict(popsize=popsize, gens=40, objective="one_foot", limit=1.0, seed=s,
                        base_params=jump, name=run_name("one_foot", 1.0, s))
                   for s in seeds[:2]]  # fmt: skip
        for n in pool.imap_unordered(cma_run, t3):
            print("done", n, flush=True)


HOP_LIMITS = (1.0, 1.75)
HOP_RISE_LIMITS = (1.0, 1.75, None)  # stage 1 also without a limit: is it the current?


def hop_objectives(flights=HOP_FLIGHTS) -> list[str]:
    return [f"hop_f{round(1000 * f)}" for f in flights]


def hop_search(workers: int, gens: int, seeds: tuple[int, ...], popsize: int) -> None:
    """Probe d, the one-leg hop (shards in HOP_RUNS). Stage 1: hop_rise (take-off only) at
    HOP_RISE_LIMITS. Stage 2: hop_f20/40/60 at HOP_LIMITS, each started from its stage-1 run's
    (same limit, same seed) candidate with the best stage-2 fitness, at SIGMA_SEEDED."""
    base = dict(popsize=popsize, gens=gens)
    with get_context("spawn").Pool(workers, initializer=_init_worker, maxtasksperchild=4) as pool:
        t1 = [dict(base, objective="hop_rise", limit=c, seed=s, name=run_name("hop_rise", c, s))
              for c in HOP_RISE_LIMITS for s in seeds]  # fmt: skip
        for n in pool.imap_unordered(cma_run, t1):
            print("done", n, flush=True)
        t2 = []
        for o in hop_objectives():
            for c in HOP_LIMITS:
                for s in seeds:
                    df = pd.read_parquet(HOP_RUNS / f"{run_name('hop_rise', c, s)}.parquet")
                    f = df.apply(lambda row, o=o: fitness(o, row.to_dict()), axis=1)
                    t2.append(dict(base, objective=o, limit=c, seed=s, sigma0=SIGMA_SEEDED,
                                   x0=list(df.loc[f.idxmax(), "u"]),
                                   name=run_name(o, c, s)))  # fmt: skip
        for n in pool.imap_unordered(cma_run, t2):
            print("done", n, flush=True)


def hop_stand_check(b: Bench, limit, seconds: float = 10.0) -> dict:
    """HOP_HOLD held open-loop from HOP_SNAP (no program): longest left-foot-only run with
    tilt < HOP_TILT, and the tilt range."""
    set_current(b, limit)
    hop_start(b)
    sim = b.sim
    tgt = np.clip(HOP_HOLD, Program.lo, Program.hi)
    run = best = 0
    tilts, peak = [], 0.0
    for _ in range(round(seconds / CTRL_DT)):
        sim.bam_ctrl.q_target[:] = tgt
        for _ in range(md.DECIMATION):
            sim._physics_step(None)
            lf, rf, rest = floor_contacts(b)
            ok = lf == 1 and rf == 0 and rest == 0 and sim.tilt() < HOP_TILT
            run = run + 1 if ok else 0
            best = max(best, run)
            tilts.append(sim.tilt())
            peak = max(peak, float(np.abs(sim.current)[LEGS].max()))
    return {"limit": limit, "seconds": seconds, "one_foot_s": best * md.SIM_DT,
            "min_tilt": float(min(tilts)), "max_tilt": float(max(tilts)),
            "end_tilt": float(tilts[-1]), "peak_current": peak}  # fmt: skip


def hop_trace(b: Bench, p: dict, limit) -> tuple[pd.DataFrame, dict]:
    """Re-run a hop with record=True and replay its qpos/qvel through mj_forward: per physics
    step, contacts, both soles' lowest z, COM z and tilt (the lifted foot really stayed up?)."""
    r = evaluate(b, "hop_f20", p, limit, record=True)
    sim = b.sim
    m, d = sim.model, sim.data
    rows = []
    for t, q, v in zip(r["record"]["t"], r["record"]["qpos"], r["record"]["qvel"], strict=True):
        d.qpos[:], d.qvel[:] = q, v
        mujoco.mj_forward(m, d)
        lz, rz = sole_z(b)
        rows.append(dict(t=t - HOP_SETTLE_S, lf=floor_contacts(b)[0], rf=floor_contacts(b)[1],
                         rest=floor_contacts(b)[2], left_sole_z=lz, right_sole_z=rz,
                         com_z=float(d.subtree_com[sim.trunk_id][2]), tilt=sim.tilt()))  # fmt: skip
    return pd.DataFrame(rows), r


def hop_report() -> None:
    """Sanity checks, stage 1 (take-off) and, per flight threshold x limit, the longest hold
    among ALL hop candidates at that limit (whichever run found them), into HOP_OUT."""
    df = pd.concat([pd.read_parquet(p) for p in sorted(HOP_RUNS.glob("*.parquet"))],
                   ignore_index=True)  # fmt: skip
    df["limit_key"] = df.limit.map(lambda v: "none" if pd.isna(v) else f"{v:.2f}A")
    lim_of = {"none": None, "1.00A": 1.0, "1.75A": 1.75}
    b = make_bench()
    rows = []
    for c in HOP_LIMITS:
        st = hop_stand_check(b, c)
        z = evaluate(b, "hop_f20", hop_zero(), c)
        rows += [{"kind": "hop_stand", **st}, {"kind": "hop_zero", "limit": c, **_scalars(z)}]
        print(f"zero push {c} A: HOP_HOLD held {st['one_foot_s']:.2f} s of 10 on the left foot "
              f"(tilt {st['min_tilt']:.1f}-{st['max_tilt']:.1f}, I max {st['peak_current']:.2f} "
              f"A); zero program: hop {z['flight']}, max tilt {z['max_tilt_all']:.1f}")  # fmt: skip
    walls = df.groupby("run").wall_s.first()
    print(f"\n{len(df)} hop rollouts in {len(walls)} runs, {walls.sum() / 60:.1f} core-min "
          f"({1000 * walls.sum() / len(df):.1f} ms per rollout)")  # fmt: skip
    print(
        "\nstage 1, hop_rise (take-off only): genuine hops = airborne >= 10 ms with the COM rising"
    )
    for key, sub in df[df.objective == "hop_rise"].groupby("limit_key"):
        fl = sub[sub.flight]
        best = sub.loc[sub.ballistic_gain_max.idxmax()]
        pj = np.asarray(best.peak_current_joint)
        ft = 1000 * fl.flight_time.max() if len(fl) else 0.0
        rise = 100 * fl.com_rise.max() if len(fl) else float("nan")
        print(f"  {key:6s} {len(sub)} rollouts, {len(fl)} hops, longest {ft:.0f} ms, "
              f"best rise {rise:.2f} cm; best push: "
              f"v_z {best.vz_push_max:.3f} m/s (v^2/2g {100 * best.ballistic_gain_max:.2f} cm), "
              f"I max {best.peak_current:.2f} A, joints at >= 98 % of it: "
              f"{[md.JOINTS[i] for i in LEGS if pj[i] >= 0.98 * best.peak_current]}")  # fmt: skip
        rows.append({"kind": "hop_rise_best", "limit_key": key, "n": len(sub), "n_hops": len(fl),
                     **{k: best[k] for k in ("vz_push_max", "ballistic_gain_max",
                                              "peak_current", "params")}})  # fmt: skip
    print(f"\n{'flight':>6s} {'limit':6s} {'hold':>6s} {'contact':>7s} {'stays':>5s} "
          f"{'fly ms':>6s} {'rise cm':>7s} {'v2/2g':>6s} {'I max':>5s} {'tilt max':>8s} "
          f"{'end':>5s} {'n ok':>6s} {'n>=1s':>6s}  found by")  # fmt: skip
    for o in hop_objectives():
        fmin = int(o[5:]) / 1000
        for key in sorted(set(df.limit_key)):
            sub = df[df.limit_key == key]
            ok = sub[sub.flight & (sub.flight_time >= fmin - 1e-9) & (sub.rf_pre == 0)]
            n1 = int((ok.hold_s >= 1.0).sum())
            if not len(ok):
                print(f"{1000 * fmin:4.0f}ms {key:6s}  no candidate hopped >= {1000 * fmin:.0f} ms "
                      f"({len(sub)} candidates)")  # fmt: skip
                rows.append({"kind": "hop_best", "objective": o, "limit_key": key, "n_ok": 0})
                continue
            row = ok.loc[ok.hold_s.idxmax()]
            p = json.loads(row.params)
            r = evaluate(b, o, p, lim_of[key])  # re-check in this process
            assert r["hold_s"] == row.hold_s, (r["hold_s"], row.hold_s)
            print(f"{1000 * fmin:4.0f}ms {key:6s} {r['hold_s']:6.3f} {r['hold_contact_s']:7.3f} "
                  f"{r['stays']!s:>5s} {1000 * r['flight_time']:6.0f} {100 * r['com_rise']:7.2f} "
                  f"{100 * r['ballistic_takeoff']:6.2f} {r['peak_current']:5.2f} "
                  f"{r['max_tilt_after']:8.1f} {r['end_tilt']:5.1f} {len(ok):6d} {n1:6d}  "
                  f"{row.run} gen {row.gen:.0f}")  # fmt: skip
            rows.append({"kind": "hop_best", "objective": o, "limit_key": key, "run": row.run,
                         "gen": row.gen, "params": row.params, "n_ok": len(ok), "n_hold_1s": n1,
                         **_scalars(r)})  # fmt: skip
    cand = df.assign(kind="candidate")
    fin = pd.DataFrame(rows)
    for frame in (cand, fin):
        for col in ("u", "peak_current_joint"):
            if col in frame:
                frame[col] = frame[col].map(lambda v: None if v is None or isinstance(v, float)
                                            else [float(x) for x in v])  # fmt: skip
    pd.concat([cand, fin], ignore_index=True).to_parquet(HOP_OUT)
    print("wrote", HOP_OUT)


def one_foot_base(df: pd.DataFrame) -> dict | None:
    """The jump the one-foot probe lands: the best (a) jump at 1.0 A, the highest trunk apex
    with any landing (its own landing pose is then replaced). None if nothing flew."""
    br = best_rows(df, "height")
    br = br[br.limit_key == "1.00A"]
    return json.loads(br.iloc[0].params) if len(br) else None


def load_runs() -> pd.DataFrame:
    df = pd.concat([pd.read_parquet(p) for p in sorted(RUNS.glob("*.parquet"))],
                   ignore_index=True)  # fmt: skip
    df["limit_key"] = df.limit.map(lambda v: "none" if pd.isna(v) else f"{v:.2f}A")
    mtime = {p.stem: p.stat().st_mtime for p in RUNS.glob("*.parquet")}
    df["t_end"] = df.run.map(mtime)  # when the shard was written (wall-clock span in report)
    return df


def best_rows(df: pd.DataFrame, objective: str) -> pd.DataFrame:
    """Per limit, the best candidate. Plain objectives: max metric among flights of their own
    runs (equal budgets). _upright: max metric among ALL upright candidates at that limit,
    whichever jump run found them (upright landings are rare; any one measured counts)."""
    metric = METRIC.get(objective.removesuffix("_upright"))
    if objective.endswith("_upright"):
        pool = df[df.objective.isin(OBJECTIVES)]
        pool = pool[pool.upright.fillna(False).astype(bool)]
    elif objective in BASE_OBJECTIVES:
        pool = df[(df.objective == objective) & df.flight]
    else:
        pool = df[df.objective == objective]
        metric = "fitness"
    idx = pool.groupby("limit_key")[metric].idxmax()
    return pool.loc[idx.values]


# --- checks ------------------------------------------------------------------------------------
def stance_check(b: Bench, limit, seconds: float = 10.0, pose=None) -> dict:
    """Hold `pose` (default STANCE) open-loop; t_tilt20 = first time tilt passes 20 deg."""
    set_current(b, limit)
    reset(b)
    sim = b.sim
    tilts = []
    pose = STANCE if pose is None else pose
    for _ in range(round(seconds / CTRL_DT)):
        sim.bam_ctrl.q_target[:] = pose
        for _ in range(md.DECIMATION):
            sim._physics_step(None)
        tilts.append(sim.tilt())
    over = np.nonzero(np.array(tilts) > 20.0)[0]
    return {"limit": limit, "max_tilt": float(max(tilts)), "end_tilt": float(tilts[-1]),
            "z_end": float(sim.data.qpos[sim.base_q + 2]),
            "t_tilt20": float((over[0] + 1) * CTRL_DT) if len(over) else float("nan")}  # fmt: skip


def selftest() -> None:
    """Reset == fresh sim, and switching max_current on one sim == a fresh Config sim."""
    p = denorm(JUMP_PARAMS, x0_of(JUMP_PARAMS))
    b = make_bench()
    r1 = evaluate(b, "height", p, 1.0)
    r2 = evaluate(b, "height", p, None)
    r3 = evaluate(b, "height", p, 1.0)
    fresh = md.MicroduckSim(md.Config(max_current=1.0, ort_threads=1))
    bf = Bench(fresh, fresh.model.dof_frictionloss.copy(), fresh.model.dof_damping.copy(),
               b.legs_q, b.feet, b.floor, b.robot_geoms, b.sole_verts)  # fmt: skip
    r4 = simulate(bf, Jump(p))
    for k in ("apex_gain", "flight_time", "peak_current", "max_dq", "z_stand"):
        print(f"{k:14s} 1.0A {r1[k]!s:24s} none {r2[k]!s:24s} again {r3[k]!s:24s} fresh {r4[k]!s}")
        assert r1[k] == r3[k] or (math.isnan(r1[k]) and math.isnan(r3[k])), k
        assert r1[k] == r4[k] or (math.isnan(r1[k]) and math.isnan(r4[k])), k
    assert r1["peak_current"] <= 1.0 + 1e-9 or r1["dq_flag"]
    t = time.perf_counter()
    n = 20
    for _ in range(n):
        r = evaluate(b, "height", p, 1.0)
    dt = (time.perf_counter() - t) / n
    print(f"per rollout {dt * 1e3:.1f} ms ({r['sim_s'] + SETTLE_S:.2f} s simulated)")
    for c in CURRENTS:
        print("stance", stance_check(b, c))
    print("selftest ok")


def finals(df: pd.DataFrame) -> pd.DataFrame:
    """Re-evaluate every best in a fresh process state, replay it under the other limits
    (cross) and on the backlash robot (backlash), hold the stance (stance)."""
    b = make_bench()
    rows = []
    for c in CURRENTS:
        rows.append({"kind": "stance", **stance_check(b, c)})
        rows.append({"kind": "stance_home", **stance_check(b, c, seconds=4.0, pose=HOME)})
    bests = {}
    for o in (*OBJECTIVES, "static", "one_foot"):
        br = best_rows(df, o)
        for _, row in br.iterrows():
            limit = None if row.limit_key == "none" else float(row.limit)
            p = json.loads(row.params)
            land = None
            if o == "one_foot":
                land, p = p, json.loads(row.base_params)
            r = evaluate(b, o, p, limit, landing=land)
            bests[(o, row.limit_key)] = (p, land, limit)
            rows.append({"kind": "best", "objective": o, "limit_key": row.limit_key,
                         "limit": row.limit, "run": row.run, "gen": row.gen,
                         "params": row.params, **_scalars(r)})  # fmt: skip
            if o in OBJECTIVES:
                for c in CURRENTS:
                    rc = evaluate(b, o, p, c)
                    rows.append({"kind": "cross", "objective": o, "limit_key": row.limit_key,
                                 "replay_limit": "none" if c is None else f"{c:.2f}A",
                                 **_scalars(rc)})  # fmt: skip
    del b
    gc.collect()
    bl = make_bench(backlash=True)
    for c in CURRENTS:
        rows.append({"kind": "stance_backlash", **stance_check(bl, c)})
    for (o, key), (p, _land, limit) in bests.items():
        if o in OBJECTIVES:
            r = evaluate(bl, o, p, limit)
            rows.append({"kind": "backlash", "objective": o, "limit_key": key, **_scalars(r)})
    del bl
    gc.collect()
    return pd.DataFrame(rows)


# --- renders -----------------------------------------------------------------------------------
TITLES = {"height": "highest jump", "height_upright": "highest jump that lands upright",
          "rise": "highest COM rise in flight",
    "rise_upright": "highest COM rise that lands upright",
    "distance": "longest jump", "distance_upright": "longest jump that lands upright",
          "one_foot": "one-foot landing probe", "static": "one-foot stance, no jump",
          "hop_f20": "one-leg hop, >= 20 ms flight", "hop_f40": "one-leg hop, >= 40 ms flight",
          "hop_f60": "one-leg hop, >= 60 ms flight"}  # fmt: skip
EVERY = 2  # physics steps per frame: 10 ms of sim per 1/30 s = 0.3x speed
FPS = 30


def render_best(b: Bench, model_themed, objective: str, p: dict, limit, landing=None,
                size=(480, 720), azimuth: float = 90.0) -> Path:  # fmt: skip
    import viz

    r = evaluate(b, objective, p, limit, landing=landing, record=True)
    rec = r["record"]
    n = len(rec["t"])
    t_prog = rec["t"] - SETTLE_S
    i0 = max(0, int(np.searchsorted(t_prog, -0.1)))
    i1 = n
    if r.get("flight"):
        hold = HOP_WIN if objective.startswith("hop") else UPRIGHT_S
        i1 = min(n, int(np.searchsorted(t_prog, r["t_touchdown"] + hold)))
    run = viz.FineRun(model_themed, None, rec["t"], rec["qpos"], rec["qvel"], rec["ctrl"],
                      np.zeros(n, int), np.arange(n), duck="micro", dt=md.SIM_DT,
                      torque=rec["torque"])  # fmt: skip
    xs = rec["qpos"][i0:i1, 0]
    cam = dict(
        lookat=(float((xs.min() + xs.max()) / 2), 0.0, 0.11),
        distance=0.55 + 1.2 * float(xs.max() - xs.min()),
        azimuth=azimuth,
        elevation=-6.0,
    )
    dr = viz.DuckRenderer(run, size, cam)
    z0, x0 = r["stand"]["z"], r["stand"]["x"]
    lim = CURRENT_LABEL[limit]
    tag = "none" if limit is None else f"{limit:.2f}A"
    cur = np.abs(rec["torque"][:, LEGS]).max(1) / b.sim.bam_ctrl.model.kt.value

    def frames():
        peak = 0.0
        for i in range(i0, i1, EVERY):
            peak = max(peak, float(cur[max(i0, i - EVERY) : i + 1].max()))
            f = dr.frame(i)
            f = compose.label(f, f"{TITLES[objective]} · {lim}", pos="bl", size=17,
                              margin=34)  # fmt: skip
            q = rec["qpos"][i]
            txt = (
                f"t {t_prog[i]:+5.2f} s   trunk z {100 * (q[2] - z0):+5.1f} cm   "
                f"x {100 * (q[0] - x0):+5.1f} cm   I max {peak:4.2f} A"
            )
            f = compose.label(f, txt, pos="bl", size=14, mono=True, margin=6)
            f = compose.label(f, "0.3x speed", pos="tl", size=13, color=theme.MUTED, margin=8)
            yield f

    path = video.write_mp4(MEDIA / f"ceiling_{objective}_{tag}.mp4", frames(), fps=FPS, crf=23)
    dr.close()
    return path


def render_all(df: pd.DataFrame) -> list[Path]:
    b = make_bench()
    model = md.load_model(themed=True)
    out = []
    for o in (*OBJECTIVES, "one_foot", "static"):
        for _, row in best_rows(df, o).iterrows():
            limit = None if row.limit_key == "none" else float(row.limit)
            p, land = json.loads(row.params), None
            if o == "one_foot":
                land, p = p, json.loads(row.base_params)
            out.append(render_best(b, model, o, p, limit, landing=land))
            print("wrote", out[-1].name, flush=True)
    return out


# --- chart -------------------------------------------------------------------------------------
def _chart_best(ax, best, name: str, keys, xl, scale: float) -> str:
    """Best open-loop jump per current limit: any landing (FG) vs landing upright (ACCENT)."""
    metric = METRIC[name]
    labels = {"height": ("trunk apex over standing", "Highest trunk apex"),
              "rise": ("COM rise above takeoff", "Real jump: COM rise in flight"),
              "distance": ("trunk x, takeoff to touchdown", "Longest jump")}  # fmt: skip
    top, low, ys_by = 0.0, 0.0, {}
    for obj, color, marker, lbl in [(name, theme.FG, "o", "any landing"),
                                    (f"{name}_upright", theme.ACCENT, "s",
                                     "lands upright")]:  # fmt: skip
        ys = [best.loc[(obj, k), metric] * scale if (obj, k) in best.index else np.nan
              for k in keys]  # fmt: skip
        ys_by[lbl] = ys
        ax.plot(range(3), ys, color=color, marker=marker, ms=8, lw=2)
        top = max([top, *[y for y in ys if np.isfinite(y)]])
        low = min([low, *[y for y in ys if np.isfinite(y)]])
        for i, y in enumerate(ys):
            if np.isfinite(y):
                ax.annotate(f"{y:.1f}", (i, y), textcoords="offset points", xytext=(-6, 9),
                            color=theme.FG, fontsize=11, ha="right",
                            fontfamily=theme.MONO_FAMILY)  # fmt: skip
        if np.isfinite(ys[-1]):
            theme.end_label(ax, 2, ys[-1], lbl, color, dx=14, fontsize=11)
    ax.set_xticks(range(3), xl)
    ax.set_xlim(-0.3, 2.9)
    pad = 0.1 * (top - low)
    ax.set_ylim(low - pad, top + 0.2 * (top - low))
    if low < 0:
        ax.axhline(0, color=theme.MUTED, lw=1)
    ax.set_ylabel(f"{labels[name][0]} (cm)")
    theme.style_axes(ax)
    ax.tick_params(labelsize=11)
    a, u = ys_by["any landing"][0], ys_by["lands upright"][0]
    return f"{labels[name][1]} at 1.0 A: {a:.1f} cm, {u:.1f} cm landing upright"


def _chart_convergence(ax, df, name: str, keys, scale: float) -> str:
    """CMA-ES best-so-far per seed; one colour per current limit, labelled at the end."""
    styles = {"1.00A": theme.ACCENT, "1.75A": theme.FG, "none": theme.MUTED}
    finals = {}
    for k in keys:
        sub = df[(df.objective == name) & (df.limit_key == k)]
        ends = []
        for _, g in sub.groupby("seed"):
            curve = g.groupby("gen").fitness.max().cummax() * scale
            ax.plot(curve.index, curve.values, color=styles[k], lw=1.6, alpha=0.9)
            ends.append((curve.index[-1], curve.values[-1]))
        if ends:
            finals[k] = (max(e[1] for e in ends), sub.seed.nunique(), max(e[0] for e in ends))
    # end labels, nudged apart so they don't overlap
    lo, hi = ax.get_ylim()
    gap, placed = 0.07 * (hi - lo), []
    for k, (y, _, x) in sorted(finals.items(), key=lambda kv: -kv[1][0]):
        y_l = min(y, placed[-1] - gap) if placed else y
        placed.append(y_l)
        ax.annotate(
            CURRENT_LABEL[None if k == "none" else float(k[:-1])],
            (x, y),
            xytext=(x + 2, y_l),
            textcoords="data",
            va="center",
            color=styles[k],
            fontsize=11,
            fontfamily=theme.MONO_FAMILY,
            annotation_clip=False,
        )
    ax.set_xlabel("CMA-ES generation (16 candidates each)")
    ax.set_ylabel("best fitness so far (cm)")
    theme.style_axes(ax)
    ax.tick_params(labelsize=11)
    n = max((v[1] for v in finals.values()), default=0)
    best = " · ".join(f"{k} {v[0]:.1f}" for k, v in finals.items())
    return f"Convergence, {name}: best of {n} seeds {best}"


def chart(df: pd.DataFrame, fin: pd.DataFrame) -> Path:
    """media/ceiling_chart.png (all six panels) and each panel on its own in media/charts/."""
    import matplotlib.pyplot as plt

    theme.apply_mpl()
    keys = ["1.00A", "1.75A", "none"]
    xl = ["1.0 A\nreal robot", "1.75 A\nmjlab", "no limit"]
    best = fin[fin.kind == "best"].set_index(["objective", "limit_key"])
    scale = 100
    note = ("Pollen Microduck, CPU BAM sim, open-loop scripted jumps (lower bounds). "
            "Microduck © Pollen Robotics · meshes CC BY-NC-SA 4.0")  # fmt: skip
    fig, axs = plt.subplots(2, 3, figsize=(19, 9.6), layout="constrained")
    for col, name in enumerate(BASE_OBJECTIVES):
        axs[0, col].set_title(_chart_best(axs[0, col], best, name, keys, xl, scale), loc="left",
                              fontsize=13)  # fmt: skip
        axs[1, col].set_title(_chart_convergence(axs[1, col], df, name, keys, scale), loc="left",
                              fontsize=13)  # fmt: skip
    fig.suptitle(note, x=0.01, ha="left", fontsize=11, color=theme.MUTED)
    path = MEDIA / "ceiling_chart.png"
    MEDIA.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    (MEDIA / "charts").mkdir(parents=True, exist_ok=True)
    for name in BASE_OBJECTIVES:
        for kind in ("best", "convergence"):
            fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
            t = (_chart_best(ax, best, name, keys, xl, scale) if kind == "best" else
                 _chart_convergence(ax, df, name, keys, scale))  # fmt: skip
            ax.set_title(t, loc="left", fontsize=13)
            fig.suptitle(note, x=0.01, ha="left", fontsize=10, color=theme.MUTED)
            fig.savefig(MEDIA / "charts" / f"ceiling_{name}_{kind}.png", dpi=150)
            plt.close(fig)
    return path


def merge(df: pd.DataFrame, fin: pd.DataFrame) -> None:
    cand = df.assign(kind="candidate")
    for c in ("u", "peak_current_joint", "peak_torque_joint", "max_dq_joint"):
        for frame in (cand, fin):
            if c in frame:
                frame[c] = frame[c].map(lambda v: None if v is None or (isinstance(v, float))
                                        else [float(x) for x in v])  # fmt: skip
    pd.concat([cand, fin], ignore_index=True).to_parquet(OUT)
    print("wrote", OUT, len(cand), "candidates +", len(fin), "checks")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gens", type=int, default=GENERATIONS)
    ap.add_argument("--popsize", type=int, default=POPSIZE)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument(
        "--render-only",
        action="store_true",
        help="chart + films from the existing shards and ceiling.parquet (no search, "
        "no re-measurement)",
    )
    ap.add_argument("--hop", action="store_true", help="probe d only: one-leg hop search + report")
    ap.add_argument("--hop-report", action="store_true", help="probe d: report the shards only")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if args.hop or args.hop_report:
        if args.hop:
            hop_search(args.workers, args.gens, tuple(args.seeds), args.popsize)
        hop_report()
        return
    if args.render_only:
        df = load_runs()
        fin = pd.read_parquet(OUT)
        fin = fin[fin.kind != "candidate"]
        print("chart", chart(df, fin))
        if not args.no_render:
            render_all(df)
        return
    search(args.workers, args.gens, tuple(args.seeds), args.popsize)
    df = load_runs()
    fin = finals(df)
    merge(df, fin)
    print("chart", chart(df, fin))
    if not args.no_render:
        render_all(df)
    import report

    report.main()


if __name__ == "__main__":
    main()
