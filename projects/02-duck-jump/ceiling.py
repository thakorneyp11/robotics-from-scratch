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
    reset(b)
    steps = []
    rec = {"t": [], "qpos": [], "qvel": [], "torque": [], "ctrl": []} if record else None
    n_settle = round(SETTLE_S / CTRL_DT)
    t_cap = prog.end + (3.0 if mode == "jump" else 2.5)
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
    out = _metrics(steps, stand, flight, mode)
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
    else:
        raise ValueError(objective)
    if objective.endswith("_upright"):
        base -= landing_penalty(r)
    return float(base)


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
    path = RUNS / f"{name}.parquet"
    if path.exists():
        return name
    b = _BENCH
    spec = {"static": STATIC_PARAMS, "one_foot": LANDING_PARAMS}.get(task["objective"], JUMP_PARAMS)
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
    RUNS.mkdir(parents=True, exist_ok=True)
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
          "one_foot": "one-foot landing probe", "static": "one-foot stance, no jump"}  # fmt: skip
EVERY = 2  # physics steps per frame: 10 ms of sim per 1/30 s = 0.3x speed
FPS = 30


def render_best(b: Bench, model_themed, objective: str, p: dict, limit, landing=None,
                size=(480, 720)) -> Path:  # fmt: skip
    import viz

    r = evaluate(b, objective, p, limit, landing=landing, record=True)
    rec = r["record"]
    n = len(rec["t"])
    t_prog = rec["t"] - SETTLE_S
    i0 = max(0, int(np.searchsorted(t_prog, -0.1)))
    i1 = n
    if r.get("flight"):
        i1 = min(n, int(np.searchsorted(t_prog, r["t_touchdown"] + UPRIGHT_S)))
    run = viz.FineRun(model_themed, None, rec["t"], rec["qpos"], rec["qvel"], rec["ctrl"],
                      np.zeros(n, int), np.arange(n), duck="micro", dt=md.SIM_DT,
                      torque=rec["torque"])  # fmt: skip
    xs = rec["qpos"][i0:i1, 0]
    cam = dict(
        lookat=(float((xs.min() + xs.max()) / 2), 0.0, 0.11),
        distance=0.55 + 1.2 * float(xs.max() - xs.min()),
        azimuth=90.0,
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
def chart(df: pd.DataFrame, fin: pd.DataFrame) -> Path:
    import matplotlib.pyplot as plt

    theme.apply_mpl()
    keys = ["1.00A", "1.75A", "none"]
    xl = ["1.0 A\nreal robot", "1.75 A\nmjlab default", "no limit"]
    best = fin[fin.kind == "best"].set_index(["objective", "limit_key"])
    fig, axs = plt.subplots(2, 3, figsize=(16, 8.4))
    panels = {"height": ("trunk apex over standing", "Highest trunk apex"),
              "rise": ("COM rise above takeoff", "Real jump: COM rise in flight"),
              "distance": ("trunk x, takeoff to touchdown", "Longest jump")}  # fmt: skip
    scale, unit = 100, "cm"
    for col, name in enumerate(BASE_OBJECTIVES):
        metric = METRIC[name]
        ax = axs[0, col]
        top, low = 0.0, 0.0
        for obj, color, marker, lbl in [(name, theme.FG, "o", "any landing"),
                                        (f"{name}_upright", theme.ACCENT, "s",
                                         "lands upright, stays 1 s")]:  # fmt: skip
            ys = [best.loc[(obj, k), metric] * scale if (obj, k) in best.index else np.nan
                  for k in keys]  # fmt: skip
            ax.plot(range(3), ys, color=color, marker=marker, ms=8, lw=2, label=lbl)
            top = max([top, *[y for y in ys if np.isfinite(y)]])
            low = min([low, *[y for y in ys if np.isfinite(y)]])
            for i, y in enumerate(ys):
                if np.isfinite(y):
                    ax.annotate(
                        f"{y:.1f}",
                        (i, y),
                        textcoords="offset points",
                        xytext=(8, 7),
                        color=theme.FG,
                        fontsize=10,
                    )
        ax.set_xticks(range(3), xl)
        ax.set_xlim(-0.3, 2.5)
        pad = 0.08 * (top - low)
        ax.set_ylim(low - pad, top + 0.45 * (top - low))  # headroom for the legend
        if low < 0:
            ax.axhline(0, color=theme.MUTED, lw=1)
        ax.set_ylabel(f"{panels[name][0]} ({unit})")
        ax.set_title(panels[name][1], loc="left")
        ax.legend(loc="upper left", fontsize=10)
        ax2 = axs[1, col]
        styles = {"1.00A": (theme.ACCENT, "-"), "1.75A": (theme.FG, "-"),
                  "none": (theme.MUTED, "-")}  # fmt: skip
        for k in keys:
            color, ls = styles[k]
            sub = df[(df.objective == name) & (df.limit_key == k)]
            for j, (_, g) in enumerate(sub.groupby("seed")):
                curve = g.groupby("gen").fitness.max().cummax() * scale
                ax2.plot(curve.index, curve.values, color=color, ls=ls, lw=1.6, alpha=0.9,
                         label=CURRENT_LABEL[None if k == "none" else float(k[:-1])]
                         if j == 0 else None)  # fmt: skip
        ax2.set_xlabel("CMA-ES generation (16 candidates each)")
        ax2.set_ylabel(f"best fitness so far ({unit})")
        ax2.set_title(f"Convergence, {name} (one line per seed)", loc="left")
    handles, labels = axs[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower right", ncol=3, fontsize=10, frameon=False)
    fig.text(0.01, 0.005, "Pollen Microduck, CPU BAM sim, open-loop scripted jumps "
             "(lower bounds). Microduck © Pollen Robotics · meshes CC BY-NC-SA 4.0",
             color=theme.MUTED, fontsize=9)  # fmt: skip
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path = MEDIA / "ceiling_chart.png"
    MEDIA.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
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
    args = ap.parse_args()
    if args.selftest:
        selftest()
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
