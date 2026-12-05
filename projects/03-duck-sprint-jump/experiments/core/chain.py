"""The stunt on the CPU: walk back, stand, sprint, switch to the leap at the edge, land.

01's `MicroduckSim` (BAM XL330 servos, the sprint's training robot: groundcontact collisions,
+/-1 deg backlash) on 02's gap scene, built with 03's leap geometry (leap_geometry.py: a 1.6 m
run-up, a 1.5 m landing platform, 1.2 m wide, a 0.30 m pit). Phases, one control step (50 Hz)
at a time, every switch a direct session swap (02 gap_trial's way: the joystick is frozen, so
01's skill scheduler never rebuilds the command and no behaviour timer runs):

  walkback  VelStand (01's walk, BASELINE_ONNX) at vx = WALK_VX < 0, a heading hold
            wz = -HEADING_K * yaw, until the live distance d >= the run-up R (start "walk")
  settle    the walk at a zero command for SETTLE_S
  sprint    the frozen sprint ONNX, its training command (twist vx 0.4)
  leap      at d <= D_SWITCH: the leap ONNX, the sprint's command (vx 0.4) with slot 3 (actor
            obs 51) = the live distance clipped to DIST_CLIP, every step; or a baseline:
              leap None  keep sprinting (the run-up alone, off the edge)
              leap "02"  02's gap v2 policy (trained from standing) at its own trigger, toe 4 cm
                         from the edge, with its constant [w, d] command
  end       END_S after the switch, or 0.3 s after the trunk drops into the pit

Optional post-leap phases (Trial.post, keyword-only, off by default; landing_roll.py, Part 4):
at the post trigger the leap hands over (a direct session swap, the last action carried over in
the obs as at the sprint -> leap swap, MicroduckSim's action scale 1.0 = the manifest's for
roulade.onnx), then
  post      post_w s: "roulade" = Pollen's roulade.onnx (ROULADE_ONNX), "stand" = the walk
            (BASELINE_ONNX, or post_walk_onnx); the command all zero (the leap's slot 3, the
            live distance, is not carried: the roulade and the walk read zeros there)
  stand     the walk at a zero command for post_stand_s
  walkon    the walk at twist vx = post_walk_vx for post_walk_s; the trial ends after it
Triggers: "apex" = the first control step of the leap phase whose previous step had no robot
contact with any box, the trunk root past the take-off edge and the COM falling (vz < 0);
"step" = control step k >= post_k (landing_roll.py maps a first far touch to it).

The live distance d = x_near - (trunk root x) is ground truth (sim only, as 02's gap loop).
Two sim settings, as the sprint: "reference" and "as_trained" (cmd delay 3-6 physics steps,
joint velocity lagged one control step, implicitfast 30/50).

Outcome per trial (leap_geometry): crossed, at_rest; plus the take-off (last step a robot geom
touches the run-up box before the first landing or pit contact): speed, live distance; flight
time (no contact at all); first touchdown x past the take-off edge (any robot geom, on the
landing box), COM rise above its take-off height.

  uv run --no-sync python -m experiments.core.chain \
      --sprint data/training/sprint_upright_1a0/iter_0800.onnx \
      --width 0.15 --runup 1.2 --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import gc
import math
from dataclasses import KW_ONLY, asdict, dataclass

import common  # noqa: F401  (MUJOCO_GL before mujoco)

import gap_perception as gp
import gap_scene as gs
import numpy as np
import onnxruntime as ort
from ducks import microduck as md

from ..leap import leap_geometry as lg
from ..sprint.sprint_replay import BASELINE_ONNX, CMD_VX
from .paths import HERE

P02 = HERE.parent / "02-duck-jump"
GAP02_ONNX = {1.0: P02 / "data/training/jump_gap_v2_1a0_s42/iter_1200.onnx",
              1.75: P02 / "data/training/jump_gap_v2_1a75_s42/iter_0900.onnx"}  # fmt: skip
GAP02_TRIGGER_TOE = 0.04  # 02's d range top (gap_geometry.D_RANGE): toe to edge (m)
# walk-back command: VelStand's training range is -0.4..0.4, but in the CPU sim (1.0 A, as
# trained) it does not move at -0.1, -0.2 or -0.3 (< 2 mm in 4 s), and walks back at -0.4
WALK_VX = -0.4
HEADING_K = 1.5  # wz = -K * yaw (rad/s per rad), clipped to WZ_MAX
WZ_MAX = 0.6
WALK_START_TOE = 0.05  # "walk" start: toe this far from the edge (m)
WALKBACK_MAX_S = 20.0
SETTLE_S = 1.0
SPRINT_MAX_S = 4.0  # a sprint that never reaches the switch distance ends the trial
END_S = 3.0  # after the switch
PIT_STOP_S = 0.3
# CPU landing box: long enough that a duck still running END_S after the switch (1.36 m/s at
# 1.75 A) stays on it; with leap_geometry's 1.5 m, runners that had crossed fell off its far
# end and were scored as pit falls (step 0 v1: the 1.75 A sprint alone, 15 cm, 3/3)
LANDING_LEN_CPU = 4.5
# Pollen's forward roll (Part 4's post-leap phase): 61-D obs, 14-D action, no action_scale in
# the manifest (= 1.0)
ROULADE_ONNX = HERE.parent / "01-duck-brain/vendor/microduck-policies/roulade.onnx"
POST_PHASES = ("post", "stand", "walkon")


@dataclass
class Trial:
    width: float
    runup: float  # R: live distance at the sprint start (m)
    sprint: str  # sprint ONNX
    leap: str | None = None  # leap ONNX, None = keep sprinting, "02" = 02's gap v2 policy
    start: str = "stand"  # "stand" at R, or "walk" back to R from WALK_START_TOE
    max_current: float = 1.0
    seed: int = 0
    as_trained: bool = True
    heading_hold: bool = True
    d_switch: float = lg.D_SWITCH
    record: bool = False  # qpos per physics step (films)
    themed: bool = False
    full: bool = False  # per control step obs / action / command (hand-off checks)
    label: str = ""
    residual: tuple | None = None  # leap = the sprint + this open-loop residual (leap_ceiling)
    probe: bool = False  # per physics step contacts + lowest robot point (jump_quality)
    trigger: str = "distance"  # leap switch: "distance" (d <= d_switch) or "touchdown" (the
    # first left-foot touchdown at d <= d_switch: an open-loop program keeps its gait phase)
    # scripted take-off (FeedforwardSession): at live d <= d_ff during the sprint, the head-throw
    # program from program time 0. None = off (default); "replace" = the program's targets
    # alone, the policy no longer runs; "residual" = the policy's action + res_scale x the
    # program's offset from HOME, for the program's duration, then the policy alone
    ff: str | None = None
    d_ff: float = 0.0
    res_scale: float = 1.0  # "residual": the weight of the POLICY's action (1 = full policy)
    # per-leg running take-off (takeoff_search.py): the sprint + takeoff_search.takeoff_table
    # (params), keyed to the foot whose touchdown fired the switch (trigger "touchdown", at
    # d <= d_switch). None = off (default)
    takeoff: tuple | None = None
    # post-leap phases (module docstring; landing_roll.py). Keyword-only, None = off (default)
    _: KW_ONLY
    post: str | None = None  # None, "roulade" (the roll) or "stand" (the walk at zero)
    post_trigger: str = "step"  # "apex" or "step"
    post_k: int = 10**9  # "step": the control step the post phase starts at
    post_w: float = 2.0  # s, the post window
    post_stand_s: float = 1.0
    post_walk_s: float = 3.0
    post_walk_vx: float = 0.3
    post_onnx: str | None = None  # the roll policy (None = ROULADE_ONNX)
    post_walk_onnx: str | None = None  # the stand / walk-on policy (None = the sim's walk)
    # Part 4 step 1b (keyword-only, off by default). A heading hold during the sprint phase
    # only: twist wz = clip(sprint_wz - sprint_heading_k * yaw, +/-sprint_wz_max) (yaw = the
    # trunk heading vs +x, rad; sprint_wz alone = an open-loop turn command); 0 / 0 = the
    # sprint's own all-zero wz. state: each step row also gets the state its observation was
    # built from (qpos, qvel) and the obs (the bank recorder's hand-off states).
    sprint_heading_k: float = 0.0
    sprint_wz: float = 0.0
    sprint_wz_max: float = WZ_MAX
    state: bool = False
    # Part 4 feasibility (landing_feas.py; keyword-only, None = off): a factory
    # (post session, sim) -> session that wraps the post-phase policy (a residual on the roll, an
    # open-loop program). Applied to the "post" phase only; the stand / walk-on keep the walk.
    post_wrap: object = None
    # Part 4 step 1b-R (keyword-only, None = off: the post phase lasts post_w): a factory
    # scene -> detector with .physics(qpos) (fed every physics state from the trial's start) and
    # .done() (asked at each control step of the post phase); the post phase ends at the first
    # control step done() is True, or at post_w (the cap), whichever comes first
    # (landing_roll.RollExit: roll >= 270 deg own frame + head latch + upright 0.5 s).
    post_exit: object = None


class ResidualSession:
    """The sprint ONNX plus an open-loop residual from the switch on (leap_ceiling.py): looks
    like an onnxruntime session to MicroduckSim.control (get_inputs / get_outputs / run)."""

    def __init__(self, base, params):
        self.base, self.k = base, 0
        self.table = residual_table(params)

    def get_inputs(self):
        return self.base.get_inputs()

    def get_outputs(self):
        return self.base.get_outputs()

    def run(self, names, feeds):
        out = self.base.run(names, feeds)
        if self.k < len(self.table):
            out = [out[0] + self.table[self.k][None, :].astype(np.float32)]
        self.k += 1
        return out


_FF_PROGRAMS: dict[float, object] = {}
FF_LAST = slice(34, 48)  # the last_action slice of the 61-value actor obs (md.OBS_SLICES)


def ff_program(max_current: float):
    """The scripted standing head-throw jump (jump_ceiling.best_stand("distance_feet", lim,
    "head"), 02's ceiling.Jump + head) as a HeadJump: .targets(t) (14, the CPU actuator order),
    .p["t_crouch"], .end (landing switch + 0.3 s; the landing pose from s_land on), plus .S
    (02's STANCE, the pose the program ramps from). Cached per current limit."""
    if max_current not in _FF_PROGRAMS:
        from ..jump import jump_ceiling as jc  # imports chain: lazily

        C, HeadJump = jc._head_jump_cls()
        if C.Program.lo is None:
            C.make_bench()  # the joint ranges Program.pose clips to
        _FF_PROGRAMS[max_current] = HeadJump(jc.best_stand("distance_feet", max_current,
                                                           "head")["params"])  # fmt: skip
    return _FF_PROGRAMS[max_current]


def ff_targets(prog, t: float, q0: np.ndarray) -> np.ndarray:
    """The program's targets at program time t >= 0, its crouch ramp starting from q0 instead of
    STANCE: targets(t) + (1 - a) (q0 - STANCE), a = min(t / t_crouch, 1). Exact (the program's
    own ramp, re-anchored) while no push / landing step has begun before t_crouch (the 1.75 A
    program: t_crouch 0.06 s, push 0.255 s); from t_crouch on it is the program's target. Past
    prog.end it holds the landing pose (targets(t) is constant from s_land + 20 ms)."""
    a = min(t / prog.p["t_crouch"], 1.0)
    return prog.targets(min(t, prog.end)) + (1.0 - a) * (np.asarray(q0, float) - prog.S)


class FeedforwardSession:
    """The scripted take-off (Trial.ff), from the step it is built (program time 0) on: looks
    like an onnxruntime session to MicroduckSim.control, which sets the joint targets to
    default_pose + action * scale (scale 1, no low-pass: asserted), so the action returned is
    (target - default_pose) and the as-trained command delay still applies.

      replace   target = ff_targets(t, q0), q0 = the last policy targets; the policy is not run
      residual  target = default + res_scale * policy action + (ff_targets(t, HOME) - HOME):
                the program's offset from HOME (its crouch ramped from HOME, so 0 at t = 0) on
                top of the policy, until prog.end, then the policy alone. The policy sees its
                own previous action in the obs's last_action slot (as the GPU action term's
                raw action), not the summed one MicroduckSim.control stores."""

    def __init__(self, base, sim, mode: str, max_current: float, res_scale: float = 1.0):
        cfg = sim.cfg
        assert mode in ("replace", "residual"), mode
        assert cfg.get("lowpass") is None and not cfg.get("voltage_adapt")
        assert float(cfg.get("action_scale")) == 1.0
        self.base, self.mode, self.res_scale, self.k = base, mode, float(res_scale), 0
        self.prog = ff_program(max_current)
        self.dt = sim.control_dt
        self.default = np.asarray(sim.default_pose, float)
        self.last_raw = np.asarray(sim.last_action, np.float32).copy()
        self.q0 = self.default + self.last_raw  # the policy's last targets (scale 1)
        self.t_end = self.prog.end

    def get_inputs(self):
        return self.base.get_inputs()

    def get_outputs(self):
        return self.base.get_outputs()

    def offset(self, t: float) -> np.ndarray:
        """residual: the program's offset from HOME at program time t (0 past prog.end)."""
        if t >= self.t_end:
            return np.zeros_like(self.default)
        return ff_targets(self.prog, t, self.default) - self.default

    def run(self, names, feeds):
        t = self.k * self.dt
        self.k += 1
        if self.mode == "replace":
            act = ff_targets(self.prog, t, self.q0) - self.default
            return [act[None, :].astype(np.float32)]
        (key,) = feeds
        obs = np.array(feeds[key], np.float32, copy=True)
        obs[0, FF_LAST] = self.last_raw
        raw = self.base.run(names, {key: obs})[0][0].astype(np.float32)
        self.last_raw = raw.copy()
        act = self.res_scale * raw + self.offset(t)
        return [act[None, :].astype(np.float32)]


RES_STEPS = 45  # residual horizon after the switch (control steps, 0.9 s)
RES_MAX = 0.8  # rad, per joint offset bound


HEAD_MAX = 1.2  # rad, neck_pitch / head_pitch offset bound (v2)
NECK, HEAD = 5, 6  # action indices of neck_pitch and head_pitch
RES_V2 = 19
RES_STEPS_V2 = 75  # 1.5 s: k0 <= 25 plus three phases <= 16 steps each


def residual_table(params) -> np.ndarray:
    """(RES_STEPS, 14) offsets from 11 params in [-1, 1]: start step, two phase lengths, then
    per phase (hip_pitch, knee, ankle) of both legs (right = -left, as HOME), neck_pitch.
    19 params: residual_table_v2."""
    if len(params) == RES_V2:
        return residual_table_v2(params)
    p = np.clip(np.asarray(params, float), -1, 1)
    k0 = int(round((p[0] + 1) * 12.5))  # 0..25 (the edge is ~23 steps after the switch)
    d1 = 1 + int(round((p[1] + 1) * 4.5))  # 1..10
    d2 = 1 + int(round((p[2] + 1) * 4.5))
    tab = np.zeros((RES_STEPS, 14))
    for phase, (a, b) in enumerate(((k0, k0 + d1), (k0 + d1, k0 + d1 + d2))):
        hip, knee, ankle, neck = RES_MAX * p[3 + 4 * phase : 7 + 4 * phase]
        row = np.zeros(14)
        row[[2, 3, 4]] = hip, knee, ankle
        row[[11, 12, 13]] = -hip, -knee, -ankle
        row[5] = neck
        tab[a : min(b, RES_STEPS)] = row
    return tab


def residual_table_v2(params) -> np.ndarray:
    """The body program (jump_ceiling.py): 19 params in [-1, 1]. Start step k0 (0..25 after the
    switch; the edge is ~23 steps after it at 1.0 A), three phase lengths (1..16 control steps
    each: gather, push, flight; the standing jump with a head gathers ~0.9 s), then per phase
    hip_pitch, knee, ankle (both legs, mirrored, +/-RES_MAX) and neck_pitch, head_pitch
    (+/-HEAD_MAX). Head-locked runs pass zeros for the head entries (the sprint's own head
    actions stay, nothing is added)."""
    p = np.clip(np.asarray(params, float), -1, 1)
    k0 = int(round((p[0] + 1) * 12.5))
    lens = [1 + int(round((p[i] + 1) * 7.5)) for i in (1, 2, 3)]
    tab = np.zeros((RES_STEPS_V2, 14))
    a = k0
    for phase, n in enumerate(lens):
        hip, knee, ankle = RES_MAX * p[4 + 5 * phase : 7 + 5 * phase]
        neck, head = HEAD_MAX * p[7 + 5 * phase : 9 + 5 * phase]
        row = np.zeros(14)
        row[[2, 3, 4]] = hip, knee, ankle
        row[[11, 12, 13]] = -hip, -knee, -ankle
        row[NECK], row[HEAD] = neck, head
        tab[a : min(a + n, RES_STEPS_V2)] = row
        a += n
    return tab


# --- the jump probe (per physics step) --------------------------------------------------------
TOP_TOL = 0.003  # a contact this close to a box top (z = 0) is on the top, lower is the face
NEAR_EDGE = 0.35  # lowest-point tracking starts when the trunk root is this close to the edge


def hull_points(m) -> dict[int, np.ndarray]:
    """Per robot geom that collides with the scene boxes: its collision points in the geom frame
    (a mesh's convex-hull vertices, as ceiling.make_bench; a primitive's bounding-box corners)."""
    out = {}
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == 0 or not ((m.geom_contype[g] | m.geom_conaffinity[g]) & 1):
            continue
        if m.geom_type[g] == 7:  # mjGEOM_MESH
            mid = m.geom_dataid[g]
            a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            v = m.mesh_vert[a : a + n].astype(float)
            ga = m.mesh_graphadr[mid]
            if ga >= 0:
                nv = m.mesh_graph[ga]
                v = v[m.mesh_graph[ga + 2 + nv : ga + 2 + 2 * nv]]
        else:
            c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
            s = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
            v = c + s * h
        out[g] = v
    return out


PROBE_KEYS = ("t", "com", "to_top", "to_face", "land_top", "land_face", "pit", "land_x", "low_x",
              "low_z")  # fmt: skip


def probe_sample(m, d, box: dict, robot, hulls: dict, track_low: bool) -> dict:
    """One physics step of the jump probe: which box faces the robot touches (box: geom id ->
    "takeoff" / "landing" / "pit"), the landing contacts' smallest x, and (track_low) the
    robot's lowest collision point (x, z). No "t" / "com": the caller adds them."""
    c = {"to_top": False, "to_face": False, "land_top": False, "land_face": False, "pit": False}
    lx = math.inf
    for i in range(d.ncon):
        con = d.contact[i]
        for a, b in ((con.geom1, con.geom2), (con.geom2, con.geom1)):
            if a in box and robot[b]:
                kind = box[a]
                if kind == "pit":
                    c["pit"] = True
                    continue
                top = con.pos[2] >= -TOP_TOL
                c[("to_" if kind == "takeoff" else "land_") + ("top" if top else "face")] = True
                if kind == "landing":
                    lx = min(lx, float(con.pos[0]))
    c["land_x"] = lx if math.isfinite(lx) else math.nan
    c["low_x"] = c["low_z"] = math.nan
    if track_low:
        best = math.inf
        for g, v in hulls.items():
            w = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            j = int(np.argmin(w[:, 2]))
            if w[j, 2] < best:
                best, c["low_x"] = float(w[j, 2]), float(w[j, 0])
        c["low_z"] = best
    return c


def jump_quality(ph: dict, edge_x: float, far_x: float, dt: float) -> dict:
    """The owner's jump (2026-11-30): up at take-off, both feet (every robot part) off the
    ground, first touch on the far platform's top, any part, not a fall that strikes the near
    or far face of the pit and gets across.

    From per-physics-step arrays (chain.run with Trial.probe): take-off = the last step a robot
    geom touches the run-up box before the first landing-box / pit contact; it must be on the
    top (a near-face touch is a fall into the gap). vz_to = the COM's vertical speed there
    (central difference), flight = contact-free time after it, first = what the first contact
    after it touches. x_clear = how far past the edge the robot's first point to drop below the
    platform-top plane is (the widest gap whose far top it would touch first; on a wide probe
    gap this is the ceiling search's score)."""
    n = len(ph["t"])
    far = ph["land_top"] | ph["land_face"] | ph["pit"]
    first = int(np.argmax(far)) if far.any() else None
    end = first if first is not None else n
    near = np.nonzero((ph["to_top"] | ph["to_face"])[:end])[0]
    out = dict(jq_takeoff=False, jq_up=False, jq_flight_s=0.0, jq_first="none",
               jq_vz_to=math.nan, jq_rise=math.nan, jq_x_clear=math.nan, jq_valid=False,
               jq_clean=False)  # fmt: skip
    if not len(near):
        return out
    i = int(near[-1])
    z = ph["com"][:, 2]
    vz = (z[min(i + 1, n - 1)] - z[max(i - 1, 0)]) / (2 * dt)
    out["jq_takeoff"] = True
    out["jq_takeoff_top"] = bool(ph["to_top"][i])
    out["jq_vz_to"] = float(vz)
    out["jq_vx_to"] = float((ph["com"][min(i + 1, n - 1), 0] - ph["com"][max(i - 1, 0), 0])
                            / (2 * dt))  # fmt: skip
    out["jq_takeoff_x"] = float(ph["com"][i, 0] - edge_x)
    out["jq_up"] = bool(vz > 0)
    if first is not None:
        out["jq_flight_s"] = float((first - i - 1) * dt)
        f = "pit" if ph["pit"][first] else ("face" if ph["land_face"][first] else "top")
        out["jq_first"] = f
        out["jq_rise"] = float(z[i : first + 1].max() - z[i])
        out["jq_first_x"] = float(ph["land_x"][first] - edge_x) if f != "pit" else math.nan
    low = np.nonzero((np.arange(n) > i) & (ph["low_z"] < -TOP_TOL))[0]
    if len(low):
        out["jq_x_clear"] = float(ph["low_x"][low[0]] - edge_x)
    out["jq_valid"] = bool(out["jq_up"] and out["jq_takeoff_top"]
                           and out["jq_flight_s"] >= 0.01 - 1e-9)  # fmt: skip
    out["jq_clean"] = bool(out["jq_valid"] and out["jq_first"] == "top")
    return out


def _session(path: str) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=opts)


def _config(t: Trial, joy: np.ndarray) -> md.Config:
    kw = {}
    if t.as_trained:
        kw = dict(integrator="implicitfast", solver_iterations=(30, 50), cmd_delay=(3, 6),
                  joint_vel_lag=1)  # fmt: skip
    return md.Config(seed=t.seed, ort_threads=1, max_current=t.max_current, backlash=True,
                     onnx=BASELINE_ONNX, command=lambda _t: joy.copy(), **kw)  # fmt: skip


def scene_for(t: Trial) -> gs.GapScene:
    toe0, _ = gs._home_toe()
    d_toe = WALK_START_TOE if t.start == "walk" else t.runup - toe0
    toe_back = toe0 + d_toe  # base x = 0: the edge sits toe0 + d_toe ahead of the base
    return gs.build(
        t.width, d_toe, takeoff_len=max(lg.RUNUP_LEN, toe_back + 0.2), themed=t.themed,
        backlash=True, landing_len=LANDING_LEN_CPU, platform_width=lg.PLATFORM_WIDTH,
    )  # fmt: skip


def _yaw(sim) -> float:
    R = sim.data.xmat[sim.trunk_id].reshape(3, 3)
    return math.atan2(R[1, 0], R[0, 0])


def run(t: Trial) -> dict:
    scene = scene_for(t)
    joy = np.zeros(md.COMMAND_DIM)
    sim = gs.make_sim(scene, _config(t, joy))
    m, d = sim.model, sim.data
    sk = sim.skills
    dt = sim.control_dt
    sprint_sess = _session(t.sprint)
    leap_sess = None
    assert t.ff is None or (t.leap is None and t.residual is None), "ff replaces the leap"
    if t.takeoff is not None:
        assert t.leap is None and t.residual is None and t.ff is None, "takeoff is the leap"
        assert t.trigger == "touchdown", "takeoff is keyed to a touchdown"
    if t.takeoff is not None:
        from ..jump import takeoff_search  # imports chain: lazily

        leap_sess = takeoff_search.TakeoffSession(_session(t.sprint), t.takeoff)
    elif t.residual is not None:
        leap_sess = ResidualSession(_session(t.sprint), t.residual)
    elif t.leap == "02":
        leap_sess = _session(GAP02_ONNX[float(t.max_current)])
    elif t.leap:
        leap_sess = _session(t.leap)
    robot = m.geom_bodyid != 0
    box = {scene.takeoff_geom: "takeoff", scene.landing_geom: "landing", scene.floor_geom: "pit"}
    post_sess = walk_sess = None
    if t.post is not None:
        assert t.post in ("roulade", "stand"), t.post
        assert t.post_trigger in ("apex", "step"), t.post_trigger
        cfg = sim.cfg  # the roulade / walk read target = default + action (scale 1, unfiltered)
        assert float(cfg.get("action_scale")) == 1.0 and cfg.get("lowpass") is None
        walk_sess = _session(t.post_walk_onnx) if t.post_walk_onnx else sim.sessions["walking"]
        post_sess = (_session(t.post_onnx or ROULADE_ONNX) if t.post == "roulade"
                     else walk_sess)  # fmt: skip
        if t.post_wrap is not None:
            post_sess = t.post_wrap(post_sess, sim)
    post_end = t.post_w + t.post_stand_s + t.post_walk_s
    exit_det = t.post_exit(scene) if t.post is not None and t.post_exit is not None else None
    exit_k = exit_reason = None

    def live_d() -> float:
        return float(scene.edge_x - d.qpos[sim.base_q])

    def freeze(name: str, sess) -> None:
        sk.session, sk.current_policy = sess, name
        sk._last_joystick = np.asarray(joy, dtype=np.float64).copy()

    qpos_phys: list[np.ndarray] = []
    hulls = hull_points(m) if t.probe else {}
    ph: dict[str, list] = {
        k: []
        for k in (
            "t",
            "com",
            "to_top",
            "to_face",
            "land_top",
            "land_face",
            "pit",
            "land_x",
            "low_x",
            "low_z",
        )
    }
    n_phys = [0]

    def probe_step() -> None:
        c = {"to_top": False, "to_face": False, "land_top": False, "land_face": False,
             "pit": False}  # fmt: skip
        lx = math.inf
        for i in range(d.ncon):
            con = d.contact[i]
            for a, b in ((con.geom1, con.geom2), (con.geom2, con.geom1)):
                if a in box and robot[b]:
                    kind = box[a]
                    if kind == "pit":
                        c["pit"] = True
                        continue
                    top = con.pos[2] >= -TOP_TOL
                    c[("to_" if kind == "takeoff" else "land_") + ("top" if top else "face")] = True
                    if kind == "landing":
                        lx = min(lx, float(con.pos[0]))
        low_x = low_z = math.nan
        if scene.edge_x - d.qpos[sim.base_q] <= NEAR_EDGE:
            best = math.inf
            for g, v in hulls.items():
                w = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
                j = int(np.argmin(w[:, 2]))
                if w[j, 2] < best:
                    best, low_x = float(w[j, 2]), float(w[j, 0])
            low_z = best
        n_phys[0] += 1
        ph["t"].append(n_phys[0] * md.SIM_DT)
        ph["com"].append(d.subtree_com[sim.trunk_id].copy())
        for k, v in c.items():
            ph[k].append(v)
        ph["land_x"].append(lx if math.isfinite(lx) else math.nan)
        ph["low_x"].append(low_x)
        ph["low_z"].append(low_z)

    def on_phys(s):
        if t.record:
            qpos_phys.append(s.data.qpos.copy())
        if t.probe:
            probe_step()
        if exit_det is not None:
            exit_det.physics(s.data.qpos)

    phase = "walkback" if t.start == "walk" else "settle"
    t_phase = 0.0
    sprint_cmd = np.zeros(13, np.float32)
    sprint_cmd[0] = CMD_VX
    leap_cmd = None
    t_switch = t_pit = None
    feet = list(sim.foot_geoms)
    lf_prev = lf_now = (False, False)
    steps = []
    k = 0
    n_max = round((WALKBACK_MAX_S + SETTLE_S + SPRINT_MAX_S + END_S + 1.0) / dt)
    t_post = None
    if t.post is not None:
        n_max += round(post_end / dt)

    def post_fires() -> bool:
        if t.post_trigger == "step":
            return k >= t.post_k
        if len(steps) < 2:
            return False
        a, b = steps[-1], steps[-2]
        airborne = not (a["takeoff"] or a["landing"] or a["pit"])
        return bool(airborne and a["base"][0] >= scene.edge_x and a["com"][2] < b["com"][2])

    while k < n_max:
        time = k * dt
        dl = live_d()
        # --- phase transitions (before this step's control) --------------------------------
        if phase == "walkback" and (dl >= t.runup or t_phase >= WALKBACK_MAX_S):
            phase, t_phase = "settle", 0.0
            joy[:] = 0.0
        elif phase == "settle" and t_phase >= SETTLE_S:
            phase, t_phase = "sprint", 0.0
            freeze("sprint", sprint_sess)
        elif phase == "sprint" and t.ff is not None:  # the scripted take-off (Trial.ff)
            if dl <= t.d_ff:
                phase, t_phase, t_switch = "leap", 0.0, time
                freeze("ff", FeedforwardSession(sprint_sess, sim, t.ff, t.max_current,
                                                t.res_scale))  # fmt: skip
            elif t_phase >= SPRINT_MAX_S:
                break
        elif phase == "sprint":
            trig = dl <= t.d_switch
            if t.trigger == "touchdown":  # gait-locked: the first foot touchdown after it (the
                # body program is symmetric, so either foot; half a stride of distance spread)
                trig = trig and any(n and not p for n, p in zip(lf_now, lf_prev, strict=True))
            if t.leap == "02":  # 02's own trigger: the toe within its trained d range
                trig = gs.true_d(scene, d) <= GAP02_TRIGGER_TOE
            if leap_sess is not None and trig:
                phase, t_phase, t_switch = "leap", 0.0, time
                freeze("leap", leap_sess)
                if t.takeoff is not None:  # the foot that just touched down pushes
                    pairs = zip(lf_now, lf_prev, strict=True)
                    leap_sess.push = next(i for i, (n, p) in enumerate(pairs)
                                          if n and not p)  # fmt: skip
                if t.leap == "02":
                    leap_cmd = np.asarray(
                        gp.gap_command(t.width, float(np.clip(gs.true_d(scene, d), 0.005, 0.04))),
                        np.float32,
                    )
            elif leap_sess is None and dl <= t.d_switch and t_switch is None:
                t_switch = time  # the run-up alone: the "switch" only starts the end clock
            elif t_phase >= SPRINT_MAX_S and t_switch is None:
                break
        elif phase == "leap" and t.post is not None and post_fires():
            phase, t_phase, t_post = "post", 0.0, time
            freeze(f"post_{t.post}", post_sess)
        elif phase == "post" and (t_phase >= t.post_w - 1e-9
                                  or (exit_det is not None and exit_det.done())):  # fmt: skip
            if exit_det is not None:
                exit_k = k
                exit_reason = "rule" if exit_det.done() else "cap"
            phase, t_phase = "stand", 0.0
            freeze("post_stand", walk_sess)
        elif phase == "stand" and t_phase >= t.post_stand_s - 1e-9:
            phase, t_phase = "walkon", 0.0
            freeze("post_walkon", walk_sess)
        elif phase == "walkon" and t_phase >= t.post_walk_s - 1e-9:
            break
        # --- commands ------------------------------------------------------------------------
        if phase == "walkback":
            joy[0] = WALK_VX
            wz = float(np.clip(-HEADING_K * _yaw(sim), -WZ_MAX, WZ_MAX))
            joy[2] = wz if t.heading_hold else 0.0
        if phase == "sprint":
            c = sprint_cmd.copy()
            if t.sprint_heading_k or t.sprint_wz:  # step 1b's heading hold (off by default)
                wz = t.sprint_wz - t.sprint_heading_k * _yaw(sim)
                c[2] = float(np.clip(wz, -t.sprint_wz_max, t.sprint_wz_max))
            sk.command = c
        elif phase == "leap":
            if t.residual is not None or t.ff is not None or t.takeoff is not None:
                sk.command = sprint_cmd.copy()  # the sprint never saw the distance slot
            elif t.leap == "02":
                sk.command = leap_cmd.copy()
            else:
                c = sprint_cmd.copy()  # the leap task keeps the sprint's twist (vx 0.4)
                c[lg.CMD_INDEX] = lg.clip_distance(dl)
                sk.command = c
        elif phase in POST_PHASES:  # all zero; the walk-on's twist vx
            c = np.zeros(13, np.float32)
            if phase == "walkon":
                c[0] = t.post_walk_vx
            sk.command = c
        r = sim.run(dt, on_physics=on_phys, stop_on_fall=False)[0]
        contacts = {"takeoff": False, "landing": False, "pit": False}
        land_x = []
        lf_prev, on = lf_now, [False, False]
        for i in range(d.ncon):
            c = d.contact[i]
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if a in box and robot[b]:
                    contacts[box[a]] = True
                    if b in feet:
                        on[feet.index(b)] = True
                    if box[a] == "landing":
                        land_x.append(float(c.pos[0]))
        com = d.subtree_com[sim.trunk_id].copy()
        row = dict(k=k, t=time, phase=phase, d=dl, base=d.qpos[sim.base_q : sim.base_q + 3].copy(),
                   com=com, yaw=math.degrees(_yaw(sim)), tilt=sim.tilt(),
                   vx=float(d.qvel[sim.base_v]), **contacts,
                   land_x=min(land_x) if land_x else math.nan)  # fmt: skip
        if t.full:
            for key in ("obs", "action", "command"):
                row[key] = np.asarray(r[key], float)
        if t.state:  # the state this step's observation was built from (before its physics)
            row["qpos"], row["qvel"] = np.asarray(r["qpos"]), np.asarray(r["qvel"])
            row["obs"] = np.asarray(r["obs"], float)
            row["action"] = np.asarray(r["action"], float)
        steps.append(row)
        lf_now = tuple(on)
        trunk_z = float(d.qpos[sim.base_q + 2])
        if t_pit is None and trunk_z < -lg.PIT_MARGIN:
            t_pit = time
        k += 1
        t_phase += dt
        if t_pit is not None and time - t_pit >= PIT_STOP_S:
            break
        if t_switch is not None and t_post is None and time - t_switch >= END_S:
            break  # (once the post phases run, they end the trial)
    out = {"trial": asdict(t), "summary": summarise(steps, scene, dt, t_switch, t_pit),
           "scene": dict(edge_x=scene.edge_x, far_x=scene.far_x, width=scene.width)}  # fmt: skip
    if t.post is not None:  # when each post phase began (None: never reached)
        first = {p: next((s["k"] for s in steps if s["phase"] == p), None) for p in POST_PHASES}
        out["summary"].update(post_fired=t_post is not None, post_k0=first["post"],
                              post_t0=t_post, stand_k0=first["stand"],
                              walkon_k0=first["walkon"])  # fmt: skip
        if exit_det is not None:
            out["summary"].update(post_exit_k=exit_k, post_exit_reason=exit_reason)
    if t.probe:
        arr = {k: np.asarray(v) for k, v in ph.items()}
        out["summary"].update(jump_quality(arr, scene.edge_x, scene.far_x, md.SIM_DT))
        s = out["summary"]
        # where the trunk first went below the tops: into the gap (x within 10 cm of it, on the
        # platforms' width) or off a platform's side / end (a duck that crossed, then kept
        # sprinting: the open-loop programs hand back to the sprint, which runs on and drifts)
        s["fell_in_gap"] = s["fell_off_side"] = False
        if t_pit is not None:
            b = next(r["base"] for r in steps if r["t"] >= t_pit)
            in_gap = (scene.edge_x - 0.1 <= b[0] <= scene.far_x + 0.1
                      and abs(b[1]) < lg.PLATFORM_WIDTH / 2)  # fmt: skip
            s["fell_in_gap"], s["fell_off_side"] = bool(in_gap), not in_gap
        s["jq_crossed"] = bool(s["jq_clean"] and s["crossed"])
        s["jq_stayed"] = bool(s["jq_clean"] and s["crossed"] and not s["fell_in_gap"])
        s["jq_stayed_strict"] = bool(s["jq_clean"] and s["stayed"])  # never below the tops
    out["steps"] = steps
    if t.record:
        out["qpos"] = np.asarray(qpos_phys)
        out["model"] = scene.model
    sk = sim = None  # free the sim before the next trial (the closures above hold `sim`)
    gc.collect()
    return out


def summarise(steps, scene, dt, t_switch, t_pit) -> dict:
    com = np.array([s["com"] for s in steps])
    trunk = np.array([s["base"][2] for s in steps])
    # crossed: latched the first time the COM is CROSS_MARGIN past the far edge with the trunk
    # out of the pit (a duck that crosses and later runs off the platform still crossed);
    # stayed: crossed and never in the pit; at rest: stayed and calm for REST_S at the end
    over = (com[:, 0] >= scene.far_x + lg.CROSS_MARGIN) & (trunk >= -lg.PIT_MARGIN)
    crossed = bool(over.any())
    stayed = crossed and t_pit is None
    speed = np.r_[0.0, np.linalg.norm(np.diff(com, axis=0), axis=1) / dt]
    calm = 0
    for v in speed[::-1]:
        if v >= lg.REST_SPEED:
            break
        calm += 1
    at_rest = stayed and calm >= lg.rest_steps(dt)
    # take-off: the last run-up contact before the first landing / pit contact
    first_far = next((i for i, s in enumerate(steps) if s["landing"] or s["pit"]), None)
    i_to = None
    if first_far is not None:
        i_to = max((i for i in range(first_far) if steps[i]["takeoff"]), default=None)
    out = dict(crossed=crossed, stayed=bool(stayed), at_rest=bool(at_rest),
               fell_in_pit=t_pit is not None, switched=t_switch is not None,
               com_end_past_far=float(com[-1, 0] - scene.far_x),
               com_max_past_far=float(com[:, 0].max() - scene.far_x),
               end_speed=float(speed[-1]))  # fmt: skip
    # contact-free take-off numbers: when the trunk root passes the take-off edge (d <= 0)
    d = np.array([s["d"] for s in steps])
    past = np.nonzero(d <= 0.0)[0]
    if len(past) and past[0] > 0:
        i = int(past[0])
        out["com_z_edge"] = float(com[i, 2])
        out["vz_edge"] = float((com[i, 2] - com[i - 1, 2]) / dt)
        out["vx_edge"] = float((com[i, 0] - com[i - 1, 0]) / dt)
        low = np.nonzero(com[i:, 2] < lg.REACH_Z)[0]
        j = i + int(low[0]) if len(low) else len(com) - 1
        out["rise_edge"] = float(com[i : j + 1, 2].max() - com[i, 2])
        out["reach"] = float(com[: j + 1, 0].max() - scene.edge_x)  # COM still >= REACH_Z
        out["airtime_edge"] = float(
            sum(1 for s in steps[i:j] if not (s["takeoff"] or s["landing"] or s["pit"])) * dt
        )
    walk = [s for s in steps if s["phase"] == "walkback"]
    if walk:
        out["walk_s"] = len(walk) * dt
        out["walk_yaw_end"] = walk[-1]["yaw"]
        out["walk_max_tilt"] = max(s["tilt"] for s in walk)
        out["walk_lateral_end"] = float(walk[-1]["base"][1])
    st = next((s for s in steps if s["phase"] == "sprint"), None)
    out["runup_actual"] = st["d"] if st else math.nan
    out["sprint_lateral_at_switch"] = math.nan
    if t_switch is not None:
        sw = next(s for s in steps if s["t"] >= t_switch)
        out["d_at_switch"] = sw["d"]
        out["vx_at_switch"] = sw["vx"]
        out["sprint_lateral_at_switch"] = float(sw["base"][1])
        out["yaw_at_switch"] = sw["yaw"]
    if i_to is not None:
        to = steps[i_to]
        out["takeoff_vx"] = to["vx"]
        out["takeoff_d"] = to["d"]
        flight = 0
        for s in steps[i_to + 1 :]:
            if s["takeoff"] or s["landing"] or s["pit"]:
                break
            flight += 1
        out["flight_s"] = flight * dt
        # (no contact-anchored rise: the last run-up contact comes after the root has passed
        # the edge, so it read 0 even for 02's jumps; rise_edge above is contact-free)
    lx = [s["land_x"] for s in steps if np.isfinite(s["land_x"])]
    out["touchdown_past_edge"] = float(lx[0] - scene.edge_x) if lx else math.nan
    return out


def row(out: dict) -> dict:
    keep = ("width", "runup", "sprint", "leap", "start", "max_current", "seed", "as_trained",
            "label")  # fmt: skip
    return {**{k: out["trial"][k] for k in keep}, **out["summary"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--sprint", required=True)
    ap.add_argument("--leap", default=None, help='leap ONNX, "02", or omit (keep sprinting)')
    ap.add_argument("--width", type=float, default=0.15)
    ap.add_argument("--runup", type=float, default=1.2)
    ap.add_argument("--start", default="stand", choices=("stand", "walk"))
    ap.add_argument("--amps", type=float, default=1.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--reference", action="store_true")
    a = ap.parse_args()
    for s in a.seeds:
        r = row(run(Trial(a.width, a.runup, a.sprint, a.leap, a.start, a.amps, s,
                          not a.reference)))  # fmt: skip
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
               if k not in ("sprint",)})  # fmt: skip


if __name__ == "__main__":
    main()
