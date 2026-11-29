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

The live distance d = x_near - (trunk root x) is ground truth (sim only, as 02's gap loop).
Two sim settings, as the sprint: "reference" and "as_trained" (cmd delay 3-6 physics steps,
joint velocity lagged one control step, implicitfast 30/50).

Outcome per trial (leap_geometry): crossed, at_rest; plus the take-off (last step a robot geom
touches the run-up box before the first landing or pit contact): speed, live distance; flight
time (no contact at all); first touchdown x past the take-off edge (any robot geom, on the
landing box), COM rise above its take-off height.

  uv run --no-sync python chain.py --sprint data/training/sprint_upright_1a0/iter_0800.onnx \
      --width 0.15 --runup 1.2 --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import gc
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import common  # noqa: F401  (MUJOCO_GL before mujoco)

import gap_perception as gp
import gap_scene as gs
import leap_geometry as lg
import numpy as np
import onnxruntime as ort
from ducks import microduck as md
from sprint_replay import BASELINE_ONNX, CMD_VX

HERE = Path(__file__).resolve().parent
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


RES_STEPS = 45  # residual horizon after the switch (control steps, 0.9 s)
RES_MAX = 0.8  # rad, per joint offset bound


def residual_table(params) -> np.ndarray:
    """(RES_STEPS, 14) offsets from 11 params in [-1, 1]: start step, two phase lengths, then
    per phase (hip_pitch, knee, ankle) of both legs (right = -left, as HOME), neck_pitch."""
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
    if t.residual is not None:
        leap_sess = ResidualSession(_session(t.sprint), t.residual)
    elif t.leap == "02":
        leap_sess = _session(GAP02_ONNX[float(t.max_current)])
    elif t.leap:
        leap_sess = _session(t.leap)
    robot = m.geom_bodyid != 0
    box = {scene.takeoff_geom: "takeoff", scene.landing_geom: "landing", scene.floor_geom: "pit"}

    def live_d() -> float:
        return float(scene.edge_x - d.qpos[sim.base_q])

    def freeze(name: str, sess) -> None:
        sk.session, sk.current_policy = sess, name
        sk._last_joystick = np.asarray(joy, dtype=np.float64).copy()

    qpos_phys: list[np.ndarray] = []

    def on_phys(s):
        if t.record:
            qpos_phys.append(s.data.qpos.copy())

    phase = "walkback" if t.start == "walk" else "settle"
    t_phase = 0.0
    sprint_cmd = np.zeros(13, np.float32)
    sprint_cmd[0] = CMD_VX
    leap_cmd = None
    t_switch = t_pit = None
    steps = []
    k = 0
    n_max = round((WALKBACK_MAX_S + SETTLE_S + SPRINT_MAX_S + END_S + 1.0) / dt)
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
        elif phase == "sprint":
            trig = dl <= t.d_switch
            if t.leap == "02":  # 02's own trigger: the toe within its trained d range
                trig = gs.true_d(scene, d) <= GAP02_TRIGGER_TOE
            if leap_sess is not None and trig:
                phase, t_phase, t_switch = "leap", 0.0, time
                freeze("leap", leap_sess)
                if t.leap == "02":
                    leap_cmd = np.asarray(
                        gp.gap_command(t.width, float(np.clip(gs.true_d(scene, d), 0.005, 0.04))),
                        np.float32,
                    )
            elif leap_sess is None and dl <= t.d_switch and t_switch is None:
                t_switch = time  # the run-up alone: the "switch" only starts the end clock
            elif t_phase >= SPRINT_MAX_S and t_switch is None:
                break
        # --- commands ------------------------------------------------------------------------
        if phase == "walkback":
            joy[0] = WALK_VX
            wz = float(np.clip(-HEADING_K * _yaw(sim), -WZ_MAX, WZ_MAX))
            joy[2] = wz if t.heading_hold else 0.0
        if phase == "sprint":
            sk.command = sprint_cmd.copy()
        elif phase == "leap":
            if t.residual is not None:
                sk.command = sprint_cmd.copy()  # the sprint never saw the distance slot
            elif t.leap == "02":
                sk.command = leap_cmd.copy()
            else:
                c = sprint_cmd.copy()  # the leap task keeps the sprint's twist (vx 0.4)
                c[lg.CMD_INDEX] = lg.clip_distance(dl)
                sk.command = c
        r = sim.run(dt, on_physics=on_phys, stop_on_fall=False)[0]
        contacts = {"takeoff": False, "landing": False, "pit": False}
        land_x = []
        for i in range(d.ncon):
            c = d.contact[i]
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if a in box and robot[b]:
                    contacts[box[a]] = True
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
        steps.append(row)
        trunk_z = float(d.qpos[sim.base_q + 2])
        if t_pit is None and trunk_z < -lg.PIT_MARGIN:
            t_pit = time
        k += 1
        t_phase += dt
        if t_pit is not None and time - t_pit >= PIT_STOP_S:
            break
        if t_switch is not None and time - t_switch >= END_S:
            break
    out = {"trial": asdict(t), "summary": summarise(steps, scene, dt, t_switch, t_pit),
           "scene": dict(edge_x=scene.edge_x, far_x=scene.far_x, width=scene.width)}  # fmt: skip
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
