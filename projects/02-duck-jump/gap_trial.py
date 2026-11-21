"""Gap trials in 01's CPU BAM sim: walk up to the edge, estimate it, decide, (jump).

Each trial builds gap_scene.build(width, start_d) and runs MicroduckSim (mode "reference",
the groundcontact robot, BAM M6 servos at --max-current A) in a closed loop at 50 Hz:

  sense     ToF frame every --tof-every control steps (gap_perception.ToF: tof.py's model,
            dropouts, optional mounting error); IMU gravity + gyro; joint encoders
  estimate  gap_perception.StateEstimator (IMU attitude + leg odometry + head kinematics)
            -> EdgeMap (evidence grid in the odometry frame = the memory)
  plan      gap_perception.Planner: walk with velstand.onnx at vx 0.3, look down, stop at
            d_hat <= d_target, settle, decide against the feasibility table
  act       jump: switch the policy session to --gap-onnx with gap_command(w, d) as the
            constant command; without --gap-onnx the trial ends at the decision

Modes: v1 = the estimates above; v0 = the oracle (true w and true toe-to-edge d, from the
simulator) driving the same planner, the baseline the RL task trains with.

Outputs under data/gap_trials/<tag>/:
  trial_<id>.npz   per control step: t, planner state, commands, true base / quat / COM /
                   toe / d, estimated base / yaw / toe, edge estimates; per ToF frame: step
                   index, distance, status, ray origin + directions (world), odom points;
                   odom_origin_world (EVAL ONLY: maps odom-frame estimates into the world
                   for plots; the estimator never sees it)
  summary.parquet  one row per trial (errors at the decision, decision, outcome)
  summary.json     error statistics over the batch

  uv run python projects/02-duck-jump/gap_trial.py --grid            # 5 w x 4 d x 3 seeds
  uv run python projects/02-duck-jump/gap_trial.py --width 0.15 --d-target 0.025 --seed 0
  uv run python projects/02-duck-jump/gap_trial.py --calibrate       # gait start / coast
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import common  # noqa: F401  (headless GL setup; import before mujoco)

import gap_perception as gp
import gap_scene as gs
import numpy as np
import pandas as pd
from ducks import microduck as md
from gap_geometry import D_RANGE, GAP_DEPTH, HOLD_S, SUCCESS_MIN_TRUNK_Z, TOE_X

HERE = Path(__file__).resolve().parent
OUT = HERE / "data" / "gap_trials"
TABLE_REAL = HERE / "data" / "gap_feasibility.json"  # eval_gap.py's output, when it exists
TABLE_PLACEHOLDER = HERE / "data" / "gap_feasibility_placeholder.json"
# Outcome thresholds, as Rfs-JumpGap (jump_gap_env_cfg.py) terminates and scores: a fall =
# trunk 3 cm below the platform tops or tilt > 50 deg; success = both soles past the far edge,
# standing (tilt < 30 deg, trunk above SUCCESS_MIN_TRUNK_Z), for HOLD_S of steps with landing
# contact in an unbroken standing run (gap_geometry.hold_steps: contact flicker neither counts
# nor resets, as in mdp_gap).
PIT_Z = -0.03
FALL_TILT, UPRIGHT_TILT = 50.0, 30.0
WIDTHS = (0.05, 0.10, 0.15, 0.20, 0.30)
D_TARGETS = tuple(float(x) for x in np.linspace(D_RANGE[0], D_RANGE[1], 4))
SEEDS = (0, 1, 2)


def default_table() -> Path:
    if TABLE_REAL.exists():
        return TABLE_REAL
    if not TABLE_PLACEHOLDER.exists():  # data/ is git-ignored: a fresh clone has neither
        raise FileNotFoundError(f"no feasibility table: {TABLE_REAL} or {TABLE_PLACEHOLDER}")
    return TABLE_PLACEHOLDER


@dataclass
class TrialSpec:
    width: float
    d_target: float
    seed: int = 0
    mode: str = "v1"  # v1 = estimated, v0 = true w, d
    start_d: float | None = None  # toe-to-edge at spawn (None: 0.40 +/- 0.05 from the seed)
    max_current: float | None = 1.0
    gap_onnx: str | None = None
    table: str | None = None
    tof_every: int = 3  # 50 Hz / 3 = 16.7 Hz (the VL53L5CX runs 15 Hz at 8x8)
    dropout: float = 0.05
    mount_error_deg: float | None = None
    mount_pitch_deg: float = 0.0
    mount_yaw_deg: float = 0.0
    gyro_bias: float = 0.0  # rad/s, constant yaw-rate bias (0 = ideal gyro)
    backlash: bool = False  # +/-1 deg servo backlash (the gap task's robot); default reference
    jump_s: float = 2.5
    ready_s: float = gp.PlannerConfig.ready_s  # head-level hold before the trigger
    post_s: float = 0.5  # after a refusal, keep simulating this long (walked off?)
    max_s: float = 30.0
    tag: str = "v1"
    save: bool = True

    @property
    def id(self) -> str:
        return f"w{self.width:.3f}_d{self.d_target:.3f}_s{self.seed}"

    def resolved_start_d(self) -> float:
        if self.start_d is not None:
            return self.start_d
        return 0.40 + float(np.random.default_rng(1000 + self.seed).uniform(-0.05, 0.05))


def _yaw(q) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def oracle_estimate(scene: gs.GapScene, data) -> gp.EdgeEstimate:
    """v0: the truth, in EdgeEstimate form (world x brackets, collapsed)."""
    d = gs.true_d(scene, data)
    return gp.EdgeEstimate(True, d, scene.width, scene.width, 0.0, 1.0, 1.0, scene.edge_x,
                           scene.edge_x, scene.far_x, scene.far_x, d, d_safe=d, w_src="true",
                           w_lo=scene.width, w_hi=scene.width, near_observed=True)  # fmt: skip


def run_trial(spec: TrialSpec) -> dict:
    """One approach (+ jump). Returns the summary row; writes the npz if spec.save."""
    import onnxruntime as ort

    start_d = spec.resolved_start_d()
    scene = gs.build(spec.width, start_d, backlash=spec.backlash)
    joy = np.zeros(13)
    cfg = md.Config(seed=spec.seed, ort_threads=1, max_current=spec.max_current,
                    backlash=spec.backlash,
                    command=lambda t: joy.copy())  # fmt: skip
    sim = gs.make_sim(scene, cfg)
    if spec.gap_onnx:
        sim.sessions["gap"] = ort.InferenceSession(spec.gap_onnx)
    dt = sim.control_dt
    m, d = sim.model, sim.data
    tof = gp.ToF(m, seed=spec.seed, dropout=spec.dropout,
                 mount_error_deg=spec.mount_error_deg, mount_pitch_deg=spec.mount_pitch_deg,
                 mount_yaw_deg=spec.mount_yaw_deg)  # fmt: skip
    est = gp.StateEstimator(m, scene.foot_geoms, scene.sole_verts, sim.qpos_idx,
                            gyro_bias=spec.gyro_bias, seed=spec.seed)  # fmt: skip
    emap = gp.EdgeMap()
    table = gp.FeasibilityTable.load(spec.table or default_table())
    planner = gp.Planner(
        gp.PlannerConfig(d_target=spec.d_target, ready_s=spec.ready_s), table, D_RANGE
    )
    gyro = sim.gyro_adr

    def on_physics(s):
        est.on_gyro(s.data.sensordata[gyro : gyro + 3], md.SIM_DT)

    steps, frames = [], []
    odom_origin = None
    jump_t = None
    decided_t = None
    fell_t = None
    last_pit_view_t = math.nan
    last_edge_view = (math.nan, math.nan)
    jump_cmd_seen, hold, crossed = None, 0, False
    gap_cmd = None
    n_max = round(spec.max_s / dt)
    for k in range(n_max):
        t = k * dt
        pose = est.update(sim.projected_gravity(), sim.joint_pos())
        if odom_origin is None:  # EVAL ONLY: where the odom frame sits in the world
            odom_origin = d.qpos[sim.base_q : sim.base_q + 3] - pose.p
            odom_origin[2] = 0.0  # odom z is already relative to the take-off plane
        counts = {}
        if k % spec.tof_every == 0:
            fr = tof.frame(d)
            pts = gp.EdgeMap.points(fr.distance, fr.valid, pose.tof_origin, pose.tof_R,
                                    tof.nominal)  # fmt: skip
            counts = emap.add(pts, pose.tof_origin)
            if counts["n_below"] > 0:
                last_pit_view_t = t
            # EVAL ONLY: the near edge itself in this frame (true geometry): a platform return
            # within 2 cm before it and a drop return crossing within 2 cm after it
            hit = fr.origin + fr.directions * np.nan_to_num(fr.distance)[:, None]
            okv = fr.valid
            near_top = okv & (np.abs(hit[:, 2]) < 0.005) & (hit[:, 0] > scene.edge_x - 0.02)
            near_top &= hit[:, 0] <= scene.edge_x
            drop = okv & (hit[:, 2] < -0.01) & (hit[:, 0] < scene.edge_x + 0.02 + 1.0)
            if near_top.any() and drop.any():
                last_edge_view = (t, est.odo.travel)
            frames.append(
                (k, fr.distance, fr.status, fr.origin, fr.directions, pts, pose.tof_origin.copy())
            )
        e = emap.estimate(pose.toe_x)
        used = e if spec.mode == "v1" else oracle_estimate(scene, d)
        if jump_t is None:
            joy[:] = planner.step(t, pose, used)
            if planner.state == "decided" and decided_t is None:
                decided_t = t
                dec = planner.decision
                at_decision = dict(
                    e=e,
                    used=used,
                    d_true=gs.true_d(scene, d),
                    t=t,
                    walked=est.odo.travel,
                    # EVAL ONLY: odometry x error so far (estimated - true base displacement)
                    odom_err_x=float(pose.p[0] + odom_origin[0] - d.qpos[sim.base_q]),
                    t_since_pit_view=t - last_pit_view_t,
                    t_since_edge_view=t - last_edge_view[0],
                    blind_travel=est.odo.travel - last_edge_view[1],
                )
            if decided_t is not None and planner.ready(t) and "d_cmd_policy" not in at_decision:
                # after the ready hold (head level, standing): the task's d is trunk-nominal
                # (spawn: trunk at x_near - d - TOE_X, HOME pose), not the walked feet's
                # front: convert with the estimated base, as it is now
                if spec.mode == "v1":
                    x_edge = 0.5 * (e.near_lo + e.near_hi)
                    d_pol = x_edge - pose.p[0] - TOE_X
                else:
                    d_pol = scene.edge_x - d.qpos[sim.base_q] - TOE_X
                at_decision["d_cmd_policy"] = float(np.clip(d_pol, *D_RANGE))
                at_decision["d_policy_true"] = float(
                    scene.edge_x - d.qpos[sim.base_q] - TOE_X
                )  # EVAL ONLY
                if "gap" in sim.sessions:
                    jump_t = t
                    gap_cmd = gp.gap_command(dec.w_cmd, at_decision["d_cmd_policy"])
                    sk = sim.skills
                    sk.session, sk.current_policy = sim.sessions["gap"], "gap"
                    # joy changed on this step (the head command); 01's Skills.joystick would
                    # rebuild the command from it and overwrite gap_cmd: mark it as seen
                    sk._last_joystick = np.asarray(joy, dtype=np.float64).copy()
        if jump_t is not None:
            sim.skills.command = gap_cmd.copy()  # joystick is frozen: nothing overwrites it
        rec = sim.run(dt, on_physics=on_physics, stop_on_fall=False)[0]
        base = d.qpos[sim.base_q : sim.base_q + 3].copy()
        tilt = sim.tilt()
        if fell_t is None and (base[2] < PIT_Z or tilt > FALL_TILT):
            fell_t = t
        if jump_t is not None:
            if jump_cmd_seen is None:
                jump_cmd_seen = rec["command"].copy()  # what the gap policy saw, first step
            soles = gs.sole_world(d, scene.foot_geoms, scene.sole_verts)
            on = (
                min(p[:, 0].min() for p in soles) > scene.far_x
                and tilt < UPRIGHT_TILT
                and base[2] > SUCCESS_MIN_TRUNK_Z
            )
            grounded = gs.platform_contacts(scene, d)["landing"] > 0
            hold = hold + int(grounded) if on else 0
            if hold * dt >= HOLD_S:
                crossed = True
        steps.append(dict(
            k=k, t=t, state=planner.state if jump_t is None else "jump",
            joy=joy.copy(), head_cmd=float(joy[gp.HEAD_PITCH_SLOT]),
            base=base, quat=d.qpos[sim.base_q + 3 : sim.base_q + 7].copy(),
            com=d.subtree_com[sim.trunk_id].copy(),
            toe_true=scene.edge_x - gs.true_d(scene, d), d_true=gs.true_d(scene, d),
            base_est=pose.p.copy(), yaw_est=est.imu.yaw, toe_est=pose.toe_x,
            tof_pitch_est=pose.tof_pitch_deg,
            d_hat=used.d_hat, w_hat=used.w_hat, w_min=used.w_min, conf_d=used.conf_d,
            conf_w=used.conf_w, seen=used.seen, near_lo=used.near_lo, near_hi=used.near_hi,
            far_lo=used.far_lo, far_hi=used.far_hi, d_safe=used.d_safe, w_lo=used.w_lo,
            w_hi=used.w_hi, w_frames=emap.w_frames,
            n_below=counts.get("n_below", -1), n_top=counts.get("n_top", -1),
        ))  # fmt: skip
        if fell_t is not None and t - fell_t > 0.3:
            break
        if jump_t is not None and (t - jump_t >= spec.jump_s or crossed):
            break
        # a jump decision first holds still for ready_s (head level) before the trigger
        wait = (
            spec.post_s + (planner.cfg.ready_s if planner.decision.jump else 0.0)
            if decided_t is not None
            else 0.0
        )
        if decided_t is not None and jump_t is None and t - decided_t >= wait:
            break

    # --- outcome -----------------------------------------------------------------------------
    dec = planner.decision
    if dec is None:
        outcome = "fell" if fell_t is not None else "undecided"
    elif not dec.jump:
        outcome = "walked_off" if fell_t is not None else "refused"
    elif jump_t is None:
        outcome = "jump_no_policy"  # the decision path only (no --gap-onnx)
    elif crossed:  # checked before falls: a success is latched once held (as in training)
        outcome = "crossed"
    elif fell_t is not None:
        outcome = "fell"
    elif d.qpos[sim.base_q] > scene.far_x:
        # on the landing side at the end, but the success hold (standing: tilt < 30 deg, trunk
        # above SUCCESS_MIN_TRUNK_Z, soles past the far edge, 0.5 s) was not met in jump_s
        outcome = "across_unconfirmed"
    else:
        outcome = "short"
    a = at_decision if decided_t is not None else None
    ea = a["e"] if a else None
    row = dict(
        id=spec.id, mode=spec.mode, width=spec.width, d_target=spec.d_target, seed=spec.seed,
        start_d=start_d, max_current=spec.max_current, dropout=spec.dropout,
        backlash=spec.backlash,
        mount_pitch_deg=tof.mount_pitch_deg, mount_yaw_deg=tof.mount_yaw_deg,
        gyro_bias=spec.gyro_bias, table=table.path, table_placeholder=table.placeholder,
        stop_reason=planner.stop_reason,
        decision=None if dec is None else ("jump" if dec.jump else "refuse"),
        reason=None if dec is None else dec.reason,
        w_cmd=math.nan if dec is None else dec.w_cmd, d_cmd=math.nan if dec is None else dec.d_cmd,
        rate=math.nan if dec is None else dec.rate,
        outcome=outcome, t_decision=decided_t if decided_t is not None else math.nan,
        d_true=a["d_true"] if a else math.nan,
        d_hat=ea.d_hat if a else math.nan, w_hat=ea.w_hat if a else math.nan,
        w_min=ea.w_min if a else math.nan, dz=ea.dz if a else math.nan,
        conf_d=ea.conf_d if a else math.nan, conf_w=ea.conf_w if a else math.nan,
        w_src=ea.w_src if a else "", w_lo=ea.w_lo if a else math.nan,
        w_hi=ea.w_hi if a else math.nan, w_frames=emap.w_frames, w_conflicts=emap.w_conflicts,
        odom_err_x=(a["odom_err_x"] if a else math.nan),
        walked_odom=a["walked"] if a else math.nan,
        d_cmd_policy=a.get("d_cmd_policy", math.nan) if a else math.nan,
        d_policy_true=a.get("d_policy_true", math.nan) if a else math.nan,
        jump_cmd_w=float(jump_cmd_seen[3]) if jump_cmd_seen is not None else math.nan,
        jump_cmd_d=float(jump_cmd_seen[4]) if jump_cmd_seen is not None else math.nan,
        t_since_pit_view=a["t_since_pit_view"] if a else math.nan,
        t_since_edge_view=a["t_since_edge_view"] if a else math.nan,
        blind_travel=a["blind_travel"] if a else math.nan,
        fell_t=fell_t if fell_t is not None else math.nan,
        yaw_true_end=_yaw(d.qpos[sim.base_q + 3 : sim.base_q + 7]), yaw_est_end=est.imu.yaw,
    )  # fmt: skip
    row["err_d"] = row["d_hat"] - row["d_true"]
    row["err_w"] = row["w_hat"] - spec.width
    if spec.save:
        _save(spec, steps, frames, odom_origin, scene, row)
    del sim
    gc.collect()
    return row


def _save(spec, steps, frames, odom_origin, scene, row) -> None:
    out = OUT / spec.tag
    out.mkdir(parents=True, exist_ok=True)
    arr = {}
    for key in steps[0]:
        v = [s[key] for s in steps]
        arr[key] = np.array(v) if key != "state" else np.array(v, dtype="U16")
    np.savez_compressed(
        out / f"trial_{spec.id}.npz",
        **arr,
        tof_k=np.array([f[0] for f in frames]),
        tof_distance=np.array([f[1] for f in frames]),
        tof_status=np.array([f[2] for f in frames]),
        tof_origin=np.array([f[3] for f in frames]),
        tof_dirs=np.array([f[4] for f in frames]),
        tof_points_odom=np.array([f[5] for f in frames]),
        tof_origin_odom=np.array([f[6] for f in frames]),
        odom_origin_world=odom_origin,
        edge_x=scene.edge_x,
        far_x=scene.far_x,
        width=scene.width,
        gap_depth=GAP_DEPTH,
        spec=json.dumps(asdict(spec)),
        summary=json.dumps(row, default=float),
    )


# --- batch ---------------------------------------------------------------------------------
def stats(df: pd.DataFrame) -> dict:
    """Median / p90 of |w_hat - w| and |d_hat - d| at the decision, stop distances, counts."""

    def q(x):
        x = np.abs(np.asarray(x, dtype=float))
        x = x[np.isfinite(x)]
        if not x.size:
            return {"n": 0}
        return {"n": int(x.size), "median": float(np.median(x)),
                "p90": float(np.percentile(x, 90)), "max": float(x.max())}  # fmt: skip

    out = {
        "trials": len(df),
        "abs_err_d": q(df["err_d"]),
        "abs_err_w": q(df["err_w"]),
        "width_unknown": int((~np.isfinite(df["w_hat"].astype(float))).sum()),
        "stop_d_true": {
            "median": float(np.nanmedian(df["d_true"])),
            "min": float(np.nanmin(df["d_true"])),
            "max": float(np.nanmax(df["d_true"])),
        },  # fmt: skip
        "stop_minus_target": q(df["d_true"] - df["d_target"]),
        "outcomes": df["outcome"].value_counts().to_dict(),
        "reasons": df["reason"].value_counts().to_dict(),
        "by_width": {},
    }
    for w, g in df.groupby("width"):
        out["by_width"][f"{w:.3f}"] = {
            "abs_err_w": q(g["err_w"]),
            "abs_err_d": q(g["err_d"]),
            "width_unknown": int((~np.isfinite(g["w_hat"].astype(float))).sum()),
            "decisions": g["decision"].value_counts().to_dict(),
            "outcomes": g["outcome"].value_counts().to_dict(),
        }
    return out


def run_batch(specs: list[TrialSpec], workers: int, tag: str) -> pd.DataFrame:
    rows = []
    if workers > 1:
        # spawn, and no worker recycling: forked pools that replace workers hung here
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            for r in ex.map(run_trial, specs):
                rows.append(r)
                print(_line(r), flush=True)
    else:
        for s in specs:
            r = run_trial(s)
            rows.append(r)
            print(_line(r), flush=True)
    df = pd.DataFrame(rows)
    out = OUT / tag
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "summary.parquet")
    st = stats(df)
    (out / "summary.json").write_text(json.dumps(st, indent=2, default=float))
    print(json.dumps({k: st[k] for k in st if k != "by_width"}, indent=2, default=float))
    return df


def _line(r: dict) -> str:
    return (
        f"{r['id']} {r['mode']}: stop d={r['d_true']:.3f} (target {r['d_target']:.3f}) "
        f"d_hat={r['d_hat']:.3f} w_hat={r['w_hat']:.3f} w_min={r['w_min']:.3f} "
        f"conf_w={r['conf_w']:.2f} -> {r['decision']} ({r['reason']}) => {r['outcome']}"
    )


# --- calibration: what the walk policy does with these commands ------------------------------
def calibrate(max_current: float | None) -> None:
    """Flat floor (scene.xml), velstand.onnx at vx 0.3: (1) the head pitched down from t = 0
    vs after the gait has started; (2) how far the base coasts after vx -> 0, head down."""
    for label, head_t in (("head down from t=0", 0.0), ("head down after 1.5 s", 2.0)):

        def cmd(t, head_t=head_t):
            c = np.zeros(13)
            c[0] = 0.3 if 0.5 <= t < 6.0 else 0.0
            if t >= head_t:
                c[gp.HEAD_PITCH_SLOT] = 0.8
            return c

        sim = md.MicroduckSim(md.Config(ort_threads=1, max_current=max_current, command=cmd))
        r = sim.run(8.0, stop_on_fall=False)
        x = np.array([s["qpos"][sim.base_q] for s in r])
        i6 = round(6.0 / sim.control_dt)
        print(
            f"{label}: base x at 6 s {x[i6]:.3f} m (walked {x[i6] - x[0]:.3f}), "
            f"coast after vx -> 0: {x[-1] - x[i6]:+.4f} m, fallen {r[-1]['fallen']}"
        )
        del sim
        gc.collect()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--mode", choices=("v0", "v1"), default="v1")
    ap.add_argument("--width", type=float)
    ap.add_argument("--d-target", type=float, default=0.025)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start-d", type=float)
    ap.add_argument("--grid", action="store_true", help="5 widths x 4 d targets x 3 seeds")
    ap.add_argument("--widths", type=float, nargs="*", default=list(WIDTHS))
    ap.add_argument("--d-targets", type=float, nargs="*", default=list(D_TARGETS))
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    ap.add_argument("--max-current", type=float, default=1.0, help="A; <= 0 = no limit")
    ap.add_argument("--gap-onnx", default=None, help="gap skill policy; None = stop at decision")
    ap.add_argument(
        "--table", default=None, help="feasibility JSON (default: real, else placeholder)"
    )
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--mount-error-deg", type=float, default=None)
    ap.add_argument("--gyro-bias", type=float, default=0.0)
    ap.add_argument("--backlash", action="store_true", help="servo backlash (the gap task's)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--calibrate", action="store_true")
    a = ap.parse_args()
    mc = a.max_current if a.max_current > 0 else None
    if a.calibrate:
        calibrate(mc)
        return
    tag = a.tag or a.mode
    common_kw = dict(mode=a.mode, max_current=mc, gap_onnx=a.gap_onnx, table=a.table,
                     dropout=a.dropout, mount_error_deg=a.mount_error_deg,
                     gyro_bias=a.gyro_bias, backlash=a.backlash, tag=tag)  # fmt: skip
    if a.grid:
        specs = [TrialSpec(w, dt, s, **common_kw) for w in a.widths for dt in a.d_targets
                 for s in a.seeds]  # fmt: skip
        run_batch(specs, min(a.workers, 2), tag)
    else:
        if a.width is None:
            ap.error("--width (or --grid / --calibrate)")
        r = run_trial(TrialSpec(a.width, a.d_target, a.seed, start_d=a.start_d, **common_kw))
        print(_line(r))
        print(json.dumps(r, indent=2, default=float))


if __name__ == "__main__":
    main()
