"""Replay sprint ONNX policies (trained in mjlab on the GPU) in 01's CPU BAM sim.

Each replay is 01's `MicroduckSim` with the sprint's training robot (groundcontact collisions,
+/-1 deg backlash, BAM XL330 servos at the run's current limit), started the way 01's skill
scheduler runs an episodic skill (as 02's replay.py does for the jumps):
  1. PRE_S of velstand.onnx at a zero joystick: the duck stands;
  2. the sprint ONNX is registered as a behaviour session and triggered with
     `Skills.trigger_behavior`; for one training episode (5 s) its constant command (twist
     vx = 0.4, the training command) sits in `skills.command`;
  3. `post_s` of the gait again (films only).
Two sim settings, as 02: "reference" (Euler, no delays) and "as_trained" (implicitfast, solver
30/50, BAM command delay 3-6 physics steps, joint velocity lagged one control step).

A baseline spec (onnx None) replays the walk the sprints started from instead: 01's VelStand
retrain (iteration 2999, the checkpoint every sprint run warm-starts from, BASELINE_ONNX) walking
at the same command from the same standing start, measured over the same 5 s window; the GPU
eval's baseline is the same checkpoint (sprint_results.VELSTAND_PT).

Measured per control step over the window (sprint_metrics, the GPU eval's own definitions):
forward progress of the whole-robot COM along the trigger-time heading, lateral offset, heading
change, tilt, trunk height, whole-robot and sole contact, plus per servo: joint speed (through
the backlash, what the encoder reads), BAM torque and peak current.

  uv run --no-sync python sprint_replay.py --onnx data/training/sprint_any_1a0/iter_1499.onnx \
      --amps 1.0 --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import gc
import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import common  # noqa: F401  (MUJOCO_GL before mujoco)

import mujoco
import numpy as np
import onnxruntime as ort
import sprint_metrics as sm
from ducks import microduck as md

SKILL = "sprint"
# the walk every sprint warm-starts from: 01's VelStand retrain, iteration 2999 (its ONNX export)
BASELINE_ONNX = str(
    Path(__file__).resolve().parent.parent / "01-duck-brain/data/micro/training/velstand/"
    "iter_2999.onnx"
)
EPISODE_S = 5.0  # the training episode
CMD_VX = 0.4  # the training command (sprint_env_cfg.CMD_VX)
PRE_S = 0.5


@dataclass
class Spec:
    onnx: str | None  # None: the baseline walk (BASELINE_ONNX)
    max_current: float | None = 1.0
    seed: int = 0
    as_trained: bool = False
    post_s: float = 0.0
    record: bool = False  # qpos per physics step (films)
    themed: bool = False
    label: str = ""
    full: bool = False  # also keep each control step's obs (61), action (14), target (14)


@lru_cache(maxsize=4)
def _model(themed: bool) -> mujoco.MjModel:
    return md.load_model(themed=themed, backlash=True)


def _config(spec: Spec) -> md.Config:
    kw = {}
    if spec.as_trained:
        kw = dict(integrator="implicitfast", solver_iterations=(30, 50), cmd_delay=(3, 6),
                  joint_vel_lag=1)  # fmt: skip
    behavior_s = dict(md.Config().behavior_s)
    # + one control step: the scheduler's timer counts the trigger step too (02 replay.py)
    behavior_s[SKILL] = EPISODE_S + md.SIM_DT * md.DECIMATION
    if spec.onnx is None:  # the baseline walks with the sprints' warm start
        kw["onnx"] = BASELINE_ONNX
    return md.Config(seed=spec.seed, ort_threads=1, max_current=spec.max_current, backlash=True,
                     behavior_s=behavior_s, **kw)  # fmt: skip


def _yaw(sim) -> float:
    R = sim.data.xmat[sim.trunk_id].reshape(3, 3)
    return math.atan2(R[1, 0], R[0, 0])


def run(spec: Spec) -> dict:
    model = _model(spec.themed)
    sim = md.MicroduckSim(_config(spec), model=model)
    m, d = sim.model, sim.data
    if spec.onnx:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(spec.onnx, sess_options=opts)
        sim.sessions[SKILL] = sess
        sim.skills.behavior_sessions[SKILL] = sess
    cmd = np.zeros(13, dtype=np.float32)
    cmd[0] = CMD_VX
    world = m.geom_bodyid == 0
    feet = list(sim.foot_geoms)
    dt = sim.control_dt
    n_pre, n_ep, n_post = round(PRE_S / dt), round(EPISODE_S / dt), round(spec.post_s / dt)
    qpos_phys: list[np.ndarray] = []

    def on_phys(s):
        if spec.record:
            qpos_phys.append(s.data.qpos.copy())

    keys = ("progress", "lateral", "yaw", "tilt", "trunk_z", "airborne", "feet", "qd", "tau",
            "current", "policy", "alive")  # fmt: skip
    if spec.full:  # what the policy saw and did this step (before its physics steps)
        keys += ("obs", "action", "target")
    rec = {k: [] for k in keys}
    origin = fwd = None
    yaw0 = 0.0
    for k in range(n_pre + n_ep + n_post):
        if k == n_pre:
            if spec.onnx:
                sim.skills.trigger_behavior(SKILL)
            else:
                sim.skills.set_vel_cmd(CMD_VX, 0.0, 0.0)
            origin = d.subtree_com[sim.trunk_id][:2].copy()
            yaw0 = _yaw(sim)
            fwd = np.array([math.cos(yaw0), math.sin(yaw0)])
        if spec.onnx and sim.skills.behavior_mode == SKILL:
            sim.skills.command = cmd.copy()
        r = sim.run(dt, on_physics=on_phys, stop_on_fall=False)[0]
        if k < n_pre:
            continue
        rel = d.subtree_com[sim.trunk_id][:2] - origin
        rec["progress"].append(float(rel @ fwd))
        rec["lateral"].append(float(rel @ np.array([-fwd[1], fwd[0]])))
        dy = _yaw(sim) - yaw0
        rec["yaw"].append(math.degrees(math.atan2(math.sin(dy), math.cos(dy))))
        rec["tilt"].append(sim.tilt())
        rec["trunk_z"].append(float(d.qpos[sim.base_q + 2]))
        touch, ground = np.zeros(2, bool), False
        for i in range(d.ncon):
            g1, g2 = d.contact[i].geom1, d.contact[i].geom2
            for a, b in ((g1, g2), (g2, g1)):
                if world[a] and not world[b]:
                    ground = True
                    if b in feet:
                        touch[feet.index(b)] = True
        rec["airborne"].append(not ground)
        rec["feet"].append(touch)
        rec["qd"].append(sim.joint_vel())
        rec["tau"].append(np.asarray(r["torque"], float))
        rec["current"].append(np.asarray(r["current_peak"], float))
        rec["policy"].append(r["policy"])
        rec["alive"].append(True)
        if spec.full:
            for key in ("obs", "action", "target"):
                rec[key].append(np.asarray(r[key], float))
    steps = {k: np.asarray(v) for k, v in rec.items()}
    win = {k: v[:n_ep] for k, v in steps.items()}
    summary = sm.summarise(win, dt)
    cur = win["current"]
    summary["current_peak_A"] = float(np.nanmax(cur)) if np.isfinite(cur).any() else math.nan
    if spec.max_current:
        summary["at_limit_frac"] = float((cur >= 0.98 * spec.max_current).mean())
    summary["policy_ok"] = bool((win["policy"] == (SKILL if spec.onnx else "walking")).all())
    out = {"spec": asdict(spec), "summary": summary, "steps": steps, "n_ep": n_ep, "dt": dt,
           "n_pre": n_pre}  # fmt: skip
    if spec.record:
        out["qpos"] = np.asarray(qpos_phys)
        out["model"] = model
    del sim
    gc.collect()
    return out


def row(out: dict) -> dict:
    sp = out["spec"]
    keep = ("onnx", "max_current", "seed", "as_trained", "label")
    return {**{k: sp[k] for k in keep}, **out["summary"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--onnx", help="sprint ONNX; omit for the velstand baseline")
    ap.add_argument("--amps", type=float, default=1.0, help="current limit (A); <= 0 = none")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    amps = a.amps if a.amps > 0 else None
    for at in (False, True):
        rows = [row(run(Spec(a.onnx, amps, s, at))) for s in a.seeds]
        print(sm.line("as_trained" if at else "reference", [{**r, "env": 0} for r in rows]))
        print("           current peak", [round(r["current_peak_A"], 2) for r in rows],
              "at limit", [round(r.get("at_limit_frac", 0), 3) for r in rows])  # fmt: skip


if __name__ == "__main__":
    main()
