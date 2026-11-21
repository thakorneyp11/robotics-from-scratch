"""Replay jump ONNX policies (trained in mjlab on the GPU) in 01's verified CPU BAM sim.

Does a policy trained in mjlab transfer to our CPU sim at the same servo current limit? Each
replay is 01's `MicroduckSim` (mode "reference": BAM XL330 servos with `Config.max_current`,
the groundcontact robot, +/-1 deg backlash by default as every jump task trains with), started
the way 01's skill scheduler runs an episodic skill (Roulade, the kicks):

  1. `pre_s` of the walking policy (velstand.onnx) at a zero joystick: the duck stands;
  2. the jump ONNX is registered as a behaviour session and triggered with
     `Skills.trigger_behavior`, exactly the path a Roulade key press takes: the scheduler swaps
     the session, starts the behaviour timer (one training episode: 3 s JumpHigh / gap, 4 s
     one-foot) and hands back to the gait when it runs out;
  3. while the behaviour runs, the task's constant command sits in `skills.command` (the
     scheduler zeroes it for a behaviour; JumpHigh trains with zero, so only one-foot and gap
     need the override, as gap_trial.py does for the gap skill):
       jump_high  zeros(13)
       onefoot    twist vy = +1 (stand on the left foot) / -1 (right), command[1]
       gap        gap_perception.gap_command(w, d): [w, d] in the head_command slots 3, 4
  4. `post_s` of the gait again (for the films).

Measured over the behaviour window, the way eval_jumps.py measures a GPU episode (50 Hz samples,
ARM = 5 steps after the trigger, the episode ends at the first termination: tilt > 50 deg or
trunk z < 0.05 m, as Rfs-JumpHigh terminates): COM rise above its step-ARM height (eval_jumps'
`com_rise_cm`), COM rise above its take-off height in the longest flight (`com_rise_to_cm`,
ceiling.py's `com_rise`: the ballistic jump), longest flight, foot clearance, survived, end tilt,
max |joint speed|, peak servo current (`current_peak`, A), one-foot hold. For the gap: the
outcome (success / pit / fall / refusal / other, eval_gap.py's classes; success = both soles
past the far edge on the landing box, upright, 0.5 s, as gap_trial.py scores it) and the COM
travel.

`summarise_episode` is shared with results.py, which applies it to eval_jumps.py's per-step
npz logs, so GPU and CPU numbers come from one function.

  uv run --no-sync python replay.py --onnx data/training/jump_high/iter_0200.onnx \
      --task jump_high --amps 1.0 --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from dataclasses import asdict, dataclass, field
from functools import lru_cache

import common  # noqa: F401  (headless GL setup; import before mujoco)

import gap_perception as gp
import gap_scene as gs
import mujoco
import numpy as np
import onnxruntime as ort
from ducks import microduck as md
from gap_geometry import HOLD_S, SUCCESS_MIN_TRUNK_Z, TOE_X, hold_steps

ARM = 5  # eval_jumps.ARM / mdp.ARM_STEPS
FALL_TILT = 50.0  # jump_high_env_cfg.FALL_TILT_DEG
MIN_TRUNK_Z = 0.05  # jump_high_env_cfg.MIN_TRUNK_Z (on the take-off plane, z = 0)
PIT_Z = -0.03  # gap: trunk 3 cm below the platform tops (gap_trial.PIT_Z, fell_in_pit)
UPRIGHT_TILT = 30.0  # gap success (gap_geometry.hold_steps)
JUMPED_MS = 40.0  # eval_jumps: a "jumper" flew >= 40 ms
# one training episode per task (jump_high_env_cfg / onefoot_env_cfg EPISODE_LENGTH_S; the gap
# task is built from JumpHigh and keeps its 3 s)
EPISODE_S = {"jump_high": 3.0, "onefoot": 4.0, "onefoot_stand": 4.0, "gap": 3.0}
ONEFOOT = ("onefoot", "onefoot_stand")  # tasks with the foot command
TASKS = tuple(EPISODE_S)
SKILL = "jump"


@dataclass
class ReplaySpec:
    onnx: str
    task: str = "jump_high"
    max_current: float | None = 1.0
    seed: int = 0
    backlash: bool = True
    foot: float = 1.0  # onefoot: +1 left, -1 right
    width: float = 0.10  # gap
    d: float = 0.025  # gap: toe -> take-off edge at spawn (m), inside D_RANGE
    pre_s: float = 0.5
    post_s: float = 0.0
    as_trained: bool = False  # implicitfast 30/50, BAM command delay 3-6, joint_vel lag 1
    record: bool = False  # keep qpos per physics step (films)
    themed: bool = False
    label: str = ""
    extra: dict = field(default_factory=dict)


def command(spec: ReplaySpec, scene: gs.GapScene | None = None) -> np.ndarray:
    c = np.zeros(13, dtype=np.float32)
    if spec.task in ONEFOOT:
        c[1] = spec.foot
    elif spec.task == "gap":
        # the task's d is trunk-nominal: spawn base x = x_near - d - TOE_X (mdp_gap.reset);
        # MicroduckSim starts the base at x = 0, so d_policy = edge_x - TOE_X
        c[:] = gp.gap_command(spec.width, scene.edge_x - TOE_X)
    return c


@lru_cache(maxsize=4)
def _model(backlash: bool, themed: bool) -> mujoco.MjModel:
    return md.load_model(themed=themed, backlash=backlash)


def _config(spec: ReplaySpec) -> md.Config:
    kw = {}
    if spec.as_trained:
        kw = dict(integrator="implicitfast", solver_iterations=(30, 50), cmd_delay=(3, 6),
                  joint_vel_lag=1)  # fmt: skip
    behavior_s = dict(md.Config().behavior_s)
    # + one control step: the scheduler's timer counts the trigger step's dt as well, so a
    # window of exactly EPISODE_S would give the skill one step less than a training episode
    behavior_s[SKILL] = EPISODE_S[spec.task] + md.SIM_DT * md.DECIMATION
    return md.Config(seed=spec.seed, ort_threads=1, max_current=spec.max_current,
                     backlash=spec.backlash, behavior_s=behavior_s, **kw)  # fmt: skip


def run(spec: ReplaySpec) -> dict:
    """One replay. Returns {"spec", "summary", "steps" (per control step arrays), optionally
    "qpos" (per physics step) and the gap scene geometry}."""
    scene = None
    if spec.task == "gap":
        scene = gs.build(spec.width, spec.d, backlash=spec.backlash, themed=spec.themed)
        model = scene.model
    else:
        model = _model(spec.backlash, spec.themed)
    sim = md.MicroduckSim(_config(spec), model=model)
    m, d = sim.model, sim.data
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(spec.onnx, sess_options=opts)
    sim.sessions[SKILL] = sess
    sim.skills.behavior_sessions[SKILL] = sess  # what Skills.__init__ does for roulade.onnx
    cmd = command(spec, scene)

    world = m.geom_bodyid == 0
    robot_geoms = ~world
    sites = [m.site("left_foot").id, m.site("right_foot").id]
    feet = list(sim.foot_geoms)
    dt = sim.control_dt
    n_pre = round(spec.pre_s / dt)
    n_ep = round(EPISODE_S[spec.task] / dt)
    n_post = round(spec.post_s / dt)
    qpos_phys: list[np.ndarray] = []
    phys_com, phys_air = [], []  # every 5 ms physics step: COM z, whole robot off the ground

    def on_phys(s):
        dd = s.data
        phys_com.append(float(dd.subtree_com[s.trunk_id][2]))
        phys_air.append(not any(world[dd.contact[i].geom1] != world[dd.contact[i].geom2]
                                for i in range(dd.ncon)))  # fmt: skip
        if spec.record:
            qpos_phys.append(dd.qpos.copy())

    keys = ("t", "trunk_z", "trunk_x", "com_z", "com_x", "foot_z", "airborne", "feet", "tilt",
            "qd", "current", "policy", "soles_min_x", "landing")  # fmt: skip
    rec = {k: [] for k in keys}
    for k in range(n_pre + n_ep + n_post):
        if k == n_pre:
            sim.skills.trigger_behavior(SKILL)
        if sim.skills.behavior_mode == SKILL:
            sim.skills.command = cmd.copy()
        # the state the policy acts on this step (eval_jumps logs it before the policy step)
        touch = np.zeros(2, bool)
        ground = False
        landing = False
        for i in range(d.ncon):
            g1, g2 = d.contact[i].geom1, d.contact[i].geom2
            for a, b in ((g1, g2), (g2, g1)):
                if world[a] and robot_geoms[b]:
                    ground = True
                    if b in feet:
                        touch[feet.index(b)] = True
                    if scene is not None and a == scene.landing_geom:
                        landing = True
        com = d.subtree_com[sim.trunk_id]
        rec["t"].append(k * dt)
        rec["trunk_z"].append(float(d.qpos[sim.base_q + 2]))
        rec["trunk_x"].append(float(d.qpos[sim.base_q]))
        rec["com_z"].append(float(com[2]))
        rec["com_x"].append(float(com[0]))
        rec["foot_z"].append(float(min(d.site_xpos[s][2] for s in sites)))
        rec["airborne"].append(not ground)
        rec["feet"].append(touch)
        rec["tilt"].append(sim.tilt())
        rec["qd"].append(float(np.abs(sim.joint_vel()).max()))
        rec["landing"].append(landing)
        if scene is not None:
            soles = gs.sole_world(d, scene.foot_geoms, scene.sole_verts)
            rec["soles_min_x"].append(float(min(p[:, 0].min() for p in soles)))
        else:
            rec["soles_min_x"].append(math.nan)
        r = sim.run(dt, on_physics=on_phys, stop_on_fall=False)[0]
        rec["policy"].append(r["policy"])
        rec["current"].append(np.asarray(r["current_peak"], float))
    steps = {k: np.asarray(v) for k, v in rec.items()}
    summary = summarise_replay(steps, spec, n_pre, n_ep, scene)
    summary.update(rise_200hz(np.asarray(phys_com), np.asarray(phys_air, bool), n_pre,
                              summary["steps"]))  # fmt: skip
    out = {"spec": asdict(spec), "summary": summary, "steps": steps, "n_pre": n_pre,
           "n_ep": n_ep, "dt": dt}  # fmt: skip
    if spec.record:
        out["qpos"] = np.asarray(qpos_phys)
        out["model"] = model
    if scene is not None:
        out["scene"] = dict(edge_x=scene.edge_x, far_x=scene.far_x, width=scene.width)
    del sim, sess
    gc.collect()
    return out


# --- measurement ----------------------------------------------------------------------------
def longest_run(mask: np.ndarray) -> tuple[int, int]:
    """(length, start) of the longest run of True (eval_jumps.longest_run)."""
    best, start, cur, cur_start = 0, -1, 0, 0
    for i, v in enumerate(mask):
        if v:
            if cur == 0:
                cur_start = i
            cur += 1
            if cur > best:
                best, start = cur, cur_start
        else:
            cur = 0
    return best, start


def summarise_episode(com_z, trunk_z, foot_z, airborne, tilt, qd, last: int, T: int,
                      dt: float, feet=None, support_left: bool | None = None) -> dict:  # fmt: skip
    """One episode's numbers, eval_jumps.summarise's definitions plus the take-off-referenced
    rise and a one-foot hold. Arrays are per control step from the episode's first step;
    `last` = steps alive (before the first termination), T = the episode's full length.
    feet = [left, right] contact. With `support_left` (the one-foot command), the hold counts
    only the COMMANDED foot alone on the ground; without it, either foot alone."""
    sl = slice(0, last)
    com, trunk, foot = com_z[sl], trunk_z[sl], foot_z[sl]
    air = np.asarray(airborne[sl], bool)
    flight, fstart = longest_run(air[ARM:]) if last > ARM else (0, -1)
    fstart = fstart + ARM if flight else -1
    clear = float(foot[fstart : fstart + flight].max() - foot[ARM]) if flight else 0.0
    rise_to = 0.0
    if flight:
        rise_to = float(com[fstart : fstart + flight].max() - com[max(fstart - 1, 0)])
    one = 0.0
    if feet is not None and last > ARM:
        f = np.asarray(feet[sl], bool)
        if support_left is None:
            alone = f.sum(-1) == 1
        else:
            sup, lift = (0, 1) if support_left else (1, 0)
            alone = f[:, sup] & ~f[:, lift]
        single = alone & (np.asarray(tilt[sl]) < UPRIGHT_TILT)
        after = fstart + flight if flight else ARM
        one = longest_run(single[after:])[0] * dt
    return dict(
        steps=int(last),
        survived=bool(last == T),
        com_rise_cm=100 * float(com[ARM:].max() - com[ARM]) if last > ARM else 0.0,
        com_rise_to_cm=100 * rise_to,
        trunk_rise_cm=100 * float(trunk[ARM:].max() - trunk[ARM]) if last > ARM else 0.0,
        flight_ms=1000 * flight * dt,
        takeoff_s=fstart * dt if flight else math.nan,
        foot_clear_cm=100 * clear,
        max_tilt_deg=float(np.max(tilt[sl])) if last else 0.0,
        end_tilt_deg=float(tilt[last - 1]) if last else 0.0,
        max_qd=float(np.max(qd[sl])) if last else 0.0,
        onefoot_s=one,
    )


def rise_200hz(com: np.ndarray, air: np.ndarray, n_pre: int, last: int) -> dict:
    """The take-off-referenced COM rise at the physics rate (200 Hz), as ceiling.py measures
    com_rise: the longest flight after step ARM of the skill, max COM z in it minus COM z at
    the physics step before lift-off. The 50 Hz version references a sample up to 20 ms before
    lift-off, while the COM is still rising, so it reads higher."""
    k = md.DECIMATION
    a0, a1 = (n_pre + ARM) * k, (n_pre + last) * k
    if a1 <= a0:
        return dict(com_rise_200hz_cm=0.0, flight_200hz_ms=0.0)
    n, s = longest_run(air[a0:a1])
    s += a0
    rise = float(com[s : s + n].max() - com[s - 1]) if n else 0.0
    return dict(com_rise_200hz_cm=100 * rise, flight_200hz_ms=1000 * n * md.SIM_DT)


def summarise_replay(s: dict, spec: ReplaySpec, n_pre: int, n_ep: int, scene) -> dict:
    ep = slice(n_pre, n_pre + n_ep)
    tilt, trunk = s["tilt"][ep], s["trunk_z"][ep]
    low = PIT_Z if scene is not None else MIN_TRUNK_Z
    bad = (tilt > FALL_TILT) | (trunk < low)
    # the episode ends at the first termination; a gap episode may end in the pit (the trunk
    # far below the floor's 0.05 m) without the tilt limit firing
    if scene is not None:
        over = (s["com_x"][ep] > scene.edge_x) & (s["com_x"][ep] < scene.far_x)
        bad |= (trunk < MIN_TRUNK_Z) & ~over
    last = int(np.argmax(bad)) if bad.any() else n_ep
    support_left = spec.foot > 0 if spec.task in ONEFOOT else None
    out = summarise_episode(s["com_z"][ep], trunk, s["foot_z"][ep], s["airborne"][ep], tilt,
                            s["qd"][ep], last, n_ep, md.SIM_DT * md.DECIMATION,
                            feet=s["feet"][ep], support_left=support_left)  # fmt: skip
    cur = s["current"][ep][: max(last, 1)]
    out["current_peak_A"] = float(np.nanmax(cur)) if np.isfinite(cur).any() else math.nan
    out["policy_ok"] = bool((s["policy"][ep] == SKILL).all())
    out["com_travel_cm"] = 100 * float(s["com_x"][ep][max(last - 1, 0)] - s["com_x"][ep][ARM])
    if scene is not None:
        out.update(gap_outcome(s, ep, last, n_ep, scene))
    return out


def gap_outcome(s: dict, ep: slice, last: int, n_ep: int, scene) -> dict:
    dt = md.SIM_DT * md.DECIMATION
    on = (s["soles_min_x"][ep] > scene["far_x"] if isinstance(scene, dict) else
          s["soles_min_x"][ep] > scene.far_x)  # fmt: skip
    edge = scene["edge_x"] if isinstance(scene, dict) else scene.edge_x
    far = scene["far_x"] if isinstance(scene, dict) else scene.far_x
    # gap_geometry's success test (as mdp_gap): standing past the edge, counting landing-contact
    # steps; a step without contact neither counts nor breaks the run
    on = on & (s["tilt"][ep] < UPRIGHT_TILT) & (s["trunk_z"][ep] > SUCCESS_MIN_TRUNK_Z)
    held = hold_steps(on[:last], s["landing"][ep][:last])
    success = held * dt >= HOLD_S
    terminated = last < n_ep
    com_x = s["com_x"][ep]
    over_gap = last > 0 and edge < com_x[last - 1] < far
    pit = bool((s["trunk_z"][ep][: last + 1] < PIT_Z).any()) if last else False
    if success:
        outcome = "success"
    elif terminated and (pit or over_gap):
        outcome = "pit"
    elif terminated:
        outcome = "fall"
    elif s["soles_min_x"][ep][last - 1] < edge and s["tilt"][ep][last - 1] < UPRIGHT_TILT:
        outcome = "refusal"
    else:
        outcome = "other"
    return dict(
        outcome=outcome,
        width_cm=100 * (far - edge),
        com_max_past_edge_cm=100 * float(com_x[:last].max() - edge) if last else 0.0,
    )


def row(out: dict) -> dict:
    """A flat, JSON-able row: the spec's key fields plus the summary."""
    sp = out["spec"]
    keep = ("onnx", "task", "max_current", "seed", "backlash", "foot", "width", "d", "pre_s",
            "as_trained", "label")  # fmt: skip
    return {**{k: sp[k] for k in keep}, **out["summary"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--task", choices=TASKS, default="jump_high")
    ap.add_argument("--amps", type=float, default=1.0, help="current limit (A); <= 0 = none")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--no-backlash", action="store_true")
    ap.add_argument("--as-trained", action="store_true")
    ap.add_argument("--foot", type=float, default=1.0)
    ap.add_argument("--width", type=float, default=0.10)
    ap.add_argument("--d", type=float, default=0.025)
    ap.add_argument("--pre-s", type=float, default=0.5)
    a = ap.parse_args()
    for seed in a.seeds:
        spec = ReplaySpec(a.onnx, a.task, a.amps if a.amps > 0 else None, seed,
                          not a.no_backlash, a.foot, a.width, a.d, a.pre_s,
                          as_trained=a.as_trained)  # fmt: skip
        print(json.dumps(row(run(spec)), default=float), flush=True)


if __name__ == "__main__":
    main()
