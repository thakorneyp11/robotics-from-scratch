"""Puppet on the floor: a target pose the Microduck holds with its policy off.

The Duck Lab's Puppet mode drops the Microduck on the floor with the policy off and every servo
held at a constant target by BAM's XL330 model. At HOME (infer_policy.py DEFAULT_POSE, which is
also scene.xml's STAND keyframe) it pitches forward and falls: `--why` prints the fall. The floor
default is HOME with the neck pitched further back, NECK_PITCH_DEG (the owner's pick). The default
run sweeps the neck pitch and counts how many single-servo nudges the pick survives.

No constant pose found so far holds for good: the loaded servos sag slowly (the knee's error
grows), the lean grows with it, and the duck tips in the end. tip_time() measures when.

The start is the web Puppet's floor start, exactly: MicroduckSim's reset (reference mode, BAM on,
trunk at TRUNK_Z0, joints at HOME), then the targets set once and held; physics steps only (no
policy, no control step). A pose *stands* when the trunk stays upright (tilt < RECOVERED_TILT and
trunk z > RECOVERED_Z, experiments.py's "gets up" test) at every physics step for STAND_S seconds.
A *nudge*: after SETTLE_S seconds standing, one servo's target moves by ± some degrees (clipped to
the joint's range) and the run goes on for NUDGE_S seconds; the pose survives it if it stays
upright throughout. 14 servos x 2 signs = 28 nudges.

    uv run --no-sync python floor_pose.py            # the neck sweep, then the pick's nudges
    uv run --no-sync python floor_pose.py --why      # HOME's fall, every 0.2 s

web_export.py writes floor_targets() into the Microduck's meta.json as puppet.floor_targets.
"""

import argparse
import gc
from multiprocessing import Pool

import common  # noqa: F401  (headless GL setup; import before mujoco)

import numpy as np
from ducks import microduck as md

RECOVERED_TILT, RECOVERED_Z = 25.0, 0.09  # experiments.py:128 (the "gets up" test)
STAND_S = 10.0
LONG_S = 300.0  # tip_time() gives up here
SETTLE_S = 2.0
NUDGE_S = 5.0
WORKERS = 12  # processes for the sweep

NECK = md.JOINTS.index("neck_pitch")
NECK_PITCH_DEG = 28.5  # the owner's pick (2026-12-06); HOME has 20
SWEEP_DEG = (20, 22, 24, 25, 26, 27, 28, 28.5, 29, 30, 31, 32, 34, 36, 40)
HIP, KNEE, ANKLE = (md.JOINTS.index(f"left_{n}") for n in ("hip_pitch", "knee", "ankle"))


def pose(neck_deg: float = NECK_PITCH_DEG) -> np.ndarray:
    """HOME with the neck pitch target at `neck_deg`."""
    q = md.HOME.astype(np.float64).copy()
    q[NECK] = np.radians(neck_deg)
    return q


def floor_targets() -> np.ndarray:
    return pose()


def upright(sim: md.MicroduckSim) -> bool:
    return sim.tilt() < RECOVERED_TILT and sim.data.qpos[sim.base_q + 2] > RECOVERED_Z


def hold(targets: np.ndarray, seconds: float = STAND_S,
         nudge: tuple[int, float] | None = None) -> dict:  # fmt: skip
    """Targets held from the floor start. With `nudge` = (servo, rad): after SETTLE_S s, that
    servo's target moves by rad (clipped to its range), then `seconds` more."""
    tgt = np.asarray(targets, dtype=np.float64).copy()
    gc.collect()  # a dropped MicroduckSim is freed only by the cycle collector
    sim = md.MicroduckSim(md.Config())  # reference mode, BAM on: the web Puppet's sim
    sim._set_targets(tgt)
    m = sim.model
    phases = [(SETTLE_S, None), (seconds, nudge)] if nudge else [(seconds, None)]
    worst = 0.0
    for dur, nd in phases:
        if nd is not None:
            j, dq = nd
            lo, hi = m.jnt_range[m.actuator_trnid[j, 0]]
            tgt[j] = float(np.clip(tgt[j] + dq, lo, hi))
            sim._set_targets(tgt)
        for _ in range(round(dur / md.SIM_DT)):
            sim._physics_step(None)
            worst = max(worst, sim.tilt())
            if not upright(sim):
                return {"stood": False, "t_fail": sim.counter * md.SIM_DT, "tilt_max": worst}
    return {"stood": True, "t_fail": None, "tilt_max": worst, "tilt_end": sim.tilt(),
            "z_end": float(sim.data.qpos[sim.base_q + 2])}  # fmt: skip


def tip_time(targets: np.ndarray | None = None) -> float | None:
    """When the held pose stops being upright (s), or None if it lasts LONG_S."""
    return hold(floor_targets() if targets is None else targets, LONG_S)["t_fail"]


def _nudge(args):
    targets, j, deg = args
    return hold(targets, NUDGE_S, nudge=(j, np.radians(deg)))["stood"]


def nudges(targets: np.ndarray, deg: float, pool=None) -> list[bool]:
    """Whether the pose survives each of the 28 nudges, in (servo, +deg), (servo, −deg) order."""
    jobs = [(targets, j, s * deg) for j in range(len(md.JOINTS)) for s in (+1, -1)]
    return pool.map(_nudge, jobs) if pool else [_nudge(a) for a in jobs]


def why() -> None:
    """HOME's fall: tilt, the whole-body CoM against the soles, the leg servos' errors and
    torques, and their stiffness against what an inverted pendulum of this robot needs."""
    tgt = md.HOME.astype(np.float64)
    sim = md.MicroduckSim(md.Config())
    sim._set_targets(tgt)
    d, m = sim.data, sim.model
    mass = float(m.body_subtreemass[sim.trunk_id])
    print(f"robot mass {mass:.3f} kg; force limit {m.actuator_forcerange[KNEE, 1]:.3f} N·m")
    legs = [HIP, KNEE, ANKLE]
    while sim.counter * md.SIM_DT < 3.0:
        sim._physics_step(None)
        if sim.counter % 40:
            continue
        com = d.subtree_com[sim.trunk_id]
        sole = np.mean([d.geom_xpos[g] for g in sim.foot_geoms], axis=0)
        err = np.degrees(sim.joint_pos() - tgt)[legs]
        tau = d.actuator_force[legs]
        print(f"t {sim.counter * md.SIM_DT:4.1f}  tilt {sim.tilt():5.1f}  "
              f"CoM x − sole x {1000 * (com[0] - sole[0]):+6.1f} mm  "
              f"error hip/knee/ankle {err[0]:+5.1f} {err[1]:+5.1f} {err[2]:+5.1f} deg  "
              f"torque {tau[0]:+.3f} {tau[1]:+.3f} {tau[2]:+.3f} N·m")  # fmt: skip
        if sim.counter == 40:
            h = float(com[2] - d.geom_xpos[sim.foot_geoms[0]][2])
            k = abs(tau[1] / np.radians(err[1]))
            print(f"  knee stiffness ~{k:.2f} N·m/rad per servo; two ankles need > m·g·h = "
                  f"{mass * 9.81 * h:.3f} N·m/rad together to hold the CoM "
                  f"({1000 * h:.0f} mm up) like an inverted pendulum")  # fmt: skip
        if not upright(sim):
            print("down at", sim.counter * md.SIM_DT, "s")
            break


def _stand(deg):
    return hold(pose(deg))


def sweep() -> None:
    """Which neck pitch targets stand, then the pick's nudge counts."""
    q = floor_targets()
    with Pool(WORKERS) as pool:
        rows = pool.map(_stand, SWEEP_DEG)
        n10, n5 = nudges(q, 10.0, pool), nudges(q, 5.0, pool)
    print("neck pitch  stands  max tilt  falls at")
    for deg, r in zip(SWEEP_DEG, rows, strict=True):
        fell = "" if r["stood"] else f"{r['t_fail']:6.2f} s"
        print(f"  {deg:6.1f}°   {'yes' if r['stood'] else 'no ':3}   {r['tilt_max']:6.1f}°  {fell}")
    tip = tip_time()
    held = f"tips at {tip:.1f} s" if tip else f"holds {LONG_S:g} s"
    print(f"pick {NECK_PITCH_DEG}°: {held}")
    print(f"pick {NECK_PITCH_DEG}°: ±10° nudges {sum(n10)} / 28, ±5° nudges {sum(n5)} / 28")
    for deg, ok in ((10, n10), (5, n5)):
        fails = [f"{md.JOINTS[i // 2]} {'+' if i % 2 == 0 else '−'}{deg}°"
                 for i, good in enumerate(ok) if not good]  # fmt: skip
        print(f"  falls after ±{deg}°:", ", ".join(fails) or "none")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--why", action="store_true", help="print HOME's fall")
    a = ap.parse_args()
    why() if a.why else sweep()


if __name__ == "__main__":
    main()
