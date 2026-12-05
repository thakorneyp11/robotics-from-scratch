"""The imitation prior's reference: the scripted standing head-throw jump as joint targets (CPU).

jump_ceiling.py's `stand` search (objective distance_feet, head arm) found a standing jump that
clears 22.5 cm at 1.75 A: crouch, throw neck / head, push with the feet, land on the far top.
This samples that program (02's ceiling.Jump + head, jump_ceiling._head_jump_cls) at every
control step (20 ms) from program time 0 to t_takeoff + TAIL_S, t_takeoff from one run of
ceiling.simulate (02's sim: reference BAM, groundcontact robot, no backlash, from STANCE):

    data/reference/headthrow_{1a75,1a0}.npz
      names      (14,) joint names, the CPU actuator order (from the model, not a list)
      q_target   (K, 14) the program's servo targets at t = k * 20 ms (absolute angles, rad)
      q_actual   (K, 14) the simulated joint positions at the same times (k = 0: after the
                 first physics step; then the end of control step k - 1)
      t          (K,) program time (s); dt = 0.02
      t_push, t_takeoff, t_touchdown, limit, com_vz_takeoff, flight_time, dist_trunk
      root_x     (K,) trunk root x minus its value at t = 0 (m); root_dx_takeoff: at t_takeoff
      toe0       the HOME toe's x ahead of the root (m): standing with the toe at the edge, the
                 live distance is toe0
      home       (14,) the CPU HOME (ducks.microduck.HOME), stance (14,) 02's STANCE

The GPU task maps the columns to its own joints BY NAME (mdp_leap.load_reference).

  uv run --no-sync python imit_reference.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "02-duck-jump"))
import jump_ceiling as jc  # noqa: E402

OUT = HERE / "data/reference"
TAIL_S = 0.2  # sampled past take-off: the throw's follow-through into the flight
LIMITS = {"1a75": 1.75, "1a0": 1.0}


def export(tag: str, lim: float) -> dict:
    import gap_scene as gs
    import mujoco
    from ducks import microduck as md

    C, HeadJump = jc._head_jump_cls()
    best = jc.best_stand("distance_feet", lim, "head")
    b = C.make_bench()
    C.set_current(b, lim)
    prog = HeadJump(best["params"])
    r = C.simulate(b, prog, record=True)
    m = b.sim.model
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[i, 0]))
             for i in range(m.nu)]  # fmt: skip
    t_to = float(r["t_takeoff"])
    n = int(round((t_to + TAIL_S) / C.CTRL_DT)) + 1
    t = np.arange(n) * C.CTRL_DT
    q_target = np.stack([prog.targets(float(x)) for x in t])
    rec = r["record"]
    ts = rec["t"] - C.SETTLE_S  # program time at the end of each physics step
    qj = rec["qpos"][:, b.sim.qpos_idx]
    near = [int(np.argmin(np.abs(ts - max(x, md.SIM_DT)))) for x in t]
    q_actual = qj[near]
    root_x = rec["qpos"][near, b.sim.base_q]
    i_to = int(np.argmin(np.abs(ts - t_to)))
    toe0 = float(gs._home_toe()[0])  # the toe's x in the HOME frame (root at x = 0)
    out = dict(names=np.array(names), q_target=q_target, q_actual=q_actual, t=t,
               t_push=float(prog.t_push), t_takeoff=t_to,
               t_touchdown=float(r["t_touchdown"]), limit=lim,
               com_vz_takeoff=float(r["com_vz_takeoff"]), flight_time=float(r["flight_time"]),
               dist_trunk=float(r["dist_trunk"]), home=np.asarray(md.HOME[: m.nu], float),
               stance=np.asarray(C.STANCE, float), root_x=root_x - root_x[0],
               root_dx_takeoff=float(rec["qpos"][i_to, b.sim.base_q] - root_x[0]),
               toe0=toe0)  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"headthrow_{tag}.npz", **out)
    return out


def main() -> None:
    for tag, lim in LIMITS.items():
        o = export(tag, lim)
        print(f"{tag}: t_push {o['t_push']:.3f} s, t_takeoff {o['t_takeoff']:.3f} s, "
              f"touchdown {o['t_touchdown']:.3f} s, K {len(o['t'])} steps "
              f"({o['t'][-1]:.2f} s), vz_to {o['com_vz_takeoff']:.2f} m/s, "
              f"flight {o['flight_time'] * 1000:.0f} ms, trunk distance "
              f"{o['dist_trunk'] * 100:.1f} cm")  # fmt: skip
        print(
            f"  toe0 {o['toe0'] * 100:.1f} cm, root dx at take-off "
            f"{o['root_dx_takeoff'] * 100:.1f} cm"
        )
        print("  names", [str(n) for n in o["names"]])
        print("  home  ", np.round(o["home"], 3).tolist())
        print("  stance", np.round(o["stance"], 3).tolist())
        err = np.abs(o["q_actual"] - o["q_target"])
        print("  |actual - target| mean per joint", np.round(err.mean(0), 3).tolist())


if __name__ == "__main__":
    main()
