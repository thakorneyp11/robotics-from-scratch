"""The dog's body in numbers, all measured from Luwu's MuJoCo model: limits beside the firmware's,
where the mass is, how hard the servos work just to stand, and how the simulated servo answers a
step. The last two are what the real robot gets compared with first.

    uv run --no-sync python -m experiments.anatomy.body
"""

import json

import common  # noqa: F401  (before mujoco)

import mujoco
import numpy as np

from ..core import dog
from ..core.paths import RESULTS
from .kinematics import LATERAL, leg_angles, lower_leg_in_model

GROUPS = {
    "body": ("base_model",),
    "legs": ("_hip", "_thigh", "_calf"),
    "wheels": ("_wheel",),
    "arm": ("arm_", "hand_"),
}


def limits(model) -> list[dict]:
    """Every servo: its ID, the simulator's range, the firmware's, and where they disagree."""
    rows = []
    for s in dog.SERVOS:
        row = {"id": s.id, "joint": s.joint, "firmware_deg": list(s.firmware_deg)}
        if s.joint:
            lo, hi = dog.limits_deg(model, s.joint)
            ctrl = np.degrees(model.actuator(s.joint).ctrlrange)
            row["sim_deg"] = [round(lo, 1), round(hi, 1)]
            row["sim_command_deg"] = [round(float(c), 1) for c in ctrl]
        rows.append(row)
    return rows


def masses(model) -> dict:
    out = dict.fromkeys(GROUPS, 0.0)
    for b in range(1, model.nbody):
        name = model.body(b).name
        if model.body_mass[b] == 0:
            continue
        # arm_thigh also contains "_thigh", so the arm is asked first
        for group in ("arm", "wheels", "body", "legs"):
            if any(k in name for k in GROUPS[group]):
                out[group] += model.body_mass[b]
                break
        else:
            raise ValueError(f"{name} is in no group")
    return {k: round(1000 * v, 1) for k, v in out.items()}


def hold_torque(model, pose: dict[str, float], seconds: float = 3.0) -> dict:
    """Stand in ``pose`` until settled; what each leg servo is pushing with."""
    data = mujoco.MjData(model)
    dog.set_pose(model, data, pose, height=0.15)
    for _ in range(round(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
    legs = [j for j in dog.POSITION_JOINTS if not j.startswith("arm")]
    tau = {j: abs(float(data.actuator(j).force[0])) for j in legs}
    worst = max(tau, key=tau.get)
    return {"worst_nm": round(tau[worst], 4), "joint": worst, "up": round(dog.up(data), 4),
            "height_mm": round(1000 * float(data.qpos[2]), 1),
            "still": bool(np.abs(data.qvel).max() < 0.05)}  # fmt: skip


def stand_at(height_mm: float, lower: float) -> dict[str, float]:
    """Whole-body stance at a firmware body height: wheels straight below the hips, and 10 mm
    further in than the leg is wide (the wheel-legged stance in profile.cpp)."""
    angles = leg_angles(0.0, LATERAL - 10.0, height_mm, lower)
    pose = {k: v for k, v in dog.STAND.items() if k.startswith("arm")}
    for leg in dog.LEGS:
        for part, deg in zip(dog.PARTS, angles, strict=True):
            pose[f"{leg}_{part}_joint"] = float(np.radians(deg))
    return pose


def step_response(model, joint: str, step: float = 0.3) -> dict:
    """The body held still in the air, one servo asked to jump by ``step`` rad."""
    data = mujoco.MjData(model)
    dog.set_pose(model, data, dog.STAND, height=0.5)
    start = data.qpos.copy()

    def run(seconds):
        trace = []
        for _ in range(round(seconds / model.opt.timestep)):
            mujoco.mj_step(model, data)
            data.qpos[:7], data.qvel[:6] = start[:7], 0.0  # the body is clamped
            trace.append(float(data.joint(joint).qpos[0]))
        return np.array(trace)

    before = run(1.0)[-1]
    data.actuator(joint).ctrl[0] += step
    q = run(1.5) - before
    t = np.arange(1, len(q) + 1) * model.opt.timestep
    done = q[-1]
    return {
        "asked_rad": step,
        "moved_rad": round(float(done), 4),
        "rise_10_90_ms": round(1000 * float(t[q >= 0.9 * done][0] - t[q >= 0.1 * done][0]), 1),
        "overshoot_pct": round(100 * float(q.max() / done - 1), 1),
    }


def main() -> dict:
    model = dog.load()
    data = mujoco.MjData(model)
    lower = lower_leg_in_model(model, data)
    air = dog.load(floor=False)
    heights = {h: hold_torque(model, stand_at(h, lower)) for h in (70, 80, 90, 100, 110, 114)}
    report = {
        "servos": limits(model),
        "wheels": {"ids": list(dog.WHEEL_IDS), "radius_mm": 22.0,
                   "sim_torque_nm": float(model.actuator("fl_wheel_joint").ctrlrange[1])},
        "mass_g": masses(model),
        "total_g": round(1000 * float(model.body_subtreemass[1]), 1),
        "servo_torque_nm": dog.RATED_TORQUE,
        # the model has no speed limit of its own: drag eats all the torque at this speed
        "servo_top_speed_rad_s": {
            str(t): round(t / float(model.joint("fl_calf_joint").damping[0]), 2)
            for t in (dog.RATED_TORQUE, 0.15)
        },
        "hold_default_pose": hold_torque(model, dog.STAND),
        "hold_by_height_mm": heights,
        "step": {j: step_response(air, j) for j in dog.POSITION_JOINTS[:3]},
    }  # fmt: skip
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "body.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


if __name__ == "__main__":
    r = main()
    for s in r.pop("servos"):
        print(s)
    print(json.dumps(r, indent=1))
