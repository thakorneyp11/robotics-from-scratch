"""Config.max_current: BAM's firmware current limiter in the CPU Microduck sim.

Needs the Microduck vendor files (`uv run python fetch_vendor.py --duck micro` in
projects/01-duck-brain); skipped without them, so the suite never clones anything.
"""

import common  # noqa: F401  (headless GL setup; import before mujoco)

import numpy as np
import pytest

md = pytest.importorskip("ducks.microduck", reason="rfs-01-duck-brain is not installed")
pytest.importorskip("bam", reason="BAM (better-actuator-models) is not installed")
if not (md.MICRO_RL.exists() and md.MICRO_WALK_ONNX.exists()):
    pytest.skip("Microduck vendor files missing (fetch_vendor.py --duck micro)",
                allow_module_level=True)  # fmt: skip

LIMIT = 1.0
STEPS = 400  # 2 s of 5 ms physics steps
HALF_PERIOD = 20  # physics steps per half of the square wave (0.1 s)
AMP = 0.8  # rad, every joint, about home


def bang_bang(max_current: float | None) -> tuple[np.ndarray, np.ndarray, md.MicroduckSim]:
    """Every servo's target jumps between home +/- AMP: the firmware P loop saturates the PWM.
    Returns the motor current (A) and joint speed (rad/s) at every physics step."""
    sim = md.MicroduckSim(md.Config(max_current=max_current))
    cur, dq = [], []
    for i in range(STEPS):
        sign = 1.0 if (i // HALF_PERIOD) % 2 == 0 else -1.0
        sim.bam_ctrl.q_target[:] = sim.default_pose + sign * AMP
        sim._physics_step(None)
        cur.append(sim.current.copy())
        dq.append(sim.data.qvel[sim.qvel_idx].copy())
    return np.array(cur), np.array(dq), sim


def test_default_is_off():
    assert md.Config().max_current is None
    sim = md.MicroduckSim()
    assert sim.bam_ctrl.model.actuator.max_current is None


def test_limit_holds_and_bites():
    free, _, _ = bang_bang(None)
    capped, dq, sim = bang_bang(LIMIT)
    assert sim.bam_ctrl.model.actuator.max_current == LIMIT
    # without the limiter the same rollout draws well over the limit...
    assert np.abs(free).max() > 1.5 * LIMIT
    # ...with it, never more than the limit, and it does reach it
    assert np.abs(capped).max() <= LIMIT + 1e-9
    assert np.abs(capped).max() > 0.99 * LIMIT
    # BAM clamps the duty to +/-max_pwm after the limiter, so the bound only holds below the
    # speed where the back-EMF alone exceeds what the window allows: (vin + R*I) / kt
    bam = sim.bam_ctrl.model
    v_min = md.BAM_VIN_MIN  # the voltage-drop model's floor
    assert np.abs(dq).max() < (v_min + bam.R.value * LIMIT) / bam.kt.value


def test_run_records_peak_current():
    sim = md.MicroduckSim(md.Config(max_current=LIMIT))
    records = sim.run(0.2)
    peak = np.array([r["current_peak"] for r in records])
    assert peak.shape == (len(records), sim.model.nu)
    assert (peak >= 0).all() and peak.max() <= LIMIT + 1e-9
