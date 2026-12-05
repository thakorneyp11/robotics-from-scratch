"""What caps the sprint: each servo's torque and speed against the XL330's own envelope.

The BAM XL330 model (bam M6, the one every sim here runs) gives the motor constants: torque
constant kt and winding resistance R, at the 7.4 V supply 01's sim uses. A DC motor under a
current-limited PWM can deliver at most

    tau_max(omega) = min( kt * I_max ,  kt * (V - kt * |omega|) / R )        (>= 0)

the current limit (flat) up to the corner speed (V - R * I_max) / kt, then the voltage line
down to the no-load speed V / kt. (Before the gearbox and joint friction, which BAM subtracts.)

For one CPU replay (sprint_replay.run) this reports, per servo: the share of control steps at
the envelope (|tau| >= 95 % of tau_max at its speed), the peak speed against no-load, and the
share of steps past the corner speed (where the voltage, not the current limit, binds).

  uv run --no-sync python -m experiments.core.limits \
      --onnx data/training/sprint_any_1a0/iter_1499.onnx --amps 1.0
"""

from __future__ import annotations

import argparse

import common  # noqa: F401

import numpy as np
from bam.model import load_model as bam_load
from ducks import microduck as md

V = 7.4  # MicroduckSim's BAM supply (Config.vin)
AT_ENVELOPE = 0.95


def motor() -> dict:
    m = bam_load(motor_name=md.BAM_MOTOR, model=md.BAM_MODEL)
    kt, R = float(m.kt.value), float(m.R.value)
    return dict(kt=kt, R=R, V=V, no_load=V / kt, stall=kt * V / R)


def envelope(omega: np.ndarray, i_max: float | None, mt: dict | None = None) -> np.ndarray:
    mt = mt or motor()
    volt = mt["kt"] * (mt["V"] - mt["kt"] * np.abs(omega)) / mt["R"]
    cur = mt["kt"] * i_max if i_max else np.inf
    return np.clip(np.minimum(cur, volt), 0.0, None)


def corner(i_max: float | None, mt: dict | None = None) -> float:
    mt = mt or motor()
    return (mt["V"] - mt["R"] * i_max) / mt["kt"] if i_max else 0.0


def analyse(out: dict, i_max: float | None) -> list[dict]:
    """Per servo, over the replay's skill window."""
    mt = motor()
    n = out["n_ep"]
    qd, tau = out["steps"]["qd"][:n], out["steps"]["tau"][:n]
    env = envelope(qd, i_max, mt)
    at = np.abs(tau) >= AT_ENVELOPE * np.maximum(env, 1e-9)
    rows = []
    for j, name in enumerate(md.JOINTS):
        w = np.abs(qd[:, j])
        rows.append(dict(
            joint=name,
            at_envelope=float(at[:, j].mean()),
            peak_speed=float(w.max()),
            peak_speed_frac=float(w.max() / mt["no_load"]),
            past_corner=float((w > corner(i_max, mt)).mean()) if i_max else 0.0,
            peak_tau=float(np.abs(tau[:, j]).max()),
            mean_power_w=float(np.clip(tau[:, j] * qd[:, j], 0, None).mean()),
        ))  # fmt: skip
    return rows


def main() -> None:
    from ..sprint import sprint_replay as sr

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--onnx")
    ap.add_argument("--amps", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--as-trained", action="store_true")
    a = ap.parse_args()
    mt = motor()
    print(f"XL330 (bam M6): kt {mt['kt']:.3f} N m/A, R {mt['R']:.2f} ohm, at {V} V: no-load "
          f"{mt['no_load']:.1f} rad/s, stall {mt['stall']:.3f} N m; at {a.amps} A: "
          f"{mt['kt'] * a.amps:.3f} N m up to {corner(a.amps, mt):.1f} rad/s")  # fmt: skip
    out = sr.run(sr.Spec(a.onnx, a.amps, a.seed, a.as_trained))
    print(f"top {out['summary']['top_speed']:.3f} m/s")
    for r in analyse(out, a.amps):
        print(f"  {r['joint']:16s} at envelope {r['at_envelope']:5.1%}"
              f"  peak {r['peak_speed']:5.1f} rad/s ({r['peak_speed_frac']:4.0%} of no-load)"
              f"  past corner {r['past_corner']:5.1%}  peak tau {r['peak_tau']:.3f} N m"
              f"  mean +power {r['mean_power_w']:.3f} W")  # fmt: skip


if __name__ == "__main__":
    main()
