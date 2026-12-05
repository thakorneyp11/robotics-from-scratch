"""Sprint metrics, shared by the GPU eval (eval_sprint.py, microduck_rl's venv) and the CPU
replay (sprint_replay.py, the rfs workspace): numpy only.

Inputs per episode, one sample per control step from the episode's first step:
  progress  forward progress of the whole-robot COM along the spawn heading, m
  lateral   COM offset perpendicular to it, m;  yaw  heading change, deg
  tilt      trunk tilt, deg;  trunk_z  trunk height above the floor, m
  airborne  no robot geom touches the floor;  feet  (T, 2) sole contact
  alive     True until the episode's first termination
Speeds are 1 s moving averages (WIN), about 2.5 strides of a walk, so a stride's own surge does
not count as running speed (as sprint.py measures the existing policies):
  top_speed     the highest 1 s average forward speed, m/s
  t_top90/d90   time (end of that 1 s window) and progress when the 1 s average first reaches
                90 % of top_speed; the instantaneous speed got there up to WIN/2 earlier
  mean_speed    progress at the end / time alive;  dist  progress at the end, m
"""

from __future__ import annotations

import numpy as np

WIN = 1.0  # s
UPRIGHT_TILT = 45.0  # deg


def summarise(r: dict, dt: float, e: int | None = None) -> dict:
    """One episode. `r` holds (T,) arrays, or (T, N) arrays with `e` the env index."""

    def col(k):
        v = np.asarray(r[k])
        return v[:, e] if e is not None else v

    alive = col("alive").astype(bool)
    last = int(alive.sum()) if not alive.all() else len(alive)
    p = col("progress")[:last]
    n = round(WIN / dt)
    v = (p[n:] - p[:-n]) / WIN if last > n else np.zeros(0)
    top = float(v.max()) if v.size else 0.0
    k90 = int(np.argmax(v >= 0.9 * top)) + n if v.size and top > 0.01 else -1
    feet = col("feet")[:last].astype(bool)
    tilt = col("tilt")[:last]
    out = dict(
        steps=last,
        survived=bool(alive.all()),
        top_speed=top,
        t_top=float((int(np.argmax(v)) + n) * dt) if v.size else float("nan"),
        t_top90=float(k90 * dt) if k90 >= 0 else float("nan"),
        d_top90=float(p[k90]) if k90 >= 0 else float("nan"),
        mean_speed=float(p[-1] / (last * dt)) if last else 0.0,
        dist=float(p[-1]) if last else 0.0,
        lateral_end=float(col("lateral")[last - 1]) if last else 0.0,
        yaw_end=float(col("yaw")[last - 1]) if last else 0.0,
        upright_frac=float((tilt < UPRIGHT_TILT).mean()) if last else 0.0,
        tilt_med=float(np.median(tilt)) if last else 0.0,
        tilt_max=float(tilt.max()) if last else 0.0,
        trunk_z_med=float(np.median(col("trunk_z")[:last])) if last else 0.0,
        airborne_frac=float(col("airborne")[:last].astype(bool).mean()) if last else 0.0,
        feet_off_frac=float((~feet.any(-1)).mean()) if last else 0.0,
    )
    if "qd" in r:
        qd = np.abs(np.asarray(r["qd"])[:last, e] if e is not None else np.asarray(r["qd"])[:last])
        out["qd_peak"] = float(qd.max()) if last else 0.0
    if "tau" in r:
        tau = np.asarray(r["tau"])
        tau = np.abs(tau[:last, e] if e is not None else tau[:last])
        out["tau_peak"] = float(tau.max()) if last else 0.0
    return out


def summarise_batch(r: dict, dt: float) -> list[dict]:
    n = np.asarray(r["alive"]).shape[1]
    return [dict(env=e, **summarise(r, dt, e)) for e in range(n)]


def line(label: str, rows: list[dict]) -> str:
    def med(k):
        return float(np.nanmedian([x[k] for x in rows]))

    def q(k, p):
        return float(np.nanpercentile([x[k] for x in rows], p))

    surv = sum(x["survived"] for x in rows)
    return (f"{label:>10}  top {med('top_speed'):.3f} m/s (IQR {q('top_speed', 25):.3f}-"
            f"{q('top_speed', 75):.3f}, max {max(x['top_speed'] for x in rows):.3f})  "
            f"t90 {med('t_top90'):.2f} s  d90 {med('d_top90'):.2f} m  mean {med('mean_speed'):.3f}"
            f"  dist {med('dist'):.2f} m  lat {med('lateral_end'):+.2f} m"
            f"  yaw {med('yaw_end'):+.0f}  upright {med('upright_frac'):.2f}"
            f"  tilt {med('tilt_med'):.0f}  air {med('airborne_frac'):.3f}"
            f"  survived {surv}/{len(rows)}")  # fmt: skip
