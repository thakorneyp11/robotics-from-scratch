"""Print every number ceiling.py measured (reads data/ceiling.parquet; nothing is recomputed).

Run:  uv run --no-sync python report.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "data" / "ceiling.parquet"
KEYS = ["1.00A", "1.75A", "none"]
OBJ = ("height", "height_upright", "rise", "rise_upright", "distance", "distance_upright")
METRIC = {"height": "apex_gain", "rise": "com_rise", "distance": "dist_trunk"}
DQ_FLAG = 24.0


def _f(v, scale=1.0, fmt="{:.1f}") -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "-"
    return "-" if not np.isfinite(v) else fmt.format(v * scale)


def _row(r) -> str:
    flag = "!" if r.max_dq > DQ_FLAG else " "
    return (f"{r.objective:17s} {r.limit_key:6s} {_f(r.apex_gain, 100):>6s} "
            f"{_f(r.com_rise, 100):>6s} {_f(r.foot_clearance, 100):>6s} "
            f"{_f(r.flight_time, 1000, '{:.0f}'):>5s} {_f(r.dist_trunk, 100):>6s} "
            f"{_f(r.dist_feet, 100):>6s} {_f(r.peak_current, 1, '{:.2f}'):>5s} "
            f"{_f(r.peak_torque, 1, '{:.3f}'):>6s} {_f(r.max_dq):>5s}{flag} "
            f"{_f(r.landing_tilt):>5s} {_f(r.max_tilt_after):>5s} "
            f"{'yes' if r.upright else 'no':>4s}")  # fmt: skip


HEAD = (f"{'objective':17s} {'limit':6s} {'apex':>6s} {'rise':>6s} {'sole':>6s} {'fly':>5s} "
        f"{'dx':>6s} {'dfeet':>6s} {'I pk':>5s} {'tau pk':>6s} {'dq pk':>5s}  "
        f"{'tiltL':>5s} {'tilt1':>5s} {'upr':>4s}\n"
        f"{'':17s} {'':6s} {'cm':>6s} {'cm':>6s} {'cm':>6s} {'ms':>5s} {'cm':>6s} {'cm':>6s} "
        f"{'A':>5s} {'Nm':>6s} {'rad/s':>5s}  {'deg':>5s} {'deg':>5s}")  # fmt: skip


def main() -> None:
    df = pd.read_parquet(OUT)
    cand = df[df.kind == "candidate"]
    best = df[df.kind == "best"]

    print("== Stance (open-loop STANCE held 10 s) ==")
    for kind in ("stance", "stance_backlash", "stance_home"):
        for _, r in df[df.kind == kind].iterrows():
            lim = "none" if pd.isna(r.limit) else f"{r.limit:.2f}A"
            t20 = "" if pd.isna(r.get("t_tilt20")) else f", tilt > 20 deg after {r.t_tilt20:.2f} s"
            print(
                f"  {kind:16s} {lim:6s} max tilt {r.max_tilt:5.2f} deg, end {r.end_tilt:5.2f}"
                f" deg, trunk z {100 * r.z_end:.2f} cm{t20}"
            )
    print("  (stance_home: the home pose held 4 s; stance / stance_backlash: STANCE held 10 s)")

    print("\n== Best open-loop jumps (lower bounds on the hardware) ==")
    print("apex = trunk z gain over standing; rise = COM rise above its takeoff height (the")
    print("ballistic jump); sole = lowest sole point's clearance over the floor in flight;")
    print("dx = trunk x takeoff->touchdown, dfeet = mean foot x; tiltL = tilt at touchdown,")
    print("tilt1 = max tilt in the 1 s after; ! = joint speed over 24 rad/s (limit can't hold)")
    print(HEAD)
    for o in OBJ:
        for k in KEYS:
            r = best[(best.objective == o) & (best.limit_key == k)]
            if len(r):
                print(_row(r.iloc[0]))
            else:
                print(f"{o:17s} {k:6s} none found")
    print("\nPeak current per leg joint of each best (A; L hip yaw/roll/pitch/knee/ankle | R):")
    for _, r in best[best.objective.isin(OBJ)].iterrows():
        pj = np.asarray(r.peak_current_joint, float)
        print(f"  {r.objective:17s} {r.limit_key:6s} "
              + " ".join(f"{v:4.2f}" for v in pj[:5]) + " | "
              + " ".join(f"{v:4.2f}" for v in pj[9:14]))  # fmt: skip
    print("\nMax |dq| per leg joint of each best (rad/s):")
    for _, r in best[best.objective.isin(OBJ)].iterrows():
        dj = np.asarray(r.max_dq_joint, float)
        print(f"  {r.objective:17s} {r.limit_key:6s} "
              + " ".join(f"{v:5.1f}" for v in dj[:5]) + " | "
              + " ".join(f"{v:5.1f}" for v in dj[9:14]))  # fmt: skip

    print("\n== Every jump candidate (the 6 jump objectives, all limits) ==")
    jc = cand[cand.objective.isin(OBJ)]
    fl = jc.flight.fillna(False).astype(bool)
    up = jc.upright.fillna(False).astype(bool)
    long = fl & (jc.flight_time >= 0.05)
    print(
        f"  {len(jc)} candidates, {fl.sum()} with flight, {up.sum()} land upright; longest "
        f"upright flight {1000 * jc[up].flight_time.max():.0f} ms"
    )
    print(f"  {long.sum()} with >= 50 ms of flight, {(long & up).sum()} of them upright")
    print(
        f"  max |dq| over every candidate {jc.max_dq.max():.1f} rad/s "
        f"({(jc.max_dq > DQ_FLAG).sum()} over {DQ_FLAG:.0f})"
    )
    for k in KEYS:
        s = jc[long & (jc.limit_key == k)]
        if len(s):
            r = s.loc[s.apex_gain.idxmax()]
            print(
                f"  {k:6s} best trunk apex with >= 50 ms flight: {100 * r.apex_gain:.1f} cm "
                f"(COM rise {100 * r.com_rise:.1f} cm, sole {100 * r.foot_clearance:.1f} cm, "
                f"{1000 * r.flight_time:.0f} ms, from {r.objective})"
            )

    print("\n== Seed spread: best metric per seed (cm; flights only, upright only for _upright) ==")
    for o in OBJ:
        m = METRIC[o.removesuffix("_upright")]
        for k in KEYS:
            sub = cand[(cand.limit_key == k) & cand.flight.fillna(False).astype(bool)]
            if o.endswith("_upright"):
                sub = sub[
                    sub.upright.fillna(False).astype(bool)
                    & sub.objective.isin([o, o.removesuffix("_upright")])
                ]
            else:
                sub = sub[sub.objective == o]
            per = sub.groupby("seed")[m].max() * 100
            cells = " ".join(f"{v:5.1f}" for v in per.values) if len(per) else "none"
            print(f"  {o:17s} {k:6s} {cells}")

    print("\n== Cross-check: each best replayed under every limit (metric, cm; * = upright) ==")
    cross = df[df.kind == "cross"]
    print(f"{'objective':17s} {'found at':8s} " + " ".join(f"{k:>9s}" for k in KEYS))
    for o in OBJ:
        m = METRIC[o.removesuffix("_upright")]
        for k in KEYS:
            sub = cross[(cross.objective == o) & (cross.limit_key == k)]
            if not len(sub):
                continue
            cells = []
            for rk in KEYS:
                r = sub[sub.replay_limit == rk]
                v = r.iloc[0] if len(r) else None
                cells.append("-" if v is None or not v.flight else
                             f"{_f(v[m], 100)}{'*' if v.upright else ' '}")  # fmt: skip
            print(f"{o:17s} {k:8s} " + " ".join(f"{c:>9s}" for c in cells))

    print("\n== Backlash (+/-1 deg per servo): each best replayed on scene_backlash.xml ==")
    bl = df[df.kind == "backlash"]
    for o in OBJ:
        m = METRIC[o.removesuffix("_upright")]
        for k in KEYS:
            a = best[(best.objective == o) & (best.limit_key == k)]
            b = bl[(bl.objective == o) & (bl.limit_key == k)]
            if len(a) and len(b):
                a, b = a.iloc[0], b.iloc[0]
                bv = f"{_f(b[m], 100)} cm" if b.flight else "no flight"
                print(
                    f"  {o:17s} {k:6s} {_f(a[m], 100):>5s} cm -> {bv:>9s}, upright "
                    f"{'yes' if a.upright else 'no'} -> {'yes' if b.upright else 'no'}"
                )

    print("\n== One-foot probe (1.0 A, open loop; need >= 0.5 s on the left foot alone) ==")
    for o, what in (("static", "no jump: shift weight, lift the right leg"),
                    ("one_foot",
                     "land the best 1.0 A trunk-apex jump (any landing) on one foot")):  # fmt: skip
        r = best[best.objective == o]
        n = (cand.objective == o).sum()
        if not len(r):
            print(f"  {what}: not run")
            continue
        r = r.iloc[0]
        extra = ""
        if o == "one_foot":
            extra = (
                f", flight {_f(r.flight_time, 1000, '{:.0f}')} ms, first touchdown on one "
                f"foot: {'yes' if r.one_foot_touchdown is True else 'no'}"
            )
        verdict = "HOLDS" if r.one_foot_s >= 0.5 else "does not hold"
        print(
            f"  {what}: longest one-foot stance {r.one_foot_s:.3f} s ({verdict}; "
            f"best of {n} candidates){extra}"
        )

    print("\n== Compute ==")
    runs = cand.groupby("run").agg(n=("fitness", "size"), wall=("wall_s", "first"))
    per = (runs.wall / runs.n).mean()
    print(
        f"  {len(cand)} rollouts in {len(runs)} CMA-ES runs; {1000 * per:.1f} ms per rollout "
        f"(mean, one core); {runs.wall.sum() / 60:.1f} core-min in total"
    )
    span = (cand.groupby("run").t_end.first() - runs.wall).min(), cand.t_end.max()
    print(
        f"  first shard started to last shard written: {(span[1] - span[0]) / 60:.1f} min "
        "wall clock (includes any pause between resumed invocations)"
    )
    by = cand.groupby(["objective", "limit_key"]).size().unstack()
    print("  rollouts per condition:\n" + by.to_string())


if __name__ == "__main__":
    main()
