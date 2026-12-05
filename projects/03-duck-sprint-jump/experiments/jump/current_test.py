"""E4: the motor current limit raised from 1.75 A to 2.5 A (DEMO-ONLY sim experiment: the real
XL330 may not take 2.5 A). CPU only, same code and seeds at both limits.

BAM's XL330 model: R 2.811 ohm, kt 0.366, vin 7.4 V, so the stall current is vin / R = 2.63 A;
a 2.5 A firmware limit binds only near stall, above it the PWM clamp limits the current.

  stand     standing head-throw search on the backlash bench at 2.5 A (leap_research standbl:
            distance_feet, CMA seeds 1-3), then the 2.5 A and 1.75 A bests at a real gap edge
            (20 / 25 / 30 cm, reference integrator, backlash, jump_ceiling.GAP_TOES)
  sprint    the 1.75 A sprint alone on the 65-trial layout at 25 cm, both limits: speed at the
            switch, falls before the edge
  leaps     the trained leaps (v2 it1499, spot pilot 2 it349) on the 65-trial grid at 25 / 30
            cm, both limits (leap_research lip --current)
  hipshare  share of the push stance each leg joint spends at >= 98 % of the limit, the trained
            leaps, both limits, 6 run-ups (takeoff_search.current's measure; push leg = the
            last foot on the run-up box before take-off)
  search    takeoff_search (E2's per-leg running take-off) at 2.5 A: 2 restarts, E2's budget
            (pop 16, 150 gens), then its gate (25 / 30 cm, run-ups x seeds 300-314)
  report    the comparison tables from the saved data

  uv run --no-sync python -m experiments.jump.current_test MODE [--procs 12]
"""

from __future__ import annotations

import argparse
import collections
import gc
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

from ..core import chain
from ..core.paths import HERE
from ..leap import leap_research as L

sys.path.insert(0, str(HERE.parent / "02-duck-jump"))
OUT = HERE / "data/research/current"
HI = 2.5
LO = 1.75
LEAPS = {
    "leap_v2": "data/training/leap_any_1a75/iter_1499.onnx",
    "spot_p2": "data/training/leapspot_1a75_pilot2/iter_0349.onnx",
}
TAG = "DEMO-ONLY 2.5 A (sim; the real XL330 may not take it)"


def amps(a: float) -> str:
    return f"{a:.2f}A"


# --- 1. standing head-throw -------------------------------------------------------------------
def stand(procs: int) -> None:
    from . import jump_ceiling as J

    OUT.mkdir(parents=True, exist_ok=True)
    L.BL_LIMITS = (HI,)
    J.OUT = OUT / "standbl"
    tasks = [dict(limit=HI, seed=s, objective="distance_feet", arm="head") for s in L.BL_SEEDS]
    with mp.get_context("fork").Pool(min(procs, len(tasks)), initializer=L._bl_init) as pool:
        res = pool.map(J.stand_run, tasks, chunksize=1)
    best = {HI: max((r["best"] for r in res), key=lambda b: b["fitness"])}
    J.OUT = HERE / "data/research/standbl"  # the 1.75 A search (leap_research standbl)
    best[LO] = J.best_stand("distance_feet", LO, "head")
    jobs = [(best[a]["params"], a, w, toe, False) for a in (LO, HI) for w in (0.20, 0.25, 0.30)
            for toe in J.GAP_TOES]  # fmt: skip
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=8) as pool:
        rows = pool.map(L._standgap_bl, jobs)
    for (_p, a, w, toe, _at), r in zip(jobs, rows, strict=True):
        r.update(limit=a, width=w, toe=toe)
    out = dict(best={amps(a): b for a, b in best.items()},
               per_seed=[r["best"]["fitness"] for r in res], edge=rows)  # fmt: skip
    (OUT / "stand.json").write_text(json.dumps(out, indent=1, default=str))
    report_stand()


def report_stand() -> None:
    d = json.loads((OUT / "stand.json").read_text())
    print(f"1. standing head-throw, backlash bench, distance_feet [{TAG}]")
    for a in (LO, HI):
        b = d["best"][amps(a)]
        print(f"  {a} A: trunk distance {b['dist_trunk'] * 100:.1f} cm, rise "
              f"{b['com_rise'] * 100:.2f} cm, take-off vz {b['com_vz_takeoff']:.2f} m/s, "
              f"flight {b['flight_time'] * 1000:.0f} ms, peak current "
              f"{b['peak_current']:.2f} A")  # fmt: skip
    print("  2.5 A per CMA seed: " + " ".join(f"{f * 100:.1f}" for f in d["per_seed"]) + " cm")
    print("  at a real gap edge (reference integrator, backlash; toe 0 / 1 / 2 cm behind):")
    for a in (LO, HI):
        for w in (0.20, 0.25, 0.30):
            rr = [r for r in d["edge"] if r["limit"] == a and r["width"] == w]
            st = sum(bool(r.get("jq_stayed")) for r in rr)
            xc = [r.get("jq_x_clear") for r in rr]
            fs = [r.get("jq_first") for r in rr]
            print(f"    {a} A {int(w * 100)} cm: stayed {st}/{len(rr)}, first touch {fs}, "
                  f"x_clear " + " ".join(f"{x * 100:.1f}" if x is not None else "nan"
                                         for x in xc) + " cm")  # fmt: skip


# --- 2. the sprint at 2.5 A -------------------------------------------------------------------
def _sprint_one(job) -> dict:
    runup, seed, a = job
    t = chain.Trial(0.25, runup, L.S175, None, max_current=a, seed=seed)
    out = chain.run(t)
    s = out["summary"]
    run = [r for r in out["steps"] if r["phase"] == "sprint" and r["d"] > 0.0]  # before the edge
    row = dict(runup=runup, seed=seed, limit=a, switched=bool(s.get("switched")),
               vx_at_switch=s.get("vx_at_switch"), d_at_switch=s.get("d_at_switch"),
               max_tilt_runup=max((r["tilt"] for r in run), default=math.nan),
               lateral_at_switch=s.get("sprint_lateral_at_switch"),
               yaw_at_switch=run[-1]["yaw"] if run else math.nan)  # fmt: skip
    out = None
    gc.collect()
    return {k: (v.item() if isinstance(v, np.generic) else v) for k, v in row.items()}


def sprint(procs: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(r, s, a) for a in (LO, HI) for r in L.LIP_R for s in range(300, 305)]
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=8) as pool:
        rows = pool.map(_sprint_one, jobs)
    (OUT / "sprint.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    report_sprint()


FALL_TILT = 45.0  # deg: a run-up with the trunk tilted past this counts as a fall


def report_sprint() -> None:
    rows = [json.loads(x) for x in (OUT / "sprint.jsonl").open()]
    print(f"2. the 1.75 A sprint alone, 65 trials at 25 cm (run-up 1.200-1.260 x seeds 300-304) "
          f"[{TAG}]")  # fmt: skip
    for a in (LO, HI):
        rr = [r for r in rows if r["limit"] == a]
        vx = [r["vx_at_switch"] for r in rr if r["vx_at_switch"] is not None]
        tilt = [r["max_tilt_runup"] for r in rr]
        print(f"  {a} A: reached the switch {sum(r['switched'] for r in rr)}/{len(rr)}, "
              f"trunk vx at the switch median {np.median(vx):.2f} m/s (p10 "
              f"{np.percentile(vx, 10):.2f}, p90 "
              f"{np.percentile(vx, 90):.2f}), run-up max tilt median {np.median(tilt):.0f} deg, "
              f"> {FALL_TILT:.0f} deg {sum(t > FALL_TILT for t in tilt)}/{len(rr)}")  # fmt: skip


# --- 3. the trained leaps on the grids ---------------------------------------------------------
GRID = {  # (leap, width, limit) -> data/research/<stem>.jsonl; existing 1.75 A rows are reused
    ("leap_v2", 0.25, LO): "lip",
    ("spot_p2", 0.25, LO): "spot_leapspot_1a75_pilot2_it349_w0.25",
}


def stem(leap: str, w: float, a: float) -> str:
    return GRID.get((leap, w, a), f"current/{leap}_{amps(a)}_w{w:.2f}")


def leaps(procs: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for a in (HI, LO):
        for leap, onnx in LEAPS.items():
            for w in (0.25, 0.30):
                p = HERE / "data/research" / f"{stem(leap, w, a)}.jsonl"
                if p.exists():
                    continue
                L.lip(procs, None if leap == "leap_v2" else onnx, w, 300, stem(leap, w, a),
                      a if a != LO else None)  # fmt: skip
    report_leaps()


def _summ(rows: list[dict]) -> dict:
    c = collections.Counter(L.classify(r)[0] for r in rows)
    rr = [r for r in rows if "to_com_x" in r and r.get("jq_takeoff_top")]
    vz = [r["jq_vz_to"] for r in rows if r.get("jq_vz_to") is not None
          and math.isfinite(r["jq_vz_to"])]  # fmt: skip
    vx = [r["jq_vx_to"] for r in rows if r.get("jq_vx_to") is not None
          and math.isfinite(r["jq_vx_to"])]  # fmt: skip
    rise = [r["jq_rise"] for r in rows if r.get("jq_rise") is not None
            and math.isfinite(r["jq_rise"])]  # fmt: skip
    return dict(n=len(rows), stayed=c["j"], cls=c,
                spot=sum(0.02 <= r["to_com_x"] < 0.05 and r["to_vz"] > 0 for r in rr),
                vz=float(np.median(vz)) if vz else math.nan,
                vx=float(np.median(vx)) if vx else math.nan,
                rise=float(np.median(rise)) if rise else math.nan,
                rise1=sum(x >= 0.01 for x in rise))  # fmt: skip


def report_leaps() -> None:
    print(f"3. trained leaps, 65-trial grid (run-up 1.200-1.260 x seeds 300-304) [{TAG}]")
    print(
        "   first failed: c vz<=0, f far face, h far top but COM not across, i fell back, j STAYED"
    )
    for leap in LEAPS:
        for w in (0.25, 0.30):
            for a in (LO, HI):
                p = HERE / "data/research" / f"{stem(leap, w, a)}.jsonl"
                if not p.exists():
                    print(f"  {leap} {int(w * 100)} cm {a} A: not run")
                    continue
                s = _summ([json.loads(x) for x in p.open()])
                print(f"  {leap:8s} {int(w * 100)} cm {a:4.2f} A: stayed "
                      f"{s['stayed']:2d}/{s['n']}, spot-window up {s['spot']:2d}, take-off vz "
                      f"{s['vz']:+.2f} vx {s['vx']:.2f} "
                      f"m/s, rise {s['rise'] * 100:.2f} cm (>= 1 cm: {s['rise1']}); "
                      + " ".join(f"{k}:{s['cls'].get(k, 0)}" for k in "abcdefghij"))  # fmt: skip


# --- 4. push-leg current share ------------------------------------------------------------------
LEG = ((2, 3, 4), (11, 12, 13))
JN = ("hip_pitch", "knee", "ankle")


def _share_one(job) -> dict | None:
    import gap_scene as gs

    leap, a, runup, seed = job
    cap: dict = {}
    make = gs.make_sim

    def mk(*args, **kw):
        sim = make(*args, **kw)
        step, log, feet = sim._physics_step, [], []
        fg = list(sim.foot_geoms)

        def logged(cb):
            step(cb)
            log.append(np.abs(np.asarray(sim.current, float)).copy())
            d = sim.data
            on = [False, False]
            for i in range(d.ncon):
                g1, g2 = d.contact[i].geom1, d.contact[i].geom2
                for g, o in ((g1, g2), (g2, g1)):
                    if g in fg and o == cap["takeoff"]:
                        on[fg.index(g)] = True
            feet.append(on)

        sim._physics_step = logged
        cap.update(sim=sim, log=log, feet=feet)
        return sim

    build = gs.build

    def bd(*args, **kw):
        sc = build(*args, **kw)
        cap["takeoff"] = sc.takeoff_geom
        return sc

    gs.make_sim, gs.build = mk, bd
    try:
        t = chain.Trial(0.50, runup, L.S175, LEAPS[leap], max_current=a, seed=seed, probe=True)
        out = chain.run(t)
    finally:
        gs.make_sim, gs.build = make, build
    s = out["summary"]
    log, feet = np.asarray(cap["log"]), np.asarray(cap["feet"])
    n_dec = round(cap["sim"].control_dt / 0.005)
    k_sw = next((r["k"] for r in out["steps"] if r["phase"] == "leap"), None)
    edge = out["scene"]["edge_x"]
    x0 = s.get("jq_takeoff_x")
    if k_sw is None or x0 is None or not math.isfinite(x0):
        return None
    k_to = next((r["k"] for r in out["steps"] if r["com"][0] >= edge + x0), None)
    if k_to is None or k_to <= k_sw:
        return None
    a0, a1 = k_sw * n_dec, (k_to + 1) * n_dec
    on = np.nonzero(feet[a0:a1].any(1))[0]
    if not len(on):
        return None
    last = feet[a0 + on[-1]]
    push = 0 if last[0] and not last[1] else (1 if last[1] and not last[0] else None)
    if push is None:  # both feet down at the last contact: the one with more stance time
        push = int(feet[a0:a1, 1].sum() > feet[a0:a1, 0].sum())
    seg = log[a0:a1]
    row = dict(leap=leap, limit=a, runup=runup, seed=seed, vz=s.get("jq_vz_to"),
               peak={f"{lg} {jn}": float(seg[:, j].max()) for lg, leg in (("push", push),
                     ("swing", 1 - push)) for j, jn in zip(LEG[leg], JN, strict=True)})  # fmt: skip
    for lg, leg in (("push", push), ("swing", 1 - push)):
        for j, jn in zip(LEG[leg], JN, strict=True):
            row[f"{lg} {jn}"] = float((seg[:, j] >= 0.98 * a).mean())
    out = None
    gc.collect()
    return row


def hipshare(procs: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(leap, a, r, 300) for leap in LEAPS for a in (LO, HI) for r in L.LIP_R[:6]]
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=8) as pool:
        rows = [r for r in pool.map(_share_one, jobs) if r is not None]
    (OUT / "hipshare.json").write_text(json.dumps(rows, indent=1, default=str))
    report_hipshare()


def report_hipshare() -> None:
    rows = json.loads((OUT / "hipshare.json").read_text())
    print(f"4. share of the push stance (switch -> take-off) at >= 98 % of the limit, 6 run-ups, "
          f"seed 300 [{TAG}]")  # fmt: skip
    keys = [f"{lg} {jn}" for lg in ("push", "swing") for jn in JN]
    for leap in LEAPS:
        for a in (LO, HI):
            rr = [r for r in rows if r["leap"] == leap and r["limit"] == a]
            if not rr:
                continue
            pk = {k: max(r["peak"][k] for r in rr) for k in keys}
            print(
                f"  {leap:8s} {a:4.2f} A (n {len(rr)}, take-off vz "
                f"{np.mean([r['vz'] for r in rr]):+.2f}): "
                + ", ".join(f"{k} {np.mean([r[k] for r in rr]):.2f}" for k in keys)
                + f"; peak push hip {pk['push hip_pitch']:.2f} A, knee {pk['push knee']:.2f} A"
            )


# --- 5. the per-leg running take-off search at 2.5 A ---------------------------------------------
def _eval_hi(job):
    from . import takeoff_search as ts

    ts.AMPS = HI
    return ts._eval(job)


def _gate_hi(job):
    from . import takeoff_search as ts

    ts.AMPS = HI
    return ts._gate_one(job)


def search(procs: int) -> None:
    from . import takeoff_search as ts

    ts.AMPS = HI
    ts.OUT = OUT / "takeoff"
    orig_eval, orig_gate = ts._eval, ts._gate_one
    ts._eval, ts._gate_one = _eval_hi, _gate_hi
    try:
        ts.search(procs, 2, 150, 16)
        ts.gate(procs)
    finally:
        ts._eval, ts._gate_one = orig_eval, orig_gate


def report_search() -> None:
    print(f"5. per-leg running take-off search (E2's code and budget per restart) [{TAG}]")
    for a, d in ((LO, HERE / "data/research/takeoff"), (HI, OUT / "takeoff")):
        rs = [json.loads(f.read_text()) for f in sorted(d.glob("search_c*.json"))]
        if not rs:
            print(f"  {a} A: not run")
            continue
        print(
            f"  {a} A: best search score per restart (COM z at +30 cm, mean of 6 trials) "
            + " ".join(f"c{r['cma_seed']} {r['best']['score'] * 100:.1f}" for r in rs)
            + " cm"
        )
        g = d / "gate.json"
        if not g.exists():
            continue
        rows = json.loads(g.read_text())["rows"]
        for w in (0.25, 0.30):
            for name, seeds in (("gate 300-304", range(300, 305)),
                                ("fresh 310-314", range(310, 315))):  # fmt: skip
                rr = [r for r in rows if r["width"] == w and r["seed"] in seeds]
                s = _summ(rr)
                print(f"    {int(w * 100)} cm {name}: stayed {s['stayed']}/{s['n']}, take-off vz "
                      f"{s['vz']:+.2f} vx {s['vx']:.2f} m/s, rise {s['rise'] * 100:.2f} cm "
                      f"(>= 1 cm: {s['rise1']}); "
                      + " ".join(f"{k}:{s['cls'].get(k, 0)}" for k in "abcdefghij"))  # fmt: skip


def report() -> None:
    for f in (report_stand, report_sprint, report_leaps, report_hipshare, report_search):
        try:
            f()
        except FileNotFoundError as e:
            print(f"  ({f.__name__}: missing {Path(e.filename).name})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("stand", "sprint", "leaps", "hipshare", "search", "report"))
    ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    {"stand": stand, "sprint": sprint, "leaps": leaps, "hipshare": hipshare,
     "search": search}.get(a.mode, lambda _p: report())(a.procs)  # fmt: skip


if __name__ == "__main__":
    main()
