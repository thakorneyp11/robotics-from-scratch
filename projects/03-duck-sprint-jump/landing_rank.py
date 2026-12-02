"""The landing rank of the leap-jump review package (owner 2026-12-02: film the run-jumps that
succeed AND land best). The rule was fixed in data/STATE.md before any trial was ranked:

  candidates: the fresh-seed report trials (seeds 315-319 and 320-324, 13 run-ups, 20 / 25 /
    30 cm) that jumped and stayed (leap_research.classify == "j");
  measured on a CPU re-run with record=True: the first far-touch robot body, the max trunk tilt
    (trunk up axis against world up) from that first touch to touch + 2 s, and the rise;
  qualifies: first touch is a foot (an ankle / foot body) AND max tilt < 45 deg;
  rank per current and width: lowest max tilt, then highest rise. If none qualifies, the stayed
  trial with the lowest max tilt is used and its caption says so.

Writes data/package/landing_rank.json (every candidate's measurement, the order per group, and
the winner). The re-run must reproduce the report row (same class, same first-touch body).

  uv run --no-sync python landing_rank.py [--procs 12]
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
from pathlib import Path

import common  # noqa: F401  (headless GL setup; import before mujoco)

import chain
import leap_research as L
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "data/package/landing_rank.json"
RUNS = {"e3": ("leapspot2_1a75", 1500, 1.75), "e4": ("leapspot2_2a5_demo", 700, 2.5)}
WIDTHS = (0.20, 0.25, 0.30)
SEED0S = (315, 320)
WINDOW_S = 2.0
MAX_TILT = 45.0


FOOT_BODIES = ("ankle_left", "ankle_right")  # the bodies of microduck.FOOT_GEOMS (checked below)


def is_foot(body: str | None) -> bool:
    return body in FOOT_BODIES


def candidates() -> list[dict]:
    out = []
    for key, (run, it, amps) in RUNS.items():
        for w in WIDTHS:
            for s0 in SEED0S:
                p = HERE / f"data/research/rep_{run}_it{it}_w{w:.2f}_s{s0}.jsonl"
                for ln in p.open():
                    r = json.loads(ln)
                    if L.classify(r)[0] == "j":
                        out.append(dict(key=key, amps=amps, width=w, seed=r["seed"],
                                        runup=r["runup"], onnx=r["onnx"],
                                        rep_first_body=r.get("first_body"),
                                        rep_rise=r["jq_rise"]))  # fmt: skip
    return out


def measure(c: dict) -> dict:
    """Re-run one candidate (record=True) and measure its landing from the per-physics-step
    qpos: the first far-box contact (the same test as leap_research.replay) and the trunk tilt
    over [first touch, first touch + WINDOW_S]."""
    import mujoco
    from ducks import microduck as md

    cfg = {**L.CONFIGS["leap_v2_R1.2"], "runup": c["runup"], "leap": c["onnx"],
           "max_current": c["amps"]}  # fmt: skip
    t = L._trial_of(cfg, c["width"], c["seed"])
    out = chain.run(t)
    s = out["summary"]
    scene = chain.scene_for(t)
    m = scene.model
    d = mujoco.MjData(m)
    box = {scene.takeoff_geom: "takeoff", scene.landing_geom: "landing", scene.floor_geom: "pit"}
    robot = m.geom_bodyid != 0
    trunk = m.body("trunk_base").id
    feet = {m.body(m.geom_bodyid[m.geom(n).id]).name for n in md.FOOT_GEOMS}
    assert feet == set(FOOT_BODIES), feet
    tilt, fi, first = [], None, None
    for i, q in enumerate(out["qpos"]):
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        tilt.append(math.degrees(math.acos(max(-1.0, min(1.0, float(d.xmat[trunk][8]))))))
        if fi is not None:
            continue
        for k in range(d.ncon):
            con = d.contact[k]
            for a, b in ((con.geom1, con.geom2), (con.geom2, con.geom1)):
                if fi is None and a in box and robot[b] and box[a] != "takeoff":
                    top = con.pos[2] >= -chain.TOP_TOL
                    kind = "pit" if box[a] == "pit" else ("top" if top else "face")
                    fi, first = i, (kind, m.body(m.geom_bodyid[b]).name)
    tilt = np.asarray(tilt)
    dt = md.SIM_DT
    row = dict(c, cls=L.classify(s)[0], rise=float(s["jq_rise"]), at_rest=bool(s["at_rest"]),
               first_kind=first[0] if first else None, first_body=first[1] if first else None,
               t_touch=fi * dt if fi is not None else None)  # fmt: skip
    if fi is not None:
        n = round(WINDOW_S / dt)
        win = tilt[fi : fi + n + 1]
        over = np.nonzero(win >= MAX_TILT)[0]
        row.update(window_s=float((len(win) - 1) * dt), max_tilt=float(win.max()),
                   tilt_at_touch=float(tilt[fi]), tilt_end=float(win[-1]),
                   upright_s=float(over[0] * dt) if len(over) else float((len(win) - 1) * dt),
                   tilt_s=[round(float(tilt[min(fi + round(k * 0.25 / dt), len(tilt) - 1)]), 1)
                           for k in range(9)])  # fmt: skip
    row["reproduced"] = bool(row["cls"] == "j" and row["first_body"] == c["rep_first_body"]
                             and abs(row["rise"] - c["rep_rise"]) < 1e-9)  # fmt: skip
    row["foot_first"] = is_foot(row["first_body"])
    row["full_window"] = bool(row.get("window_s", 0.0) >= WINDOW_S - 1e-9)
    row["qualifies"] = bool(row["foot_first"] and row["full_window"]
                            and row.get("max_tilt", 180.0) < MAX_TILT)  # fmt: skip
    return row


def rank(rows: list[dict]) -> dict:
    groups = {}
    for key in RUNS:
        for w in WIDTHS:
            g = [r for r in rows if r["key"] == key and r["width"] == w]
            order = lambda r: (r.get("max_tilt", 180.0), -r["rise"])  # noqa: E731
            q = sorted((r for r in g if r["qualifies"]), key=order)
            full = [r for r in g if r["full_window"]]  # the fallback: a full 2 s window only
            winner = q[0] if q else (min(full, key=order) if full else None)
            foot = sorted((r for r in full if r["foot_first"]), key=order)
            groups[f"{key}_w{w:.2f}"] = dict(
                key=key, amps=RUNS[key][2], width=w, candidates=len(g), qualifying=len(q),
                met_rule=bool(q), winner=winner, best_foot_first=foot[0] if foot else None,
                foot_first=len([r for r in g if r["foot_first"]]),
                longest_upright=max(full, key=lambda r: (r["upright_s"], -r["max_tilt"]))
                if full else None,
                order=[(r["seed"], r["runup"], round(r.get("max_tilt", 180.0), 2),
                        round(r["rise"] * 100, 2), r["first_body"], r["qualifies"])
                       for r in sorted(g, key=order)],
            )  # fmt: skip
    return groups


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    cs = candidates()
    print(f"{len(cs)} stayed candidates", flush=True)
    with mp.get_context("spawn").Pool(a.procs, maxtasksperchild=8) as pool:
        rows = []
        for i, r in enumerate(pool.imap_unordered(measure, cs), 1):
            rows.append(r)
            if i % 20 == 0:
                print(f"  {i}/{len(cs)}", flush=True)
    rows.sort(key=lambda r: (r["key"], r["width"], r["seed"], r["runup"]))
    bad = [(r["key"], r["width"], r["seed"], r["runup"]) for r in rows if not r["reproduced"]]
    groups = rank(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(
        rule=dict(candidates="fresh-seed report trials (seeds 315-324, 13 run-ups) with "
                  "classify == 'j' (jumped and stayed)", window_s=WINDOW_S, max_tilt_deg=MAX_TILT,
                  qualifies="first far touch is an ankle / foot body AND max trunk tilt over "
                  "[touch, touch + 2 s] < 45 deg", order="lowest max tilt, then highest rise",
                  fallback="no qualifying trial: the stayed trial with the lowest max tilt",
                  upright_s="seconds from first touch until the tilt first reaches 45 deg "
                  "(reported, not ranked)", tilt_s="tilt at touch + 0, 0.25 .. 2 s"),
        runs={k: dict(run=v[0], it=v[1], amps=v[2]) for k, v in RUNS.items()},
        not_reproduced=bad, groups=groups, rows=rows), indent=1))  # fmt: skip
    for k, g in groups.items():
        w = g["winner"]
        print(f"{k}: {g['qualifying']}/{g['candidates']} qualify; winner seed {w['seed']} R "
              f"{w['runup']} first {w['first_body']} max tilt {w['max_tilt']:.1f} rise "
              f"{w['rise'] * 100:.2f} cm upright {w['upright_s']:.2f} s met {g['met_rule']}; "
              f"foot-first {g['foot_first']}", flush=True)  # fmt: skip
        b = g["best_foot_first"]
        if b is not None and b is not w:
            print(f"    best foot-first: seed {b['seed']} R {b['runup']} {b['first_body']} max "
                  f"tilt {b['max_tilt']:.1f} upright {b['upright_s']:.2f} s rise "
                  f"{b['rise'] * 100:.2f} cm", flush=True)  # fmt: skip
        u = g["longest_upright"]
        print(
            f"    longest upright: seed {u['seed']} R {u['runup']} {u['first_body']} "
            f"{u['upright_s']:.2f} s, max tilt {u['max_tilt']:.1f}",
            flush=True,
        )
    print(f"not reproduced: {bad}", flush=True)
    print(OUT, flush=True)


if __name__ == "__main__":
    main()
