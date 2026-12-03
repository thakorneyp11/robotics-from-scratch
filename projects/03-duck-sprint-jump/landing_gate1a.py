"""Part 4 step 1a gate (CPU): a leap ONNX on the 130 stand-start report trials at 25 cm (run-up
leap_research.LIP_R, 13 values x seeds 315-324: E3's report trials, leap_research lip / landing_rank
configured exactly so), its touchdown state, and Pollen's roulade.onnx handed over at touch +
0.1 s (arm C) on the trials that jumped and stayed.

The gate (data/STATE.md "owner decisions after step 0", fixed before the run):
  pilot   jumped & stayed >= 40/130 AND median |own-frame roll at touch| < 44 deg AND arm C
          recovered > 2
  full    (fresh seeds 400-409) jumped & stayed >= 45/130 AND median |yaw at touch| <= 20 AND
          median |roll at touch| <= 20 AND arm C recovered / jumped & stayed >= 11 %
Measured with landing_roll.py's code:
  jumped & stayed  leap_research.classify == "j" on the trial with the leap running on (arm A)
  touch state      landing_roll.touch_state at the first far-box contact (td_yaw: heading vs +x;
                   td_roll_h: roll in the duck's own heading frame; first_x: that contact's x past
                   the far edge); medians over the jumped-and-stayed trials
  arm C            landing_roll's probe arm C: roulade.onnx at the touch's control step + 5
                   (touch + 0.1 s) for W = 3 s, then velstand.onnx 1 s at zero, 3 s at vx 0.3
  recovered        landing_roll.score(axis="pollen") (the owner's choice: the duck's own frame,
                   Pollen's way: rot_pollen >= 270 deg = body-frame omega_y, support-gated,
                   sagittal-flatness smoothstep; head = Pollen's head latch; then upright 1 s
                   within 4 s of touch, then the walk-on); score(axis="world") (step 0's measure)
                   stored alongside as rec_world
  pit after swap   arm C's fell_in_pit

Outputs data/landroll/step1a/<key>_arm_a.jsonl, <key>_arm_c.jsonl (resumable: rows are appended
and skipped by id), <key>_gate.json; `compare` prints the table of every key done.

  uv run --no-sync python landing_gate1a.py run --key e3 \
      --onnx data/training/leapspot2_1a75/iter_1500.onnx
  uv run --no-sync python landing_gate1a.py run --key p349 \
      --onnx data/training/leapsquare_1a75_pilot/iter_0349.onnx
  uv run --no-sync python landing_gate1a.py compare
  uv run --no-sync python landing_gate1a.py sheet --key p349 --onnx ...  # typical arm C landing
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import common  # noqa: F401  (MUJOCO_GL before mujoco)

import chain
import landing_roll as LR
import leap_research as L
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "data/landroll/step1a"
WIDTH = 0.25
SEEDS = tuple(range(315, 325))  # the tuning set (pilot gate); the full run: 400-409
TRIGGER = "touch+0.1"
W = 3.0
PILOT = dict(stayed=40, roll_lt=44.0, rec_gt=2)  # STATE.md, fixed


def trial(onnx: str, runup: float, seed: int, width: float = WIDTH) -> chain.Trial:
    """The report trial (leap_research._lip_one, landing_rank.measure): stand start, 1.75 A."""
    cfg = {**L.CONFIGS["leap_v2_R1.2"], "runup": runup, "leap": onnx}
    return L._trial_of(cfg, width, seed)


def _arm_a(job: dict) -> dict:
    t = trial(job["onnx"], job["runup"], job["seed"])
    out = chain.run(t)
    s, qs = out["summary"], out["qpos"]
    row = dict(id=job["id"], key=job["key"], seed=job["seed"], runup=job["runup"],
               cls=L.classify(s)[0], at_rest=bool(s.get("at_rest")),
               fell_in_pit=bool(s.get("fell_in_pit")), rise=s.get("jq_rise"),
               vz_to=s.get("jq_vz_to"))  # fmt: skip
    if row["cls"] != "j":
        return row
    scene = chain.scene_for(t)
    a = LR.extract(qs, scene)
    fi = a["fi"]
    row.update(fi=fi, i_to=a["i_to"], k_touch=fi // LR.DECIM + 1, first_kind=a["first"][0],
               first_body=a["first"][1], first_x=a["first"][2])  # fmt: skip
    row.update(LR.touch_state(a, scene))
    row.pop("series", None)
    return row


def _arm_c(job: dict) -> dict:
    A = job["a"]
    t = dataclasses.replace(trial(job["onnx"], A["runup"], A["seed"]), post="roulade", post_w=W,
                            post_walk_onnx=LR.VELSTAND_POLLEN, post_trigger="step",
                            post_k=A["k_touch"] + LR.TRIG_STEPS[TRIGGER])  # fmt: skip
    out = chain.run(t)
    s, qs = out["summary"], out["qpos"]
    a = LR.extract(qs, chain.scene_for(t))
    row = dict(id=job["id"], key=A["key"], seed=A["seed"], runup=A["runup"], cls=L.classify(s)[0],
               fell_in_pit=bool(s["fell_in_pit"]), fell_in_gap=s.get("fell_in_gap"),
               post_fired=s["post_fired"], post_k0=s["post_k0"], fi=a["fi"],
               same_touch=a["fi"] == A["fi"])  # fmt: skip
    if a["fi"] is None or a["i_to"] is None:
        row.update(recovered=False, rec_world=False, no_touch=True)
        return row
    walk = (LR.DECIM * s["walkon_k0"] - 1, len(qs) - 1) if s["walkon_k0"] is not None else None
    sp = LR.score(a, a["i_to"], a["fi"], job["stand_z"], walk, axis="pollen")
    sw = LR.score(a, a["i_to"], a["fi"], job["stand_z"], walk)
    row.update(sp)
    row.update(rec_world=sw["recovered"], roll_world=sw["roll"], head_top_w=sw["head_top"],
               upright_world=sw["upright"], walkon_world=sw["walkon"])  # fmt: skip
    return row


def _med_abs(rows, k):
    v = [abs(r[k]) for r in rows if r.get(k) is not None]
    return float(np.median(v)) if v else None


def summarise(key: str) -> dict:
    A = LR._jsonl(OUT / f"{key}_arm_a.jsonl")
    C = LR._jsonl(OUT / f"{key}_arm_c.jsonl")
    j = [r for r in A if r["cls"] == "j"]
    crit = ("roll", "head_top", "upright", "walkon")
    g = dict(
        key=key, n=len(A), stayed=len(j), at_rest=sum(r["at_rest"] for r in A),
        cls={c: sum(r["cls"] == c for r in A) for c in "abcdefghij"},
        med_abs_roll_h=_med_abs(j, "td_roll_h"), med_abs_yaw=_med_abs(j, "td_yaw"),
        med_abs_pitch_h=_med_abs(j, "td_pitch_h"),
        med_yaw_takeoff=_med_abs(j, "td_yaw_takeoff"),
        med_first_x=float(np.median([r["first_x"] for r in j])) if j else None,
        first_x_ge_1cm=sum(r["first_x"] >= 0.01 for r in j),
        med_td_vx=float(np.median([r["td_vx"] for r in j])) if j else None,
        first_body={b: sum(r["first_body"] == b for r in j) for b in
                    sorted({r["first_body"] for r in j})},
        median_vz_to=float(np.median([r["vz_to"] for r in A if r.get("vz_to") is not None])),
        arm_c_n=len(C), recovered=sum(bool(r.get("recovered")) for r in C),
        rec_world=sum(bool(r.get("rec_world")) for r in C),
        **{f"c_{k}": sum(bool(r.get(k)) for r in C) for k in crit},
        pit_after_swap=sum(r["fell_in_pit"] for r in C),
        same_touch=sum(bool(r.get("same_touch")) for r in C),
    )  # fmt: skip
    g["pilot_gate"] = dict(stayed=g["stayed"] >= PILOT["stayed"],
                           roll=g["med_abs_roll_h"] is not None
                           and g["med_abs_roll_h"] < PILOT["roll_lt"],
                           recovered=g["recovered"] > PILOT["rec_gt"])  # fmt: skip
    g["pilot_pass"] = all(g["pilot_gate"].values())
    (OUT / f"{key}_gate.json").write_text(json.dumps(g, indent=1))
    return g


def run_mode(key: str, onnx: str, procs: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if not (HERE / onnx).exists():
        raise SystemExit(f"no {onnx}")
    sz = LR.stand_z()
    jobs = [dict(id=f"{key}|{s}|{r}", key=key, onnx=onnx, runup=r, seed=s)
            for s in SEEDS for r in L.LIP_R]  # fmt: skip
    A = LR._run_pool(_arm_a, jobs, OUT / f"{key}_arm_a.jsonl", procs)
    jobs = [dict(id=r["id"], a=r, onnx=onnx, stand_z=sz) for r in A if r["cls"] == "j"]
    LR._run_pool(_arm_c, jobs, OUT / f"{key}_arm_c.jsonl", procs)
    print(json.dumps(summarise(key), indent=1), flush=True)


def compare_mode() -> None:
    keys = sorted(p.name[: -len("_arm_a.jsonl")] for p in OUT.glob("*_arm_a.jsonl"))
    gs = [summarise(k) for k in keys]
    rows = [("jumped & stayed /130", "stayed"), ("median |roll_h| at touch", "med_abs_roll_h"),
            ("median |yaw| at touch", "med_abs_yaw"),
            ("median |yaw| at take-off", "med_yaw_takeoff"),
            ("median |pitch_h| at touch", "med_abs_pitch_h"),
            ("median first-contact x past edge (m)", "med_first_x"),
            ("first contact >= 1 cm past", "first_x_ge_1cm"),
            ("arm C recovered (Pollen axis)", "recovered"),
            ("arm C recovered (world)", "rec_world"),
            ("arm C roll >= 270 (Pollen)", "c_roll"), ("arm C head latch", "c_head_top"),
            ("arm C upright", "c_upright"), ("arm C walk-on", "c_walkon"),
            ("arm C pit falls after swap", "pit_after_swap"), ("arm C trials", "arm_c_n"),
            ("median take-off vz (m/s)", "median_vz_to"), ("at rest /130", "at_rest")]  # fmt: skip
    print("".ljust(38) + "".join(k.rjust(12) for k in keys))
    for name, k in rows:
        cells = []
        for g in gs:
            v = g[k]
            cells.append(("-" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v))
                         .rjust(12))  # fmt: skip
        print(name.ljust(38) + "".join(cells))
    for g in gs:
        print(g["key"], "pilot gate", g["pilot_gate"], "PASS" if g["pilot_pass"] else "FAIL",
              "first body", g["first_body"], "classes", g["cls"])  # fmt: skip


def sheet_mode(key: str, onnx: str) -> None:
    """The typical pilot landing with arm C. Rule (fixed before any frame was rendered): among
    the key's arm C trials, the one whose |td_roll_h| at touch is the median (lower of the two
    middle ones; ties by seed, then run-up)."""
    from kit02 import media as m02

    sz = LR.stand_z()
    A = {r["id"]: r for r in LR._jsonl(OUT / f"{key}_arm_a.jsonl")}
    C = sorted(LR._jsonl(OUT / f"{key}_arm_c.jsonl"),
               key=lambda r: (abs(A[r["id"]]["td_roll_h"]), r["seed"], r["runup"]))  # fmt: skip
    r = C[(len(C) - 1) // 2]
    a0 = A[r["id"]]
    t = dataclasses.replace(trial(onnx, a0["runup"], a0["seed"]), post="roulade", post_w=W,
                            post_walk_onnx=LR.VELSTAND_POLLEN, post_trigger="step",
                            post_k=a0["k_touch"] + LR.TRIG_STEPS[TRIGGER], themed=True)  # fmt: skip
    o = chain.run(t)
    a = LR.extract(o["qpos"], chain.scene_for(t))
    s = o["summary"]
    walk = ((LR.DECIM * s["walkon_k0"] - 1, len(o["qpos"]) - 1)
            if s["walkon_k0"] is not None else None)  # fmt: skip
    sc = LR.score(a, a["i_to"], a["fi"], sz, walk, axis="pollen")
    sc["_i0"] = a["i_to"]
    ks = [("leap", 0)] + [(k.replace("post", "roulade"), s[f"{k}_k0"])
                          for k in ("post", "stand", "walkon")
                          if s[f"{k}_k0"] is not None]  # fmt: skip

    def phases(i, ks=ks):
        k = (i + 1) // LR.DECIM
        return next((n for n, k0 in reversed(ks) if k >= k0), ks[0][0])

    title = (f"{key} typical arm C: 1.75 A, 25 cm, seed {a0['seed']}, R {a0['runup']} m; touch: "
             f"yaw {a0['td_yaw']:.0f}, own roll {a0['td_roll_h']:.0f}, own pitch "
             f"{a0['td_pitch_h']:.0f} deg, first {a0['first_body']} {a0['first_x'] * 100:.1f} cm "
             f"past; roulade at touch + 0.1 s, W 3 s; t from the first far touch")  # fmt: skip
    path = LR.sheet(f"{key}_C_typical", m02.Film(o["model"], o["qpos"]), o["scene"], a, sc,
                    a["fi"], phases, title, out=OUT)  # fmt: skip
    same = sc["recovered"] == r["recovered"] and abs(sc["rot_pollen"] - r["rot_pollen"]) < 1e-6
    print(json.dumps(dict(file=str(path.relative_to(HERE)), id=r["id"], matches_cached=same,
                          **{k: sc[k] for k in ("rot", "rot_pollen", "latch_pollen", "upright",
                                                "walkon", "recovered")}), default=str))  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("mode", choices=("run", "compare", "sheet"))
    ap.add_argument("--key")
    ap.add_argument("--onnx", help="the leap ONNX, relative to this project")
    ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    if a.mode == "run":
        run_mode(a.key, a.onnx, a.procs)
    elif a.mode == "sheet":
        sheet_mode(a.key, a.onnx)
    else:
        compare_mode()


if __name__ == "__main__":
    main()
