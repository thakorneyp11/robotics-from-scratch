"""Part 4 step 1b (CPU): the sprint's heading hold, and the landing bank recorded in the CPU chain.

The jump stays E3 (data/training/leapspot2_1a75/iter_1500.onnx, 1.75 A); the roll policy
trained in Rfs-LandRoll-1A75-MicroDuck spawns from the states recorded here (data/STATE.md,
"owner: ROLL FROM CPU LANDINGS").

Modes (outputs under data/landroll/step1b/; JSONL caches append and skip rows done):
  heading-open   does the sprint ONNX respond to a twist wz at all? A constant wz in WZ_OPEN
                 during the sprint phase (chain.Trial.sprint_wz; the leap after the switch as
                 always), seeds HEADING_SEEDS x run-ups HEADING_R at 25 cm: the heading at the
                 switch, the speed there, the jump class. Seeds 0-9 are bank seeds, not the
                 tuning set.
  heading-closed the hold wz = clip(-K yaw, +/-chain.WZ_MAX) for K in HEADING_KS, same trials.
  heading-adopt  the adoption rule (STATE.md, fixed): on tuning seeds 315-324, 25 cm, the 130
                 stand-start report trials (landing_gate1a's arm A), adopt K if jumped & stayed
                 >= E3's 57/130 AND the median |yaw at touch| drops by >= 10 deg against E3
                 (plain chain, re-run here as key e3).
  record         the bank trials: E3 (+ the hold if adopted: --heading-k), widths BANK_WIDTHS x
                 run-ups leap_research.LIP_R x seeds 0-299 (only; 315-324 tune, 400-409 are
                 spent, 500-509 are the final gate). Every trial that JUMPED (classes h, i, j:
                 a valid flight whose first touch is the far top, whether or not it then stayed)
                 stores the state at the start of control steps k_touch + o, o in OFFSETS (the
                 state the roll policy's first observation is built from when it takes over at
                 that step: chain.Trial post_trigger "step", post_k = k_touch + o; k_touch is
                 landing_gate1a's: the control step after the one holding the first far
                 contact): qpos / qvel (every joint, the backlash hinges too), the last action
                 (obs slots 34-47: what the leap did at step k - 1), the one before it, and the
                 gate's own accounting up to that state (landing_roll.score, axis "pollen":
                 the support-gated, flatness-weighted body-omega_y sum from the take-off, its
                 frontier, and Pollen's head latch so far). Positions stay in the CPU scene's
                 frame (x past the far edge is qpos x - far_x; the platform's centre line is
                 y = 0; its top z = 0).
  summary        counts per width / class / offset -> bank_manifest_cpu.json.
  fk             the transplant check's CPU side (fk_mode) -> fk_cpu.npz.
  sheet          contact sheets of a gate run (sheet_mode): --onnx / --name as for gate.
  gate           the 1b pilot gate (gate_mode): --onnx <roll onnx> --name <key>; no --onnx =
                 Pollen's roulade.onnx at the same hand-off (the baseline row).

--demo-2a5 (step 1b-D, DEMO ONLY, sim only: the real XL330 may not take 2.5 A): record / summary
/ fk / gate / sheet with E4 (data/training/leapspot2_2a5_demo/iter_0700.onnx) and the whole chain
at 2.5 A (landing_rank.RUNS["e4"]), the caches in data/landroll/step1b_2a5/ (arm A key e4) and the
2.5 A pilot gate PILOT_1B_2A5 (STATE.md, fixed: recovered >= 25 AND pit after the swap <= 45);
--trigger runs gate's arm C at another hand-off (the baseline at step 0's touch+0.1).

  uv run --no-sync python -m experiments.landing.landing_bank heading-open
  uv run --no-sync python -m experiments.landing.landing_bank heading-adopt --heading-k 1.5
  uv run --no-sync python -m experiments.landing.landing_bank record [--heading-k K] [--seeds 0 299]
  uv run --no-sync python -m experiments.landing.landing_bank summary
  uv run --no-sync python -m experiments.landing.landing_bank record --demo-2a5 --procs 6
  uv run --no-sync python -m experiments.landing.landing_bank gate --demo-2a5 --procs 6 \
      --name roulade
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path

import common  # noqa: F401  (MUJOCO_GL before mujoco)

import numpy as np

from ..core import chain
from ..core.paths import HERE
from ..leap import leap_research as L
from . import landing_gate1a as G
from . import landing_roll as LR

OUT = HERE / "data/landroll/step1b"
E3 = "data/training/leapspot2_1a75/iter_1500.onnx"
# step 1b-D, DEMO ONLY (sim only; the real XL330 may not take 2.5 A): E4 at 2.5 A
E4 = "data/training/leapspot2_2a5_demo/iter_0700.onnx"
OUT_2A5 = HERE / "data/landroll/step1b_2a5"
# step 1b-R (STATE.md "owner: FALLBACK, REDESIGNED", fixed): E3 at 20 cm (recorded into OUT_R)
# and 22.5 cm (step 1b's rows), feet / leg first (the first far-touch body; the bank records
# ankle_left, ankle_right, hip_l, jaw_soft, leg, trunk_base: "foot" never occurs). The same
# constants as landroll_bank.R_SOURCES / R_FIRST (its check looks up fk_mode's keys in the bank)
OUT_R = HERE / "data/landroll/step1b_R"
R_SOURCES = ((OUT_R, 0.2), (OUT, 0.225))
R_FIRST = ("ankle_left", "ankle_right", "leg", "foot")
R_WIDTHS = (0.20, 0.225)
DEMO_2A5 = dict(leap=E4, leap_key="e4", amps=2.5)  # landing_rank.RUNS["e4"]
HEADING_SEEDS = tuple(range(10))
HEADING_R = (1.2, 1.23, 1.26)
WZ_OPEN = (-0.6, -0.3, 0.0, 0.3, 0.6)
HEADING_KS = ((1.5, 0.6), (3.0, 0.6), (3.0, 1.0))  # (K, wz clip): chain.HEADING_K / WZ_MAX first
ADOPT = dict(stayed=57, yaw_drop=10.0)  # STATE.md, fixed: >= E3's 57/130, |yaw| -10 deg
BANK_WIDTHS = (0.225, 0.25, 0.275)
BANK_SEEDS = (0, 299)  # inclusive
OFFSETS = tuple(range(-5, 6))  # control steps around k_touch (20 ms each: -0.1 .. +0.1 s)
JUMPED = "hij"  # leap_research.classify: far top first (crossed or not, stayed or not)
LAST = slice(34, 48)  # the last-action slots of the 61-value actor obs


# --- the heading hold ---------------------------------------------------------------------------
def _heading_trial(job: dict) -> chain.Trial:
    cfg = {**L.CONFIGS["leap_v2_R1.2"], "runup": job["runup"], "leap": E3}
    if job.get("wz"):
        cfg["sprint_wz"] = job["wz"]
    if job.get("k"):
        cfg["sprint_heading_k"] = job["k"]
    if job.get("wz_max") is not None:
        cfg["sprint_wz_max"] = job["wz_max"]
    return L._trial_of(cfg, job.get("width", G.WIDTH), job["seed"])


def _heading_one(job: dict) -> dict:
    t = _heading_trial(job)
    out = chain.run(t)
    s = out["summary"]
    sp = [r for r in out["steps"] if r["phase"] == "sprint"]
    row = dict(id=job["id"], wz=job.get("wz", 0.0), k=job.get("k", 0.0), km=job.get("km"),
               seed=job["seed"],
               runup=job["runup"], cls=L.classify(s)[0], yaw_switch=s.get("yaw_at_switch"),
               vx_switch=s.get("vx_at_switch"), switched=s["switched"],
               sprint_s=len(sp) * 0.02, sprint_max_tilt=max((r["tilt"] for r in sp), default=None),
               lateral_switch=s.get("sprint_lateral_at_switch"))  # fmt: skip
    if row["cls"] in JUMPED:
        a = LR.extract(out["qpos"], chain.scene_for(t))
        row["td_yaw"] = LR.touch_state(a, chain.scene_for(t))["td_yaw"]
    return row


def _med(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return round(float(np.median(v)), 2) if v else None


def heading_table(rows: list[dict], key: str) -> list[dict]:
    out = []
    for val in sorted({r[key] for r in rows}):
        rr = [r for r in rows if r[key] == val]
        out.append({key: val, "n": len(rr), "switched": sum(r["switched"] for r in rr),
                    "yaw_switch_med": _med([r["yaw_switch"] for r in rr]),
                    "yaw_switch_absmed": _med([abs(r["yaw_switch"]) for r in rr
                                               if r["yaw_switch"] is not None]),
                    "vx_switch_med": _med([r["vx_switch"] for r in rr]),
                    "sprint_tilt_max_med": _med([r["sprint_max_tilt"] for r in rr]),
                    "jumped": sum(r["cls"] in JUMPED for r in rr),
                    "stayed": sum(r["cls"] == "j" for r in rr),
                    "td_yaw_med": _med([r.get("td_yaw") for r in rr])})  # fmt: skip
    return out


def heading_mode(kind: str, procs: int) -> None:
    if kind == "open":
        jobs = [dict(id=f"open|{w}|{s}|{r}", wz=w, seed=s, runup=r)
                for w in WZ_OPEN for s in HEADING_SEEDS for r in HEADING_R]  # fmt: skip
        key = "wz"
    else:
        jobs = [dict(id=f"closed|{k}|{m}|{s}|{r}", k=k, wz_max=m, seed=s, runup=r,
                     km=f"{k:g}/{m:g}")
                for k, m in ((0.0, chain.WZ_MAX), *HEADING_KS) for s in HEADING_SEEDS
                for r in HEADING_R]  # fmt: skip
        key = "km"
    rows = LR._run_pool(_heading_one, jobs, OUT / f"heading_{kind}.jsonl", procs)
    tab = heading_table(rows, key)
    (OUT / f"heading_{kind}.json").write_text(json.dumps(tab, indent=1))
    for r in tab:
        print(r)


def adopt_mode(k: float, procs: int) -> dict:
    """The fixed adoption rule: arm A of landing_gate1a on the tuning seeds, plain (key e3) and
    with the hold (key e3_hk<K>), 25 cm."""
    G.run_mode("e3", E3, procs, out=OUT, triggers=())
    G.run_mode(f"e3_hk{k:g}", E3, procs, out=OUT, triggers=(), heading_k=k)
    res = {}
    for key in ("e3", f"e3_hk{k:g}"):
        A = LR._jsonl(OUT / f"{key}_arm_a.jsonl")
        j = [r for r in A if r["cls"] == "j"]
        res[key] = dict(n=len(A), stayed=len(j), med_abs_yaw=G._med_abs(j, "td_yaw"),
                        med_abs_roll_h=G._med_abs(j, "td_roll_h"),
                        jumped=sum(r["cls"] in JUMPED for r in A))  # fmt: skip
    b, h = res["e3"], res[f"e3_hk{k:g}"]
    drop = b["med_abs_yaw"] - h["med_abs_yaw"]
    res["rule"] = dict(stayed_ok=h["stayed"] >= ADOPT["stayed"], yaw_drop=drop,
                       yaw_ok=drop >= ADOPT["yaw_drop"])  # fmt: skip
    res["adopt"] = bool(res["rule"]["stayed_ok"] and res["rule"]["yaw_ok"])
    (OUT / f"heading_adopt_k{k:g}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res


# --- the bank ---------------------------------------------------------------------------------
def gate_state(a: dict, i0: int, j: int) -> dict:
    """landing_roll.score's Pollen accounting (axis "pollen") from state i0 (the take-off) up to
    state j (the rotation between consecutive states i -> i + 1 counts for i in [i0, j - 1]):
    the running sum, its frontier (max, >= 0) and the head latch so far."""
    if j <= i0:
        return dict(acc=0.0, acc_max=0.0, latch=False)
    sl = slice(i0, j)
    lat = np.abs(a["R"][sl, 2, 1])
    flat = LR._smooth((LR.FLAT_ZERO - lat) / (LR.FLAT_ZERO - LR.FLAT_FULL))
    pol = np.cumsum(a["wb"][sl, 1] * LR.SIM_DT * a["sup"][sl].astype(float) * flat)
    lo, hi = (math.radians(v) for v in LR.HEAD_LATCH_DEG)
    win = (pol > lo) & (pol < hi)
    latch = bool((a["jaw_any"][sl] & win & (a["head_z"][sl] < -LR.HEAD_TOP_DOWN_MIN)).any())
    return dict(acc=float(pol[-1]), acc_max=max(0.0, float(pol.max())), latch=latch)


def _bank_one(job: dict) -> dict:
    t = G.trial(job.get("leap", E3), job["runup"], job["seed"], job["width"],
                heading_k=job.get("heading_k", 0.0),
                max_current=job.get("amps", G.AMPS))  # fmt: skip
    t = dataclasses.replace(t, state=True)
    out = chain.run(t)
    s = out["summary"]
    row = dict(id=job["id"], seed=job["seed"], runup=job["runup"], width=job["width"],
               heading_k=job.get("heading_k", 0.0), cls=L.classify(s)[0],
               fell_in_pit=bool(s["fell_in_pit"]), fell_in_gap=s.get("fell_in_gap"))  # fmt: skip
    if "leap" in job:  # step 1b-D: the jump and the current go into the row (landroll_bank checks)
        row.update(leap=job["leap"], amps=t.max_current)
    if row["cls"] not in JUMPED:
        return row
    scene = chain.scene_for(t)
    a = LR.extract(out["qpos"], scene)
    fi, i_to = a["fi"], a["i_to"]
    k_touch = fi // LR.DECIM + 1
    ts = LR.touch_state(a, scene)
    ts.pop("series", None)
    row.update(fi=fi, i_to=i_to, k_touch=k_touch, first_kind=a["first"][0],
               first_body=a["first"][1], first_x=a["first"][2], far_x=scene.far_x,
               edge_x=scene.edge_x, **{k: v for k, v in ts.items()})  # fmt: skip
    by_k = {r["k"]: r for r in out["steps"]}
    states = []
    for o in OFFSETS:
        k = k_touch + o
        r, rp = by_k.get(k), by_k.get(k - 1)
        if r is None or rp is None or r["phase"] != "leap":
            continue
        j = LR.DECIM * k - 1  # the recorded state after physics step DECIM k = control step k's
        err = float(np.abs(out["qpos"][j] - r["qpos"]).max())
        assert err < 1e-9, (job["id"], o, err)
        states.append(dict(o=o, k=k, qpos=r["qpos"].tolist(), qvel=r["qvel"].tolist(),
                           obs=[round(x, 6) for x in r["obs"].tolist()],
                           last_action=r["obs"][LAST].tolist(),
                           prev_action=rp["obs"][LAST].tolist(),
                           com=a["com"][j].tolist(), **gate_state(a, i_to, j)))  # fmt: skip
    row["states"] = states
    return row


def record_mode(procs: int, seeds: tuple[int, int], heading_k: float, *, out: Path = OUT,
                leap: str | None = None, amps: float = G.AMPS,
                widths: tuple[float, ...] = BANK_WIDTHS) -> None:  # fmt: skip
    """leap / amps (step 1b-D, keyword-only): another jump and current (None: E3 at 1.75 A, the
    rows as step 1b recorded them); out: the cache folder. widths (step 1b-R, keyword-only): the
    gaps recorded (1b-R: 0.20 alone, into data/landroll/step1b_R)."""
    lo, hi = seeds
    if not (0 <= lo <= hi <= 299):
        raise SystemExit("bank seeds: 0-299 only (315-324 tune, 400-409 spent, 500-509 gate)")
    jobs = [dict(id=f"{w}|{s}|{r}", width=w, seed=s, runup=r, heading_k=heading_k)
            for s in range(lo, hi + 1) for w in widths for r in L.LIP_R]  # fmt: skip
    if leap is not None:
        for j in jobs:
            j.update(leap=leap, amps=amps)
    out.mkdir(parents=True, exist_ok=True)
    LR._run_pool(_bank_one, jobs, out / "bank_cpu.jsonl", procs)
    summary_mode(out=out, widths=widths)


def summary_mode(*, out: Path = OUT, widths: tuple[float, ...] = BANK_WIDTHS) -> dict:
    rows = LR._jsonl(out / "bank_cpu.jsonl")
    man = dict(trials=len(rows), heading_k=sorted({r["heading_k"] for r in rows}),
               leap=sorted({r.get("leap", E3) for r in rows}),
               amps=sorted({r.get("amps", G.AMPS) for r in rows}),
               seeds=[min(r["seed"] for r in rows), max(r["seed"] for r in rows)] if rows else [],
               offsets=list(OFFSETS), per_width={})  # fmt: skip
    for w in widths:
        rr = [r for r in rows if r["width"] == w]
        jr = [r for r in rr if r["cls"] in JUMPED]
        st = [s for r in jr for s in r["states"]]
        man["per_width"][str(w)] = dict(
            trials=len(rr), cls={c: sum(r["cls"] == c for r in rr) for c in "abcdefghij"},
            jumped=len(jr), stayed=sum(r["cls"] == "j" for r in rr),
            jumped_then_pit=sum(r["fell_in_pit"] for r in jr), states=len(st),
            per_offset={str(o): sum(s["o"] == o for s in st) for o in OFFSETS},
            med_abs_yaw_touch=_med([abs(r["td_yaw"]) for r in jr]),
            med_abs_roll_h_touch=_med([abs(r["td_roll_h"]) for r in jr]),
            med_first_x=_med([r["first_x"] for r in jr]),
            med_td_vx=_med([r["td_vx"] for r in jr]), med_td_vz=_med([r["td_vz"] for r in jr]),
            latched_at_states=sum(s["latch"] for s in st),
            med_acc_max_deg=_med([math.degrees(s["acc_max"]) for s in st]),
        )  # fmt: skip
    (out / "bank_manifest_cpu.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1))
    return man


FK_N = 512


def rows_r() -> list[dict]:
    """Step 1b-R's bank rows (landroll_bank.rows_r's): the jumped rows of each R_SOURCES file at
    its width whose first far-touch body is in R_FIRST."""
    return [r for src, w in R_SOURCES for r in LR._jsonl(src / "bank_cpu.jsonl")
            if r["cls"] in JUMPED and abs(r["width"] - w) < 1e-9
            and r["first_body"] in R_FIRST]  # fmt: skip


def fk_mode(n: int = FK_N, *, out: Path = OUT, leap: str = E3, amps: float = G.AMPS,
            rows: list[dict] | None = None) -> None:  # fmt: skip
    """The transplant check's CPU side: n bank states (rng 0), each set on its own trial's CPU
    scene (mj_forward): every robot body's link position past the far edge (x - far_x, y, z),
    its quaternion, and its link-origin velocity (mj_objectVelocity, mjOBJ_XBODY, world:
    [angular, linear]) -> fk_cpu.npz, keyed "<trial id>|<offset>" (landroll_bank.py check
    compares the GPU robot's after the same state is written into it). out / leap / amps (step
    1b-D, keyword-only): the bank's folder, jump and current."""
    import mujoco

    if rows is None:  # (step 1b-R, keyword-only: rows_r(), the filtered two-width rows)
        rows = [r for r in LR._jsonl(out / "bank_cpu.jsonl") if r["cls"] in JUMPED]
    pool = [(r, s) for r in rows for s in r["states"]]
    pick = np.random.default_rng(0).choice(len(pool), size=min(n, len(pool)), replace=False)
    keys, xpos, xquat, vel = [], [], [], []
    names = None
    for i in pick:
        r, s = pool[i]
        scene = chain.scene_for(G.trial(leap, r["runup"], r["seed"], r["width"],
                                        max_current=amps))  # fmt: skip
        m = scene.model
        d = mujoco.MjData(m)
        d.qpos[:] = s["qpos"]
        d.qvel[:] = s["qvel"]
        mujoco.mj_forward(m, d)
        bodies = [b for b in range(m.nbody) if m.body(b).name != "world"]
        names = [m.body(b).name for b in bodies]
        p = d.xpos[bodies].copy()
        p[:, 0] -= scene.far_x
        v = np.zeros((len(bodies), 6))
        for j, b in enumerate(bodies):
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, b, v[j], 0)
        keys.append(f"{r['id']}|{s['o']}")
        xpos.append(p)
        xquat.append(d.xquat[bodies].copy())
        vel.append(v)
    np.savez(out / "fk_cpu.npz", keys=np.array(keys), names=np.array(names),
             xpos=np.array(xpos), xquat=np.array(xquat), vel=np.array(vel))  # fmt: skip
    print(f"fk_cpu.npz: {len(keys)} states, {len(names)} bodies")


# --- the 1b pilot gate --------------------------------------------------------------------------
GATE_TRIGGER = "touch"  # the hand-off declared in RESUME.txt before any eval (offset 0)
PILOT_1B = dict(recovered_ge=10, pit_le=40)  # STATE.md, fixed
PILOT_1B_2A5 = dict(recovered_ge=25, pit_le=45)  # STATE.md (D), fixed: E4 at 2.5 A, 91 stayed


def gate_mode(onnx: str | None, name: str, procs: int, *, out: Path = OUT, leap: str = E3,
              leap_key: str = "e3", amps: float = G.AMPS, pilot: dict = PILOT_1B,
              trigger: str = GATE_TRIGGER) -> dict:  # fmt: skip
    """The 1b pilot gate (STATE.md, fixed): tuning seeds 315-324, 25 cm, the 130 stand-start
    trials, E3's jump (arm A, cached as key e3), then on every jumped & stayed trial the roll
    policy `onnx` (None = Pollen's roulade.onnx) from the declared hand-off GATE_TRIGGER for W s,
    then velstand.onnx (landing_gate1a arm C). Scored with landing_roll.score(axis="pollen").
    -> <out>/gate1b_<name>.json (out: the cache folder, default step 1b's; pilot 2 uses its own,
    with a copy of e3_arm_a.jsonl, the same E3 jump, so arm A is not re-run)
    Step 1b-D (keyword-only): leap / leap_key / amps (the jump, its arm A cache key, the whole
    chain's current: DEMO_2A5), pilot (the thresholds: PILOT_1B_2A5) and trigger (arm C's
    hand-off; the gate's is GATE_TRIGGER)."""
    G.run_mode(leap_key, leap, procs, out=out, triggers=(trigger,), post_onnx=onnx, c_key=name,
               max_current=amps)  # fmt: skip
    A = LR._jsonl(out / f"{leap_key}_arm_a.jsonl")
    C = LR._jsonl(out / G._c_name(name, trigger))
    if amps != G.AMPS:  # every row of both arms ran at this current
        assert all(r.get("amps") == amps for r in A + C), "rows at another current"
    j = [r for r in A if r["cls"] == "j"]
    crit = ("roll", "head_top", "upright", "walkon")
    g = dict(name=name, post_onnx=onnx or "roulade.onnx", trigger=trigger, w_s=G.W,
             n=len(A), jumped=sum(r["cls"] in JUMPED for r in A), stayed=len(j),
             arm_c_n=len(C), recovered=sum(bool(r.get("recovered")) for r in C),
             rec_world=sum(bool(r.get("rec_world")) for r in C),
             **{f"c_{k}": sum(bool(r.get(k)) for r in C) for k in crit},
             pit_after_swap=sum(r["fell_in_pit"] for r in C),
             same_touch=sum(bool(r.get("same_touch")) for r in C),
             post_fired=sum(bool(r.get("post_fired")) for r in C),
             med_rot_pollen_deg=_med([r["rot_pollen"] for r in C
                                      if r.get("rot_pollen") is not None]))  # fmt: skip
    # every jumped & stayed trial was handed over, and the roll policy took over in each
    assert g["arm_c_n"] == g["stayed"], (g["arm_c_n"], g["stayed"])
    assert g["post_fired"] == g["arm_c_n"], (g["post_fired"], g["arm_c_n"])
    if amps != G.AMPS:
        g.update(leap=leap, amps=amps, pilot_thresholds=pilot)
    g["pilot_gate"] = dict(recovered=g["recovered"] >= pilot["recovered_ge"],
                           pit=g["pit_after_swap"] <= pilot["pit_le"])  # fmt: skip
    g["pilot_pass"] = all(g["pilot_gate"].values())
    fn = f"gate1b_{name}.json" if trigger == GATE_TRIGGER else f"gate1b_{name}_{trigger}.json"
    (out / fn).write_text(json.dumps(g, indent=1))
    print(json.dumps(g, indent=1), flush=True)
    return g


def _sheet_picks(C: list[dict], A: dict) -> dict:
    """The sheet trials, by rules fixed before any frame was rendered. best: the recovered trial
    with the largest Pollen-axis rotation (none recovered: the largest rotation among the trials
    that stayed out of the pit; none: the largest overall). typical: landing_gate1a's rule, the
    trial whose |own roll at touch| is the median (the lower middle; ties by seed, run-up)."""
    rot = lambda r: r.get("rot_pollen") or 0.0  # noqa: E731
    pool = [r for r in C if r.get("recovered")] or [r for r in C if not r["fell_in_pit"]] or C
    srt = sorted(C, key=lambda r: (abs(A[_a_id(r)]["td_roll_h"]), r["seed"], r["runup"]))
    return {"best": max(pool, key=rot), "typical": srt[(len(srt) - 1) // 2]}


def _a_id(c_row: dict) -> str:
    return c_row["id"].removesuffix(f"|{GATE_TRIGGER}")


def sheet_mode(onnx: str | None, name: str, *, out: Path = OUT, leap: str = E3,
               leap_key: str = "e3", amps: float = G.AMPS) -> list[dict]:  # fmt: skip
    """Contact sheets of the gate's arm C (cache <name>_arm_c_touch.jsonl): the best and the
    typical trial (_sheet_picks), re-run in the chain with the roll ONNX at the hand-off, scored
    again (must match the cache) -> <out>/sheets/<name>_{best,typical}.png (out default step1b)
    leap / leap_key / amps (step 1b-D, keyword-only): as gate_mode's."""
    from ..core.kit02 import media as m02

    sz = LR.stand_z()
    A = {r["id"]: r for r in LR._jsonl(out / f"{leap_key}_arm_a.jsonl")}
    C = LR._jsonl(out / G._c_name(name, GATE_TRIGGER))
    log = []
    for kind, r in _sheet_picks(C, A).items():
        a0 = A[_a_id(r)]
        t = dataclasses.replace(G.trial(leap, a0["runup"], a0["seed"], max_current=amps),
                                post="roulade",
                                post_w=G.W, post_walk_onnx=LR.VELSTAND_POLLEN, post_onnx=onnx,
                                post_trigger="step",
                                post_k=a0["k_touch"] + LR.TRIG_STEPS[GATE_TRIGGER],
                                themed=True)  # fmt: skip
        o = chain.run(t)
        a = LR.extract(o["qpos"], chain.scene_for(t))
        s = o["summary"]
        walk = ((LR.DECIM * s["walkon_k0"] - 1, len(o["qpos"]) - 1)
                if s["walkon_k0"] is not None else None)  # fmt: skip
        sc = LR.score(a, a["i_to"], a["fi"], sz, walk, axis="pollen")
        sc["_i0"] = a["i_to"]
        ks = [("leap", 0)] + [(k.replace("post", "roll"), s[f"{k}_k0"])
                              for k in ("post", "stand", "walkon")
                              if s[f"{k}_k0"] is not None]  # fmt: skip

        def phases(i, ks=ks):
            k = (i + 1) // LR.DECIM
            return next((n for n, k0 in reversed(ks) if k >= k0), ks[0][0])

        demo = " (DEMO, sim only)" if amps != G.AMPS else ""
        title = (f"{name} {kind} arm C: {amps:g} A{demo}, 25 cm, seed {a0['seed']}, "
                 f"R {a0['runup']} m; touch: yaw {a0['td_yaw']:.0f}, own roll "
                 f"{a0['td_roll_h']:.0f} deg, first "
                 f"{a0['first_body']} {a0['first_x'] * 100:.1f} cm past; roll policy at touch, "
                 f"W {G.W:g} s; t from the first far touch")  # fmt: skip
        path = LR.sheet(f"{name}_{kind}", m02.Film(o["model"], o["qpos"]), o["scene"], a, sc,
                        a["fi"], phases, title, out=out)  # fmt: skip
        same = (sc["recovered"] == r["recovered"]
                and abs(sc["rot_pollen"] - r["rot_pollen"]) < 1e-6)  # fmt: skip
        row = dict(kind=kind, file=str(path.relative_to(HERE)), id=r["id"], matches_cached=same,
                   fell_in_pit=bool(s["fell_in_pit"]),
                   **{k: sc[k] for k in ("rot_pollen", "latch_pollen", "roll", "upright",
                                         "walkon", "recovered")})  # fmt: skip
        log.append(row)
        print(json.dumps(row, default=str), flush=True)
    (out / f"sheets_{name}.json").write_text(json.dumps(log, indent=1, default=str))
    return log


# --- the 1b-R pilot gate -------------------------------------------------------------------------
R_GATE = dict(rate_ge=0.25, x_roulade=2.0)  # STATE.md 1b-R, fixed: both at 22.5 cm
R_VERDICT_W = 0.225
R_SHEET_T = (-0.2, 7.0, 0.2)  # s from the first far touch: the crawl, the late roll and the swap


def _wk(w: float) -> str:
    return "w" + f"{w * 100:g}".replace(".", "")  # 0.2 -> w20, 0.225 -> w225


def _q(v: list[float]) -> dict | None:
    if not v:
        return None
    return {k: round(float(np.quantile(v, q)), 3) for k, q in
            (("p10", 0.1), ("p50", 0.5), ("p90", 0.9), ("max", 1.0))}  # fmt: skip


def gate_r_width(onnx: str | None, name: str, procs: int, w: float, *, out: Path = OUT_R,
                 seeds: tuple[int, ...] = G.SEEDS, start: str = "stand") -> dict:  # fmt: skip
    """One width of the 1b-R gate: arm A (E3, the 130 stand-start trials, key e3_<w>), then on every
    jumped & stayed trial the roll ONNX from the touch (o = 0) until landing_roll.RollExit fires
    (roll >= 270 own frame + latch + upright EXIT_HOLD_S) or EXIT_CAP_S, then velstand.onnx 1 s at
    zero and 3 s at vx 0.3 (cache <name>_<w>_arm_c_touch.jsonl), scored landing_roll.score(axis=
    "pollen"). Full gate (keyword-only): seeds (default the tuning set 315-324) and start ("walk":
    the walk-back start); each seed set / start needs its own `out` (arm A rows are keyed by
    key|seed|run-up only), and the arm A rows used are exactly `seeds` x LIP_R."""
    from collections import Counter

    key, ck = f"e3_{_wk(w)}", f"{name}_{_wk(w)}"
    G.run_mode(key, E3, procs, width=w, out=out, triggers=(GATE_TRIGGER,), post_onnx=onnx,
               post_w=LR.EXIT_CAP_S, c_key=ck, post_exit_hold_s=LR.EXIT_HOLD_S, seeds=seeds,
               start=start)  # fmt: skip
    A = LR._jsonl(out / f"{key}_arm_a.jsonl")
    C = LR._jsonl(out / G._c_name(ck, GATE_TRIGGER))
    if seeds != G.SEEDS or start != "stand":  # no other trial set's rows in these caches
        want = {f"{key}|{s}|{r}" for s in seeds for r in L.LIP_R}
        assert {r["id"] for r in A} == want, f"{key}: arm A ids != seeds x LIP_R"
        assert all(r.get("start", "stand") == start for r in A + C), f"{key}: start != {start}"
    j = [r for r in A if r["cls"] == "j"]
    fl = {r["id"] for r in j if r["first_body"] in R_FIRST}
    rec = [r for r in C if r.get("recovered")]
    rule = [r for r in C if r.get("exit_reason") == "rule"]
    crit = ("roll", "head_top", "upright", "walkon")
    g = dict(width=w, n=len(A), jumped=sum(r["cls"] in JUMPED for r in A), stayed=len(j),
             arm_c_n=len(C), recovered=len(rec),
             rate=round(len(rec) / len(j), 4) if j else None,
             rec_world=sum(bool(r.get("rec_world")) for r in C),
             **{f"c_{k}": sum(bool(r.get(k)) for r in C) for k in crit},
             upright_any=sum(bool(r.get("upright_any")) for r in C),
             pit_after_handoff=sum(r["fell_in_pit"] for r in C),
             pit_phase=dict(Counter(str(r.get("pit_phase")) for r in C if r["fell_in_pit"])),
             post_fired=sum(bool(r.get("post_fired")) for r in C),
             exit_reason=dict(Counter(str(r.get("exit_reason")) for r in C)),
             exit_s_rule=_q([r["exit_s"] for r in rule]),
             exit_s_touch_rule=_q([r["exit_s_touch"] for r in rule]),
             rule_exits_recovered=sum(bool(r.get("recovered")) for r in rule),
             exit_inconsistent=sum(r.get("exit_consistent") is False for r in C),
             first_body_stayed=dict(Counter(r["first_body"] for r in j)),
             feet_leg=dict(stayed=len(fl), recovered=sum(_a_id(r) in fl for r in rec)),
             med_rot_pollen_deg=_med([r["rot_pollen"] for r in C
                                      if r.get("rot_pollen") is not None]),
             recovered_ids=sorted(_a_id(r) for r in rec))  # fmt: skip
    fls = g["feet_leg"]
    fls["rate"] = round(fls["recovered"] / fls["stayed"], 4) if fls["stayed"] else None
    if seeds != G.SEEDS or start != "stand":
        g.update(seeds=[min(seeds), max(seeds)], start=start,
                 same_touch=sum(bool(r.get("same_touch")) for r in C),
                 rate_all=round(len(rec) / len(A), 4) if A else None)  # fmt: skip
    assert g["arm_c_n"] == g["stayed"], (g["arm_c_n"], g["stayed"])
    assert g["post_fired"] == g["arm_c_n"], (g["post_fired"], g["arm_c_n"])
    return g


def gate_r_mode(onnx: str | None, name: str, procs: int, *, out: Path = OUT_R,
                seeds: tuple[int, ...] = G.SEEDS, widths: tuple[float, ...] = R_WIDTHS,
                start: str = "stand") -> dict:  # fmt: skip
    """The 1b-R pilot gate (STATE.md, fixed): gate_r_width at 20 and 22.5 cm; PASS iff at 22.5 cm
    recovered >= 25 % of jumped & stayed AND recovered >= 2 x roulade.onnx's count there (the
    baseline row: --name roulade, no --onnx, run first). -> <out>/gate1bR_<name>.json
    Full run (keyword-only): seeds / start (gate_r_width's), widths (must include 22.5 cm). The
    pilot verdict is written only where <out>/gate1bR_roulade.json exists (or name is roulade);
    the full gate's own verdict is computed from these files by its script."""
    g = dict(name=name, post_onnx=onnx or "roulade.onnx", trigger=GATE_TRIGGER,
             exit_hold_s=LR.EXIT_HOLD_S, cap_s=LR.EXIT_CAP_S, widths={})  # fmt: skip
    if seeds != G.SEEDS or start != "stand":
        g.update(seeds=[min(seeds), max(seeds)], start=start)
    for w in widths:
        g["widths"][_wk(w)] = gate_r_width(onnx, name, procs, w, out=out, seeds=seeds,
                                           start=start)  # fmt: skip
        print(json.dumps(g["widths"][_wk(w)]), flush=True)
    v = g["widths"][_wk(R_VERDICT_W)]
    ref = out / "gate1bR_roulade.json"
    if name == "roulade":
        rou = v["recovered"]
    elif not ref.exists():
        (out / f"gate1bR_{name}.json").write_text(json.dumps(g, indent=1))
        print(json.dumps({k: v for k, v in g.items() if k != "widths"}, indent=1), flush=True)
        return g
    else:
        rou = json.loads(ref.read_text())["widths"][_wk(R_VERDICT_W)]["recovered"]
    g["roulade_recovered_225"] = rou
    g["pilot_gate"] = dict(rate=v["recovered"] >= R_GATE["rate_ge"] * v["stayed"],
                           vs_roulade=v["recovered"] >= R_GATE["x_roulade"] * rou)  # fmt: skip
    g["pilot_pass"] = all(g["pilot_gate"].values())
    if rou == 0:
        g["note"] = "roulade recovered 0 at 22.5 cm: 2 x 0 = 0, any count meets the second test"
    (out / f"gate1bR_{name}.json").write_text(json.dumps(g, indent=1))
    print(json.dumps({k: v for k, v in g.items() if k != "widths"}, indent=1), flush=True)
    return g


def sheet_r_mode(onnx: str | None, name: str, *, out: Path = OUT_R, w: float = R_VERDICT_W
                 ) -> list[dict]:  # fmt: skip
    """1b-R contact sheets (the gate's arm C at width w, cache <name>_<w>_arm_c_touch.jsonl): the
    best and the typical trial (_sheet_picks' rules), re-run with the exit rule, scored again (must
    match the cache) -> <out>/sheets/<name>_<w>_{best,typical}.png, frames R_SHEET_T."""
    import functools

    from ..core.kit02 import media as m02

    sz = LR.stand_z()
    A = {r["id"]: r for r in LR._jsonl(out / f"e3_{_wk(w)}_arm_a.jsonl")}
    C = LR._jsonl(out / G._c_name(f"{name}_{_wk(w)}", GATE_TRIGGER))
    log = []
    for kind, r in _sheet_picks(C, A).items():
        a0 = A[_a_id(r)]
        t = dataclasses.replace(G.trial(E3, a0["runup"], a0["seed"], w), post="roulade",
                                post_w=LR.EXIT_CAP_S, post_walk_onnx=LR.VELSTAND_POLLEN,
                                post_onnx=onnx, post_trigger="step",
                                post_k=a0["k_touch"] + LR.TRIG_STEPS[GATE_TRIGGER], themed=True,
                                post_exit=functools.partial(LR.RollExit, stand_z=sz,
                                                            hold_s=LR.EXIT_HOLD_S))  # fmt: skip
        o = chain.run(t)
        a = LR.extract(o["qpos"], chain.scene_for(t))
        s = o["summary"]
        walk = ((LR.DECIM * s["walkon_k0"] - 1, len(o["qpos"]) - 1)
                if s["walkon_k0"] is not None else None)  # fmt: skip
        sc = LR.score(a, a["i_to"], a["fi"], sz, walk, axis="pollen")
        sc["_i0"] = a["i_to"]
        ks = [("leap", 0)] + [(k.replace("post", "roll"), s[f"{k}_k0"])
                              for k in ("post", "stand", "walkon")
                              if s[f"{k}_k0"] is not None]  # fmt: skip

        def phases(i, ks=ks):
            k = (i + 1) // LR.DECIM
            return next((n for n, k0 in reversed(ks) if k >= k0), ks[0][0])

        ex = G.exit_fields(s, o["steps"], a["fi"], sc)
        title = (f"{name} {kind}: 1.75 A, {w * 100:g} cm, seed {a0['seed']}, R {a0['runup']} m; "
                 f"touch: yaw {a0['td_yaw']:.0f}, own roll {a0['td_roll_h']:.0f} deg, first "
                 f"{a0['first_body']} {a0['first_x'] * 100:.1f} cm past; roll policy at touch "
                 f"until the exit rule ({ex['exit_reason']}, {ex['exit_s']} s), then velstand; "
                 f"t from the first far touch")  # fmt: skip
        path = LR.sheet(f"{name}_{_wk(w)}_{kind}", m02.Film(o["model"], o["qpos"]), o["scene"], a,
                        sc, a["fi"], phases, title, out=out, t_range=R_SHEET_T)  # fmt: skip
        same = (sc["recovered"] == r["recovered"]
                and abs(sc["rot_pollen"] - r["rot_pollen"]) < 1e-6
                and ex["exit_k"] == r["exit_k"])  # fmt: skip
        row = dict(kind=kind, file=str(path.relative_to(HERE)), id=r["id"], matches_cached=same,
                   fell_in_pit=bool(s["fell_in_pit"]), **ex,
                   **{k: sc[k] for k in ("rot_pollen", "latch_pollen", "roll", "upright",
                                         "up_start_s", "walkon", "walk_dx",
                                         "recovered")})  # fmt: skip
        log.append(row)
        print(json.dumps(row, default=str), flush=True)
    (out / f"sheets_{name}_{_wk(w)}.json").write_text(json.dumps(log, indent=1, default=str))
    return log


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("mode", choices=("heading-open", "heading-closed", "heading-adopt", "record",
                                     "summary", "fk", "gate", "sheet", "gate-r",
                                     "sheet-r"))  # fmt: skip
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--heading-k", type=float, default=0.0)
    ap.add_argument("--seeds", type=int, nargs=2, default=list(BANK_SEEDS))
    ap.add_argument("--onnx", help="gate: the roll ONNX (relative to this project); none = roulade")
    ap.add_argument("--name", help="gate: the arm C cache key, e.g. p0300 or roulade")
    ap.add_argument("--out", help="gate / sheet: the cache folder (relative to this project); "
                    "default data/landroll/step1b")  # fmt: skip
    ap.add_argument("--demo-2a5", action="store_true",
                    help="step 1b-D (DEMO ONLY, sim only): E4 at 2.5 A, caches in "
                    "data/landroll/step1b_2a5, the 2.5 A pilot gate")  # fmt: skip
    ap.add_argument(
        "--trigger",
        default=GATE_TRIGGER,
        help="gate: arm C's hand-off (touch = the gate's; touch+0.1 = step 0's)",
    )
    ap.add_argument("--widths", type=float, nargs="+",
                    help="record / summary (step 1b-R): the gaps")  # fmt: skip
    ap.add_argument(
        "--landroll-r",
        action="store_true",
        help="fk (step 1b-R): the filtered 20 + 22.5 cm rows -> step1b_R/fk_cpu.npz",
    )
    ap.add_argument("--width", type=float, default=R_VERDICT_W, help="sheet-r: the gap")
    ap.add_argument("--gate-seeds", type=int, nargs=2, metavar=("FIRST", "LAST"),
                    help="gate-r (full run): seeds, inclusive (default 315-324)")  # fmt: skip
    ap.add_argument("--start", default="stand", choices=("stand", "walk"),
                    help="gate-r (full run): the trials' start")  # fmt: skip
    a = ap.parse_args()
    if a.mode == "gate-r":  # step 1b-R: caches in data/landroll/step1b_R (default)
        kw = dict(out=HERE / a.out) if a.out else {}
        if a.gate_seeds:
            kw["seeds"] = tuple(range(a.gate_seeds[0], a.gate_seeds[1] + 1))
        if a.widths:
            kw["widths"] = tuple(a.widths)
        if a.start != "stand":
            kw["start"] = a.start
        gate_r_mode(str(HERE / a.onnx) if a.onnx else None, a.name, a.procs, **kw)
        return
    if a.mode == "sheet-r":
        kw = dict(out=HERE / a.out) if a.out else {}
        sheet_r_mode(str(HERE / a.onnx) if a.onnx else None, a.name, w=a.width, **kw)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    out = HERE / a.out if a.out else (OUT_2A5 if a.demo_2a5 else OUT)
    demo = dict(DEMO_2A5) if a.demo_2a5 else {}
    if a.demo_2a5 and a.mode in ("heading-open", "heading-closed", "heading-adopt"):
        raise SystemExit("--demo-2a5: record / summary / fk / gate / sheet only")
    if a.mode == "gate":
        gate_mode(
            str(HERE / a.onnx) if a.onnx else None,
            a.name,
            a.procs,
            out=out,
            trigger=a.trigger,
            **demo,
            **(dict(pilot=PILOT_1B_2A5) if demo else {}),
        )
    elif a.mode == "sheet":
        sheet_mode(str(HERE / a.onnx) if a.onnx else None, a.name, out=out, **demo)
    elif a.demo_2a5 and a.mode == "record":
        record_mode(a.procs, tuple(a.seeds), a.heading_k, out=out, leap=E4, amps=demo["amps"])
    elif a.mode == "fk" and a.landroll_r:
        fk_mode(out=OUT_R, rows=rows_r())
    elif a.demo_2a5 and a.mode == "fk":
        fk_mode(out=out, leap=E4, amps=demo["amps"])
    elif a.demo_2a5 and a.mode == "summary":
        summary_mode(out=out)
    elif a.mode == "heading-open":
        heading_mode("open", a.procs)
    elif a.mode == "heading-closed":
        heading_mode("closed", a.procs)
    elif a.mode == "heading-adopt":
        adopt_mode(a.heading_k, a.procs)
    elif a.mode in ("record", "summary") and a.widths:  # step 1b-R: --out / --widths
        w = tuple(a.widths)
        if a.mode == "record":
            record_mode(a.procs, tuple(a.seeds), a.heading_k, out=out, widths=w)
        else:
            summary_mode(out=out, widths=w)
    elif a.mode == "record":
        record_mode(a.procs, tuple(a.seeds), a.heading_k)
    elif a.mode == "fk":
        fk_mode()
    else:
        summary_mode()


if __name__ == "__main__":
    main()
