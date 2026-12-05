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

  uv run --no-sync python -m experiments.landing.landing_gate1a run --key e3 \
      --onnx data/training/leapspot2_1a75/iter_1500.onnx
  uv run --no-sync python -m experiments.landing.landing_gate1a run --key p349 \
      --onnx data/training/leapsquare_1a75_pilot/iter_0349.onnx
  uv run --no-sync python -m experiments.landing.landing_gate1a compare
  # typical arm C landing
  uv run --no-sync python -m experiments.landing.landing_gate1a sheet --key p349 --onnx ...

The step 1a diagnosis (data/landroll/step1a_diag/; keyword-only, every default above unchanged):
--seeds / --width / --out pick the trial set and the output folder; --diag also stores, on
EVERY arm A trial with a far touch (not only "j"), the heading (yaw) and own-frame roll
(mdp_leap.heading_roll's definitions) at the sprint -> leap switch (the state the first leap
step observes), at the take-off (the last run-up contact before the first far touch), at the
first far touch (physics step) and at the end of that touch's control step (where the GPU's
jump_square reads it), and the control step at which the COM is COM_PAST past the far edge;
--triggers runs arm C at other hand-offs (touch+0.2, touch+0.3, com3), each in its own file;
`decompose` prints where the yaw and the roll come from.

  uv run --no-sync python -m experiments.landing.landing_gate1a run --key e3_w20 --width 0.20 \
      --diag \
      --out data/landroll/step1a_diag --onnx data/training/leapspot2_1a75/iter_1500.onnx
  uv run --no-sync python -m experiments.landing.landing_gate1a decompose --key e3_w20 \
      --out data/landroll/step1a_diag
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
from pathlib import Path

import common  # noqa: F401  (MUJOCO_GL before mujoco)

import numpy as np

from ..core import chain
from ..core.paths import HERE
from ..leap import leap_research as L
from . import landing_roll as LR

OUT = HERE / "data/landroll/step1a"
WIDTH = 0.25
SEEDS = tuple(range(315, 325))  # the tuning set (pilot gate); the full run: 400-409
TRIGGER = "touch+0.1"
W = 3.0
AMPS = 1.75  # the report trial's current (leap_research._trial_of's default); E4 passes 2.5
PILOT = dict(stayed=40, roll_lt=44.0, rec_gt=2)  # STATE.md, fixed
# the diagnosis's later hand-offs (control steps after the touch's control step), and "com3":
# the first control step whose state has the whole-robot COM COM_PAST past the far edge
LATE_TRIGGERS = {"touch+0.2": 10, "touch+0.3": 15}
COM_PAST = 0.03


def trial(onnx: str, runup: float, seed: int, width: float = WIDTH, *,
          heading_k: float = 0.0, max_current: float = AMPS,
          start: str = "stand") -> chain.Trial:  # fmt: skip
    """The report trial (leap_research._lip_one, landing_rank.measure): stand start, 1.75 A.
    heading_k (step 1b, keyword-only, 0 = off): chain.Trial.sprint_heading_k. max_current (step
    1b-D, keyword-only): the whole trial's servo current (E4: 2.5, landing_rank.RUNS["e4"]).
    start (step 1b-R full gate, keyword-only): chain.Trial.start ("walk": walk back from the edge
    to the run-up first, as review_candidates.c_trial / jump_media.trial set it)."""
    cfg = {**L.CONFIGS["leap_v2_R1.2"], "runup": runup, "leap": onnx}
    if heading_k:
        cfg["sprint_heading_k"] = heading_k
    if max_current != AMPS:
        cfg["max_current"] = max_current
    if start != "stand":
        cfg["start"] = start
    return L._trial_of(cfg, width, seed)


def heading_roll(R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(yaw, roll_own) in degrees of trunk rotation matrices (..., 3, 3): the heading of the
    body x axis against +x and the lean of the body up axis to its own right in the heading
    frame (mdp_leap.heading_roll; landing_roll.touch_state's td_yaw / td_roll_h)."""
    yaw = np.arctan2(R[..., 1, 0], R[..., 0, 0])
    uh_y = -np.sin(yaw) * R[..., 0, 2] + np.cos(yaw) * R[..., 1, 2]
    return np.degrees(yaw), np.degrees(np.arcsin(np.clip(-uh_y, -1.0, 1.0)))


def _wrap(d: float) -> float:
    return (d + 180.0) % 360.0 - 180.0


def diag_states(a: dict, steps: list[dict], far_x: float) -> dict:
    """--diag: the heading and own-frame roll at the switch, take-off, first far touch and the end
    of the touch's control step, the signed changes between them, and the com3 trigger step."""
    yaw, roll = heading_roll(a["R"])
    out = {}
    k_sw = next((s["k"] for s in steps if s["phase"] == "leap"), None)
    pts = {"sw": LR.DECIM * k_sw - 1 if k_sw else None, "to": a["i_to"], "td": a["fi"]}
    if a["fi"] is not None:
        k_touch = a["fi"] // LR.DECIM + 1
        pts["tdk"] = min(LR.DECIM * k_touch - 1, len(yaw) - 1)
    for n, i in pts.items():
        out[f"{n}_i"] = i
        out[f"{n}_yaw"] = float(yaw[i]) if i is not None else None
        out[f"{n}_roll_h"] = float(roll[i]) if i is not None else None
    if k_sw:
        out["sw_d"] = next(s["d"] for s in steps if s["k"] == k_sw)
    for a_, b_ in (("sw", "to"), ("to", "td"), ("sw", "td")):
        for q in ("yaw", "roll_h"):
            va, vb = out.get(f"{a_}_{q}"), out.get(f"{b_}_{q}")
            out[f"d_{a_}_{b_}_{q}"] = _wrap(vb - va) if va is not None and vb is not None else None
    out["k_com3"] = None
    if a["fi"] is not None:
        past = np.nonzero(a["com"][a["fi"] :, 0] >= far_x + COM_PAST)[0]
        if len(past):
            out["k_com3"] = int((a["fi"] + past[0]) // LR.DECIM + 1)
    return out


def _arm_a(job: dict) -> dict:
    t = trial(job["onnx"], job["runup"], job["seed"], job.get("width", WIDTH),
              heading_k=job.get("heading_k", 0.0),
              max_current=job.get("max_current", AMPS),
              start=job.get("start", "stand"))  # fmt: skip
    out = chain.run(t)
    s, qs = out["summary"], out["qpos"]
    row = dict(id=job["id"], key=job["key"], seed=job["seed"], runup=job["runup"],
               cls=L.classify(s)[0], at_rest=bool(s.get("at_rest")),
               fell_in_pit=bool(s.get("fell_in_pit")), rise=s.get("jq_rise"),
               vz_to=s.get("jq_vz_to"))  # fmt: skip
    if t.max_current != AMPS:  # step 1b-D: the current is recorded (a guard against 1.75 A rows)
        row["amps"] = t.max_current
    if t.start != "stand":  # the full gate's walk-start rows say so
        row["start"] = t.start
    if job.get("diag"):
        scene = chain.scene_for(t)
        a = LR.extract(qs, scene)
        row.update(width=t.width, **diag_states(a, out["steps"], scene.far_x))
        if row["cls"] != "j" and a["fi"] is not None:
            row.update(first_kind=a["first"][0], first_body=a["first"][1],
                       first_x=a["first"][2])  # fmt: skip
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


def _post_k(A: dict, trigger: str) -> int | None:
    if trigger == "com3":
        return A.get("k_com3")
    return A["k_touch"] + {**LR.TRIG_STEPS, **LATE_TRIGGERS}[trigger]


def exit_fields(s: dict, steps: list[dict], fi: int | None, sp: dict | None) -> dict:
    """Step 1b-R (arm C with chain.Trial.post_exit): how the roll policy's window ended ("rule":
    landing_roll.RollExit fired; "cap": post_w ran out; None: the trial ended first, e.g. a pit
    fall), when (s after the hand-off, and after the first far touch: the last physics state the
    rule had seen), where a pit fall happened (the phase of the first control step whose trunk
    root is lg.PIT_MARGIN below the tops, as chain's t_pit; s after the hand-off), and whether the
    offline score agrees with a rule exit (exit_consistent: roll and head_top True and the 270-deg
    time at or before the exit; None when the rule did not fire)."""
    k0, kx = s.get("post_k0"), s.get("post_exit_k")
    dt = LR.DECIM * LR.SIM_DT
    out = dict(exit_reason=s.get("post_exit_reason"), exit_k=kx,
               exit_s=(kx - k0) * dt if kx is not None and k0 is not None else None,
               exit_s_touch=((LR.DECIM * kx - 1 - fi) * LR.SIM_DT
                             if kx is not None and fi is not None else None),
               pit_phase=None, pit_s=None, exit_consistent=None)  # fmt: skip
    pit = next((r for r in steps if r["base"][2] < -chain.lg.PIT_MARGIN), None)
    if pit is not None:
        out["pit_phase"] = pit["phase"]
        out["pit_s"] = (pit["k"] - k0) * dt if k0 is not None else None
    if out["exit_reason"] == "rule" and sp is not None:
        out["exit_consistent"] = bool(sp["roll"] and sp["head_top"] and sp["t_roll_s"] is not None
                                      and sp["t_roll_s"] <= out["exit_s_touch"] + 1e-9)  # fmt: skip
    return out


def _arm_c(job: dict) -> dict:
    A = job["a"]
    trig = job.get("trigger", TRIGGER)
    t = dataclasses.replace(trial(job["onnx"], A["runup"], A["seed"], job.get("width", WIDTH),
                                  heading_k=job.get("heading_k", 0.0),
                                  max_current=job.get("max_current", AMPS),
                                  start=job.get("start", "stand")),
                            post="roulade", post_w=job.get("post_w", W),
                            post_walk_onnx=LR.VELSTAND_POLLEN, post_onnx=job.get("post_onnx"),
                            post_trigger="step", post_k=_post_k(A, trig))  # fmt: skip
    hold = job.get("exit_hold_s")  # step 1b-R: the hand-off out of the roll policy
    if hold is not None:
        t = dataclasses.replace(t, post_exit=functools.partial(LR.RollExit,
                                                               stand_z=job["stand_z"],
                                                               hold_s=hold))  # fmt: skip
    out = chain.run(t)
    s, qs = out["summary"], out["qpos"]
    a = LR.extract(qs, chain.scene_for(t))
    row = dict(id=job["id"], key=A["key"], seed=A["seed"], runup=A["runup"], cls=L.classify(s)[0],
               fell_in_pit=bool(s["fell_in_pit"]), fell_in_gap=s.get("fell_in_gap"),
               post_fired=s["post_fired"], post_k0=s["post_k0"], fi=a["fi"],
               same_touch=a["fi"] == A["fi"])  # fmt: skip
    if t.max_current != AMPS:
        row["amps"] = t.max_current
    if t.start != "stand":
        row["start"] = t.start
    if trig != TRIGGER:
        row.update(trigger=trig, post_k=t.post_k,
                   offset_s=(t.post_k - A["k_touch"]) * LR.DECIM * LR.SIM_DT)  # fmt: skip
    if a["fi"] is None or a["i_to"] is None:
        row.update(recovered=False, rec_world=False, no_touch=True)
        if hold is not None:
            row.update(exit_fields(s, out["steps"], a["fi"], None))
        return row
    walk = (LR.DECIM * s["walkon_k0"] - 1, len(qs) - 1) if s["walkon_k0"] is not None else None
    sp = LR.score(a, a["i_to"], a["fi"], job["stand_z"], walk, axis="pollen")
    sw = LR.score(a, a["i_to"], a["fi"], job["stand_z"], walk)
    row.update(sp)
    row.update(rec_world=sw["recovered"], roll_world=sw["roll"], head_top_w=sw["head_top"],
               upright_world=sw["upright"], walkon_world=sw["walkon"])  # fmt: skip
    if hold is not None:
        row.update(exit_fields(s, out["steps"], a["fi"], sp))
    return row


def _med_abs(rows, k):
    v = [abs(r[k]) for r in rows if r.get(k) is not None]
    return float(np.median(v)) if v else None


def _c_name(key: str, trigger: str = TRIGGER) -> str:
    return f"{key}_arm_c.jsonl" if trigger == TRIGGER else f"{key}_arm_c_{trigger}.jsonl"


def summarise(key: str, *, out: Path = OUT, trigger: str = TRIGGER) -> dict:
    A = LR._jsonl(out / f"{key}_arm_a.jsonl")
    C = LR._jsonl(out / _c_name(key, trigger))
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
    if out != OUT or trigger != TRIGGER:  # the diagnosis: recoveries per seed, the hand-off
        g["trigger"] = trigger
        g["recovered_by_seed"] = {str(s): sum(bool(r.get("recovered")) for r in C
                                              if r["seed"] == s)
                                  for s in sorted({r["seed"] for r in A})}  # fmt: skip
        g["stayed_by_seed"] = {str(s): sum(r["cls"] == "j" for r in A if r["seed"] == s)
                               for s in sorted({r["seed"] for r in A})}  # fmt: skip
        offs = [r["offset_s"] for r in C if r.get("offset_s") is not None]
        g["offset_s_median"] = float(np.median(offs)) if offs else None
    name = f"{key}_gate.json" if trigger == TRIGGER else f"{key}_gate_{trigger}.json"
    (out / name).write_text(json.dumps(g, indent=1))
    return g


def run_mode(key: str, onnx: str, procs: int, *, seeds=SEEDS, width: float = WIDTH,
             out: Path = OUT, triggers=(TRIGGER,), diag: bool = False, heading_k: float = 0.0,
             post_onnx: str | None = None, post_w: float = W,
             c_key: str | None = None, max_current: float = AMPS,
             post_exit_hold_s: float | None = None, start: str = "stand") -> None:  # fmt: skip
    """The gate (defaults: step 1a's). Keyword-only: the seeds, the gap width, the output folder,
    the arm C hand-offs (TRIGGER, LR.TRIG_STEPS / LATE_TRIGGERS keys or "com3"; none: arm A
    only) and --diag's extra arm A states (diag_states). Arm A rows are cached per key.
    Step 1b: heading_k (the sprint's heading hold, chain.Trial.sprint_heading_k), post_onnx /
    post_w (arm C's roll policy and window; None = roulade.onnx, W) and c_key (arm C's file
    key, default the arm A key: several roll policies against one arm A cache; with c_key the
    1a summary is not written). Step 1b-D: max_current (both arms' trials, the whole chain; E4
    2.5). Step 1b-R: post_exit_hold_s (None = off): arm C's roll window ends by
    landing_roll.RollExit (hold this long upright after the roll + latch) or at post_w; its rows
    get exit_fields(). Step 1b-R full gate: start (both arms' trials; "walk" = the walk-back
    start; use its own `out`, the arm A cache is keyed by id = key|seed|run-up only)."""
    out.mkdir(parents=True, exist_ok=True)
    if not (HERE / onnx).exists():
        raise SystemExit(f"no {onnx}")
    sz = LR.stand_z()
    jobs = [dict(id=f"{key}|{s}|{r}", key=key, onnx=onnx, runup=r, seed=s)
            for s in seeds for r in L.LIP_R]  # fmt: skip
    if width != WIDTH or diag:
        for j in jobs:
            j.update(width=width, diag=diag)
    if heading_k:
        for j in jobs:
            j["heading_k"] = heading_k
    if max_current != AMPS:
        for j in jobs:
            j["max_current"] = max_current
    if start != "stand":
        for j in jobs:
            j["start"] = start
    A = LR._run_pool(_arm_a, jobs, out / f"{key}_arm_a.jsonl", procs)
    if start != "stand":  # a stand-start cache under the same key would be silently reused
        assert all(r.get("start") == start for r in A), f"{key}: arm A rows not start {start}"
    extra = {k: v for k, v in (("heading_k", heading_k), ("post_onnx", post_onnx)) if v}
    if post_w != W:
        extra["post_w"] = post_w
    if max_current != AMPS:
        extra["max_current"] = max_current
    if start != "stand":
        extra["start"] = start
    if post_exit_hold_s is not None:
        extra["exit_hold_s"] = post_exit_hold_s
    for trig in triggers:
        jobs = [dict(id=r["id"] if trig == TRIGGER else f"{r['id']}|{trig}", a=r, onnx=onnx,
                     stand_z=sz, **extra) for r in A if r["cls"] == "j"]  # fmt: skip
        if width != WIDTH or trig != TRIGGER:
            for j in jobs:
                j.update(width=width, trigger=trig)
        skip = [j for j in jobs if _post_k(j["a"], trig) is None]
        if skip:
            print(f"{trig}: {len(skip)} trials never reach the trigger (skipped)", flush=True)
        jobs = [j for j in jobs if _post_k(j["a"], trig) is not None]
        LR._run_pool(_arm_c, jobs, out / _c_name(c_key or key, trig), procs)
        if c_key is None:
            print(json.dumps(summarise(key, out=out, trigger=trig), indent=1), flush=True)


def decompose(key: str, *, out: Path = OUT) -> dict:
    """--diag's arm A states of one key: per population (j = jumped & stayed; hij = the far top
    first = the GPU's clear; all = every trial that switched), the median |.| and the signed
    median of yaw and own-frame roll at switch / take-off / touch / touch's control step end, the
    mean |.| (square_stats' statistic), and the medians of the signed per-trial changes."""
    A = [r for r in LR._jsonl(out / f"{key}_arm_a.jsonl") if "sw_yaw" in r]
    pops = {"j": [r for r in A if r["cls"] == "j"], "hij": [r for r in A if r["cls"] in "hij"],
            "all": [r for r in A if r.get("sw_yaw") is not None]}  # fmt: skip
    res = {"key": key, "n": len(A), "width": A[0].get("width") if A else None}
    for pn, rows in pops.items():
        p = {"n": len(rows)}
        for pt in ("sw", "to", "td", "tdk"):
            for q in ("yaw", "roll_h"):
                k = f"{pt}_{q}"
                v = [r[k] for r in rows if r.get(k) is not None]
                if v:
                    p[k] = dict(med_abs=round(float(np.median(np.abs(v))), 2),
                                mean_abs=round(float(np.mean(np.abs(v))), 2),
                                med=round(float(np.median(v)), 2), n=len(v))  # fmt: skip
        for d in ("d_sw_to", "d_to_td", "d_sw_td"):
            for q in ("yaw", "roll_h"):
                k = f"{d}_{q}"
                v = [r[k] for r in rows if r.get(k) is not None]
                if v:
                    a = np.abs(v)
                    p[k] = dict(med=round(float(np.median(v)), 2),
                                med_abs=round(float(np.median(a)), 2), n=len(v))  # fmt: skip
        res[pn] = p
    (out / f"{key}_decompose.json").write_text(json.dumps(res, indent=1))
    return res


def decompose_mode(keys, *, out: Path) -> None:
    for key in keys:
        r = decompose(key, out=out)
        print(f"\n{key} (width {r['width']}, {r['n']} trials)")
        for pn in ("j", "hij", "all"):
            p = r[pn]
            cells = []
            for pt in ("sw", "to", "td", "tdk"):
                y, ro = p.get(f"{pt}_yaw"), p.get(f"{pt}_roll_h")
                if y:
                    cells.append(f"{pt} |yaw| {y['med_abs']:5.1f} (mean {y['mean_abs']:5.1f}, "
                                 f"signed {y['med']:+6.1f}) |roll_h| {ro['med_abs']:5.1f} "
                                 f"(mean {ro['mean_abs']:5.1f})")  # fmt: skip
            dl = [f"{d}: yaw {p[f'{d}_yaw']['med']:+.1f} roll_h {p[f'{d}_roll_h']['med']:+.1f}"
                  for d in ("d_sw_to", "d_to_td") if f"{d}_yaw" in p]  # fmt: skip
            print(f"  {pn:3s} n={p['n']:3d}\n    " + "\n    ".join(cells + dl))


def compare_mode(*, out: Path = OUT) -> None:
    keys = sorted(p.name[: -len("_arm_a.jsonl")] for p in out.glob("*_arm_a.jsonl"))
    gs = [summarise(k, out=out) for k in keys]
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
    from ..core.kit02 import media as m02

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
    ap.add_argument("mode", choices=("run", "compare", "sheet", "decompose"))
    ap.add_argument("--key", nargs="+", help="one key (run / sheet); one or more (decompose)")
    ap.add_argument("--onnx", help="the leap ONNX, relative to this project")
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--width", type=float, default=WIDTH)
    ap.add_argument("--out", type=Path, default=OUT, help="output folder (default step 1a's)")
    ap.add_argument("--triggers", nargs="*", default=[TRIGGER],
                    help="arm C hand-offs: touch+0.1 (default), touch+0.2, touch+0.3, com3; "
                    "none = arm A only")  # fmt: skip
    ap.add_argument("--diag", action="store_true", help="arm A: diag_states on every trial")
    a = ap.parse_args()
    out = a.out if a.out.is_absolute() else HERE / a.out
    key = a.key[0] if a.key else None
    if a.mode == "run":
        run_mode(key, a.onnx, a.procs, seeds=tuple(a.seeds), width=a.width, out=out,
                 triggers=tuple(a.triggers), diag=a.diag)  # fmt: skip
    elif a.mode == "sheet":
        sheet_mode(key, a.onnx)
    elif a.mode == "decompose":
        decompose_mode(a.key, out=out)
    else:
        compare_mode(out=out)


if __name__ == "__main__":
    main()
