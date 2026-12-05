"""Part 4 demo candidates (round p4): the landing roll, for the owner to pick from. Everything is
written to data/review/candidates/p4/ (gitignored); only --publish copies the owner's picks
(PICKS) into media/roll/.

The policy: data/training/landroll3_1a75_full/iter_1499.onnx (the full run's selected checkpoint,
data/landroll/step1b_full/selection.json). The sequence is the 1b-R full gate's arm C
(landing_bank.gate_r_width): E3's jump at 1.75 A; at the first far touch the roll policy takes
over until landing_roll.RollExit fires (roll >= 270 deg own frame + head latch + upright 0.5 s)
or the 5 s cap; then Pollen's velstand.onnx stands 1 s at zero and walks 3 s at vx 0.3. Only
trials whose gate row says recovered are filmed; every film run is re-scored
(landing_roll.score(axis="pollen"), landing_gate1a.exit_fields) and must reproduce its gate row.

  D1, D2   the 2 walk-start recoveries at 22.5 cm (walk/, seeds 500-504 x LIP_R), whole stunt:
           D1 / D2 on fixed cameras (wide through the sprint, close from the last stride; C12's),
           D1t / D2t on the tracking camera (C13's). Order: rot_pollen, largest first.
  D3       fresh 22.5 cm recovery with the largest own-frame rotation (rot_pollen)
  D4       fresh 22.5 cm recovery with the cleanest stand: the smallest max trunk tilt from the
           swap to velstand to the trial's end (stand 1 s + walk-on 3 s); ties -> the earlier
           upright start (up_start_s); not D3
  D5       fresh 22.5 cm recovery with the longest walk-on (walk_dx); not D3 / D4
  D6       fresh 20 cm recovery with the largest rot_pollen (the gate sheets' "best" rule)
  D7       side by side from the identical touch state, 22.5 cm fresh: roulade.onnx (left) |
           our roll policy (right, lit). Pool: recovered by ours, not by roulade, not D3-D5;
           roulade fell into the pit inside its own roll window (pit_phase "post"), then our
           largest rot_pollen (refined after viewing the first rule's pick, now D7B)
  D7B      the first D7 rule's pick: roulade in the pit in any phase, then our largest
           rot_pollen (its roulade rolls and stands; velstand's walk-on takes it into the pit)
  D8       landing_roll_chart.png: recovered share of jumped & stayed (fresh seeds 500-509) at
           20 and 22.5 cm, roulade vs ours, the walk-start end-to-end share, the 25 % gate
These pick rules are fixed here before any trial is rendered. Ranking metrics the gate rows do
not hold (D4's tilt) come from the re-run pass (--rerun: every recovered row re-run on the CPU,
checked against its row, cache p4/cache/rerun.jsonl).

  uv run --no-sync python -m experiments.review.review_p4 --rerun [--procs 12]     (CPU)
  (EGL renders, one at a time)
  uv run --no-sync python -m experiments.review.review_p4 [--only D3,D1]
  uv run --no-sync python -m experiments.review.review_p4 --chart | --pick-list | --zip
  (the picks -> media/roll/)
  uv run --no-sync python -m experiments.review.review_p4 --publish
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import zipfile
from pathlib import Path

import common  # noqa: F401  (MUJOCO_GL before mujoco)
from common import compose, theme

import numpy as np

from ..core import chain
from ..core.kit02 import media as m02
from ..core.kit02 import story as st
from ..core.paths import HERE
from ..jump import jump_media as jm
from ..landing import landing_bank as LB
from ..landing import landing_gate1a as G
from ..landing import landing_roll as LR
from ..leap import leap_media as lm
from . import review_candidates as rc

FULL = HERE / "data/landroll/step1b_full"
OUT = HERE / "data/review/candidates/p4"
CACHE = OUT / "cache"
ZIP = HERE / "data/review/rfs-03-duck-sprint-jump-candidates-p4.zip"
ONNX = HERE / "data/training/landroll3_1a75_full/iter_1499.onnx"
OURS, ROU = "s1499", "roulade"
SRC = {  # set: (cache folder, gap, start)
    "w225": (FULL / "fresh", 0.225, "stand"),
    "w20": (FULL / "fresh", 0.20, "stand"),
    "walk": (FULL / "walk", 0.225, "walk"),
}
IDS = ("D1", "D1t", "D2", "D2t", "D3", "D4", "D5", "D6", "D7", "D7B", "D8")
HERO, HT = jm.HERO, jm.HT  # (360, 640), 15 px
TILE = (420, 479)  # D7: two tiles + a 1 px hairline = 959 px wide
SLOW = 0.25
SLOW_LEAD = 0.10  # the 0.25x shot starts this long before take-off
AMPS_TXT = "1.75 A · sim"
PHASE = {"walkback": "walk back", "settle": "settle", "sprint": "sprint", "leap": "leap",
         "post": "roll policy", "stand": "velstand: stand",
         "walkon": "velstand: walk on"}  # fmt: skip
CHECK = ("recovered", "fi", "exit_k", "exit_reason", "fell_in_pit")
CHECK_F = ("rot_pollen", "walk_dx", "up_start_s")


# --- the gate rows ---------------------------------------------------------------------------
def jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.open()] if p.exists() else []


def arm_a(s: str) -> dict:
    d, w, _ = SRC[s]
    return {r["id"]: r for r in jsonl(d / f"e3_{LB._wk(w)}_arm_a.jsonl")}


def arm_c(s: str, name: str = OURS) -> list[dict]:
    d, w, _ = SRC[s]
    return jsonl(d / G._c_name(f"{name}_{LB._wk(w)}", LB.GATE_TRIGGER))


def gate(s: str, name: str = OURS) -> dict:
    d, w, _ = SRC[s]
    return json.loads((d / f"gate1bR_{name}.json").read_text())["widths"][LB._wk(w)]


# --- one trial: build, run, re-score, check against the gate row ----------------------------
@functools.lru_cache
def stand_z() -> float:
    return LR.stand_z()


def build(s: str, a0: dict, onnx: str | None, themed: bool) -> chain.Trial:
    """landing_bank.sheet_r_mode's trial (= gate_r_width's arm C) for arm A row a0."""
    _, w, start = SRC[s]
    t = G.trial(LB.E3, a0["runup"], a0["seed"], w, start=start)
    return dataclasses.replace(
        t, post="roulade", post_w=LR.EXIT_CAP_S, post_walk_onnx=LR.VELSTAND_POLLEN,
        post_onnx=onnx, post_trigger="step", post_k=a0["k_touch"] + LR.TRIG_STEPS["touch"],
        themed=themed,
        post_exit=functools.partial(LR.RollExit, stand_z=stand_z(), hold_s=LR.EXIT_HOLD_S),
    )  # fmt: skip


def rescore(out: dict, t: chain.Trial) -> dict:
    """The gate's scoring of one run (gate_r_width's arm C), plus the max trunk tilt from the swap
    to velstand to the trial's end (D4) and the pit time."""
    a = LR.extract(out["qpos"], chain.scene_for(t))
    s = out["summary"]
    walk = ((LR.DECIM * s["walkon_k0"] - 1, len(out["qpos"]) - 1)
            if s["walkon_k0"] is not None else None)  # fmt: skip
    sp = LR.score(a, a["i_to"], a["fi"], stand_z(), walk, axis="pollen")
    r = dict(sp, **G.exit_fields(s, out["steps"], a["fi"], sp), fi=a["fi"], i_to=a["i_to"],
             fell_in_pit=bool(s["fell_in_pit"]), first_body=a["first"][1],
             post_k0=s["post_k0"], stand_k0=s["stand_k0"], walkon_k0=s["walkon_k0"])  # fmt: skip
    tilt = LR.signed(a["R"])["tilt"]
    r["post_max_tilt"] = (float(tilt[LR.DECIM * s["stand_k0"] - 1 :].max())
                          if s["stand_k0"] is not None else None)  # fmt: skip
    return rc.plain(r)


def mismatch(r: dict, row: dict) -> list[str]:
    bad = [k for k in CHECK if r.get(k) != row.get(k)]
    for k in CHECK_F:
        a, b = r.get(k), row.get(k)
        if (a is None) != (b is None) or (a is not None and abs(a - b) > 1e-6):
            bad.append(k)
    return bad


def a_id(row: dict) -> str:
    return LB._a_id(row)


def rerun_job(job: dict) -> dict:
    s, rid, name = job["set"], job["id"], job["name"]
    row = next(r for r in arm_c(s, name) if r["id"] == rid)
    a0 = arm_a(s)[a_id(row)]
    t = build(s, a0, str(ONNX) if name == OURS else None, themed=False)
    r = rescore(chain.run(t), t)
    return dict(set=s, name=name, id=rid, seed=a0["seed"], runup=a0["runup"],
                mismatch=mismatch(r, row), **r)  # fmt: skip


def rerun(procs: int) -> list[dict]:
    p = CACHE / "rerun.jsonl"
    if p.exists():
        return jsonl(p)
    jobs = [dict(set=s, id=r["id"], name=OURS) for s in SRC for r in arm_c(s) if r["recovered"]]
    rows = rc.pool_map(rerun_job, jobs, procs)
    CACHE.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    bad = [(r["id"], r["mismatch"]) for r in rows if r["mismatch"]]
    print(f"rerun: {len(rows)} recovered rows re-run, mismatches {bad or 'none'}", flush=True)
    return rows


# --- the picks (fixed rules, module docstring) -----------------------------------------------
def picks() -> dict:
    """{cid: (set, arm C id)} from the re-run rows (which must all reproduce their gate rows)."""
    rows = jsonl(CACHE / "rerun.jsonl")
    if not rows:
        raise SystemExit("run --rerun first")
    assert not any(r["mismatch"] for r in rows), "a recovered row did not reproduce"
    by = {s: [r for r in rows if r["set"] == s] for s in SRC}
    out = {}
    walk = sorted(by["walk"], key=lambda r: -r["rot_pollen"])
    assert len(walk) == 2, len(walk)
    for i, r in enumerate(walk):
        out[f"D{i + 1}"] = out[f"D{i + 1}t"] = ("walk", r["id"])
    f = by["w225"]
    d3 = max(f, key=lambda r: r["rot_pollen"])
    d4 = min((r for r in f if r["id"] != d3["id"]),
             key=lambda r: (r["post_max_tilt"], r["up_start_s"]))  # fmt: skip
    d5 = max((r for r in f if r["id"] not in (d3["id"], d4["id"])), key=lambda r: r["walk_dx"])
    out.update(D3=("w225", d3["id"]), D4=("w225", d4["id"]), D5=("w225", d5["id"]))
    out["D6"] = ("w20", max(by["w20"], key=lambda r: r["rot_pollen"])["id"])
    rou = {r["id"]: r for r in arm_c("w225", ROU)}
    taken = {d3["id"], d4["id"], d5["id"]}
    pool = [r for r in f if r["id"] not in taken and not rou[r["id"]]["recovered"]]
    # D7 (refined after viewing the first pick, see D7B): roulade fell into the pit while it was
    # still in control (pit_phase "post"), so the failure is the roll's, not velstand's
    d7 = max((r for r in pool if rou[r["id"]].get("pit_phase") == "post"),
             key=lambda r: r["rot_pollen"])  # fmt: skip
    out["D7"] = ("w225", d7["id"])
    # D7B: the first D7 rule's pick (roulade in the pit in any phase, then our largest rotation)
    d7b = min((r for r in pool if r["id"] != d7["id"]),
              key=lambda r: (not rou[r["id"]]["fell_in_pit"], -r["rot_pollen"]))  # fmt: skip
    out["D7B"] = ("w225", d7b["id"])
    return out


def pick_counts() -> dict:
    rows = jsonl(CACHE / "rerun.jsonl")
    f = [r for r in rows if r["set"] == "w225"]
    rou = {r["id"]: r for r in arm_c("w225", ROU)}
    pool = [r for r in f if not rou[r["id"]]["recovered"]]
    return dict(w225=len(f), w20=sum(r["set"] == "w20" for r in rows),
                walk=sum(r["set"] == "walk" for r in rows), d7_ours_not_roulade=len(pool),
                d7_roulade_pit=sum(rou[r["id"]]["fell_in_pit"] for r in pool),
                d7_roulade_pit_post=sum(rou[r["id"]].get("pit_phase") == "post"
                                        for r in pool))  # fmt: skip


# --- the film run ------------------------------------------------------------------------------
def film_trial(s: str, rid: str, name: str = OURS) -> dict:
    """The themed run of one gate row, re-scored; it must reproduce the row. Returns jump_media's
    trial dict shape (film, steps, scene, summary) plus the score and the film times."""
    row = next(r for r in arm_c(s, name) if r["id"] == rid)
    a0 = arm_a(s)[a_id(row)]
    t = build(s, a0, str(ONNX) if name == OURS else None, themed=True)
    out = chain.run(t)
    sc = rescore(out, t)
    bad = mismatch(sc, row)
    assert not bad, (s, rid, name, bad)
    o = dict(out, film=m02.Film(out.pop("model"), out.pop("qpos")), key="e3", seed=a0["seed"],
             runup=a0["runup"], w=SRC[s][1], start=SRC[s][2], set=s, id=rid, name=name, sc=sc,
             a0=a0, row=row)  # fmt: skip
    dt = LR.SIM_DT
    o["t_sprint"] = lm.t_first(o, lambda x: x["phase"] == "sprint", 0.0)
    o["t_sw"] = lm.t_first(o, lambda x: x["phase"] in ("leap", "post"), o["t_sprint"])
    o["t_to"], o["t_touch"] = sc["i_to"] * dt, sc["fi"] * dt
    o["t_post"] = lm.t_first(o, lambda x: x["phase"] == "post")
    o["t_stand"] = lm.t_first(o, lambda x: x["phase"] == "stand")
    o["t_walk"] = lm.t_first(o, lambda x: x["phase"] == "walkon")
    o["t_settle"] = lm.t_first(o, lambda x: x["phase"] != "walkback", 0.0)
    o["t_end"] = lm.t_last(o)
    print(f"  {name} {rid}: recovered {sc['recovered']} rot {sc['rot_pollen']:.0f} exit "
          f"{sc['exit_reason']} {sc['exit_s']} s, upright +{sc['up_start_s']} s, walk "
          f"{sc['walk_dx']} m; reproduces its gate row", flush=True)  # fmt: skip
    return o


def cam_pair(os_: list[dict], t0: float, t1: float, size, x0: float, x1: float,
             z: float = jm.CAM_Z) -> dict:  # fmt: skip
    """One fixed side camera for several trials (jump_media.fixed_cam over their union)."""
    lo, hi, ys = x0, x1, []
    for o in os_:
        g = jm.gpos(o)[max(int(t0 / LR.SIM_DT), 0) : int(np.ceil(t1 / LR.SIM_DT)) + 1]
        lo, hi = min(lo, float(g[..., 0].min())), max(hi, float(g[..., 0].max()))
        ys.append(float(g[..., 1].mean()))
    for pad in np.arange(0.25, 2.5, 0.05):
        cam = lm.view_cam(lo - pad, hi + pad, z, size)
        cam["lookat"] = (cam["lookat"][0], float(np.mean(ys)), z)
        if all(jm.fits(o, cam, t0, t1, size) for o in os_):
            return cam
    raise SystemExit(f"no fixed camera holds the ducks in [{t0:.2f}, {t1:.2f}] s")


def t_slow_end(o: dict) -> float:
    """The 0.25x shot ends at the swap to velstand (the end of the roll)."""
    return o["t_stand"] if o["t_stand"] is not None else o["t_end"]


def shots(o: dict, track: bool, size=HERO) -> list:
    """C12 / C13's cuts: (walk back sped up,) settle and sprint real time, take-off - SLOW_LEAD to
    the swap to velstand at 0.25x, then real time to the end (stand 1 s, walk on 3 s)."""
    sc = o["scene"]
    walk = o["start"] == "walk"
    t0 = 0.0 if walk else o["t_sprint"]
    if track:
        wide = close = jm.track_cam(o, t0, o["t_end"], size)
    else:
        wide = jm.fixed_cam(o, t0, o["t_sw"], size, sc["edge_x"] - o["runup"] - 0.1,
                            sc["edge_x"] + 0.1)  # fmt: skip
        close = jm.fixed_cam(o, o["t_sw"], o["t_end"], size, sc["edge_x"] - 0.3,
                             sc["far_x"] + 0.3)  # fmt: skip
    s0, s1 = max(o["t_to"] - SLOW_LEAD, o["t_sw"]), t_slow_end(o)
    tail = [(o["t_sw"], s0, 1.0, close), (s0, s1, SLOW, close), (s1, o["t_end"], 1.0, close)]
    if not walk:
        return [(t0, o["t_sw"], 1.0, wide)] + tail

    def plan(sp: float) -> list:
        return [(0.0, o["t_settle"], sp, wide), (o["t_settle"], o["t_sw"], 1.0, wide)] + tail

    sp = next((w for w in (lm.WALK_SPEED, 3.0, 4.0) if lm.seconds_of(plan(w)) <= 22.0), 4.0)
    o["_walk_speed"] = sp
    return plan(sp)


# --- labels ------------------------------------------------------------------------------------
def head_txt(o: dict) -> str:
    r = "walk to R" if o["start"] == "walk" else "R"
    return f"{AMPS_TXT} · gap {o['w'] * 100:g} cm · {r} {o['runup']:g} m · seed {o['seed']}"


PIT_IN = {"post": "in roulade.onnx's window", "stand": "in velstand's stand",
          "walkon": "in velstand's walk-on"}  # fmt: skip


def result_txt(o: dict) -> tuple[str, str, str]:
    """(line 1, line 2, colour) of the measured result."""
    sc = o["sc"]
    roll = f"roll {sc['rot_pollen']:.0f}°"
    if sc["recovered"]:
        return (f"recovered · {roll}", f"upright at touch +{sc['up_start_s']:.2f} s · walk-on "
                f"{sc['walk_dx']:.2f} m", theme.ACCENT)  # fmt: skip
    if sc["fell_in_pit"]:
        where = PIT_IN.get(sc.get("pit_phase"), "")
        when = f"hand-off +{sc['pit_s']:.2f} s" if sc.get("pit_s") is not None else ""
        return f"fell into the pit · {roll}", f"{when} {where}".strip(), theme.BAD
    up = "was upright" if sc["upright_any"] else "never upright"
    return f"not recovered · {roll}", up, theme.BAD


def live_txt(o: dict, t: float, sp: float) -> str:
    s = lm.step_at(o, t)
    ph = PHASE[s["phase"]]
    if s["phase"] == "post" and o["name"] == ROU:
        ph = "roulade.onnx"
    slow = "" if sp == 1.0 else f" · {sp:g}x"
    return f"{ph}{slow}  vx {s['vx']:+.2f} m/s  tilt {s['tilt']:3.0f}°"


def labeller(o: dict, note: str):
    r1, r2, col = result_txt(o)

    def text(f, t, sp):
        f = compose.label(f, head_txt(o), pos="tl", size=HT, caps=True, color=theme.MUTED,
                          margin=12)  # fmt: skip
        y = 12 + HT * 2
        f = compose.label(f, live_txt(o, t, sp), pos=(12, y), size=HT + 1, mono=True)
        if t >= o["t_touch"]:
            f = compose.label(f, f"touch {t - o['t_touch']:+.2f} s", pos=(12, y + HT * 2),
                              size=HT + 1, mono=True, color=theme.MUTED)  # fmt: skip
        yb = HERO[0] - 26 - HT  # above the attribution line (kit02 media.attribute)
        # over the light platform: backed, else unreadable (jump_media.hero's rule)
        f = compose.label(f, note, pos=(12, yb), size=HT, color=theme.MUTED, backing=True)
        for k, line in enumerate((r2, r1)):
            f = compose.label(f, line, pos=(12, yb - HT * 2 * (k + 1)), size=HT, caps=True,
                              color=col, backing=True)  # fmt: skip
        return f

    return text


# --- the films ---------------------------------------------------------------------------------
def write(cid: str, o: dict, segs: list, note: str) -> Path:
    print(f"{cid}: {o['id']} {lm.seconds_of(segs):.1f} s of film", flush=True)
    text = labeller(o, note)
    return st.write_gif(OUT / f"{cid}.gif", lambda: jm.seg_frames(o, segs, HERO, text),
                        width=HERO[1], gif_fps=12)  # fmt: skip


def params(o: dict, onnx: str) -> dict:
    return dict(current_A=1.75, gap_m=o["w"], start=o["start"], runup_m=o["runup"],
                seed=o["seed"], leap_onnx=LB.E3, roll_onnx=onnx,
                stand_walk_onnx=rc.rel(LR.VELSTAND_POLLEN), hand_off="first far touch",
                exit_rule=f"roll >= 270 own frame + head latch + upright {LR.EXIT_HOLD_S} s, cap "
                f"{LR.EXIT_CAP_S} s", gate_row=f"{rc.rel(SRC[o['set']][0])} {o['id']}")  # fmt: skip


def outcome(o: dict) -> dict:
    sc = o["sc"]
    keep = ("recovered", "rot_pollen", "t_roll_s", "latch_pollen", "upright", "up_start_s",
            "walkon", "walk_dx", "walk_max_tilt", "post_max_tilt", "exit_reason", "exit_s",
            "exit_s_touch", "fell_in_pit", "pit_phase", "pit_s", "first_body")  # fmt: skip
    return dict({k: sc.get(k) for k in keep},
                measure="chain.run (themed, as trained) re-scored by landing_roll.score(axis="
                "'pollen') + landing_gate1a.exit_fields; reproduces the gate row (" +
                ", ".join(CHECK + CHECK_F) + ")")  # fmt: skip


def record(cid: str, prm: dict, oc: dict, caption: str, notes: str, n: int = 10) -> dict:
    p = OUT / (f"{cid}.gif" if cid != "D8" else "landing_roll_chart.png")
    e = dict(id=cid, file=rc.rel(p), params=rc.plain(prm), outcome=rc.plain(oc), caption=caption,
             notes=notes, size_kB=round(p.stat().st_size / 1024, 1))  # fmt: skip
    if p.suffix == ".gif":
        e["sheet"] = rc.rel(rc.sheet(cid, p, caption, n=n))
        e["gif"] = rc.gif_info(p)
    mf = OUT / "manifest.json"
    man = [x for x in (json.loads(mf.read_text()) if mf.exists() else []) if x["id"] != cid]
    man = sorted(man + [e], key=lambda x: IDS.index(x["id"]))
    mf.write_text(json.dumps(man, indent=1, ensure_ascii=False))
    print(f"{cid}: {e['file']} {e['size_kB']:.0f} kB | {caption}", flush=True)
    return e


def nums(sc: dict) -> str:
    return (f"own-frame roll {sc['rot_pollen']:.0f}°, upright {sc['up_start_s']:.2f} s after the "
            f"touch, walk-on {sc['walk_dx']:.2f} m in 3 s")  # fmt: skip


def film(cid: str, pk: dict) -> None:
    s, rid = pk[cid]
    o = film_trial(s, rid)
    sc = o["sc"]
    track = cid.endswith("t")
    cnt = pick_counts()
    g = gate(s)
    if s == "walk":
        rank = "1st" if cid.startswith("D1") else "2nd"
        note = f"one of {g['recovered']} recoveries in {g['n']} walk-start trials"
        what = (f"the whole stunt from the walk-back start: walks back to {o['runup']:g} m, "
                f"sprints, jumps {o['w'] * 100:g} cm, rolls, stands and walks on")  # fmt: skip
        why = (f"{rank} of the {g['recovered']} walk-start recoveries by rotation "
               f"({g['n']} walk-start trials, seeds 500-504 x 13 run-ups, {g['stayed']} jumped "
               "and stayed)")  # fmt: skip
    else:
        rule = {"D3": "the largest own-frame rotation", "D4": "the cleanest stand (the least "
                f"max tilt after the swap to velstand, {sc['post_max_tilt']:.1f}°)",
                "D5": "the longest walk-on",
                "D6": "the largest own-frame rotation"}[cid]  # fmt: skip
        note = (f"{rule.split(' (')[0]} of {g['recovered']} recoveries in {g['stayed']} "
                f"jumped & stayed")  # fmt: skip
        what = (f"stand start, {o['w'] * 100:g} cm fresh-seed recovery: sprint, jump, roll, "
                "stand, walk on")  # fmt: skip
        why = (f"{rule} of the {g['recovered']} recoveries in {g['stayed']} jumped and stayed "
               "(fresh seeds 500-509 x 13 run-ups)")  # fmt: skip
    segs = shots(o, track)
    p = write(cid, o, segs, note)
    print(f"  {p.name}: {p.stat().st_size / 1e6:.2f} MB", flush=True)
    cam = ("tracking camera (C13's jump_media.track_cam) for the whole film" if track else
           "fixed cameras (C12's jump_media.fixed_cam): wide through the sprint, close from the "
           "last stride")  # fmt: skip
    walk = f" Walk back at {o['_walk_speed']:g}x." if "_walk_speed" in o else ""
    cap = f"{AMPS_TXT}, {what}; {nums(sc)}; {why}."
    notes = (f"{cam}; take-off - {SLOW_LEAD:g} s to the swap to velstand at 0.25x (rule exit "
             f"{sc['exit_s']:.2f} s after the hand-off), then real time through the stand and "
             f"walk-on.{walk} Whole duck in frame on every physics step shown (jump_media.fits). "
             f"First far touch: {sc['first_body']}. Pick counts: {json.dumps(cnt)}.")  # fmt: skip
    record(cid, params(o, rc.rel(ONNX)), outcome(o), cap, notes, n=15)


# --- D7: roulade | ours from the identical touch state -------------------------------------------
def pair_text(o: dict, f: np.ndarray, t: float, sp: float, lit: bool) -> np.ndarray:
    pol = "our roll policy (it 1499)" if lit else "Pollen's roulade.onnx (no landing training)"
    f = compose.label(f, head_txt(o), pos=(14, 10), size=HT - 2, caps=True, color=theme.MUTED)
    f = compose.label(f, pol, pos=(14, 10 + HT * 2), size=HT + 1, color=theme.FG)
    f = compose.label(f, live_txt(o, t, sp), pos=(14, 10 + HT * 4), size=HT, mono=True)
    if t >= o["t_touch"]:
        f = compose.label(f, f"touch {t - o['t_touch']:+.2f} s", pos=(14, 10 + HT * 6), size=HT,
                          mono=True, color=theme.MUTED)  # fmt: skip
    r1, r2, col = result_txt(o)
    yb = TILE[0] - 28 - HT  # above the attribution line
    f = compose.label(f, r2, pos=(14, yb), size=HT, caps=True, color=col, backing=True)
    return compose.label(f, r1, pos=(14, yb - HT * 2), size=HT, caps=True, color=col,
                         backing=True)  # fmt: skip


def yaw_at(o: dict, phase: str) -> float | None:
    """The trunk heading (deg from the jump direction +x) at the first step of a phase."""
    s = next((x for x in o["steps"] if x["phase"] == phase), None)
    return None if s is None else float(s["yaw"])


def d7(pk: dict, cid: str = "D7") -> None:
    s, rid = pk[cid]
    ours, rou = film_trial(s, rid), film_trial(s, rid, ROU)
    k0 = ours["sc"]["post_k0"]
    assert rou["sc"]["post_k0"] == k0 and rou["sc"]["fi"] == ours["sc"]["fi"]
    n = LR.DECIM * k0  # every physics state before the hand-off's control step
    qa, qb = ours["film"].qpos, rou["film"].qpos
    diff = float(np.abs(np.asarray(qa[:n]) - np.asarray(qb[:n])).max())
    assert diff == 0.0, diff
    sc = ours["scene"]
    t_end = max(ours["t_end"], rou["t_end"])
    wide = cam_pair([ours, rou], ours["t_sprint"], ours["t_sw"], TILE,
                    sc["edge_x"] - ours["runup"] - 0.1, sc["edge_x"] + 0.1)  # fmt: skip
    close = cam_pair([ours, rou], ours["t_sw"], t_end, TILE, sc["edge_x"] - 0.4,
                     sc["far_x"] + 0.4, z=0.0)  # fmt: skip
    s0, s1 = max(ours["t_to"] - SLOW_LEAD, ours["t_sw"]), t_slow_end(ours)
    segs = [(ours["t_sprint"], ours["t_sw"], 1.0, wide), (ours["t_sw"], s0, 1.0, close),
            (s0, s1, SLOW, close), (s1, t_end, 1.0, close)]  # fmt: skip

    def gen():
        for t0, t1, sp, cam in segs:
            gens = [jm.frames(o, t0, t1, TILE, cam, sp, attrib=False) for o in (rou, ours)]
            for j, cells in enumerate(zip(*gens, strict=True)):
                t = t0 + j * sp / st.FPS
                both = zip((rou, ours), cells, strict=True)
                cells = [pair_text(o, c, t, sp, k == 1) for k, (o, c) in enumerate(both)]
                g = compose.grid([[c] for c in cells], cols=2, highlight=1)[0]
                yield m02.attribute(g)

    print(f"{cid}: {rid} {lm.seconds_of(segs):.1f} s of film", flush=True)
    p = st.write_gif(OUT / f"{cid}.gif", gen, width=2 * TILE[1] + 1, gif_fps=12)
    print(f"  {p.name}: {p.stat().st_size / 1e6:.2f} MB", flush=True)
    a, b = ours["sc"], rou["sc"]
    r1, r2, _ = result_txt(rou)
    yw = yaw_at(rou, "walkon")
    why = ""
    if b.get("pit_phase") == "walkon" and yw is not None:
        why = (f" (roulade's exit rule fired: {b['exit_reason']}, roll + head latch + upright "
               f"0.5 s; it faced {yw:.0f}° from the jump direction at the walk-on start and fell "
               "in during velstand's walk-on)")  # fmt: skip
    cap = (f"{AMPS_TXT}, the same {ours['w'] * 100:g} cm landing from the identical touch state: "
           f"Pollen's roulade.onnx (left) {r1}, {r2}{why}; our roll policy (right) recovers: "
           f"{nums(a)}.")  # fmt: skip
    cnt = pick_counts()
    notes = (f"Identical up to the hand-off: qpos max abs difference {diff} over the "
             f"{n} physics states before it (same first far touch, hand-off control step {k0}). "
             f"Both re-runs reproduce their gate rows (fresh/{ROU}_w225 and {OURS}_w225). Pool: "
             f"{cnt['d7_ours_not_roulade']} trials ours recovered and roulade did not, "
             f"{cnt['d7_roulade_pit']} of them roulade fell into the pit, "
             f"{cnt['d7_roulade_pit_post']} of those in roulade's own window; D3-D5 excluded. "
             f"{RULE7[cid]} Both "
             "tiles on one clock: real time through the sprint, take-off - 0.1 s to our swap to "
             "velstand at 0.25x, then real time to the longer trial's end (the shorter holds its "
             "last frame); one fixed camera pair down to the pit floor, whole ducks in frame "
             "(jump_media.fits).")  # fmt: skip
    oc = dict(ours=outcome(ours), roulade=outcome(rou), qpos_diff_before_handoff=diff,
              roulade_yaw_at_walkon_deg=yw)  # fmt: skip
    prm = params(ours, rc.rel(ONNX))
    prm["left_roll_onnx"] = "roulade.onnx (chain.ROULADE_ONNX)"
    record(cid, prm, oc, cap, notes)


RULE7 = {
    "D7": "Rule (refined after viewing D7B): roulade fell into the pit inside its own roll window "
    "(pit_phase post), then our largest rotation.",
    "D7B": "Rule (D7's first rule): roulade fell into the pit in any phase, then our largest "
    "rotation; kept because its roulade failure is velstand's walk-on, not the roll.",
}


# --- D8: the chart -------------------------------------------------------------------------------
def chart() -> Path:
    import matplotlib.pyplot as plt

    theme.apply_mpl()
    xs = [20.0, 22.5]
    ws = ("w20", "w225")
    g = {n: [gate(w, n) for w in ws] for n in (OURS, ROU)}
    share = {n: [100 * x["recovered"] / x["stayed"] for x in g[n]] for n in g}
    wk = gate("walk")
    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=100)
    ax.axhline(25, color=theme.MUTED, lw=1.5, ls=(0, (4, 3)))
    ax.annotate("full gate 25 % (fixed for 22.5 cm)", (xs[0], 25), xytext=(0, 6),
                textcoords="offset points", color=theme.MUTED, fontsize=12,
                fontfamily=theme.MONO_FAMILY)  # fmt: skip
    for n, col, lab in ((ROU, theme.FG, "Pollen's roulade.onnx"),
                        (OURS, theme.ACCENT, "our roll policy (it 1499)")):  # fmt: skip
        ax.plot(xs, share[n], color=col, lw=2.5, marker="o", ms=8)
        theme.end_label(ax, xs[-1], share[n][-1], lab, col, dx=16)
        for x, y, r in zip(xs, share[n], g[n], strict=True):
            ax.annotate(f"{r['recovered']}/{r['stayed']}", (x, y), xytext=(0, 10),
                        textcoords="offset points", ha="center", color=col, fontsize=12,
                        fontfamily=theme.MONO_FAMILY)  # fmt: skip
    yw = 100 * wk["rate_all"]
    ax.plot([xs[-1]], [yw], marker="s", ms=8, color=theme.MUTED, ls="none")
    theme.end_label(ax, xs[-1], yw, f"walk-back start, end to end: {wk['recovered']} of "
                    f"{wk['n']} trials", theme.MUTED, dx=16)  # fmt: skip
    theme.style_axes(ax)
    ax.set_xticks(xs, [f"{x:g} cm" for x in xs])
    ax.set_xlabel("gap")
    ax.set_ylabel("recovered (%)")
    ax.set_ylim(0, 80)
    ax.set_xlim(19.2, 23.3)
    i = ws.index("w225")
    ax.set_title(f"At 22.5 cm our roll recovers {share[OURS][i]:.0f} % of the landings, "
                 f"roulade.onnx {share[ROU][i]:.0f} %", loc="left")  # fmt: skip
    fig.text(0.01, 0.015, f"{AMPS_TXT} · E3 jump, CPU chain · recovered = 270° own-frame roll + "
             "upright 1 s + 0.3 m walk-on · share of jumped & stayed, stand start, fresh seeds "
             f"500-509 x 13 run-ups · walk-back start: seeds 500-504, share of all {wk['n']} "
             "trials",
             color=theme.MUTED, fontsize=10.5)  # fmt: skip
    fig.subplots_adjust(right=0.66, bottom=0.14)
    p = OUT / "landing_roll_chart.png"
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, facecolor=theme.BG)
    plt.close(fig)
    cap = (f"Recovered share of jumped & stayed, fresh seeds 500-509: ours "
           f"{g[OURS][0]['recovered']}"
           f"/{g[OURS][0]['stayed']} at 20 cm and {g[OURS][1]['recovered']}/{g[OURS][1]['stayed']}"
           f" at 22.5 cm; roulade.onnx {g[ROU][0]['recovered']}/{g[ROU][0]['stayed']} and "
           f"{g[ROU][1]['recovered']}/{g[ROU][1]['stayed']}; walk-back start end to end "
           f"{wk['recovered']}/{wk['n']}; 25 % gate line.")  # fmt: skip
    record("D8", dict(sources=[rc.rel(SRC[w][0] / f"gate1bR_{n}.json") for w in ("w225", "walk")
                               for n in (OURS, ROU)]),
           dict(ours=[x["recovered"] for x in g[OURS]], roulade=[x["recovered"] for x in g[ROU]],
                stayed=[x["stayed"] for x in g[OURS]], walk=[wk["recovered"], wk["n"]]),
           cap, "Counts read from the full gate's JSON files (no new trials).")  # fmt: skip
    return p


# --- the pick list and the zip ------------------------------------------------------------
def pick_list() -> Path:
    man = json.loads((OUT / "manifest.json").read_text())
    out = ["# Part 4 demo candidates (round p4): pick list", "",
           "Built by `review_p4.py`. Policy: `data/training/landroll3_1a75_full/iter_1499.onnx`; "
           "the E3 jump at 1.75 A (sim), the roll policy from the first far touch to the exit rule "
           "(270° own-frame roll + head latch + upright 0.5 s, cap 5 s), then Pollen's velstand "
           "stands 1 s and walks 3 s. Every film is a recovered gate row, re-run and checked to "
           "reproduce it. Every number is measured by that run or read from the gate files.", "",
           "Pick rules (fixed in the script before rendering): D1/D2 = the 2 walk-start "
           "recoveries, larger rotation first; D3 = largest own-frame rotation; D4 = cleanest "
           "stand (least max trunk tilt from the swap to velstand to the end; ties: earlier "
           "upright); D5 = longest walk-on; D6 = 20 cm, largest rotation. D7 / D7B: recovered by "
           "ours, not by roulade, D3-D5 excluded. The first D7 rule (roulade in the pit in any "
           "phase, then our largest rotation) picked a trial whose roulade rolls and stands (its "
           "exit rule fires) and falls in during velstand's walk-on; after viewing it, D7 was "
           "refined to roulade falling in inside its own roll window (then our largest "
           "rotation), and the first pick is kept as D7B.", "",
           "Note: D1 and D2 (walk-start seeds 502 and 503) look alike: both hand off at control "
           "step 549 and are upright 1.49 s after the touch (rotation 312° vs 306°, walk-on "
           "0.38 vs 0.32 m). Pick one of them.", "",
           "| ID | file | kB | shows |", "|---|---|---|---|"]  # fmt: skip
    for e in man:
        out.append(f"| {e['id']} | {Path(e['file']).name} | {e['size_kB']:.0f} | {e['caption']} |")
    p = OUT / "PICK_LIST.md"
    p.write_text("\n".join(out) + "\n")
    print(f"pick list: {rc.rel(p)}", flush=True)
    return p


def make_zip() -> Path:
    root = ZIP.stem
    files = sorted(OUT.glob("*.gif")) + sorted(OUT.glob("*.png")) + [
        OUT / "manifest.json", OUT / "PICK_LIST.md"]  # fmt: skip
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f"{root}/{f.name}")
    mb = ZIP.stat().st_size / 1e6
    print(f"zip: {rc.rel(ZIP)} {mb:.2f} MB, {len(files)} files", flush=True)
    assert mb < 30, mb
    return ZIP


# the owner's picks (2026-12-05) -> the README's media
PICKS = {
    "D1.gif": "media/roll/walkback_roll_22cm.gif",
    "D1t.gif": "media/roll/walkback_roll_22cm_tracked.gif",
    "landing_roll_chart.png": "media/roll/landing_roll_chart.png",
}


def publish() -> None:
    """Copy the picked files (render them first) to their README paths."""
    import shutil

    for name, dst in PICKS.items():
        src = OUT / name
        if not src.exists():
            raise SystemExit(f"{name}: {rc.rel(src)} missing; render it first")
        (HERE / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, HERE / dst)
        print(f"{name} -> {dst} ({src.stat().st_size // 1024} kB)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--rerun", action="store_true", help="CPU: re-run every recovered row")
    ap.add_argument("--only", help="comma list of IDs (default: all), e.g. D3,D1")
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--picks", action="store_true", help="print the picks")
    ap.add_argument("--chart", action="store_true")
    ap.add_argument("--pick-list", action="store_true")
    ap.add_argument("--zip", action="store_true")
    ap.add_argument("--publish", action="store_true", help="copy the picks (PICKS) into media/")
    a = ap.parse_args()
    if a.publish:
        publish()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    if a.rerun:
        rerun(min(a.procs, 12))
        return
    if a.chart:
        chart()
        return
    if a.pick_list:
        pick_list()
        return
    if a.zip:
        make_zip()
        return
    pk = picks()
    print(json.dumps(pk), flush=True)
    if a.picks:
        return
    for cid in a.only.split(",") if a.only else IDS:
        if cid in ("D7", "D7B"):
            d7(pk, cid)
        elif cid == "D8":
            chart()
        else:
            film(cid, pk)
    pick_list()


if __name__ == "__main__":
    main()
