"""Candidate GIFs for 03's three README shots, for the owner to pick one per shot. Everything is
written to data/review/candidates/ (gitignored); media/ is only read (the copies).

  A  part 2, the leap with the run-back (leap_media.hero: start "walk", the walk back sped up,
     the settle and the sprint in real time, the leap at 0.25x)
       A1, A2  copies of media/leap/hero.gif, hero_1a0.gif (their seeds were not stored: the
               seed is re-derived by leap_media.pick_stunt's rule and the GIF re-rendered from
               it to check it is the same film)
       A3  1.75 A, leap_any_1a75, 20 cm, R 1.2 m
       A4  1.0 A upright, leap_upright_1a0, 12.5 cm, the feasibility table's best run-up
       A5  1.75 A, leap_any_1a75, the planner's widest jumped width and its run-up
     seed rule (A3-A5): SEEDS_A in order, the first trial that crossed and stayed (chain.py's
     crossed / stayed, leap_media.good)
  B  the standing head-throw jump (jump0_media's trial = jump_ceiling.gap_trial's body, toe 0,
     true slow motion)
       B1  copy of media/jump0/standing_leap_1a75.gif
       B2  head free (lit) | head locked, 1.75 A, 20 cm (jump0_media's c175 pair), no card
       B3  head swinging (lit) | the same legs, head held at stance (the headstill ablation),
           1.75 A, 20 cm
       B4  the program searched on the backlash robot (data/research/standbl), 1.75 A, 15 cm,
           backlash bench, reference setting (leap_research._standgap_bl with at=False)
       B5  the head swing close up, from the crouch to the first touch at 0.25x, neck_pitch and
           head_pitch read out live (the B2 head-free trial)
  C  part 3, the full jump (jump_media: E3 1.75 A it 1500, E4 2.5 A demo it 700)
       C1, C2  copies of media/jump/hero.gif, hero_1a75.gif
       C3  E4 25 cm, landing_rank.json's best foot-first stand-start trial (hero style)
       C4  E4 25 cm, start "walk": run-up targets LIP_R x seeds C_SEEDS; the stayed trial
           (classify 'j') with the least max trunk tilt over [touch, touch + 2 s]
           (landing_rank.landing); the whole sequence: walk back sped up, settle and sprint in
           real time, take-off to touch at 0.25x, then real time to touch + 2 s
       C5  the same at 1.75 A (E3)
       C6  E4 30 cm, landing_rank.json's winner (hero style)
       C7  C4's trial on jump_media's tracking camera
Per candidate: <ID>.gif, <ID>_sheet.png (frames across the GIF, each with its film time), and
an entry in manifest.json (merged: --only rewrites only its own entries). The trial sweeps are
kept in cache/*.jsonl. Every number drawn or written is measured by the filmed trial, or read
from the data file the entry names.

  uv run --no-sync python -m experiments.review.review_candidates [--only A3,B2,...] [--procs 12]
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import shutil
import textwrap
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import common  # noqa: F401  (MUJOCO_GL before mujoco)
from common import compose, theme, video

import numpy as np
import pandas as pd
from ducks import microduck as md

from ..core import chain
from ..core.kit02 import story as st
from ..core.paths import HERE
from ..jump import jump0_media as jm0
from ..jump import jump_ceiling as jc
from ..jump import jump_media as jm
from ..jump import landing_rank as LR
from ..leap import feasibility as fz
from ..leap import leap_media as lm
from ..leap import leap_research as L

OUT = HERE / "data/review/candidates"
CACHE = OUT / "cache"
MANIFEST = OUT / "manifest.json"
ALL = ("A1", "A2", "A3", "A4", "A5", "B1", "B2", "B3", "B4", "B5", "C1", "C2", "C3", "C4", "C5",
       "C6", "C7")  # fmt: skip
SHOT = {"A": "A: part 2, the leap with the run-back", "B": "B: the standing head-throw jump",
        "C": "C: part 3, the full jump"}  # fmt: skip
COPIES = {"A1": "media/leap/hero.gif", "A2": "media/leap/hero_1a0.gif",
          "B1": "media/jump0/standing_leap_1a75.gif", "C1": "media/jump/hero.gif",
          "C2": "media/jump/hero_1a75.gif"}  # fmt: skip
SEEDS_A = tuple(range(24))  # the A seed search's cap: seeds tried in order
A_RUNS = {  # id: (run, width or None = the planner's widest, run-up or None = see A_RUNUP)
    "A3": ("leap_any_1a75", 0.20, 1.2),
    "A4": ("leap_upright_1a0", 0.125, None),  # the table's best run-up
    "A5": ("leap_any_1a75", None, None),  # the planner's widest jumped width and its run-up
}
C_SEEDS = tuple(range(315, 320))
C_WIDTH = 0.25
SLOW_LEAD, SLOW_TAIL = 0.10, 0.10  # C4/C5/C7: the 0.25x shot starts / ends this far around
# take-off / touch (s of sim): the push and the first contact are on screen in slow motion
B_SIZE = (480, 640)  # B5's close-up
B_TEXT = 15  # >= 1/40 of the 480 + 1 + B_BAND px frame
B_BAND = 12 + B_TEXT * 6 + 12  # the readout band above B5's footage
NECK, HEAD = "neck_pitch", "head_pitch"


# --- small helpers ---------------------------------------------------------------------------
@contextmanager
def patched(obj, **kw):
    old = {k: getattr(obj, k) for k in kw}
    for k, v in kw.items():
        setattr(obj, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(obj, k, v)


def plain(v):
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return None if not math.isfinite(float(v)) else float(v)
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    if isinstance(v, dict):
        return {k: plain(x) for k, x in v.items()}
    return v


def rel(p: Path | str) -> str:
    p = Path(p)
    return str(p.relative_to(HERE)) if p.is_relative_to(HERE) else str(p)


def r3(x, scale: float = 1.0):
    return None if x is None or not math.isfinite(x) else round(float(x) * scale, 4)


def write_jsonl(name: str, rows: list[dict]) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / name
    p.write_text("".join(json.dumps(plain(r)) + "\n" for r in rows))
    return p


def pool_map(fn, jobs: list, procs: int) -> list:
    with mp.get_context("spawn").Pool(min(procs, len(jobs)), maxtasksperchild=8) as pool:
        return pool.map(fn, jobs, chunksize=1)


# --- chain trials (A and C), measured --------------------------------------------------------
ROW_KEYS = ("crossed", "stayed", "at_rest", "fell_in_pit", "switched", "runup_actual", "walk_s",
            "jq_takeoff", "jq_takeoff_top", "jq_up", "jq_vz_to", "jq_rise", "jq_flight_s",
            "jq_first", "jq_stayed", "fell_in_gap")  # fmt: skip


def measured(t: chain.Trial, out: dict, **extra) -> dict:
    """One probe + record trial's row: chain's summary, leap_research.classify and
    landing_rank.landing (first far touch body, max tilt over [touch, touch + 2 s])."""
    s = out["summary"]
    row = dict(extra, width=t.width, runup=t.runup, seed=t.seed, start=t.start,
               amps=t.max_current, sprint=t.sprint, leap=t.leap)  # fmt: skip
    for k in ROW_KEYS:
        row[k] = plain(s.get(k))
    row["cls"] = L.classify(s)
    row.update(LR.landing(out["qpos"], chain.scene_for(t)))
    row["foot_first"] = LR.is_foot(row["first_body"])
    row["full_window"] = bool((row.get("window_s") or 0.0) >= LR.WINDOW_S - 1e-9)
    row.update(LR.edge_strike(out["qpos"], chain.scene_for(t)))  # round 2's landing rule
    row["clean"] = bool(row["jq_stayed"] and row["edge_clean"])
    return plain(row)


def a_trial(job) -> dict:
    """leap_media's stunt (chain.Trial, start "walk", as trained) with probe + record."""
    run, it, width, runup, seed, *amp = job  # amp: an optional current limit override
    sprint, amps = fz.RUNS[run]
    amps = amp[0] if amp else amps
    t = chain.Trial(width, runup, sprint, fz.leap_onnx(run, it), "walk", amps, seed, probe=True,
                    record=True)  # fmt: skip
    return measured(t, chain.run(t), run=run, it=it)


def c_trial(job) -> dict:
    """jump_media's trial (leap_research._trial_of on the leap_v2 config) with start."""
    key, width, runup, seed, start = job
    cfg = {**L.CONFIGS["leap_v2_R1.2"], "runup": runup, "leap": jm.onnx(key),
           "max_current": jm.RUNS[key]["amps"], "start": start}  # fmt: skip
    t = L._trial_of(cfg, width, seed)
    return measured(t, chain.run(t), key=key, it=jm.RUNS[key]["it"])


def first_ok(rows: list[dict]) -> tuple[dict | None, int]:
    """The first row (rows in seed order) that crossed and stayed, and how many were tried up
    to it (all of them if none did)."""
    for i, r in enumerate(rows):
        if r["crossed"] and r["stayed"]:
            return r, i + 1
    return None, len(rows)


def a_setup(cid: str) -> tuple[str, int, float, float, str]:
    """(run, it, width, run-up, where width / run-up came from) of A3-A5."""
    run, w, R = A_RUNS[cid]
    it = lm.run_iter(run)
    tab = lm.table(run)[0]
    src = "given"
    if w is None:  # the planner's widest jumped width and the run-up it used there
        pl = pd.read_parquet(lm.DATA / f"planner_{run}.parquet")
        j = pl[pl["jumped"].astype(bool)]
        w = float(j["width"].max())
        rs = sorted(set(j[j["width"] == w]["runup"].astype(float)))
        assert len(rs) == 1, rs
        R = rs[0]
        assert tab.decide(w) == R, (tab.decide(w), R)
        src = f"planner_{run}.parquet (jumped widths; Table.decide agrees)"
    elif R is None:
        R = lm.best_cell(tab, w)[1]
        src = f"feasibility_{run}.json best run-up at {lm.cm(w)}"
    return run, it, float(w), float(R), src


# --- the outcome dicts -----------------------------------------------------------------------
def chain_outcome(r: dict, measure: str) -> dict:
    return dict(measure=measure, cls=r["cls"], crossed=r["crossed"], stayed=r["stayed"],
                jumped_and_stayed=r["cls"][0] == "j", at_rest=r["at_rest"],
                first_far_touch=r.get("first_kind"), first_far_touch_body=r.get("first_body"),
                takeoff_vz_m_s=r3(r.get("jq_vz_to")), rise_cm=r3(r.get("jq_rise"), 100),
                max_tilt_after_touch_deg=r3(r.get("max_tilt")),
                tilt_window_s=r3(r.get("window_s")), runup_actual_m=r3(r.get("runup_actual")),
                walk_back_s=r3(r.get("walk_s")))  # fmt: skip


def b_outcome(Lp: jm0.Leap, lnd: dict, measure: str) -> dict:
    r = Lp.row
    return dict(measure=measure, crossed=r["crossed"], stayed=r["stayed"],
                jumped_and_stayed=r["jq_stayed"], first_far_touch=r["jq_first"],
                first_far_touch_body=lnd.get("first_body"), takeoff_vz_m_s=r3(r["jq_vz_to"]),
                rise_cm=r3(r["jq_rise"] * 100), flight_ms=r3(r["jq_flight_s"] * 1000),
                fell_in_pit=r["fell_in_pit"], max_tilt_after_touch_deg=r3(lnd.get("max_tilt")),
                tilt_window_s=r3(lnd.get("window_s")))  # fmt: skip


def yes(b) -> str:
    return "yes" if b else "no"


# --- GIF facts, the contact sheet, the manifest ---------------------------------------------
def gif_info(p: Path) -> dict:
    from PIL import Image, ImageSequence

    im = Image.open(p)
    dur = [f.info.get("duration", 0) for f in ImageSequence.Iterator(im)]
    return dict(width=im.size[0], height=im.size[1], frames=len(dur),
                seconds=round(sum(dur) / 1000, 2),
                gif_fps=round(len(dur) / (sum(dur) / 1000), 1) if sum(dur) else None)  # fmt: skip


def sheet(cid: str, p: Path, caption: str, n: int = 10) -> Path:
    """About n frames evenly across the GIF at its own size, each labelled with its film time
    (GIF playback time), under a title (ID and caption) and the file's facts."""
    from PIL import Image, ImageSequence

    fr, dur = [], []
    for f in ImageSequence.Iterator(Image.open(p)):
        fr.append(np.asarray(f.convert("RGB")))
        dur.append(f.info.get("duration", 0) / 1000)
    ts = np.cumsum([0.0, *dur[:-1]])
    h, w = fr[0].shape[:2]
    cols = 5 if w <= 720 else 3
    n = n if cols == 5 else 9
    idx = np.linspace(0, len(fr) - 1, n).round().astype(int)
    rows = -(-n // cols)
    W = cols * w + cols - 1
    gi = gif_info(p)
    facts = (f"{rel(p)} · {p.stat().st_size / 1024:.0f} kB · {gi['width']}x{gi['height']} · "
             f"{gi['frames']} frames · {gi['seconds']:.2f} s at {gi['gif_fps']:g} fps · each "
             "frame at its film time")  # fmt: skip
    text = theme.min_text(rows * h) + 2
    while True:  # the title wraps to the sheet width; text >= 1/40 of the whole sheet
        strip = round(text * 1.8)  # the film time, under each frame (off the footage)
        grid_h = rows * (h + strip) + rows - 1
        cap = textwrap.wrap(f"{cid} · {caption}", max(20, int((W - 32) / (0.56 * text))))
        fac = textwrap.wrap(facts, max(20, int((W - 32) / (0.62 * text))))
        head_h = round(text * (1.3 * (len(cap) + len(fac)) + 1.4))
        if text >= theme.min_text(grid_h + 1 + head_h):
            break
        text += 1
    tiles = []
    for i in idx:
        lab = compose.label(compose.solid((strip, w)), f"t {ts[i]:.2f} s", pos=(12, strip // 5),
                            size=text, mono=True)  # fmt: skip
        tiles.append([np.vstack([fr[i], lab])])
    g = compose.grid(tiles, cols=cols)[0]
    top = compose.solid((head_h, g.shape[1]))
    top = compose.label(top, "\n".join(cap), pos=(16, round(text * 0.6)), size=text)
    top = compose.label(top, "\n".join(fac), pos=(16, round(text * (0.8 + 1.3 * len(cap)))),
                        size=text, mono=True, color=theme.MUTED)  # fmt: skip
    img = np.vstack([top, compose.solid((1, g.shape[1]), theme.LINE), g])
    return video.write_png(p.parent / f"{cid}_sheet.png", img)


def record(cid: str, params: dict, outcome: dict, caption: str, notes: str, *,
           dest: Path = OUT) -> dict:  # fmt: skip
    p = dest / f"{cid}.gif"
    sh = sheet(cid, p, caption)
    e = dict(id=cid, shot=SHOT[cid[0]], file=rel(p), sheet=rel(sh),
             size_kB=round(p.stat().st_size / 1024, 1), gif=gif_info(p), params=plain(params),
             outcome=plain(outcome), caption=caption, notes=notes)  # fmt: skip
    mf = dest / "manifest.json"
    man = json.loads(mf.read_text()) if mf.exists() else []
    man = [x for x in man if x["id"] != cid] + [e]
    man.sort(key=lambda x: (ALL + ALL2).index(x["id"]))
    mf.write_text(json.dumps(man, indent=1, ensure_ascii=False))
    kb = e["size_kB"]
    print(f"{cid}: {rel(p)} {kb:.0f} kB {e['gif']['width']}x{e['gif']['height']} "
          f"{e['gif']['seconds']} s | {caption}", flush=True)  # fmt: skip
    if kb > 5 * 1024:
        print(f"  WARNING {cid} is over 5 MB", flush=True)
    return e


def copy(cid: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    return Path(shutil.copy2(HERE / COPIES[cid], OUT / f"{cid}.gif"))


def same_gif(a: Path, b: Path) -> str:
    """How a re-rendered GIF compares with the original."""
    if a.read_bytes() == b.read_bytes():
        return "byte-identical"
    from PIL import Image, ImageSequence

    fa = [np.asarray(f.convert("RGB"), float) for f in ImageSequence.Iterator(Image.open(a))]
    fb = [np.asarray(f.convert("RGB"), float) for f in ImageSequence.Iterator(Image.open(b))]
    if len(fa) != len(fb) or fa[0].shape != fb[0].shape:
        return f"DIFFERENT: {len(fa)} vs {len(fb)} frames"
    d = max(float(np.abs(x - y).mean()) for x, y in zip(fa, fb, strict=True))
    return f"same frame count, max per-frame mean abs pixel difference {d:.2f} / 255"


# --- shot A ----------------------------------------------------------------------------------
def a_copy(cid: str, procs: int) -> None:
    """A1 / A2: the seed is re-derived (pick_stunt's rule over lm.HERO_SEEDS) and the GIF
    re-rendered from it into cache/ to check it is the film in media/."""
    copy(cid)
    run, w, R = (lm.HERO if cid == "A1" else lm.HERO_1A0)[:3]
    it = lm.run_iter(run)
    src = "leap_media.HERO" if cid == "A1" else "leap_media.HERO_1A0"
    if R is None:
        R = lm.best_cell(lm.table(run)[0], w)[1]
        src += f", run-up: feasibility_{run}.json best at {lm.cm(w)}"
    rows = pool_map(a_trial, [(run, it, w, R, s) for s in lm.HERO_SEEDS], procs)
    write_jsonl(f"{cid}_seeds.jsonl", rows)
    ok = [r for r in rows if r["crossed"] and r["stayed"]]
    r = next((x for x in ok if x["at_rest"]), ok[0] if ok else None)
    assert r is not None, f"{cid}: no seed in {lm.HERO_SEEDS} crossed and stayed"
    with patched(lm, OUT=CACHE):
        chk = lm.hero(run, w, R, r["seed"], name=f"{cid}_check.gif", it=it)
    cmp_ = same_gif(OUT / f"{cid}.gif", chk)
    sprint, amps = fz.RUNS[run]
    params = dict(current_A=amps, gap_m=w, runup_m=R, start="walk", seed=r["seed"],
                  sprint_onnx=sprint, policy_onnx=rel(fz.leap_onnx(run, it)),
                  source=src)  # fmt: skip
    oc = chain_outcome(r, "chain.py probe + record re-run (as trained, backlash), "
                       "landing_rank.landing")  # fmt: skip
    cap = (f"{lm.amps_txt(amps)} {lm.style(run)} leap: walks back to {R:g} m, sprints and leaps "
           f"a {lm.cm(w)} gap; crossed and stayed on"
           + (", at rest" if r["at_rest"] else "") + ".")  # fmt: skip
    notes = (
        f"Copy of {COPIES[cid]}. Its seed was not stored with the GIF: re-derived now by "
        f"leap_media.pick_stunt's rule (seeds {lm.HERO_SEEDS.start}-"
        f"{lm.HERO_SEEDS.stop - 1}, the first that crossed and stayed and is at rest): "
        f"{len(ok)}/{len(rows)} crossed and stayed, seed {r['seed']}. Re-rendered from that "
        f"seed into {rel(chk)}: {cmp_} to the copy. Outcome numbers are from that re-run."
    )
    record(cid, params, oc, cap, notes)


def a_new(cid: str, procs: int) -> None:
    run, it, w, R, src = a_setup(cid)
    rows = pool_map(a_trial, [(run, it, w, R, s) for s in SEEDS_A], procs)
    write_jsonl(f"{cid}_seeds.jsonl", rows)
    r, n = first_ok(rows)
    k = sum(bool(x["crossed"] and x["stayed"]) for x in rows)
    print(f"{cid}: {run} {lm.cm(w)} R {R:g}: {k}/{len(rows)} seeds crossed and stayed; first "
          f"{'none' if r is None else r['seed']} after {n} tried", flush=True)  # fmt: skip
    if r is None:
        print(f"  SKIP {cid}: no seed in {SEEDS_A[0]}-{SEEDS_A[-1]} crossed and stayed",
              flush=True)  # fmt: skip
        return
    with patched(lm, OUT=OUT):
        lm.hero(run, w, R, r["seed"], name=f"{cid}.gif", it=it)
    sprint, amps = fz.RUNS[run]
    o = lm.stunt(w, R, fz.leap_onnx(run, it), "walk", r["seed"], sprint, amps)
    for f in ("crossed", "stayed", "at_rest", "fell_in_pit"):  # the film is the measured trial
        assert bool(o["summary"][f]) == bool(r[f]), (cid, f)
    params = dict(current_A=amps, gap_m=w, runup_m=R, start="walk", seed=r["seed"],
                  sprint_onnx=sprint, policy_onnx=rel(fz.leap_onnx(run, it)), source=src,
                  seeds_tried_in_order=n)  # fmt: skip
    oc = chain_outcome(r, "chain.py probe + record (as trained, backlash), landing_rank.landing")
    cap = (f"{lm.amps_txt(amps)} {lm.style(run)} leap: walks back to {R:g} m, sprints and leaps "
           f"a {lm.cm(w)} gap; crossed and stayed on"
           + (", at rest" if r["at_rest"] else "") + ".")  # fmt: skip
    notes = (f"Seed {r['seed']}: the first of seeds {SEEDS_A[0]}-{SEEDS_A[-1]} (tried in order) "
             f"that crossed and stayed, after {n} tried; {k}/{len(rows)} of all of them did "
             f"(cache/{cid}_seeds.jsonl). Run-up: {src}. Checkpoint it {it} "
             f"(feasibility_{run}.json). The walk back overshoots: the sprint starts at "
             f"{r['runup_actual']:.3f} m.")  # fmt: skip
    record(cid, params, oc, cap, notes)


# --- shot B ----------------------------------------------------------------------------------
B_WHAT = "02's bench: reference BAM, groundcontact robot"


def b_scene(width: float, toe: float, backlash: bool = False):
    import gap_scene as gs

    return gs.build(width, toe, takeoff_len=1.0, backlash=backlash, landing_len=1.5,
                    platform_width=0.6 * 2)  # fmt: skip


def b_landing(Lp: jm0.Leap, backlash: bool = False) -> dict:
    return LR.landing(Lp.qpos, b_scene(Lp.width, Lp.toe, backlash))


def b_same(a: dict, b: dict, skip=("objective", "arm", "as_trained")) -> list[str]:
    keys = sorted((set(a) | set(b)) - set(skip))
    return [k for k in keys if not jm0._same(a.get(k, "<missing>"), b.get(k, "<missing>"))]


_B: dict = {}


def b_trial(name: str) -> jm0.Leap:
    """B's filmed trials, each checked against its reference before it is used."""
    if name in _B:
        return _B[name]
    if name in ("c175_head", "c175_locked"):
        Lp = jm0.trial(*jm0.TRIALS[name])
        bad = jm0.check(name, Lp)
        assert not bad, bad
    elif name == "still":
        p = dict(jc.best_stand(jm0.OBJ, 1.75, "head")["params"])
        p.update({n: 0.0 for n, *_ in jc.HEAD_PARAMS})
        Lp = jm0.trial("still", 1.75, 0.20, 0.0, params=p)
        ref = jc.gap_trial((p, 1.75, 0.20, 0.0))
        bad = b_same(Lp.row, ref)
        assert not bad, ("still vs gap_trial", bad)
        print(f"still: matches jump_ceiling.gap_trial on {len(set(ref) | set(Lp.row))} keys",
              flush=True)  # fmt: skip
    elif name == "bl":
        with patched(jc, OUT=HERE / "data/research/standbl"):
            p = jc.best_stand("distance_feet", 1.75, "head")["params"]
        assert jc.OUT == HERE / "data/jump0"
        Lp = jm0.trial("head", 1.75, 0.15, 0.0, params=p, backlash=True)
        ref = L._standgap_bl((p, 1.75, 0.15, 0.0, False))
        stored = [r for r in json.loads((HERE / "data/research/standgap_bl.json").read_text())
                  if abs(r["limit"] - 1.75) < 1e-9 and abs(r["width"] - 0.15) < 1e-9
                  and abs(r["toe"]) < 1e-9 and not r["as_trained"]]  # fmt: skip
        assert len(stored) == 1, len(stored)
        for what, other in (("_standgap_bl", ref), ("standgap_bl.json", stored[0])):
            bad = b_same(Lp.row, other)
            assert not bad, (what, bad)
        print("bl: matches leap_research._standgap_bl (reference) and its stored row",
              flush=True)  # fmt: skip
    else:
        raise KeyError(name)
    _B[name] = Lp
    return Lp


def in_frame(Lps: list[jm0.Leap], cam: dict, size, t0s, t1s) -> bool:
    """jump_media.fits (every robot geom centre inside the frame, every physics step)."""
    return all(jm.fits({"film": Lp.film}, cam, a, b, size)
               for Lp, a, b in zip(Lps, t0s, t1s, strict=True))  # fmt: skip


def b_copy() -> None:
    copy("B1")
    arm, lim, w, toe = jm0.TRIALS["gif"]
    old = jm0.stored_row(arm, lim, w, toe)
    oc = dict(measure=f"stored row, {rel(jm0.STORED)}", crossed=old["crossed"],
              stayed=old["stayed"], jumped_and_stayed=old["jq_stayed"],
              first_far_touch=old["jq_first"], first_far_touch_body=None,
              takeoff_vz_m_s=r3(old["jq_vz_to"]), rise_cm=r3(old["jq_rise"] * 100),
              flight_ms=r3(old["jq_flight_s"] * 1000), fell_in_pit=old["fell_in_pit"],
              max_tilt_after_touch_deg=None)  # fmt: skip
    params = dict(current_A=lim, gap_m=w, toe_m=toe, start="standing at the edge", seed=None,
                  program=f"jump_ceiling.best_stand('{jm0.OBJ}', {lim}, '{arm}')",
                  bench=B_WHAT)  # fmt: skip
    cap = (
        f"{lm.amps_txt(lim)} standing head-throw leap over a {lm.cm(w)} gap from the edge, "
        f"in 0.25x slow motion; {says(old)} (take-off vz {old['jq_vz_to']:.2f} m/s)."
    )
    record("B1", params, oc, cap, f"Copy of {COPIES['B1']} (jump0_media.py gif). Outcome from "
           "the stored standgap row; the body and tilt were not stored (null). Deterministic "
           "trial: no seed.")  # fmt: skip


def says(r: dict) -> str:
    return ("crossed and stayed" if r["jq_stayed"] else
            f"first touch {jm0.FIRST_TXT[r['jq_first']]}"
            + (", fell into the pit" if r["fell_in_pit"] else ""))  # fmt: skip


def b_pair(cid: str, names: tuple[str, str]) -> None:
    pair = [b_trial(n) for n in names]
    lit, other = pair
    cam = jm0.cam_for(pair, jm0.TILE, z=0.0)
    # pair_frames' window per tile: [take-off - pre, take-off + post] (real time; the slow
    # replay lies inside it)
    t_to = [Lp.ft(Lp.i_to if Lp.i_to is not None else 0) for Lp in pair]
    pre = max(tt - Lp.ft(0) for tt, Lp in zip(t_to, pair, strict=True)) + 0.3
    post = min(min(Lp.t_end - tt for tt, Lp in zip(t_to, pair, strict=True)) - 0.05, 2.2)
    ok = in_frame(pair, cam, jm0.TILE, [tt - pre for tt in t_to], [tt + post for tt in t_to])
    print(f"{cid}: whole duck in frame through the shot: {ok}", flush=True)
    st.write_gif(OUT / f"{cid}.gif", lambda: jm0.pair_frames(pair, card=False), width=960,
                 gif_fps=12)  # fmt: skip
    lnd = [b_landing(Lp) for Lp in pair]
    oc = {jm0.ARM_TXT[Lp.arm]: b_outcome(Lp, d, "jump0_media.trial = jump_ceiling.gap_trial "
                                         "(checked), landing_rank.landing")
          for Lp, d in zip(pair, lnd, strict=True)}  # fmt: skip
    a, b = lit.row, other.row
    params = dict(current_A=1.75, gap_m=lit.width, toe_m=0.0, start="standing at the edge",
                  seed=None, bench=B_WHAT,
                  program=f"jump_ceiling.best_stand('{jm0.OBJ}', 1.75, 'head')",
                  other=("the same program, HEAD_PARAMS zeroed (the headstill ablation)"
                         if other.arm == "still" else
                         f"jump_ceiling.best_stand('{jm0.OBJ}', 1.75, 'locked')"))  # fmt: skip
    cap =(f"Same {lm.amps_txt(1.75)} standing leap over {lm.cm(lit.width)}: "
           f"{jm0.ARM_TXT[lit.arm]} {says(a)} (take-off vz {a['jq_vz_to']:.2f} m/s), "
           f"{jm0.ARM_TXT[other.arm]} {says(b)} (vz {b['jq_vz_to']:.2f} m/s).")  # fmt: skip
    notes = (
        "Real time, then the take-off again at 0.25x (jump0_media.pair_frames, no title "
        "card); tiles aligned at take-off; lit tile: head free. "
        + (
            "The lit trial is the B2 head-free trial; the still arm is that program with "
            "the 7 head params zeroed (d_head too), measured here with gap_trial (no stored "
            "row at a gap edge; data/jump0/headstill.json is the flat-floor bench). "
            if other.arm == "still"
            else "Both trials match their stored rows in standgap_rise_feet_distance_feet.json. "
        )
        + f"Whole duck in frame (jump_media.fits) through each tile's film: {ok}."
    )
    record(cid, params, oc, cap, notes)


def b4() -> None:
    Lp = b_trial("bl")
    sub = "training robot (±1° backlash), no servo delay"
    cam = jm0.cam_for([Lp], jm0.GIF_SIZE)
    t1 = min(Lp.ft(Lp.i_first) + 1.1, Lp.t_end) if Lp.i_first is not None else Lp.t_end
    ok = in_frame([Lp], cam, jm0.GIF_SIZE, [Lp.ft(0) - 0.1], [t1])
    jm0.gif(Lp, path=OUT / "B4.gif", sub=sub)
    r = Lp.row
    oc = b_outcome(Lp, b_landing(Lp, backlash=True), "jump0_media.trial(backlash=True) = "
                   "leap_research._standgap_bl reference (checked, and against "
                   "data/research/standgap_bl.json), landing_rank.landing")  # fmt: skip
    params = dict(current_A=1.75, gap_m=0.15, toe_m=0.0, start="standing at the edge", seed=None,
                  bench="the backlash robot (+/-1 deg), reference setting (at=False)",
                  program="jump_ceiling.best_stand('distance_feet', 1.75, 'head') in "
                  "data/research/standbl")  # fmt: skip
    cap = (f"The head-throw program re-searched on the training robot (±1° backlash), no servo "
           f"delay: {lm.cm(0.15)} gap at {lm.amps_txt(1.75)}, "
           + ("crossed and stayed" if r["jq_stayed"] else "did not stay")
           + f" (take-off vz {r['jq_vz_to']:.2f} m/s).")  # fmt: skip
    notes = (
        "The task did not state the current: 1.75 A (standbl's first limit; its 1.0 A "
        "program is in the same folder). The as-trained setting is known broken "
        "(_standgap_bl's docstring) and not used. 0.25x from the program start to 1.1 s "
        f"after the first touch. Whole duck in frame (jump_media.fits): {ok}."
    )
    record("B4", params, oc, cap, notes)


def b5() -> None:
    """The head swing close up: the B2 head-free trial, program start to the first touch +
    0.25 s, at 0.25x, a fixed camera just wide enough to hold the whole duck."""
    Lp = b_trial("c175_head")
    m = Lp.film.model
    adr = {j: int(m.joint(j).qposadr[0]) for j in (NECK, HEAD)}
    t0 = Lp.ft(0) - 0.05
    t1 = min(Lp.ft(Lp.i_first) + 0.25, Lp.t_end)
    o = {"film": Lp.film, "scene": Lp.scene, "key": "B5", "seed": 0}
    g = jm.gpos(o)[int(t0 / md.SIM_DT) : int(t1 / md.SIM_DT) + 1]
    lo, hi = float(g[..., 0].min()), float(g[..., 0].max())
    zc = float((g[..., 2].min() + g[..., 2].max()) / 2)
    cam = None
    for pad in np.arange(0.02, 1.0, 0.01):
        c = lm.view_cam(lo - pad, hi + pad, zc, B_SIZE, 0.2, -6.0)
        c["lookat"] = (c["lookat"][0], float(g[..., 1].mean()), zc)
        if jm.fits(o, c, t0, t1, B_SIZE):
            cam = c
            break
    assert cam is not None
    i_to, i_f = Lp.i_to, Lp.i_first
    head = f"{lm.amps_txt(Lp.lim)} · head free · the head swing · {lm.cm(Lp.width)} gap"

    def phase(j: int) -> str:
        if i_to is not None and j < i_to:
            return "on the ground"
        if i_f is not None and j < i_f:
            return "flight"
        return "first touch" if i_f is not None and j < i_f + round(0.05 / md.SIM_DT) else "landed"

    def make() -> Iterator[np.ndarray]:
        for k, f in enumerate(jm.frames(o, t0, t1, B_SIZE, cam, jm0.SLOW)):
            t = t0 + k * jm0.SLOW / jm0.FPS
            i = min(int(round(t / md.SIM_DT)), len(Lp.qpos) - 1)
            j = i - Lp.n_pre
            q = Lp.qpos[i]
            # the readout sits on a band above the footage: over it, it covered the head
            band = compose.solid((B_BAND, B_SIZE[1]))
            band = compose.label(band, head, pos="tl", size=B_TEXT, caps=True,
                                 color=theme.MUTED, margin=12)  # fmt: skip
            band = compose.label(band, f"{jm0.SLOW:g}x   t {Lp.pt(t):+.3f} s   {phase(j)}",
                                 pos=(12, 12 + B_TEXT * 2), size=B_TEXT, mono=True)  # fmt: skip
            band = compose.label(band, f"neck_pitch {math.degrees(q[adr[NECK]]):+6.1f}°   "
                                 f"head_pitch {math.degrees(q[adr[HEAD]]):+6.1f}°",
                                 pos=(12, 12 + B_TEXT * 4), size=B_TEXT + 3, mono=True,
                                 color=theme.ACCENT)  # fmt: skip
            yield np.vstack([band, compose.solid((1, B_SIZE[1]), theme.LINE), f])

    st.write_gif(OUT / "B5.gif", make, width=B_SIZE[1], gif_fps=12)
    seg = Lp.qpos[Lp.n_pre : Lp.n_pre + (i_f if i_f is not None else len(Lp.qpos)) + 1]
    deg = np.degrees(seg)
    span = {j: (round(float(deg[:, a].min()), 1), round(float(deg[:, a].max()), 1))
            for j, a in adr.items()}  # fmt: skip
    r = Lp.row
    oc = b_outcome(Lp, b_landing(Lp), "jump0_media.trial = gap_trial (checked against the "
                   "stored row), landing_rank.landing")  # fmt: skip
    oc["angle_range_to_first_touch_deg"] = span
    params = dict(current_A=1.75, gap_m=Lp.width, toe_m=0.0, start="standing at the edge",
                  seed=None, bench=B_WHAT,
                  program=f"jump_ceiling.best_stand('{jm0.OBJ}', 1.75, 'head')")  # fmt: skip
    cap = (f"The head swing at 0.25x: neck_pitch moves over {span[NECK][0]:+.0f}° to "
           f"{span[NECK][1]:+.0f}° and head_pitch over {span[HEAD][0]:+.0f}° to "
           f"{span[HEAD][1]:+.0f}° between the program start and the first touch.")  # fmt: skip
    notes = ("The B2 head-free trial (same row). Angles are the measured joint positions "
             "(qpos), not the program's targets. Fixed camera, the narrowest that keeps every "
             "robot geom centre 5 % inside the frame on every physics step (jump_media.fits); "
             f"take-off vz {r['jq_vz_to']:.2f} m/s.")  # fmt: skip
    gap_mm, t_gap = head_leg_gap(Lp)
    oc["head_leg_min_distance_mm"] = r3(gap_mm)
    notes += (f" Closest approach of the head's geoms to the legs' (mj_geomDistance, every 2nd "
              f"physics step to touch + 0.3 s): {gap_mm:+.1f} mm at program t {t_gap:+.3f} s"
              + (" (negative: the head shell passes into the legs; robot self-collision is "
                 "off)" if gap_mm < 0 else "") + ".")  # fmt: skip
    record("B5", params, oc, cap, notes)


def head_leg_gap(Lp: jm0.Leap) -> tuple[float, float]:
    """(mm, program s): the smallest signed distance between any geom of the neck subtree and
    any geom of the two leg subtrees, program start to first touch + 0.3 s."""
    import mujoco

    m = Lp.film.model
    d = mujoco.MjData(m)

    def under(name: str) -> list[int]:
        b, out = m.body(name).id, []
        for g in range(m.ngeom):
            k = m.geom_bodyid[g]
            while k not in (0, b):
                k = m.body_parentid[k]
            if k == b:
                out.append(g)
        return out

    head = under("neck")
    legs = [g for n in ("hip_l", "hip_l_2") for g in under(n)]
    ft = np.zeros(6)
    end = Lp.n_pre + (Lp.i_first or 0) + round(0.3 / md.SIM_DT)
    best = (math.inf, 0.0)
    for i in range(Lp.n_pre, min(end, len(Lp.qpos)), 2):
        d.qpos[:] = Lp.qpos[i]
        mujoco.mj_forward(m, d)
        dm = min(mujoco.mj_geomDistance(m, d, a, b, 0.05, ft) for a in head for b in legs)
        best = min(best, (dm, (i - Lp.n_pre) * md.SIM_DT))
    return best[0] * 1000, best[1]


# --- shot C ----------------------------------------------------------------------------------
def rank_group(key: str, w: float) -> dict:
    return jm.ranking()[f"{key}_w{w:.2f}"]


def c_params(key: str, r: dict, start: str) -> dict:
    return dict(current_A=jm.RUNS[key]["amps"], gap_m=r["width"], runup_m=r["runup"],
                start=start, seed=r["seed"], policy_onnx=jm.onnx(key),
                sprint_onnx=L.S175)  # fmt: skip


def c_rank_outcome(key: str, b: dict, src: str) -> dict:
    rep = jm.grid_row(key, b["width"], b["runup"], b["seed"])
    return dict(measure=src, cls=L.classify(rep), crossed=rep["crossed"], stayed=rep["stayed"],
                jumped_and_stayed=L.classify(rep)[0] == "j", at_rest=b["at_rest"],
                first_far_touch=b["first_kind"], first_far_touch_body=b["first_body"],
                takeoff_vz_m_s=r3(rep["jq_vz_to"]), rise_cm=r3(b["rise"] * 100),
                max_tilt_after_touch_deg=r3(b["max_tilt"]),
                tilt_window_s=r3(b["window_s"]))  # fmt: skip


def demo_note(key: str) -> str:
    return f" Every frame carries '{jm.DEMO}'." if jm.RUNS[key]["amps"] > 2.0 else ""


def c_copy(cid: str) -> None:
    copy(cid)
    key = "e4" if cid == "C1" else "e3"
    b = jm.best(key, 0.25)
    src = "data/package/landing_rank.json (winner) + the rep jsonl row"
    cap = (f"{jm.RUNS[key]['name']}: run-up and jump over 25 cm, then 0.25x from the last "
           f"stride; jumped and stayed, first touch {b['first_body']}, max tilt "
           f"{b['max_tilt']:.0f}° in the 2 s after touch.")  # fmt: skip
    notes = (
        f"Copy of {COPIES[cid]} (jump_media.py hero; its header reads seed {b['seed']}, "
        f"run-up {b['runup']:g} m = landing_rank.json's {key}_w0.25 winner). Landing rule "
        f"met by none of {b['n_stayed']} stayed trials: the lowest tilt.{demo_note(key)}"
    )
    record(cid, c_params(key, b, "stand"), c_rank_outcome(key, b, src), cap, notes)


def c_ranked(cid: str, key: str, w: float, which: str, procs: int, checked: dict) -> None:
    """C3 / C6: a landing_rank.json row in jump_media.hero's style, its landing re-measured."""
    g = rank_group(key, w)
    b = dict(g[which], met_rule=g["met_rule"], n_stayed=g["candidates"])
    m_ = checked[cid]
    for k in ("cls", "first_body", "first_kind", "max_tilt", "rise", "t_touch", "window_s"):
        assert m_[k] == b[k], (cid, k, m_[k], b[k])
    lines = None
    if which == "best_foot_first":
        lines = (f"first touch {b['first_body']} · max tilt {b['max_tilt']:.0f}° in 2 s",
                 f"least tilt of the foot-first landings, {g['candidates']} stayed")  # fmt: skip
    with patched(jm, OUT=OUT):
        jm.hero(key, b, f"{cid}.gif", lines=lines)
    src = (f"data/package/landing_rank.json ({key}_w{w:.2f} {which}), re-measured by "
           "landing_rank.measure (identical)")  # fmt: skip
    oc = c_rank_outcome(key, b, src)
    what = "foot-first landing with the least tilt" if lines else "landing_rank winner"
    cap = (f"{jm.RUNS[key]['name']} at {lm.cm(w)}: the {what}; jumped and stayed, first touch "
           f"{b['first_body']}, max tilt {b['max_tilt']:.0f}° in the 2 s after touch, rise "
           f"{b['rise'] * 100:.2f} cm.")  # fmt: skip
    notes = (f"Stand start, seed {b['seed']}, run-up {b['runup']:g} m. Real time on a fixed "
             "wide camera from the sprint start to touch + 2 s, then the last stride to touch + "
             "2 s at 0.25x on jump_media's tracked camera (in-frame checked). "
             f"{g['foot_first']} of {g['candidates']} stayed trials at this gap touched "
             f"foot-first; landing rule met: {g['met_rule']}.{demo_note(key)}")  # fmt: skip
    record(cid, c_params(key, b, "stand"), oc, cap, notes)


def c_sweep(key: str, procs: int) -> list[dict]:
    p = CACHE / f"walk_{key}.jsonl"
    if p.exists():
        return [json.loads(x) for x in p.open()]
    rows = pool_map(c_trial, [(key, C_WIDTH, R, s, "walk") for R in L.LIP_R for s in C_SEEDS],
                    procs)  # fmt: skip
    write_jsonl(p.name, rows)
    return rows


def c_counts(rows: list[dict]) -> dict:
    j = [r for r in rows if r["cls"][0] == "j"]
    return dict(trials=len(rows), jumped_and_stayed=len(j),
                jq_stayed=sum(bool(r["jq_stayed"]) for r in rows),
                foot_first_of_stayed=sum(bool(r["foot_first"]) for r in j),
                foot_first_all=sum(bool(r["foot_first"]) for r in rows),
                stayed_full_window=sum(bool(r["full_window"]) for r in j),
                classes={c: sum(r["cls"][0] == c for r in rows) for c in "abcdefghij"})  # fmt: skip


def c_pick(rows: list[dict]) -> dict | None:
    full = [r for r in rows if r["cls"][0] == "j" and r["full_window"]]
    return min(full, key=lambda r: (r["max_tilt"], -r["jq_rise"])) if full else None


def full_shots(track: bool):
    """The whole sequence on fixed cameras (wide: the walk back, settle and sprint; close: the
    last stride to touch + 2 s) or one tracked camera: the walk back sped up (2x if the film
    then lasts 6-15 s, else 1x, 3x, 4x), settle and sprint real time, take-off - SLOW_LEAD to
    touch + SLOW_TAIL at 0.25x, then real time to touch + 2 s."""

    def shots(o: dict) -> list:
        t_settle = lm.t_first(o, lambda s: s["phase"] != "walkback", 0.0)
        t_sw, t_to, t_touch, t_end = jm.times(o)
        sc = o["scene"]
        if track:
            wide = close = jm.track_cam(o, 0.0, t_end, jm.HERO)
        else:
            wide = jm.fixed_cam(o, 0.0, t_sw, jm.HERO, sc["edge_x"] - o["runup"] - 0.1,
                                sc["edge_x"] + 0.1)  # fmt: skip
            close = jm.fixed_cam(o, t_sw, t_end, jm.HERO, sc["edge_x"] - 0.4, sc["far_x"] + 0.4)
        s0, s1 = max(t_to - SLOW_LEAD, t_sw), t_touch + SLOW_TAIL

        def plan(walk: float) -> list:
            return [(0.0, t_settle, walk, wide), (t_settle, t_sw, 1.0, wide),
                    (t_sw, s0, 1.0, close), (s0, s1, jm.SLOW, close),
                    (s1, t_end, 1.0, close)]  # fmt: skip

        speeds = (lm.WALK_SPEED, 1.0, 3.0, 4.0)
        walk = next((w for w in speeds if 6.0 <= lm.seconds_of(plan(w)) <= 15.0), speeds[-1])
        print(f"  walk back at {walk:g}x, {lm.seconds_of(plan(walk)):.1f} s", flush=True)
        o["_walk_speed"] = walk
        return plan(walk)

    return shots


def c_walk(cid: str, key: str, procs: int, track: bool = False) -> None:
    rows = c_sweep(key, procs)
    cnt = c_counts(rows)
    r = c_pick(rows)
    print(f"{cid}: {key} walk start at {lm.cm(C_WIDTH)}: jumped and stayed "
          f"{cnt['jumped_and_stayed']}/{cnt['trials']}, foot-first {cnt['foot_first_of_stayed']} "
          f"of them; pick {None if r is None else (r['seed'], r['runup'])}",
          flush=True)  # fmt: skip
    if r is None:
        print(f"  SKIP {cid}: no stayed walk-start trial with a full 2 s window", flush=True)
        return
    n_full = cnt["stayed_full_window"]
    b = dict(width=r["width"], runup=r["runup"], seed=r["seed"], first_body=r["first_body"],
             rise=r["jq_rise"], max_tilt=r["max_tilt"])  # fmt: skip
    lines = (f"first touch {r['first_body']} · max tilt {r['max_tilt']:.0f}° in 2 s",
             f"least tilt of {n_full} stayed walk-start trials")  # fmt: skip
    head = (f"{jm.RUNS[key]['name']} · gap {r['width'] * 100:g} cm · walk to R {r['runup']:g} m "
            f"· seed {r['seed']}")  # fmt: skip
    with patched(jm, OUT=OUT):
        jm.hero(key, b, f"{cid}.gif", lines=lines, start="walk", shots=full_shots(track),
                head=head)  # fmt: skip
    o = jm.trial(key, r["width"], r["runup"], r["seed"], start="walk")
    for f in ("crossed", "stayed", "at_rest", "fell_in_pit"):
        assert bool(o["summary"][f]) == bool(r[f]), (cid, f)
    oc = chain_outcome(r, "chain.py probe + record (as trained, backlash), "
                       "landing_rank.landing")  # fmt: skip
    oc["walk_start_counts"] = cnt
    cap = (
        f"{jm.RUNS[key]['name']}, the whole stunt: walks back from the edge to "
        f"{r['runup']:g} m, sprints and jumps {lm.cm(C_WIDTH)}; jumped and stayed, first "
        f"touch {r['first_body']}, max tilt {r['max_tilt']:.0f}° in the 2 s after touch."
    )
    walk = o.get("_walk_speed")
    cam = ("jump_media.track_cam for the whole film" if track else
           "fixed cameras (jump_media.fixed_cam): wide for the walk back, settle and sprint, "
           "close from the last stride")  # fmt: skip
    notes = (f"Walk start (chain.Trial start='walk'), never measured before: run-up targets "
             f"{L.LIP_R[0]:.3f}-{L.LIP_R[-1]:.3f} m x seeds {C_SEEDS[0]}-{C_SEEDS[-1]} "
             f"({cnt['trials']} trials, cache/walk_{key}.jsonl): jumped and stayed (classify "
             f"'j') {cnt['jumped_and_stayed']}/{cnt['trials']}, {cnt['foot_first_of_stayed']} of "
             f"them foot-first; filmed: the stayed trial with a full 2 s window and the least "
             f"max tilt over [touch, touch + 2 s] (of {n_full}). R is the target; the sprint "
             f"started at {r['runup_actual']:.3f} m. Walk back at {walk:g}x, settle and sprint "
             f"real time, take-off - {SLOW_LEAD:g} s to touch + {SLOW_TAIL:g} s at 0.25x, then "
             f"real time to touch + 2 s; {cam}; whole duck in frame checked on every physics "
             f"step (jump_media.fits).{demo_note(key)}")  # fmt: skip
    record(cid, c_params(key, r, "walk"), oc, cap, notes)


def c_checks(ids: list[str], procs: int) -> dict:
    """C3 / C6: re-run landing_rank.measure on the ranked rows (in a pool) and return them."""
    want = {"C3": ("e4", 0.25, "best_foot_first"), "C6": ("e4", 0.30, "winner")}
    jobs, names = [], []
    for cid in ids:
        if cid in want:
            key, w, which = want[cid]
            b = rank_group(key, w)[which]
            jobs.append(dict(key=key, amps=jm.RUNS[key]["amps"], width=w, seed=b["seed"],
                             runup=b["runup"], onnx=b["onnx"], rep_first_body=b["first_body"],
                             rep_rise=b["rise"]))  # fmt: skip
            names.append(cid)
    rows = pool_map(LR.measure, jobs, procs) if jobs else []
    for cid, r in zip(names, rows, strict=True):
        print(f"{cid}: landing_rank.measure re-run: {r['cls']} {r['first_body']} max tilt "
              f"{r['max_tilt']:.2f} rise {r['rise'] * 100:.2f} cm reproduced "
              f"{r['reproduced']}", flush=True)  # fmt: skip
    return dict(zip(names, rows, strict=True))


# === round 2 (the owner's review of round 1, 2026-12-03) =====================================
# Outputs in data/review/candidates/round2/ (round 1's files are not touched); the sweeps and
# checks in round2/cache/. The landing rule (landing_rank.edge_strike, fixed before any
# ranking): clean = stayed (jq_stayed), the first far touch a foot on the far top, no robot geom
# ever on the far face, no non-foot body on the landing box within 3 cm of the far edge from the
# touch to touch + 0.5 s. Ranking (landing_rank.clean_key): clean first, then stayed, then the
# least max tilt over [touch, touch + 2 s], then the largest first_x.
R2 = OUT / "round2"
R2C = R2 / "cache"
STANDBL = HERE / "data/research/standbl"
A2_RUN, A2_IT = "leap_any_1a75", 1499  # Part 2's leap (after sprint_any_1a75 it 1499)
A2_WIDTHS = (0.20, 0.225, 0.25)
A2_AMPS = (1.75, 2.5)
A2_RUNUPS = (0.3, 0.6, 0.9, 1.2)
A2_IDS = {f"A{6 + i}": c for i, c in enumerate((w, a) for w in A2_WIDTHS for a in A2_AMPS)}
A2_NOTE = "2.5 A demo, sim only; the real XL330 may not take it\nthis leap was trained at 1.75 A"
C2_KEYS = ("e3", "e4")  # 1.75 A, 2.5 A demo
C2_IDS = {f"C{8 + 6 * k + 2 * n + t}": (key, n, bool(t))
          for k, key in enumerate(C2_KEYS) for n in range(3) for t in range(2)}  # fmt: skip
C2_EXTRA_SEEDS = tuple(range(325, 335))
ALL2 = (*A2_IDS, "B6", "B7", "B8", *C2_IDS)
ES_IDS = ("A1", "A3", "C2", "C3", "C4")  # round 1's trials the rule is checked on
LANDING_RANK = HERE / "data/package/landing_rank.json"
STANDGAP_BL = HERE / "data/research/standgap_bl.json"
BL_BENCH = "the backlash robot (+/-1 deg), reference setting (leap_research._standgap_bl at=False)"
BL_SUB = "training robot (±1° backlash), no servo delay"


def near(a: float, b: float) -> bool:
    return abs(float(a) - float(b)) < 1e-9


def r2_jsonl(name: str, make) -> list[dict]:
    """A cached list of rows in round2/cache/ (made once)."""
    p = R2C / name
    if p.exists():
        return [json.loads(x) for x in p.open()]
    rows = [plain(r) for r in make()]
    R2C.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


def r2_json(name: str, make) -> dict:
    p = R2C / name
    if p.exists():
        return json.loads(p.read_text())
    d = plain(make())
    R2C.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, indent=1, ensure_ascii=False))
    return d


def es_job(job) -> dict:
    kind, j = job
    return a_trial(j) if kind == "a" else c_trial(j)


def key_of(onnx: str) -> str:
    return next(k for k in C2_KEYS if jm.onnx(k) == onnx)


def counts(rows: list[dict]) -> dict:
    st_ = [r for r in rows if r["jq_stayed"]]
    return dict(tried=len(rows), clean=sum(bool(r["clean"]) for r in rows), stayed=len(st_),
                foot_first_of_stayed=sum(bool(r["foot_first"]) for r in st_),
                face_touch_of_stayed=sum(bool(r["face_touch"]) for r in st_),
                edge_strike_of_stayed=sum(bool(r["edge_bodies"]) for r in st_))  # fmt: skip


ES_KEYS = ("cls", "first_kind", "first_body", "max_tilt", "edge_clean", "face_touch",
           "edge_bodies", "face_bodies", "first_x", "clean")  # fmt: skip


def es_text(r: dict) -> str:
    foot_top = r["es_first_kind"] == "top" and LR.is_foot(r["es_first_body"])
    why = [k for k, v in (("first touch not a foot on top", not foot_top),
                          ("far-face touch by " + "/".join(r["face_bodies"]), r["face_touch"]),
                          ("edge strike by " + "/".join(r["edge_bodies"]), bool(r["edge_bodies"])),
                          ("did not stay", not r["jq_stayed"])) if v]  # fmt: skip
    return "clean" if r["clean"] else "not clean (" + "; ".join(why) + ")"


def es_check(procs: int) -> dict:
    """The rule on round 1's filmed trials (A1, A3, C2, C3, C4, from round 1's manifest), and
    landing_rank.measure re-run on C3 against its landing_rank.json row (must be identical)."""

    def make() -> dict:
        man = {e["id"]: e for e in json.loads(MANIFEST.read_text())}
        jobs = []
        for cid in ES_IDS:
            p = man[cid]["params"]
            if cid[0] == "A":
                assert p["policy_onnx"] == rel(fz.leap_onnx(A2_RUN, A2_IT)), p
                jobs.append(("a", (A2_RUN, A2_IT, p["gap_m"], p["runup_m"], p["seed"],
                                   p["current_A"])))  # fmt: skip
            else:
                jobs.append(("c", (key_of(p["policy_onnx"]), p["gap_m"], p["runup_m"],
                                   p["seed"], p["start"])))  # fmt: skip
        rows = pool_map(es_job, jobs, procs)
        out = {}
        for cid, r in zip(ES_IDS, rows, strict=True):
            o = man[cid]["outcome"]
            mism = [k for k, mine in (("first_far_touch_body", r["first_body"]),
                                      ("max_tilt_after_touch_deg", r3(r["max_tilt"])))
                    if o.get(k) is not None and o[k] != mine]  # fmt: skip
            out[cid] = dict({k: r[k] for k in ES_KEYS}, es_first_kind=r["es_first_kind"],
                            es_first_body=r["es_first_body"], jq_stayed=r["jq_stayed"],
                            verdict=es_text(r), round1_mismatch=mism)  # fmt: skip
        g = rank_group("e4", 0.25)["best_foot_first"]
        m_ = c_checks(["C3"], procs)["C3"]
        diff = [k for k in g if m_.get(k) != g[k]]
        out["C3_measure_unchanged"] = dict(keys=len(g), differing=diff)
        return out

    res = r2_json("edge_strike_check.json", make)
    for cid in ES_IDS:
        r = res[cid]
        print(f"edge_strike {cid}: {r['verdict']} | first {r['es_first_kind']} "
              f"{r['es_first_body']}, first_x {r['first_x']}, cls {r['cls']}, max tilt "
              f"{r['max_tilt']}; round-1 mismatch {r['round1_mismatch']}", flush=True)  # fmt: skip
    print(f"landing_rank.measure on C3 vs landing_rank.json: "
          f"{res['C3_measure_unchanged']}", flush=True)  # fmt: skip
    return res


# --- round 2, A: Part 2's leap at 20-25 cm from the walk-back --------------------------------
def a2_sweep(procs: int) -> list[dict]:
    assert lm.run_iter(A2_RUN) == A2_IT
    jobs = [(A2_RUN, A2_IT, w, R, s, a) for w in A2_WIDTHS for a in A2_AMPS for R in A2_RUNUPS
            for s in SEEDS_A]  # fmt: skip
    return r2_jsonl("A_sweep.jsonl", lambda: pool_map(a_trial, jobs, procs))


def a2_cells(rows: list[dict]) -> dict:
    out = {}
    for w, a in A2_IDS.values():
        cell = [r for r in rows if near(r["width"], w) and near(r["amps"], a)]
        c = counts(cell)
        c["by_runup"] = {f"{R:g}": counts([r for r in cell if near(r["runup"], R)])
                         for R in A2_RUNUPS}  # fmt: skip
        out[f"{lm.cm(w)} {a:g} A"] = c
    return out


def refilm(o: dict, t: chain.Trial, r: dict) -> list[str]:
    """The filmed replay (themed, recorded) against its sweep row: chain's flags, then the
    landing and edge-strike measures recomputed on the film's states. Mismatched keys."""
    bad = [f for f in ("crossed", "stayed", "at_rest", "fell_in_pit")
           if bool(o["summary"][f]) != bool(r[f])]  # fmt: skip
    sc = chain.scene_for(t)
    m_ = {**LR.landing(o["film"].qpos, sc), **LR.edge_strike(o["film"].qpos, sc)}
    for k in ("first_kind", "first_body", "max_tilt", "t_touch", "edge_clean", "face_touch",
              "edge_bodies", "first_x"):  # fmt: skip
        if plain(m_.get(k)) != r.get(k):
            bad.append(k)
    return bad


def a2_film(cid: str, procs: int) -> None:
    w, amps = A2_IDS[cid]
    rows = a2_sweep(procs)
    cell = [r for r in rows if near(r["width"], w) and near(r["amps"], amps)]
    c = counts(cell)
    any_clean = any(r["clean"] for r in rows)
    r = sorted(cell, key=LR.clean_key)[0]
    tag = f"{lm.cm(w)} {amps:g} A"
    print(f"{cid}: {tag}: clean {c['clean']}/{c['tried']}, foot-first "
          f"{c['foot_first_of_stayed']}/{c['stayed']} stayed; top R {r['runup']:g} s{r['seed']} "
          f"{es_text(r)}", flush=True)  # fmt: skip
    if not r["clean"] and any_clean:
        print(f"  SKIP {cid}: no clean trial in this cell (others have one)", flush=True)
        return
    sprint = fz.RUNS[A2_RUN][0]
    leap = fz.leap_onnx(A2_RUN, A2_IT)
    with patched(lm, OUT=R2):
        lm.hero(A2_RUN, w, r["runup"], r["seed"], name=f"{cid}.gif", it=A2_IT, amps=amps,
                note=A2_NOTE if amps > 2.0 else None, verdict_backing=True)  # fmt: skip
    o = lm.stunt(w, r["runup"], leap, "walk", r["seed"], sprint, amps)
    t = chain.Trial(w, r["runup"], sprint, leap, "walk", amps, r["seed"])
    bad = refilm(o, t, r)
    ok = all(jm.fits(o, cam, t0, t1, lm.HERO_SIZE) for t0, t1, _, cam in o["segs"] if t1 > t0)
    print(f"  {cid}: film vs sweep row mismatches {bad or 'none'}; whole duck in frame {ok}",
          flush=True)  # fmt: skip
    params = dict(current_A=amps, gap_m=w, runup_m=r["runup"], start="walk", seed=r["seed"],
                  sprint_onnx=sprint, policy_onnx=rel(leap),
                  trained_at_A=fz.RUNS[A2_RUN][1])  # fmt: skip
    oc = chain_outcome(r, "chain.py probe + record (as trained, backlash), landing_rank.landing "
                       "+ edge_strike")  # fmt: skip
    oc.update(clean=r["clean"], landing_rule=es_text(r), first_x_m=r3(r["first_x"]),
              face_touch=r["face_touch"], edge_bodies=r["edge_bodies"], cell_counts=c,
              film_vs_sweep_mismatch=bad, whole_duck_in_frame=ok)  # fmt: skip
    cap = (f"{lm.amps_txt(amps)} Part 2 leap (trained at 1.75 A): walks back to "
           f"{r['runup']:g} m, sprints and leaps {lm.cm(w)}; {lm.outcome(o)[0]}, first touch "
           f"{r['first_body']} on the far {r['first_kind']}, max tilt {r['max_tilt']:.0f}° in "
           f"the 2 s after touch; {es_text(r)}.")  # fmt: skip
    rank = ("the top clean trial" if r["clean"] else
            "NO clean trial at 20 cm or more: the best non-clean one")  # fmt: skip
    demo = f"Every frame carries '{A2_NOTE.replace(chr(10), '; ')}'. " if amps > 2 else ""
    notes = (f"{rank} of this cell under the round-2 ranking (cache/A_sweep.jsonl: run-ups "
             f"{'/'.join(f'{R:g}' for R in A2_RUNUPS)} m x seeds {SEEDS_A[0]}-{SEEDS_A[-1]}): "
             f"clean {c['clean']}/{c['tried']}, foot-first {c['foot_first_of_stayed']} of "
             f"{c['stayed']} stayed. The walk back overshoots: the sprint starts at "
             f"{r['runup_actual']:.3f} m. leap_media.hero pacing (walk back sped up, sprint real "
             f"time, leap at 0.25x); the verdict label on a backing. {demo}"
             f"Film vs sweep row: {bad or 'identical'}; whole duck in frame: {ok}.")  # fmt: skip
    record(cid, params, oc, cap, notes, dest=R2)


# --- round 2, B: the backlash-robot head-throw variants ---------------------------------------
def bl_params(arm: str) -> dict:
    if arm == "02":  # 02's legs-only upward-take-off distance program (head params 0)
        return jc.locked_stand("distance", 1.75)["params"]
    with patched(jc, OUT=STANDBL):
        return jc.best_stand("distance_feet", 1.75, arm)["params"]


def stored_bl(width: float, toe: float) -> dict:
    rows = [r for r in json.loads(STANDGAP_BL.read_text())
            if near(r["limit"], 1.75) and near(r["width"], width) and near(r["toe"], toe)
            and not r["as_trained"]]  # fmt: skip
    assert len(rows) == 1, len(rows)
    return rows[0]


def b2_trial(arm: str, width: float) -> jm0.Leap:
    """A filmed backlash-bench trial (toe 0), checked against leap_research._standgap_bl
    (reference) and its stored row (standgap_bl.json for head free, the B7 edge test for head
    locked)."""
    k = (arm, width)
    if k in _B:
        return _B[k]
    p = bl_params(arm)
    Lp = jm0.trial(arm, 1.75, width, 0.0, params=p, backlash=True)
    refs = [("_standgap_bl", L._standgap_bl((p, 1.75, width, 0.0, False)))]
    if arm == "head":
        refs.append(("standgap_bl.json", stored_bl(width, 0.0)))
    elif arm == "locked":
        e = [r for r in r2_jsonl("B7_edge.jsonl", list) if r["arm"] == arm
             and near(r["width"], width) and near(r["toe"], 0.0)]  # fmt: skip
        refs.append(("cache/B7_edge.jsonl", e[0]))
    for what, ref in refs:
        bad = b_same(Lp.row, ref, skip=("objective", "arm", "as_trained", "limit"))
        assert not bad, (arm, width, what, bad)
    print(f"  {arm} {lm.cm(width)}: matches {', '.join(w for w, _ in refs)}", flush=True)
    _B[k] = Lp
    return Lp


def b7_search(procs: int) -> dict:
    """The head-locked search on the backlash robot (leap_research.standbl arm 'locked': the
    same 3 seeds and budget), and the head-free search re-run into cache/ to check it
    reproduces its stored files (23.0 cm at 1.75 A)."""

    def best(root: Path, arm: str) -> dict:
        out = {}
        for lim in L.BL_LIMITS:
            tag = "" if arm == "head" else "locked_"
            fs = sorted(root.glob(f"stand_distance_feet_{tag}{lim:.2f}A_s*.json"))
            bb = [json.loads(f.read_text())["best"] for f in fs]
            top = max(bb, key=lambda b: b["fitness"])
            out[f"{lim:.2f}A"] = dict(files=[rel(f) for f in fs],
                                      per_seed_cm=[round(b["fitness"] * 100, 2) for b in bb],
                                      best_cm=round(top["fitness"] * 100, 2),
                                      dist_trunk_cm=round(top["dist_trunk"] * 100, 2),
                                      rise_cm=round(top["com_rise"] * 100, 2),
                                      vz_to=round(top["com_vz_takeoff"], 3),
                                      flight_ms=round(top["flight_time"] * 1000))  # fmt: skip
        return out

    def make() -> dict:
        rerun = R2C / "standbl_head_rerun"
        with patched(jc, OUT=jc.OUT), patched(L, OUT=rerun):
            L.standbl(procs)
        with patched(jc, OUT=jc.OUT):
            L.standbl(procs, arm="locked")
        head, again = best(STANDBL, "head"), best(rerun / "standbl", "head")
        return dict(head_stored=head, head_rerun=again,
                    head_reproduced=all(head[k]["per_seed_cm"] == again[k]["per_seed_cm"]
                                        for k in head),
                    locked=best(STANDBL, "locked"))  # fmt: skip

    res = r2_json("B7_search.json", make)
    for k in ("head_stored", "head_rerun", "locked"):
        print(f"B7 search {k}: " + "; ".join(f"{lim} best {v['best_cm']} cm (per seed "
                                             f"{v['per_seed_cm']})" for lim, v in res[k].items()),
              flush=True)  # fmt: skip
    print(f"B7 head-free re-run reproduced: {res['head_reproduced']}", flush=True)
    return res


def b7_edge(procs: int) -> list[dict]:
    """Head free and head locked at 15 and 20 cm, toes GAP_TOES, reference setting."""
    combos = [(arm, w, toe) for arm in ("head", "locked") for w in (0.15, 0.20)
              for toe in jc.GAP_TOES]  # fmt: skip

    def make() -> list[dict]:
        rows = pool_map(L._standgap_bl, [(bl_params(a), 1.75, w, toe, False)
                                         for a, w, toe in combos], procs)  # fmt: skip
        return [dict(r, arm=a) for (a, _, _), r in zip(combos, rows, strict=True)]

    rows = r2_jsonl("B7_edge.jsonl", make)
    for r in rows:
        cmp_ = ""
        if r["arm"] == "head":
            bad = b_same(r, stored_bl(r["width"], r["toe"]), skip=("arm",))
            cmp_ = f" | vs standgap_bl.json: {bad or 'identical'}"
        print(f"B7 edge {r['arm']:6s} {lm.cm(r['width'])} toe {r['toe'] * 100:g} cm: "
              f"{says(r)}, first {r['jq_first']}, vz {r['jq_vz_to']:.3f}, rise "
              f"{r['jq_rise'] * 100:.2f} cm{cmp_}", flush=True)  # fmt: skip
    return rows


def b8_check() -> dict:
    """02's program on 02's own bench (ceiling.make_bench, no backlash) against its
    ceiling.parquet row, then the same program as jump_ceiling's HeadJump (head params 0)."""

    def same(a, b) -> bool:
        a, b = plain(a), plain(b)
        if isinstance(a, float) and isinstance(b, (int, float)) and b is not None:
            return abs(a - float(b)) < 1e-9
        return a == b

    def make() -> dict:
        import ceiling as C

        df = pd.read_parquet(HERE.parent / "02-duck-jump/data/ceiling.parquet")
        s = df[(df.objective == "distance") & (df.limit == 1.75)]
        s = s[s.flight.astype(bool) & (s.com_vz_takeoff > 0)]
        row = s.loc[s["dist_trunk"].idxmax()]
        legs = json.loads(row["params"])
        assert {**legs, **{n: 0.0 for n, *_ in jc.HEAD_PARAMS}} == bl_params("02")
        b = C.make_bench()
        r = C.evaluate(b, "distance", legs, 1.75)
        num = (bool, int, float, np.bool_, np.number)
        keys = [k for k in r if k in row.index and isinstance(r[k], num)]
        diff = {k: (plain(r[k]), plain(row[k])) for k in keys if not same(r[k], row[k])}
        _, HeadJump = jc._head_jump_cls()
        C.set_current(b, 1.75)
        h = C.simulate(b, HeadJump(bl_params("02")))
        hd = [k for k in ("dist_trunk", "com_rise", "com_vz_takeoff", "flight_time",
                          "t_takeoff") if not same(h[k], r[k])]  # fmt: skip
        return dict(row=dict(run=row["run"], seed=plain(row["seed"]), gen=plain(row["gen"]),
                             idx=plain(row["idx"])),
                    compared_keys=len(keys), differing=diff, headjump_differing=hd,
                    dist_trunk_cm=round(r["dist_trunk"] * 100, 2),
                    rise_cm=round(r["com_rise"] * 100, 2), vz_to=round(r["com_vz_takeoff"], 3),
                    flight_ms=round(r["flight_time"] * 1000))  # fmt: skip

    res = r2_json("B8_check.json", make)
    print(f"B8 02 program on 02's bench vs ceiling.parquet ({res['row']}): "
          f"{res['compared_keys']} keys, differing {res['differing'] or 'none'}; as HeadJump: "
          f"{res['headjump_differing'] or 'identical'}; dist_trunk {res['dist_trunk_cm']} cm",
          flush=True)  # fmt: skip
    return res


def r2_says(r: dict) -> str:
    """The measured outcome of a gap_trial row (its flags at the end of the trial)."""
    if r["jq_stayed"]:
        return "crossed and stayed"
    if r["fell_in_pit"]:
        return "fell into the pit"
    if r["jq_crossed"]:
        return "crossed, did not stay"
    return "did not cross and did not fall into the pit"


def b_says(Lp: jm0.Leap, lnd: dict) -> str:
    """The measured outcome, then the first body to touch."""
    r = Lp.row
    return (f"{r2_says(r)}; first touch {lnd['first_body'] or 'none'}"
            + (f" on the far {lnd['first_kind']}" if lnd["first_kind"] else "")
            + f" (take-off vz {r['jq_vz_to']:.2f} m/s)")  # fmt: skip


def b6() -> None:
    Lp = b2_trial("head", 0.20)
    cam = jm0.cam_for([Lp], jm0.GIF_SIZE)
    t1 = min(Lp.ft(Lp.i_first) + 1.1, Lp.t_end) if Lp.i_first is not None else Lp.t_end
    ok = in_frame([Lp], cam, jm0.GIF_SIZE, [Lp.ft(0) - 0.1], [t1])
    jm0.gif(Lp, path=R2 / "B6.gif", sub=BL_SUB)
    lnd = b_landing(Lp, backlash=True)
    oc = b_outcome(Lp, lnd, "jump0_media.trial(backlash=True) = leap_research._standgap_bl "
                   "reference (checked, and against data/research/standgap_bl.json), "
                   "landing_rank.landing")  # fmt: skip
    params = dict(current_A=1.75, gap_m=0.20, toe_m=0.0, start="standing at the edge",
                  seed=None, bench=BL_BENCH,
                  program="jump_ceiling.best_stand('distance_feet', 1.75, 'head') in "
                  "data/research/standbl")  # fmt: skip
    cap = (f"B4's head-throw program on the training robot (±1° backlash), no servo delay, "
           f"over {lm.cm(0.20)} at {lm.amps_txt(1.75)}: {b_says(Lp, lnd)}.")  # fmt: skip
    notes = ("B4 in the same style at 20 cm, toe 0. Matches its standgap_bl.json row and "
             "_standgap_bl. 0.25x from the program start to 1.1 s after the first touch. "
             f"Whole duck in frame (jump_media.fits): {ok}.")  # fmt: skip
    record("B6", params, oc, cap, notes, dest=R2)


def b2_pair(cid: str, other: str, search: dict | None, b8: dict | None) -> None:
    pair = [b2_trial("head", 0.15), b2_trial(other, 0.15)]
    lit, oth = pair
    cam = jm0.cam_for(pair, jm0.TILE, z=0.0)
    t_to = [Lp.ft(Lp.i_to if Lp.i_to is not None else 0) for Lp in pair]
    pre = max(tt - Lp.ft(0) for tt, Lp in zip(t_to, pair, strict=True)) + 0.3
    post = min(min(Lp.t_end - tt for tt, Lp in zip(t_to, pair, strict=True)) - 0.05, 2.2)
    ok = in_frame(pair, cam, jm0.TILE, [tt - pre for tt in t_to], [tt + post for tt in t_to])
    print(f"{cid}: whole duck in frame through the shot: {ok}", flush=True)
    st.write_gif(R2 / f"{cid}.gif", lambda: jm0.pair_frames(pair, card=False), width=960,
                 gif_fps=12)  # fmt: skip
    lnd = [b_landing(Lp, backlash=True) for Lp in pair]
    oc = {jm0.ARM_TXT[Lp.arm]: b_outcome(Lp, d, "jump0_media.trial(backlash=True) = "
                                         "leap_research._standgap_bl reference (checked), "
                                         "landing_rank.landing")
          for Lp, d in zip(pair, lnd, strict=True)}  # fmt: skip
    prog = {
        "locked": "jump_ceiling.best_stand('distance_feet', 1.75, 'locked') in "
        "data/research/standbl (the B7 head-locked search)",
        "02": "jump_ceiling.locked_stand('distance', 1.75): 02's best upward-take-off "
        "distance program in 02-duck-jump/data/ceiling.parquet, replayed unchanged",
    }
    params = dict(current_A=1.75, gap_m=0.15, toe_m=0.0, start="standing at the edge",
                  seed=None, bench=BL_BENCH,
                  program="jump_ceiling.best_stand('distance_feet', 1.75, 'head') in "
                  "data/research/standbl (B4)", other=prog[other])  # fmt: skip
    cap = (f"{lm.amps_txt(1.75)} standing leap over {lm.cm(0.15)} on the training robot (±1° "
           f"backlash): {jm0.ARM_TXT[lit.arm]} (B4) {b_says(lit, lnd[0])}; "
           f"{jm0.ARM_TXT[oth.arm]} {b_says(oth, lnd[1])}.")  # fmt: skip
    if other == "locked":
        h, k = search["head_stored"]["1.75A"], search["locked"]["1.75A"]
        oc["search_1.75A"] = dict(
            head_free_best_cm=h["best_cm"],
            head_locked_best_cm=k["best_cm"],
            head_locked_per_seed_cm=k["per_seed_cm"],
            head_free_rerun_reproduced=search["head_reproduced"],
        )
        extra = (f"Search on the backlash robot, distance_feet, 3 seeds, same budget: head free "
                 f"{h['best_cm']} cm (re-run reproduced: {search['head_reproduced']}), head "
                 f"locked {k['best_cm']} cm (per seed {k['per_seed_cm']}). Edge test: "
                 "cache/B7_edge.jsonl. ")  # fmt: skip
    else:
        oc["02_on_02_bench"] = b8
        extra = (f"The 02 program first replayed on 02's own bench: {b8['compared_keys']} "
                 f"ceiling.parquet keys compared, differing: {b8['differing'] or 'none'} "
                 f"(dist_trunk {b8['dist_trunk_cm']} cm); then moved unchanged to the backlash "
                 "bench. ")  # fmt: skip
    notes = (
        "Real time, then the take-off again at 0.25x (jump0_media.pair_frames, no title "
        "card); tiles aligned at take-off; lit tile: head free (B4's program). "
        + extra
        + f"Whole duck in frame (jump_media.fits) through each tile's film: {ok}."
    )
    record(cid, params, oc, cap, notes, dest=R2)


# --- round 2, C: more 25 cm jumps that clear the edge -----------------------------------------
def c2_rank(key: str, procs: int) -> tuple[list[dict], dict]:
    """The pool at 25 cm (landing_rank.json's stayed stand-start rows + round 1's stayed
    walk-start trials) re-run with the rule; seeds 325-334 x LIP_R added if fewer than 3 are
    clean. Rows ranked, and the counts."""
    lr = json.loads(LANDING_RANK.read_text())["rows"]
    src = [r for r in lr if r["key"] == key and near(r["width"], C_WIDTH)]
    assert all(r["cls"] == "j" and r["onnx"] == jm.onnx(key) for r in src)
    walk = [r for r in (json.loads(x) for x in (CACHE / f"walk_{key}.jsonl").open())
            if r["cls"][0] == "j"]  # fmt: skip
    jobs = [(key, C_WIDTH, r["runup"], r["seed"], "stand") for r in src]
    jobs += [(key, C_WIDTH, r["runup"], r["seed"], "walk") for r in walk]
    pool = r2_jsonl(f"C_pool_{key}.jsonl", lambda: pool_map(c_trial, jobs, procs))
    mism = 0
    for p, s in zip(pool, src + walk, strict=True):
        rise = s.get("rise", s.get("jq_rise"))
        if (p["cls"][0] != s["cls"][0] or p["first_body"] != s["first_body"]
                or p["max_tilt"] != s["max_tilt"] or p["jq_rise"] != rise):  # fmt: skip
            mism += 1
            print(f"  MISMATCH {key} s{s['seed']} R {s['runup']}: re-run {p['cls']} "
                  f"{p['first_body']} {p['max_tilt']} vs {s['cls']} {s['first_body']} "
                  f"{s['max_tilt']}", flush=True)  # fmt: skip
    cnt = dict(pool_stand=counts(pool[: len(src)]), pool_walk=counts(pool[len(src) :]),
               pool_rerun_mismatches=mism)  # fmt: skip
    rows = list(pool)
    if sum(r["clean"] for r in pool) < 3:
        ex = [(key, C_WIDTH, R, s, "stand") for s in C2_EXTRA_SEEDS for R in L.LIP_R]
        extra = r2_jsonl(f"C_extra_{key}.jsonl", lambda: pool_map(c_trial, ex, procs))
        cnt["extra_stand"] = counts(extra)
        rows += extra
    cnt["all"] = counts(rows)
    return sorted(rows, key=LR.clean_key), cnt


def c2_film(cid: str, procs: int) -> None:
    key, n, track = C2_IDS[cid]
    ranked, cnt = c2_rank(key, procs)
    r = ranked[n]
    a = cnt["all"]
    print(f"{cid}: {key} #{n + 1}: {r['start']} R {r['runup']:g} s{r['seed']}: {es_text(r)}; "
          f"clean {a['clean']}/{a['tried']}", flush=True)  # fmt: skip
    b = dict(width=r["width"], runup=r["runup"], seed=r["seed"], first_body=r["first_body"],
             rise=r["jq_rise"], max_tilt=r["max_tilt"])  # fmt: skip
    rank = (f"clean landing, #{n + 1} of {a['clean']} clean in {a['tried']}" if r["clean"] else
            f"NOT clean, #{n + 1} by rank ({a['clean']} clean in {a['tried']})")  # fmt: skip
    lines = (f"first touch {r['first_body']} · max tilt {r['max_tilt']:.0f}° in 2 s", rank)
    walk = r["start"] == "walk"
    head = (
        f"{jm.RUNS[key]['name']} · gap {r['width'] * 100:g} cm · "
        f"{'walk to R' if walk else 'run-up'} {r['runup']:g} m · seed {r['seed']}"
    )
    with patched(jm, OUT=R2):
        jm.hero(key, b, f"{cid}.gif", lines=lines, start=r["start"], shots=full_shots(track),
                head=head)  # fmt: skip
    o = jm.trial(key, r["width"], r["runup"], r["seed"], start=r["start"])
    cfg = {**L.CONFIGS["leap_v2_R1.2"], "runup": r["runup"], "leap": jm.onnx(key),
           "max_current": jm.RUNS[key]["amps"], "start": r["start"]}  # fmt: skip
    bad = refilm(o, L._trial_of(cfg, r["width"], r["seed"]), r)
    print(f"  {cid}: film vs pool row mismatches {bad or 'none'}", flush=True)
    oc = chain_outcome(r, "chain.py probe + record (as trained, backlash), landing_rank.landing "
                       "+ edge_strike")  # fmt: skip
    oc.update(
        clean=r["clean"],
        landing_rule=es_text(r),
        rank=n + 1,
        first_x_m=r3(r["first_x"]),
        face_touch=r["face_touch"],
        edge_bodies=r["edge_bodies"],
        counts=cnt,
        film_vs_pool_mismatch=bad,
        whole_duck_in_frame="asserted by jump_media.frames",
    )
    cap = (f"{jm.RUNS[key]['name']} over {lm.cm(C_WIDTH)}, "
           f"{'walk-back start' if walk else 'stand start'}: jumped and stayed, first touch "
           f"{r['first_body']} on the far {r['first_kind']}, max tilt {r['max_tilt']:.0f}° in "
           f"the 2 s after touch; {es_text(r)} (#{n + 1} of {a['clean']} clean, "
           f"{a['tried']} tried).")  # fmt: skip
    cam = ("jump_media.track_cam for the whole film (C7's camera)" if track else
           "C4's cameras: fixed wide shot through the sprint, fixed close shot from the last "
           "stride")  # fmt: skip
    extra = (f" + stand-start seeds {C2_EXTRA_SEEDS[0]}-{C2_EXTRA_SEEDS[-1]} x 13 run-ups "
             f"(cache/C_extra_{key}.jsonl)" if "extra_stand" in cnt else "")  # fmt: skip
    notes = (f"Pool: landing_rank.json's stayed stand-start rows at 25 cm + round 1's stayed "
             f"walk-start trials, re-run with record (cache/C_pool_{key}.jsonl, "
             f"{cnt['pool_rerun_mismatches']} re-run mismatches){extra}. {cam}; take-off - "
             f"{SLOW_LEAD:g} s to touch + {SLOW_TAIL:g} s at 0.25x, then real time to touch + "
             f"2 s. Film vs pool row: {bad or 'identical'}.{demo_note(key)}")  # fmt: skip
    record(cid, c_params(key, r, r["start"]), oc, cap, notes, dest=R2)


# --- round 2, the pick list -------------------------------------------------------------------
def pick_list() -> Path:
    mf = R2 / "manifest.json"
    man = json.loads(mf.read_text()) if mf.exists() else []
    out = ["# Round 2 candidates: pick list", "",
           "Built by `review_candidates.py` (round 2). Every number is measured by the filmed "
           "trial or read from the file named. Landing rule (landing_rank.edge_strike, fixed "
           "before ranking): clean = stayed, first far touch a foot on the far top, no far-face "
           "touch, no non-foot body on the landing box within 3 cm of the far edge for 0.5 s "
           "after the touch.", ""]  # fmt: skip
    es = R2C / "edge_strike_check.json"
    if es.exists():
        e = json.loads(es.read_text())
        out += ["## The rule on round 1's trials", ""]
        out += [f"- {c}: {e[c]['verdict']}" for c in ES_IDS]
        out += [f"- landing_rank.measure on C3 unchanged: {e['C3_measure_unchanged']}", ""]
    if (R2C / "A_sweep.jsonl").exists():
        cells = a2_cells(r2_jsonl("A_sweep.jsonl", list))
        out += ["## A: Part 2's leap, walk-back start (96 trials per cell)", "",
                "| cell | clean / tried | foot-first / stayed | far-face touch of stayed |",
                "|---|---|---|---|"]  # fmt: skip
        out += [
            f"| {k} | {c['clean']} / {c['tried']} | {c['foot_first_of_stayed']} / "
            f"{c['stayed']} | {c['face_touch_of_stayed']} |"
            for k, c in cells.items()
        ]
        out += [""]
    for name, title in (("B7_search.json", "B7 search"), ("B8_check.json", "B8 check")):
        if (R2C / name).exists():
            out += [f"## {title}", "", "```", (R2C / name).read_text(), "```", ""]
    if (R2C / "B7_edge.jsonl").exists():
        out += ["## B7 edge test (1.75 A, reference setting)", "",
                "| arm | gap | toe | outcome | first touch | vz m/s |",
                "|---|---|---|---|---|---|"]  # fmt: skip
        out += [
            f"| {r['arm']} | {lm.cm(r['width'])} | {r['toe'] * 100:g} cm | {r2_says(r)} | "
            f"{jm0.FIRST_TXT[r['jq_first']]} | {r['jq_vz_to']:.2f} |"
            for r in r2_jsonl("B7_edge.jsonl", list)
        ]
        out += [""]

    def cut(cid: str) -> str:
        if cid in C2_IDS:
            return "tracking (C7's)" if C2_IDS[cid][2] else "fixed wide, then close (C4's)"
        return {"A": "leap_media.hero (A5's)", "B": "fixed (B4's)"}[cid[0]]

    out += ["## Candidates", "", "| ID | file | kB | camera | caption |", "|---|---|---|---|---|"]
    out += [
        f"| {e['id']} | {Path(e['file']).name} | {e['size_kB']:.0f} | {cut(e['id'])} | "
        f"{e['caption']} |"
        for e in man
    ]
    have = {e["id"] for e in man}
    if (R2C / "A_sweep.jsonl").exists():
        cells = a2_cells(r2_jsonl("A_sweep.jsonl", list))
        for cid, (w, a) in A2_IDS.items():
            c = cells[f"{lm.cm(w)} {a:g} A"]
            if cid not in have and c["clean"] == 0:
                out += [
                    f"\n{cid} ({lm.cm(w)}, {a:g} A) not filmed: no clean trial in this cell "
                    f"(0 of {c['tried']}); cells with a clean trial are filmed instead."
                ]
    p = R2 / "PICK_LIST.md"
    p.write_text("\n".join(out) + "\n")
    print(f"pick list: {rel(p)}", flush=True)
    return p


def main2(ids: list[str], procs: int) -> None:
    R2.mkdir(parents=True, exist_ok=True)
    print(f"round 2 {ids} -> {rel(R2)}", flush=True)
    es_check(procs)  # the rule, checked before any ranking
    search = b8 = None
    if any(i in A2_IDS for i in ids):  # CPU first: sweeps and searches, then the renders
        a2_sweep(procs)
        for k, c in a2_cells(r2_jsonl("A_sweep.jsonl", list)).items():
            print(f"A cell {k}: clean {c['clean']}/{c['tried']}, foot-first "
                  f"{c['foot_first_of_stayed']}/{c['stayed']} stayed", flush=True)  # fmt: skip
    if "B7" in ids:
        search = b7_search(procs)
        b7_edge(procs)
    if "B8" in ids:
        b8 = b8_check()
    for key in C2_KEYS:
        if any(i in C2_IDS and C2_IDS[i][0] == key for i in ids):
            _, cnt = c2_rank(key, procs)
            print(f"C {key}: {json.dumps(cnt)}", flush=True)
    for cid in ids:
        if cid in A2_IDS:
            a2_film(cid, procs)
        elif cid == "B6":
            b6()
        elif cid == "B7":
            b2_pair("B7", "locked", search, None)
        elif cid == "B8":
            b2_pair("B8", "02", None, b8)
        elif cid in C2_IDS:
            c2_film(cid, procs)
    pick_list()


# --- main ------------------------------------------------------------------------------------
def main(only: str | None, procs: int) -> None:
    ids = [i for i in ALL if not only or i in only.split(",")]
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"candidates {ids} -> {rel(OUT)}", flush=True)
    for cid in ("B1", "C1", "C2"):  # copies first
        if cid in ids:
            {"B1": b_copy, "C1": lambda: c_copy("C1"), "C2": lambda: c_copy("C2")}[cid]()
    checked = c_checks(ids, procs)
    for cid in ("C4", "C5", "C7"):  # the walk-start sweeps before any render
        if cid in ids:
            c_sweep("e3" if cid == "C5" else "e4", procs)
    for cid in ids:
        if cid in ("A1", "A2"):
            a_copy(cid, procs)
        elif cid in A_RUNS:
            a_new(cid, procs)
        elif cid == "B2":
            b_pair("B2", ("c175_head", "c175_locked"))
        elif cid == "B3":
            b_pair("B3", ("c175_head", "still"))
        elif cid == "B4":
            b4()
        elif cid == "C3":
            c_ranked("C3", "e4", 0.25, "best_foot_first", procs, checked)
        elif cid == "C4":
            c_walk("C4", "e4", procs)
        elif cid == "C5":
            c_walk("C5", "e3", procs)
        elif cid == "C6":
            c_ranked("C6", "e4", 0.30, "winner", procs, checked)
        elif cid == "C7":
            c_walk("C7", "e4", procs, track=True)
    if "B5" in ids:  # the optional close-up last
        b5()
    print(f"manifest: {rel(MANIFEST)}", flush=True)


# the owner's picks (2026-12-03), round 2 -> the README's media
PICKS = {
    "A8": "media/leap/walkback_22cm.gif",
    "B6": "media/jump0/standing_20cm_backlash.gif",
    "B8": "media/jump0/head_vs_legs_only_15cm.gif",
    "C12": "media/jump/walkback_25cm.gif",
    "C13": "media/jump/walkback_25cm_tracked.gif",
}


def publish() -> None:
    """Copy the picked round-2 GIFs (render them first) to their README paths."""
    import shutil

    for cid, dst in PICKS.items():
        src = HERE / "data/review/candidates/round2" / f"{cid}.gif"
        if not src.exists():
            raise SystemExit(f"{cid}: {rel(src)} missing; run --only {cid} first")
        (HERE / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, HERE / dst)
        print(f"{cid} -> {dst} ({src.stat().st_size // 1024} kB)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--only", help="comma list of IDs (default: all of --round), e.g. A6,B7,C8")
    ap.add_argument("--round", type=int, default=2, choices=(1, 2), help="without --only")
    ap.add_argument("--procs", type=int, default=12, help="CPU workers (at most 12)")
    ap.add_argument("--publish", action="store_true", help="copy the picks (PICKS) into media/")
    a = ap.parse_args()
    if a.publish:
        publish()
        raise SystemExit(0)
    want = a.only.split(",") if a.only else list(ALL if a.round == 1 else ALL2)
    unknown = [i for i in want if i not in ALL + ALL2]
    if unknown:
        raise SystemExit(f"unknown IDs {unknown}")
    if any(i in ALL for i in want):
        main(",".join(i for i in want if i in ALL), min(a.procs, 12))
    if any(i in ALL2 for i in want):
        main2([i for i in ALL2 if i in want], min(a.procs, 12))
