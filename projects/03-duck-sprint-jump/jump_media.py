"""03 part 3, the leap-jump review package: E3 (leapspot v2 at 1.75 A, iteration 1500) and E4
(the same leap fine-tuned at 2.5 A, iteration 700: DEMO ONLY, sim only, the real XL330 may not
take 2.5 A). Every number drawn here is read from a log / jsonl under data/ (the fresh-seed
reports and checkpoint selections of jump_spot_select.sh, leap_research.py's research logs) or
from the code, or measured by the trial that is being filmed (chain.py, CPU as-trained sim).

Outputs, media/jump/ (part 1 media/ and part 2 media/leap/ are never touched):
  hero.gif, hero_1a75.gif, long.mp4, chart.png, stills/   (artifacts)
  training_chart.png, training.mp4, training.gif          (training)
  how_it_works.mp4                                         (how-it-works)
  explainer.mp4                                            (explainer)
  stack_map_jump.png                                       (skills)
then the zips data/package/rfs-03-duck-sprint-jump-jump-<theme>.zip, each < 30 MB.

  uv run --no-sync python jump_media.py [--only hero,long,chart,stills,training,how,explainer,
                                          stack,package]
"""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import common  # noqa: F401  (headless GL setup; import before mujoco)
from common import compose, theme, video

import chain
import leap_geometry as lg
import leap_media as lm
import leap_research as L
import matplotlib.pyplot as plt
import numpy as np
import sprint_films as sf
import sprint_media as sm  # noqa: F401  (sets 02's film kit project number to 03)
from kit02 import media as m02
from kit02 import story as st

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "media/jump"
PKG = DATA / "package"
SLUG = "rfs-03-duck-sprint-jump-jump"
MAX_MB = 30.0
DEMO = "2.5 A demo, sim only; the real XL330 may not take it"
ENV_CFG = HERE / "rfs_sprint_tasks/tasks/leap_env_cfg.py"
MDP = HERE / "rfs_sprint_tasks/tasks/mdp_leap.py"
FPS = st.FPS
SLOW = 0.25
WIDTHS = (0.20, 0.25, 0.30)
FRESH = (315, 320)  # the fresh seed sets of jump_spot_select.sh report (65 trials each)

RUNS = {
    "v2": dict(run="leap_any_1a75", it=1499, amps=1.75, name="first trained leap"),
    "e3": dict(run="leapspot2_1a75", it=1500, amps=1.75, name="1.75 A"),
    "e4": dict(run="leapspot2_2a5_demo", it=700, amps=2.5, name="2.5 A demo"),
}


def onnx(key: str, it: int | None = None) -> str:
    r = RUNS[key]
    return f"data/training/{r['run']}/iter_{r['it'] if it is None else it:04d}.onnx"


def tag(key: str) -> str:
    r = RUNS[key]
    return f"{r['name']} · it {r['it']}"


# --- logs ------------------------------------------------------------------------------------
GATE = re.compile(r"GATE stayed (\d+)/(\d+), up take-offs with x0 in \[2, 5\) cm (\d+)/\d+, "
                  r"median take-off vz ([+-][\d.]+) m/s, median rise ([\d.]+) cm")  # fmt: skip
REST = re.compile(r"at rest (\d+)/(\d+), run-up falls .*? (\d+)/\d+; first failed condition (.*)$")


def _blocks(path: Path, head: re.Pattern) -> dict:
    out, key = {}, None
    for ln in path.read_text().splitlines():
        m = head.search(ln)
        if m:
            key = m.groups()
            continue
        g, r = GATE.search(ln), REST.search(ln)
        if key is not None and g:
            out.setdefault(key, {}).update(stayed=int(g[1]), n=int(g[2]), spot=int(g[3]),
                                           vz=float(g[4]), rise=float(g[5]))  # fmt: skip
        if key is not None and r:
            fail = dict(kv.split(":") for kv in r[4].split())
            out.setdefault(key, {}).update(rest=int(r[1]), falls=int(r[3]),
                                           fail={k: int(v) for k, v in fail.items()})  # fmt: skip
    return out


@lru_cache
def report(key: str) -> dict:
    """{(width, seed0): {stayed, n, spot, vz, rise, rest, falls, fail}} of the fresh report."""
    r = RUNS[key]
    p = DATA / f"eval/{r['run']}/report_it{r['it']}.log"
    raw = _blocks(p, re.compile(r"== width ([\d.]+) seeds (\d+)"))
    return {(float(w), int(s)): v for (w, s), v in raw.items()}


@lru_cache
def select(key: str) -> dict:
    """{iteration: {seed0: {...}}} of the 130-trial checkpoint selection at 25 cm."""
    r = RUNS[key]
    raw = _blocks(DATA / f"eval/{r['run']}/select.log", re.compile(r"== iter_(\d+) seeds (\d+)"))
    out: dict = {}
    for (it, s), v in raw.items():
        out.setdefault(int(it), {})[int(s)] = v
    return out


def pooled(key: str, w: float) -> tuple[int, int]:
    rr = [report(key)[(w, s)] for s in FRESH]
    return sum(r["stayed"] for r in rr), sum(r["n"] for r in rr)


def rows(key: str, w: float, seed0: int, it: int | None = None, kind: str = "rep") -> list[dict]:
    r = RUNS[key]
    it = r["it"] if it is None else it
    if kind == "rep":
        p = DATA / f"research/rep_{r['run']}_it{it}_w{w:.2f}_s{seed0}.jsonl"
    else:
        p = DATA / f"research/sel_{r['run']}_iter_{it:04d}_s{seed0}.jsonl"
    rr = [json.loads(x) for x in p.open()]
    return sorted(rr, key=lambda x: (x["seed"], x["runup"]))


def grid_row(key: str, w: float, runup: float, seed: int, it: int | None = None,
             kind: str = "rep") -> dict:  # fmt: skip
    seed0 = (seed // 5) * 5
    return next(r for r in rows(key, w, seed0, it, kind)
                if r["seed"] == seed and abs(r["runup"] - runup) < 1e-9)  # fmt: skip


VERDICT = {"a": "no take-off", "b": "fell off the near edge", "c": "no lift (vz <= 0)",
           "d": "no flight", "e": "into the pit", "f": "feet hit the far face",
           "g": "no far touch", "h": "far top, COM not across", "i": "across, then fell in",
           "j": "jumped and stayed"}  # fmt: skip


def verdict(r: dict) -> tuple[str, str]:
    c = L.classify(r)[0]
    txt = VERDICT[c]
    if c == "j":
        txt += f" · rise {r['jq_rise'] * 100:.1f} cm"
        return txt, theme.FG
    return txt, theme.BAD if c in "befi" else theme.MUTED


# --- trials ----------------------------------------------------------------------------------
_TRIALS: dict = {}


def trial(key: str, w: float, runup: float, seed: int, it: int | None = None,
          currents: bool = False) -> dict:  # fmt: skip
    """chain.run of the leap (probe + replay) and its themed recording, cached. The themed run
    must reproduce the probe run (same summary outcome), else the film would not be the trial
    the numbers describe."""
    k = (key, w, runup, seed, it, currents)
    if k in _TRIALS:
        return _TRIALS[k]
    cfg = {**L.CONFIGS["leap_v2_R1.2"], "runup": runup, "leap": onnx(key, it),
           "max_current": RUNS[key]["amps"]}  # fmt: skip
    t = L._trial_of(cfg, w, seed)
    log: list = []
    import gap_scene as gs

    make = gs.make_sim
    if currents:

        def mk(*a, **kw):
            sim = make(*a, **kw)
            step = sim._physics_step

            def logged(cb):
                step(cb)
                log.append(np.asarray(sim.current, float).copy())

            sim._physics_step = logged
            return sim

        gs.make_sim = mk
    try:
        out = chain.run(t)
    finally:
        gs.make_sim = make
    row = L.replay(out, t)
    th = chain.run(replace(t, themed=True, probe=False))
    for f in ("crossed", "fell_in_pit", "at_rest"):
        assert bool(th["summary"][f]) == bool(out["summary"][f]), (k, f)
    film = m02.Film(th.pop("model"), th.pop("qpos"))
    o = dict(out, film=film, row=row, cur=np.asarray(log) if currents else None, key=key, w=w,
             runup=runup, seed=seed, it=RUNS[key]["it"] if it is None else it)  # fmt: skip
    o.pop("qpos", None)
    o.pop("model", None)
    edge = out["scene"]["edge_x"]
    st_ = out["steps"]
    o["t_sprint"] = lm.t_first(o, lambda s: s["phase"] == "sprint", 0.0)
    o["t_to"] = (next((s["t"] for s in st_ if s["com"][0] >= edge + row["to_com_x"]), None)
                 if "to_com_x" in row else None)  # fmt: skip
    o["t_touch"] = lm.t_first(o, lambda s: s["phase"] == "leap" and (s["landing"] or s["pit"]))
    o["t_rest"] = lm.t_calm(o) if out["summary"]["at_rest"] else None
    _TRIALS[k] = o
    return o


def times(o: dict) -> tuple[float, float, float]:
    """(take-off, first far touch, end) for filming; the end shows the at-rest test passing."""
    t_to = o["t_to"] if o["t_to"] is not None else lm.t_first(o, lambda s: s["phase"] == "leap")
    t_touch = o["t_touch"] if o["t_touch"] is not None else t_to + 0.3
    end = (o["t_rest"] + lg.REST_S + 0.3) if o["t_rest"] is not None else t_touch + 1.8
    return t_to, t_touch, min(end, lm.t_last(o))


def cams(o: dict, size, t_from: float) -> tuple[dict, dict, dict]:
    """Fixed side cameras (no tracking: the duck never leaves the frame): wide = the run-up and
    the gap, close = the gap, tail = the gap and wherever the duck ends up after t_from."""
    sc = o["scene"]
    x_end = max(max(float(s["base"][0]), float(s["com"][0])) for s in o["steps"]
                if s["t"] >= t_from)  # fmt: skip
    wide = lm.view_cam(sc["edge_x"] - o["runup"] - 0.15, sc["far_x"] + 0.45, 0.08, size, 1.15)
    close = lm.view_cam(sc["edge_x"] - 0.45, sc["far_x"] + 0.45, 0.09, size)
    tail = lm.view_cam(sc["edge_x"] - 0.45, max(sc["far_x"] + 0.45, x_end + 0.3), 0.09, size)
    return wide, close, tail


def pick(key: str, w: float = 0.25, seed0: int = FRESH[0], also: str | None = None) -> dict:
    """The first fresh-seed grid trial (seed, then run-up order) that jumped, stayed and came to
    rest; with `also`, the first such trial where that run did the same."""
    for r in rows(key, w, seed0):
        if not (L.classify(r)[0] == "j" and r["at_rest"]):
            continue
        if also is None:
            return r
        r2 = grid_row(also, w, r["runup"], r["seed"])
        if L.classify(r2)[0] == "j" and r2["at_rest"]:
            return r
    raise SystemExit(f"no stayed + at-rest trial for {key} at {w}")


# --- hero ------------------------------------------------------------------------------------
HERO = lm.HERO_SIZE
HT = lm.HERO_TEXT


def hero(key: str, r: dict, name: str) -> Path:
    o = trial(key, r["width"], r["runup"], r["seed"])
    t_to, t_touch, t_end = times(o)
    wide, close, tail = cams(o, HERO, t_touch)
    segs = [(o["t_sprint"], t_to - 0.15, 1.0, wide), (t_to - 0.15, t_touch + 0.3, SLOW, close),
            (t_touch + 0.3, t_end, 1.0, tail)]  # fmt: skip
    if lm.seconds_of(segs) < 6.0:
        segs.append((t_end, t_end + 6.0 - lm.seconds_of(segs), 1.0, tail))
    print(
        f"  {name}: {key} seed {r['seed']} R {r['runup']} {lm.seconds_of(segs):.1f} s", flush=True
    )
    head = f"{RUNS[key]['name']} · gap {r['width'] * 100:g} cm · run-up {r['runup']:g} m · " \
           f"it {RUNS[key]['it']}"  # fmt: skip
    row = o["row"]
    end_txt = (f"jumped · stayed · at rest\ntake-off vz {row['to_vz']:+.2f} m/s · rise "
               f"{o['summary']['jq_rise'] * 100:.1f} cm")  # fmt: skip

    def text(f, t, sp):
        s = lm.step_at(o, t)
        f = compose.label(f, head, pos="tl", size=HT, caps=True, color=theme.MUTED, margin=12)
        y = 12 + HT * 2
        if RUNS[key]["amps"] > 2.0:
            f = compose.label(f, DEMO, pos=(12, y), size=HT, caps=True, color=theme.MUTED)
            y += HT * 2
        slow = "" if sp == 1.0 else f" · {sp:g}x"
        live = (f"{lm.PHASE[s['phase']]}{slow}   d {s['d']:+.2f} m   vx {s['vx']:+.2f} m/s   "
                f"COM z {s['com'][2] * 100:.1f} cm")  # fmt: skip
        f = compose.label(f, live, pos=(12, y), size=HT + 1, mono=True)
        if t >= t_touch + 0.3:
            f = compose.label(f, end_txt, pos=(12, HERO[0] - 3 * HT - 20), size=HT, caps=True,
                              color=theme.ACCENT)  # fmt: skip
        return f

    OUT.mkdir(parents=True, exist_ok=True)
    return st.write_gif(OUT / name, lambda: lm.segment_frames(o, segs, HERO, text),
                        width=HERO[1], gif_fps=12)  # fmt: skip


# --- long: 1.75 A | 2.5 A demo, same seeds ---------------------------------------------------
TILE = (540, 639)
LONG = (720, 1280)
LONG_TRIALS = ((1.2, 315), (1.2, 316))  # the first two trials of the fresh grid (seed order)


def tile_frames(o: dict, t0: float, t1: float, cam: dict, speed: float, sec: float) -> list:
    n = round(sec * FPS)
    fr = list(o["film"].frames(t0, t1, TILE, cam, speed=speed, overlay=lm.edge_marks(o["scene"])))
    fr = fr[:n] + [fr[-1]] * max(0, n - len(fr))
    r = grid_row(o["key"], o["w"], o["runup"], o["seed"])
    assert L.classify(r) == L.classify({**o["summary"], **o["row"]}), (o["key"], r["seed"])
    txt, col = verdict(r)
    return [compose.label(f, txt, pos=(12, 44), size=16, caps=True, color=col) for f in fr]


def long_mp4() -> Path:
    def gen():
        yield from st.cards.title_card(st.NN, "1.75 A against the 2.5 A demo",
                                       f"Same seeds, same run-up. {DEMO}.", size=LONG, fps=FPS,
                                       seconds=2.5)  # fmt: skip
        for w in WIDTHS:
            for runup, seed in LONG_TRIALS:
                a, b = trial("e3", w, runup, seed), trial("e4", w, runup, seed)
                ta, tb = times(a), times(b)
                _, close, _ = cams(a, TILE, ta[1])
                x_end = max(float(s["base"][0]) for o, t in ((a, ta), (b, tb))
                            for s in o["steps"] if s["t"] >= t[1])  # fmt: skip
                sc = a["scene"]
                tail = lm.view_cam(sc["edge_x"] - runup - 0.15, max(sc["far_x"] + 0.45,
                                   x_end + 0.3), 0.08, TILE, 1.15)  # fmt: skip
                real = max(ta[2] - a["t_sprint"], tb[2] - b["t_sprint"])
                slow_sec = max((ta[1] + 0.3 - ta[0] + 0.15), (tb[1] + 0.3 - tb[0] + 0.15)) / SLOW
                for mode in ("real", "slow"):
                    if mode == "real":
                        fa = tile_frames(a, a["t_sprint"], a["t_sprint"] + real, tail, 1.0, real)
                        fb = tile_frames(b, b["t_sprint"], b["t_sprint"] + real, tail, 1.0, real)
                        how = "real time, run-up to rest"
                    else:
                        fa = tile_frames(a, ta[0] - 0.15, ta[1] + 0.3, close, SLOW, slow_sec)
                        fb = tile_frames(b, tb[0] - 0.15, tb[1] + 0.3, close, SLOW, slow_sec)
                        how = f"{1 / SLOW:g}x slow, take-off to first touch"
                    labels = [f"{tag('e3')}", f"{tag('e4')}"]
                    head = f"gap {w * 100:g} cm · run-up {runup:g} m · seed {seed} · {how}"
                    sa, na = pooled("e3", w)
                    sb, nb = pooled("e4", w)
                    foot = (f"fresh-seed grid at {w * 100:g} cm: 1.75 A stayed {sa}/{na}, 2.5 A "
                            f"demo stayed {sb}/{nb}")  # fmt: skip
                    for f in compose.side_by_side([fa, fb], labels=labels):
                        c = compose.letterbox(f, LONG)
                        c = compose.label(c, head, pos=(24, 28), size=20, caps=True)
                        c = compose.label(c, DEMO, pos=(24, 62), size=18, caps=True,
                                          color=theme.MUTED)  # fmt: skip
                        c = compose.label(c, foot, pos=(24, LONG[0] - 80), size=18, mono=True,
                                          color=theme.MUTED)  # fmt: skip
                        yield c
                print(f"  long.mp4: {w * 100:g} cm seed {seed}", flush=True)
        yield from st.cards.end_card(st.NN, size=LONG, fps=FPS, seconds=1.5)

    OUT.mkdir(parents=True, exist_ok=True)
    return video.write_mp4(OUT / "long.mp4", gen(), fps=FPS)


# --- charts ----------------------------------------------------------------------------------
def chart() -> Path:
    theme.apply_mpl()
    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=100)
    share = {k: [pooled(k, w)[0] / pooled(k, w)[1] for w in WIDTHS] for k in RUNS}
    xs = [w * 100 for w in WIDTHS]
    style = {"v2": (theme.DIM, "first trained leap (1.75 A)"), "e3": (theme.FG, "1.75 A, E3"),
             "e4": (theme.ACCENT, "2.5 A demo, E4")}  # fmt: skip
    for k, (col, lab) in style.items():
        ax.plot(xs, [100 * s for s in share[k]], color=col, lw=2.5, marker="o")
        theme.end_label(ax, xs[-1], 100 * share[k][-1], lab, col)
    theme.style_axes(ax)
    ax.set_xticks(xs)
    ax.set_xlabel("gap width (cm)")
    ax.set_ylabel("jumped and stayed (%)")
    ax.set_ylim(-3, 100)
    ax.set_xlim(xs[0] - 1, xs[-1] + 4)
    i25 = WIDTHS.index(0.25)
    ax.set_title(f"At 25 cm the 2.5 A demo jumps and stays {100 * share['e4'][i25]:.0f} %, "
                 f"1.75 A {100 * share['e3'][i25]:.0f} %, the first leap "
                 f"{100 * share['v2'][i25]:.0f} %", loc="left")  # fmt: skip
    n = pooled("e4", 0.25)[1]
    fig.text(0.01, 0.01, f"CPU as-trained sim, fresh seeds {FRESH[0]}-{FRESH[0] + 4} and "
             f"{FRESH[1]}-{FRESH[1] + 4} x 13 run-ups = {n} trials per point. {DEMO}.",
             color=theme.MUTED, fontsize=11)  # fmt: skip
    p = OUT / "chart.png"
    fig.savefig(p, facecolor=theme.BG)
    plt.close(fig)
    return p


def training_chart() -> Path:
    theme.apply_mpl()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.8, 6.0), dpi=100)
    out = {}
    for k, col in (("e3", theme.FG), ("e4", theme.ACCENT)):
        sel = select(k)
        its = sorted(sel)
        stayed = [sum(sel[i][s]["stayed"] for s in sel[i]) for i in its]
        n = [sum(sel[i][s]["n"] for s in sel[i]) for i in its]
        rise = [float(np.mean([sel[i][s]["rise"] for s in sel[i]])) for i in its]
        out[k] = (its, stayed, n)
        a1.plot(its, [100 * a / b for a, b in zip(stayed, n, strict=True)], color=col, lw=2)
        a2.plot(its, rise, color=col, lw=2)
        lab = f"{RUNS[k]['name']}"
        theme.end_label(a1, its[-1], 100 * stayed[-1] / n[-1], lab, col)
        theme.end_label(a2, its[-1], rise[-1], lab, col)
    for a, yl in ((a1, "jumped and stayed at 25 cm (%)"), (a2, "median rise (cm)")):
        theme.style_axes(a)
        a.set_xlabel("PPO iteration of the run")
        a.set_ylabel(yl)
    a1.set_ylim(0, 100)
    a2.set_ylim(bottom=0)
    e3, e4 = out["e3"], out["e4"]
    b3 = e3[1][e3[0].index(RUNS["e3"]["it"])]
    b4 = e4[1][e4[0].index(RUNS["e4"]["it"])]
    fig.suptitle(f"Selection grid at 25 cm: 1.75 A climbed from {e3[1][0]}/{e3[2][0]} to {b3}/"
                 f"{e3[2][0]} (it {RUNS['e3']['it']}); the 2.5 A demo from {e4[1][0]} to {b4} "
                 f"(it {RUNS['e4']['it']})", x=0.01, ha="left", fontsize=15)  # fmt: skip
    fig.text(0.01, 0.01, f"each point: 130 CPU trials (seeds 300-304 + 310-314 x 13 run-ups), "
             f"from data/eval/*/select.log; the 2.5 A run starts from the 1.75 A it "
             f"{RUNS['e3']['it']}. {DEMO}.", color=theme.MUTED, fontsize=10)  # fmt: skip
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    p = OUT / "training_chart.png"
    fig.savefig(p, facecolor=theme.BG)
    plt.close(fig)
    return p


# --- stills ----------------------------------------------------------------------------------
STILL = (720, 1280)


def stills(heroes: dict) -> list[Path]:
    out = []
    (OUT / "stills").mkdir(parents=True, exist_ok=True)
    for key, r in heroes.items():
        o = trial(key, r["width"], r["runup"], r["seed"])
        t_to, t_touch, t_end = times(o)
        com = np.array([s["com"] for s in o["steps"]])
        ts = np.array([s["t"] for s in o["steps"]])
        fl = (ts >= t_to) & (ts <= t_touch)
        t_apex = float(ts[fl][np.argmax(com[fl, 2])]) if fl.any() else t_to
        _, close, tail = cams(o, STILL, t_touch)
        for nm, t, cam in (("takeoff", t_to, close), ("flight", t_apex, close),
                           ("touch", t_touch, close), ("rest", t_end - 0.05, tail)):  # fmt: skip
            f = next(o["film"].frames(t, t + 0.05, STILL, cam, overlay=lm.edge_marks(o["scene"])))
            s = lm.step_at(o, t)
            f = compose.label(f, f"{RUNS[key]['name']} · {nm} · t {t - t_to:+.2f} s from "
                              f"take-off", pos="tl", size=22, caps=True, margin=20)  # fmt: skip
            f = compose.label(f, f"COM z {s['com'][2] * 100:.1f} cm   vx {s['vx']:+.2f} m/s",
                              pos=(20, 60), size=22, mono=True)  # fmt: skip
            if RUNS[key]["amps"] > 2.0:
                f = compose.label(f, DEMO, pos=(20, 100), size=18, caps=True, color=theme.MUTED)
            out.append(video.write_png(OUT / f"stills/{key}_{nm}.png", f))
    return out


# --- training film ---------------------------------------------------------------------------
TRAIN_CKPT = (("e3", 0), ("e3", 500), ("e3", 1000), ("e3", 1500), ("e4", 0), ("e4", 300),
              ("e4", 700))  # fmt: skip
TRAIN_TRIAL = (1.2, 300)  # a selection-grid trial (run-up, seed): its outcome is in sel_*.jsonl


def train_clip(key: str, it: int, size, sec: float | None = None) -> list[np.ndarray]:
    runup, seed = TRAIN_TRIAL
    o = trial(key, 0.25, runup, seed, it=it)
    r = grid_row(key, 0.25, runup, seed, it=it, kind="sel")
    t_to, t_touch, _ = times(o)
    _, close, _ = cams(o, size, t_touch)
    fr = list(o["film"].frames(t_to - 0.3, t_touch + 0.5, size, close, speed=0.5,
                               overlay=lm.edge_marks(o["scene"])))  # fmt: skip
    if sec is not None:
        n = round(sec * FPS)
        fr = fr[:n] + [fr[-1]] * max(0, n - len(fr))
    sel = select(key)[it]
    stayed, n = sum(v["stayed"] for v in sel.values()), sum(v["n"] for v in sel.values())
    rise = float(np.mean([v["rise"] for v in sel.values()]))
    txt, col = verdict(r)
    lab1 = f"{RUNS[key]['name']} · iteration {it}"
    lab2 = f"grid: stayed {stayed}/{n} · median rise {rise:.2f} cm"
    out = []
    for f in fr:
        f = compose.label(f, lab1, pos="tl", size=max(16, size[0] // 22), caps=True, margin=14)
        f = compose.label(f, lab2, pos=(14, 14 + size[0] // 11), size=max(14, size[0] // 26),
                          mono=True)  # fmt: skip
        f = compose.label(f, f"this trial: {txt}", pos="bl", size=max(14, size[0] // 26),
                          caps=True, color=col, margin=14)  # fmt: skip
        if RUNS[key]["amps"] > 2.0:
            f = compose.label(f, DEMO, pos=(14, 14 + 2 * size[0] // 11),
                              size=max(12, size[0] // 30), caps=True,
                              color=theme.MUTED)  # fmt: skip
        out.append(f)
    return out


def training_films() -> tuple[Path, Path]:
    def gen():
        yield from st.cards.title_card(st.NN, "how the leap learned",
                                       f"The same 25 cm trial (run-up {TRAIN_TRIAL[0]:g} m, seed "
                                       f"{TRAIN_TRIAL[1]}) at each checkpoint, 2x slow.",
                                       size=LONG, fps=FPS, seconds=2.5)  # fmt: skip
        for k, it in TRAIN_CKPT:
            for f in train_clip(k, it, LONG):
                yield m02.attribute(f)
            print(f"  training.mp4: {k} it {it}", flush=True)
        yield from st.cards.end_card(st.NN, size=LONG, fps=FPS, seconds=1.5)

    mp4 = video.write_mp4(OUT / "training.mp4", gen(), fps=FPS)
    quad = [("e3", 0), ("e3", 1500), ("e4", 0), ("e4", 700)]

    def make():
        clips = [train_clip(k, it, (360, 640), sec=3.0) for k, it in quad]
        return iter(compose.grid(clips, cols=2, highlight=3))

    gif = st.write_gif(OUT / "training.gif", make, width=960, gif_fps=12)
    return mp4, gif


# --- the explainer: one 2.5 A attempt, stage by stage ----------------------------------------
def explainer_data() -> dict:
    r = HEROES["e4"]
    o = trial("e4", r["width"], r["runup"], r["seed"], currents=True)
    m = o["film"].model
    import mujoco

    d = mujoco.MjData(m)
    trunk = m.body("trunk_base").id
    com = []
    for q in o["film"].qpos:
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        com.append(d.subtree_com[trunk].copy())
    com = np.asarray(com)
    from ducks import microduck as md

    vel = np.gradient(com, md.SIM_DT, axis=0)
    cur = o["cur"]
    n = min(len(com), len(cur))
    return dict(o=o, com=com[:n], vel=vel[:n], cur=cur[:n], lim=RUNS["e4"]["amps"],
                edge=o["scene"]["edge_x"], far=o["scene"]["far_x"])  # fmt: skip


HIP_L, HIP_R = 2, 11  # action / actuator order: left_hip_pitch, right_hip_pitch


def body_live(extra=None):
    def body(ax, c: st.Ctx):
        d = c.data["x"]
        i = min(max(c.p, 0), len(d["com"]) - 1)
        y = c.data["top"]
        rows_ = [("COM height", f"{d['com'][i, 2] * 100:5.1f} cm"),
                 ("COM vz", f"{d['vel'][i, 2]:+5.2f} m/s"),
                 ("COM vx", f"{d['vel'][i, 0]:+5.2f} m/s"),
                 ("COM past the edge",
                  f"{(d['com'][i, 0] - d['edge']) * 100:+6.1f} cm")]  # fmt: skip
        for k_, (nm, v) in enumerate(rows_):
            st.txt(ax, 24, y + k_ * 30, nm, 14, theme.MUTED)
            st.txt(ax, 300, y + k_ * 30, v, 14, theme.FG, mono=True)
        y += len(rows_) * 30 + 16
        st.txt(ax, 24, y, f"hip pitch current, limit {d['lim']:g} A", 13, theme.MUTED, caps=True)
        y += 26
        for k_, (nm, j) in enumerate((("left", HIP_L), ("right", HIP_R))):
            a = abs(float(d["cur"][i, j]))
            yy = y + k_ * 34
            st.txt(ax, 24, yy, nm, 14, theme.MUTED)
            ax.add_patch(plt.Rectangle((110, yy - 4), 330, 18, color=theme.PANEL, lw=0))
            ax.add_patch(plt.Rectangle((110, yy - 4), 330 * min(a / d["lim"], 1.0), 18,
                                       color=theme.ACCENT if a >= 0.98 * d["lim"] else theme.FG,
                                       lw=0))  # fmt: skip
            st.txt(ax, 455, yy, f"{a:4.2f} A", 14, theme.FG, mono=True)
        y += 2 * 34 + 14
        if extra is not None:
            extra(ax, c, y)

    return body


def explainer_chapters(d: dict) -> list[st.Chapter]:
    o = d["o"]
    row = o["row"]
    t_to, t_touch, t_end = times(o)
    size = st.DUCK
    wide, close, tail = cams(o, size, t_touch)
    film = o["film"]
    ov = lm.edge_marks(o["scene"])
    t_sw = lm.t_first(o, lambda s: s["phase"] == "leap", t_to)
    kick = "one attempt · 2.5 A demo"

    def clip(t0, t1, cam, sp):
        return lambda: st.film_clip(film, t0, t1, cam, speed=sp, overlay=ov)

    def spot(ax, c, y):
        x0 = row["to_com_x"] * 100
        st.txt(ax, 24, y, "take-off spot: COM past the edge", 13, theme.MUTED, caps=True)
        st.txt(ax, 24, y + 22, f"reward peak {sf.const(MDP, 'SPOT_X') * 100:g} cm", 13,
               theme.MUTED, caps=True)  # fmt: skip
        y += 22
        y += 30
        ax.add_patch(plt.Rectangle((24, y), 480, 14, color=theme.PANEL, lw=0))
        for xx in (2, 5):
            ax.plot([24 + xx / 8 * 480] * 2, [y - 4, y + 18], color=theme.LINE, lw=1)
        ax.add_patch(plt.Rectangle((24 + min(max(x0, 0), 8) / 8 * 480 - 3, y - 6), 6, 26,
                                   color=theme.ACCENT, lw=0))  # fmt: skip
        st.txt(ax, 24, y + 30, f"{x0:.1f} cm (scale 0-8 cm; lines at 2 and 5 cm)", 13, mono=True)

    def flight(ax, c, y):
        st.txt(ax, 24, y, f"flight {o['summary']['jq_flight_s'] * 1000:.0f} ms · rise "
               f"{o['summary']['jq_rise'] * 100:.2f} cm", 13, theme.FG, mono=True)  # fmt: skip
        st.txt(ax, 24, y + 26, f"take-off vz {row['to_vz']:+.2f} m/s", 13, theme.FG, mono=True)

    def land(ax, c, y):
        st.txt(ax, 24, y, f"first touch: {row['first_body']} on the far {row['first_kind']}",
               13, theme.FG, mono=True)  # fmt: skip
        st.txt(ax, 24, y + 26, f"  {row['first_x'] * 100:+.1f} cm past its edge", 13, theme.FG,
               mono=True)  # fmt: skip
        y += 26
        st.txt(ax, 24, y + 26, "at rest (COM < "
               f"{lg.REST_SPEED:g} m/s for {lg.REST_S:g} s): {bool(o['summary']['at_rest'])}",
               13, theme.FG, mono=True)  # fmt: skip

    key = lambda c: c.p  # noqa: E731
    gc = HERE / "chain.py"
    return [
        st.Chapter("Run-up", f"The 1.75 A sprint policy runs from {o['runup']:g} m. At a live "
                   f"distance of {lg.D_SWITCH:g} m the leap policy takes over; it sees that "
                   "distance in its command slot every step.", [sf.fn_ref(gc, "run")],
                   clip(o["t_sprint"], t_sw, wide, 1.0), body_live(), key=key, kicker=kick),
        st.Chapter("Last stride", "The leap policy crouches into its last stride and throws the "
                   "head up and forward; the hips push at the current limit.",
                   [sf.fn_ref(MDP, "jump_takeoff")],
                   clip(t_sw, t_to, close, SLOW), body_live(), key=key, kicker=kick),
        st.Chapter("Take-off", "The last run-up contact: COM moving up, from a spot just past the "
                   "edge (the take-off-spot reward pays for 2-5 cm).",
                   [sf.fn_ref(MDP, "jump_spot")], clip(t_to - 0.06, t_to + 0.06, close, 0.1),
                   body_live(spot), key=key, kicker=kick),
        st.Chapter("Flight", "Every part off the ground. The owner's jump needs at least 10 ms of "
                   "contact-free flight and the first touch on the far top.",
                   [sf.fn_ref(gc, "jump_quality")], clip(t_to, t_touch, close, SLOW),
                   body_live(flight), key=key, kicker=kick),
        st.Chapter("Landing", "First touch on the far top, then the sprint carries on and the duck "
                   "comes to rest.", [sf.fn_ref(gc, "summarise")],
                   clip(t_touch - 0.04, t_end, tail, 1.0), body_live(land), key=key,
                   kicker=kick),
    ]  # fmt: skip


def explainer() -> Path:
    p = OUT / "explainer.mp4"
    data = {"x": explainer_data()}
    chs = explainer_chapters(data["x"])
    st.film(p, chs, "the 25 cm leap, one attempt", f"{DEMO}. Stage by stage, with the live "
            "numbers of this trial.", data)  # fmt: skip
    return p


# --- how it works ----------------------------------------------------------------------------
def research_numbers() -> dict:
    """The research logs (leap_research.py, current_test.py) the how-it-works panels quote."""
    rd = DATA / "research"
    dec = (rd / "decompose.log").read_text().splitlines()
    i25 = next(i for i, ln in enumerate(dec) if ln.startswith("=== 25 cm"))
    v2 = next(ln for ln in dec[i25:] if ln.strip().startswith("leap_v2_R1.2")).split()[1:]
    bud = next(ln for ln in (rd / "budget.log").read_text().splitlines()
               if ln.startswith("leap_v2_R1.2")).split()  # fmt: skip
    lip = (rd / "lip.log").read_text().splitlines()
    cur = (rd / "current/report.log").read_text()
    stall = re.search(r"R ([\d.]+) ohm, kt ([\d.]+), vin ([\d.]+) V", Path(
        HERE / "current_test.py").read_text())  # fmt: skip
    return dict(v2_fail=dict(kv.split(":") for kv in v2), budget=bud, lip=lip[1:9], cur=cur,
                R=float(stall[1]), kt=float(stall[2]), vin=float(stall[3]))  # fmt: skip


def onnx_drift() -> float:
    """The first-update damage critic warm-up removes: max |action| difference over 20 random
    observations between the v2 leap (warm start) and E1 pilot 1's iteration 0 (after one PPO
    update with a critic trained on another reward)."""
    import onnxruntime as ort

    a = ort.InferenceSession(str(HERE / onnx("v2")))
    b = ort.InferenceSession(str(HERE / "data/training/leapspot_1a75_pilot/iter_0000.onnx"))
    n = a.get_inputs()[0].shape[1]
    m = 0.0
    for i in range(20):
        x = np.random.default_rng(i).normal(size=(1, n)).astype(np.float32)
        m = max(m, float(np.abs(a.run(None, {"obs": x})[0] - b.run(None, {"obs": x})[0]).max()))
    return m


def cm_(s: str) -> str:
    """budget.log's 'c' suffix (cm) spelled out."""
    return s.removesuffix("c") + " cm"


def text_body(lines_: list[str], mono_from: int = 0):
    def body(ax, c: st.Ctx):
        y = c.data["top"]
        for k_, ln in enumerate(lines_):
            y = (
                st.lines(
                    ax, 24, y, ln, 44 if k_ >= mono_from else 52, size=13, mono=k_ >= mono_from
                )
                + 10
            )

    return body


def how_chapters() -> list[st.Chapter]:
    rn = research_numbers()
    e4r, e3r = HEROES["e4"], HEROES["e3"]
    o4 = trial("e4", e4r["width"], e4r["runup"], e4r["seed"])
    o3 = trial("e3", e3r["width"], e3r["runup"], e3r["seed"])
    fail = next(r for r in rows("v2", 0.25, FRESH[0]) if L.classify(r)[0] == "f")
    ov_ = trial("v2", 0.25, fail["runup"], fail["seed"])
    size = st.DUCK

    def slow(o):
        t_to, t_touch, _ = times(o)
        _, close, _ = cams(o, size, t_touch)
        return lambda: st.film_clip(o["film"], t_to - 0.2, t_touch + 0.5, close, speed=SLOW,
                                    overlay=lm.edge_marks(o["scene"]))  # fmt: skip

    s4 = o4["summary"]
    f = rn["v2_fail"]
    b = rn["budget"]  # config n x0 z0 vx vz z@25 dz/dvx dz/dvz dz/dx0
    v2_25 = [report("v2")[(0.25, s)]["stayed"] for s in FRESH]
    e3_25, e4_25 = pooled("e3", 0.25), pooled("e4", 0.25)
    sel3 = select("e3")
    init3 = sum(v["stayed"] for v in sel3[0].values())
    best3 = sum(v["stayed"] for v in sel3[RUNS["e3"]["it"]].values())
    warm = re.search(r"the first (\d+) PPO updates train the critic only",
                     (DATA / "training/leapspot2_1a75_s42.log").read_text())[1]  # fmt: skip
    lo, hi = map(float, re.search(r"^SPOT2_WIDTHS = \(([\d.]+), ([\d.]+)\)",
                                  ENV_CFG.read_text(), re.M).groups())  # fmt: skip
    w_spot2, w_clear = sf.const(ENV_CFG, "W_SPOT2"), sf.const(ENV_CFG, "W_CLEAR")
    stall = rn["vin"] / rn["R"]
    hip = re.search(r"spot_p2  1.75 A .*?push hip_pitch ([\d.]+).*?\n\s*spot_p2  2.50 A .*?push "
                    r"hip_pitch ([\d.]+)", rn["cur"])  # fmt: skip
    return [
        st.Chapter("What counts as a jump", "Up at take-off, every part off the ground, the "
                   "first touch on the far platform's top (any part), and not a fall that strikes "
                   "a pit face and gets across. Measured every 5 ms from MuJoCo contacts.",
                   [sf.fn_ref(HERE / "chain.py", "jump_quality")], slow(o4),
                   text_body([f"this 2.5 A demo trial: take-off vz {s4['jq_vz_to']:+.2f} m/s, "
                              f"flight {s4['jq_flight_s'] * 1000:.0f} ms, first touch "
                              f"{s4['jq_first']}, rise {s4['jq_rise'] * 100:.2f} cm, stayed "
                              f"{bool(s4['jq_stayed'])}", DEMO], mono_from=0),
                   kicker="how it works"),
        st.Chapter("Why the first leap fell short", "The first trained leap (1.75 A) ran off the "
                   "edge with almost no lift: its feet hit the far face first, or the head "
                   "reached the top with the COM still short.",
                   ["data/research/decompose.log", "data/research/budget.log",
                    "data/research/lip.log"], slow(ov_),
                   text_body([f"25 cm, 10 seeds: stayed {f['j']}, far face first {f['f']}, far "
                              f"top but COM not across {f['h']}, no lift {f['c']}",
                              f"fresh grid at 25 cm: stayed {v2_25[0]}/65 and {v2_25[1]}/65",
                              f"COM ballistics from its take-off (vx {b[4]}, vz {b[5]} m/s): "
                              f"{cm_(b[6])} above the tops at the 25 cm far edge; +1 m/s vz "
                              f"adds {cm_(b[8])}, +1 m/s vx {cm_(b[7])}, 1 cm later take-off "
                              f"{b[9]} cm",
                              "stayed by take-off spot (COM past the edge): " +
                              "; ".join(ln.strip().replace("COM x0 ", "")
                                        for ln in rn["lip"][:5])]),
                   kicker="how it works"),
        st.Chapter("Three fixes", "A critic warm-up, so the first update no longer damages the "
                   "warm-started policy; a curriculum held at 20-30 cm gaps; and a reward for "
                   "taking off from the lip.", [sf.fn_ref(HERE / "rfs_sprint_tasks/tasks/warmup.py",
                                                          "install_critic_warmup"),
                                                sf.ref(ENV_CFG, r"^SPOT2_WIDTHS", "SPOT2_WIDTHS"),
                                                sf.ref(ENV_CFG, r"^W_SPOT2", "W_SPOT2")],
                   slow(o3),
                   text_body([f"without warm-up, one PPO update moved actions by up to "
                              f"{onnx_drift():.2f} rad; with it, {warm} critic-only updates and "
                              "the actor is bit-identical at iteration 0",
                              f"curriculum widths {lo * 100:g}-{hi * 100:g} cm; spot reward "
                              f"{w_spot2:g} units (= clearing the gap, {w_clear:g})",
                              f"selection grid at 25 cm: {init3}/130 at the start, {best3}/130 at "
                              f"it {RUNS['e3']['it']}; fresh seeds {e3_25[0]}/{e3_25[1]}"]),
                   kicker="how it works"),
        st.Chapter("What 2.5 A changes", "A demo only: the same leap fine-tuned with the servo "
                   "current limit raised from 1.75 A to 2.5 A. In the BAM servo model the "
                   "motor's stall current is below that, so the limit stops binding.",
                   [sf.ref(ENV_CFG, r"^DEMO_CURRENT_A", "DEMO_CURRENT_A"),
                    "data/research/current/report.log"], slow(o4),
                   text_body([f"stall current = {rn['vin']:g} V / {rn['R']:.3f} ohm = "
                              f"{stall:.2f} A",
                              f"push-hip time at the limit (best 1.75 A pilot policy): "
                              f"{float(hip[1]) * 100:.0f} % at 1.75 A, {float(hip[2]) * 100:.0f} "
                              "% at 2.5 A",
                              f"fresh seeds at 25 cm: 2.5 A demo stayed {e4_25[0]}/{e4_25[1]}, "
                              f"1.75 A {e3_25[0]}/{e3_25[1]}", DEMO]),
                   kicker="how it works"),
        st.Chapter("Result", "Jumped-and-stayed share against gap width on fresh seeds.",
                   ["media/jump/chart.png", "data/eval/*/report_*.log"],
                   lambda: st.still_clip(st.load_png(OUT / "chart.png"), 6.0),
                   text_body([f"{RUNS[k]['name']}: " + ", ".join(
                       f"{w * 100:g} cm {pooled(k, w)[0]}/{pooled(k, w)[1]}" for w in WIDTHS)
                       for k in RUNS] + [DEMO]), seconds=6.0, kicker="how it works"),
    ]  # fmt: skip


def how_it_works() -> Path:
    p = OUT / "how_it_works.mp4"
    st.film(p, how_chapters(), "how the duck learned to leap 25 cm",
            f"Measured in the CPU as-trained sim. {DEMO}.", {})  # fmt: skip
    return p


# --- skills: the jump stage's stack ---------------------------------------------------------
def stack_map() -> Path:
    gc, rr = HERE / "chain.py", HERE / "leap_research.py"
    sel = HERE / "jump_spot_select.sh"
    rows_ = [
        ("Sprint (1.75 A, it 1499)", "the frozen run-up policy, twist vx 0.4",
         "data/training/sprint_any_1a75/iter_1499.onnx", False),
        ("Hand-off", f"at live distance <= {lg.D_SWITCH:g} m the leap ONNX runs; the distance in "
         "command slot 51 every step", sf.fn_ref(gc, "run"), False),
        ("Leap policy (ONNX)", f"E3 {tag('e3')} · E4 {tag('e4')}",
         " · ".join(Path(onnx(k)).parent.name + "/" + Path(onnx(k)).name for k in ("e3", "e4")),
         True),
        ("BAM XL330 servos", "current limit 1.75 A (E3) or 2.5 A (E4 demo), +/-1 deg backlash",
         sf.ref(ENV_CFG, r"^DEMO_CURRENT_A", "DEMO_CURRENT_A"), False),
        ("The jump probe", "every 5 ms: contacts by box face, lowest point, COM; the owner's "
         "jump", sf.fn_ref(gc, "jump_quality"), False),
    ]  # fmt: skip
    train = [
        ("Reward v3 + take-off spot", f"spot reward {sf.const(ENV_CFG, 'W_SPOT2'):g}, clear "
         f"{sf.const(ENV_CFG, 'W_CLEAR'):g}, landed {sf.const(ENV_CFG, 'LANDED_W'):g} units",
         sf.fn_ref(MDP, "jump_spot")),
        ("Critic warm-up", "the first PPO updates train the critic only",
         sf.fn_ref(HERE / "rfs_sprint_tasks/tasks/warmup.py", "install_critic_warmup")),
        ("Selection", "130 CPU trials at 25 cm per checkpoint; report on 130 fresh",
         sel.name),
        ("Grids", "13 run-ups x 5 seeds per width, first failed condition", sf.fn_ref(rr, "lip")),
    ]  # fmt: skip
    W, H = 2000, 1000
    U = H / 40
    PT = 72 / 100
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    fig.patch.set_facecolor(theme.BG)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    def t(x, y, s, size=1.0, color=theme.FG, mono=False, **kw):
        ax.text(x, y, s, fontsize=size * U * PT, color=color, va="top",
                **(dict(family=theme.MONO_FAMILY) if mono else {}), **kw)  # fmt: skip

    def hair(x0, x1, y):
        ax.plot([x0, x1], [y, y], color=theme.LINE, lw=1)

    x0, xr = 60, 1180
    t(x0, 1.0 * U, f"#ROBOTICSFROMSCRATCH {st.NN}", 1.0, theme.MUTED, mono=True)
    t(x0, 2.4 * U, "Microduck leap: from run-up to landing", 2.2, weight="semibold")
    t(
        x0,
        5.2 * U,
        "Part 3 of 03: the jump stage on top of part 1's sprint (stack_map.png).",
        1.0,
        theme.MUTED,
    )
    top = 7.6 * U
    t(x0, top, "THE JUMP · 50 HZ", 1.0, theme.MUTED, mono=True)
    y = top + 1.7 * U
    for i, (name, what, where, lit) in enumerate(rows_, 1):
        hair(x0, xr - 60, y)
        if lit:
            ax.add_patch(plt.Rectangle((x0 - 24, y), 6, 3.75 * U, color=theme.ACCENT, lw=0))
        t(x0, y + 0.4 * U, f"{i:02d}", 1.0, theme.MUTED, mono=True)
        t(x0 + 70, y + 0.25 * U, name, 1.2, weight="semibold")
        t(x0 + 70, y + 1.55 * U, what, 1.0)
        t(x0 + 70, y + 2.6 * U, where, 0.9, theme.MUTED, mono=True)
        y += 3.75 * U
    hair(x0, xr - 60, y)
    t(xr, top, "TRAINING AND MEASURING", 1.0, theme.MUTED, mono=True)
    y = top + 1.7 * U
    for name, what, where in train:
        hair(xr, W - 60, y)
        t(xr, y + 0.25 * U, name, 1.2, weight="semibold")
        t(xr, y + 1.55 * U, what, 1.0)
        t(xr, y + 2.6 * U, where, 0.9, theme.MUTED, mono=True)
        y += 3.75 * U
    hair(xr, W - 60, y)
    t(x0, 36.5 * U, f"{DEMO}. Every number is read from the code when this page is drawn "
      "(jump_media.py).", 1.0, theme.MUTED)  # fmt: skip
    p = OUT / "stack_map_jump.png"
    fig.savefig(p, facecolor=theme.BG)
    plt.close(fig)
    return p


# --- the package -----------------------------------------------------------------------------
def package() -> list[Path]:
    J = OUT
    logs = [DATA / f"eval/{RUNS[k]['run']}/{f}" for k in RUNS
            for f in (f"report_it{RUNS[k]['it']}.log", "select.log", "best.json")]  # fmt: skip
    reps = [p for k in RUNS for p in sorted((DATA / "research").glob(
        f"rep_{RUNS[k]['run']}_it{RUNS[k]['it']}_*.jsonl"))]  # fmt: skip
    research = [
        DATA / "research" / n
        for n in ("decompose.log", "budget.log", "lip.log", "tuck_gated.log", "standgap_bl.log")
    ]
    research.append(DATA / "research/current/report.log")
    train = []
    for k in ("e3", "e4"):
        r = RUNS[k]["run"]
        for f in ("metrics.jsonl", "exports.jsonl", "init_export.json"):
            p = DATA / f"training/{r}/{f}"
            if p.exists():
                train.append((p, f"data/training/{r}/{f}"))
    themes = {
        "artifacts": [(J / n, n) for n in ("hero.gif", "hero_1a75.gif", "long.mp4", "chart.png")]
        + [(p, f"stills/{p.name}") for p in sorted((J / "stills").glob("*.png"))]
        + [(p, p.relative_to(HERE).as_posix()) for p in logs + reps + research if p.exists()],
        "training": [(J / n, n) for n in ("training.mp4", "training.gif", "training_chart.png")]
        + train + [(DATA / f"eval/{RUNS[k]['run']}/select.log",
                    f"data/eval/{RUNS[k]['run']}/select.log") for k in ("e3", "e4")],
        # part 1's sensor_map.png is the sprint's (distance slot 0): not the leap's, left out
        "how-it-works": [(J / "how_it_works.mp4", "how_it_works.mp4")],
        "explainer": [(J / "explainer.mp4", "explainer.mp4")],
        "skills": [(J / "stack_map_jump.png", "stack_map_jump.png"),
                   (HERE / "media/stack_map.png", "stack_map.png"),
                   (HERE / "media/skills.mp4", "skills.mp4"),
                   (HERE / "media/skills.gif", "skills.gif")],
    }  # fmt: skip
    PKG.mkdir(parents=True, exist_ok=True)
    out = []
    for th, items in themes.items():
        missing = [str(p) for p, _ in items if not Path(p).exists()]
        if missing:
            raise SystemExit(f"{th}: missing {missing}")
        path = PKG / f"{SLUG}-{th}.zip"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for p, n in items:
                z.write(p, n)
        mb = path.stat().st_size / 1e6
        print(f"{path.name}: {mb:.1f} MB, {len(items)} files", flush=True)
        if mb > MAX_MB:
            raise SystemExit(f"{path.name} is {mb:.1f} MB > {MAX_MB}")
        out.append(path)
    return out


HEROES: dict = {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="hero,long,chart,stills,training,how,explainer,stack,"
                    "package")  # fmt: skip
    want = set(ap.parse_args().only.split(","))
    OUT.mkdir(parents=True, exist_ok=True)
    HEROES["e4"] = pick("e4", also="e3")
    HEROES["e3"] = HEROES["e4"]
    print(
        f"hero trial: run-up {HEROES['e4']['runup']} m, seed {HEROES['e4']['seed']} "
        "(the first fresh 25 cm trial both runs jumped, stayed and rested)",
        flush=True,
    )
    if "chart" in want:
        print(chart(), training_chart(), flush=True)
    if "hero" in want:
        print(hero("e4", HEROES["e4"], "hero.gif"), hero("e3", HEROES["e3"], "hero_1a75.gif"))
    if "stills" in want:
        print(len(stills(HEROES)), "stills", flush=True)
    if "stack" in want:
        print(stack_map(), flush=True)
    if "training" in want:
        print(training_films(), flush=True)
    if "explainer" in want:
        print(explainer(), flush=True)
    if "how" in want:
        print(how_it_works(), flush=True)
    if "long" in want:
        print(long_mp4(), flush=True)
    if "package" in want:
        package()


if __name__ == "__main__":
    main()
