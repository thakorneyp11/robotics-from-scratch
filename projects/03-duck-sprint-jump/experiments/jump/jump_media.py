"""03 part 3, the leap-jump review package: E3 (leapspot v2 at 1.75 A, iteration 1500) and E4
(the same leap fine-tuned at 2.5 A, iteration 700: DEMO ONLY, sim only, the real XL330 may not
take 2.5 A). Every number drawn here is read from a log / jsonl under data/ (the fresh-seed
reports and checkpoint selections of jump_spot_select.sh, leap_research.py's research logs) or
from the code, or measured by the trial that is being filmed (chain.py, CPU as-trained sim).
The filmed trials are the landing rank's winners (landing_rank.py -> data/package/
landing_rank.json: per current and gap, the stayed fresh-seed trial with the least trunk tilt in
the 2 s after the first far touch); every close or tracked shot runs from the last run-up stride
to at least 2 s after that touch, with the whole duck checked in frame on every physics step.

Outputs, media/jump/ (part 1 media/ and part 2 media/leap/ are never touched):
  hero.gif, hero_1a75.gif, long.mp4, chart.png, stills/   (artifacts)
  training_chart.png, training.mp4, training.gif          (training)
  how_it_works.mp4                                         (how-it-works)
  explainer.mp4                                            (explainer)
  stack_map_jump.png                                       (skills)
then the zips data/package/rfs-03-duck-sprint-jump-jump-<theme>.zip, each < 30 MB.

  uv run --no-sync python -m experiments.jump.jump_media \
      [--only hero,long,chart,stills,training,how,explainer,
                                          stack,package,sheets]
(sheets: contact sheets of every film, data/package/sheets/, for review; not packaged)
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

import matplotlib.pyplot as plt
import numpy as np

from ..core import chain
from ..core.kit02 import media as m02
from ..core.kit02 import story as st
from ..core.paths import HERE
from ..leap import leap_geometry as lg
from ..leap import leap_media as lm
from ..leap import leap_research as L
from ..sprint import sprint_films as sf
from ..sprint import sprint_media as sm  # noqa: F401  (sets 02's film kit project number to 03)

DATA = HERE / "data"
EXP = HERE / "experiments"  # the moved sources, read by path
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
          currents: bool = False, *, start: str = "stand") -> dict:  # fmt: skip
    """chain.run of the leap (probe + replay) and its themed recording, cached. The themed run
    must reproduce the probe run (same summary outcome), else the film would not be the trial
    the numbers describe. start: chain.Trial's ("walk": walk back from the edge to R first)."""
    k = (key, w, runup, seed, it, currents) + (() if start == "stand" else (start,))
    if k in _TRIALS:
        return _TRIALS[k]
    cfg = {**L.CONFIGS["leap_v2_R1.2"], "runup": runup, "leap": onnx(key, it),
           "max_current": RUNS[key]["amps"]}  # fmt: skip
    if start != "stand":
        cfg["start"] = start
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


POST = 2.0  # every film runs at least this long past the first far touch (owner 2026-12-02)
TAIL = 0.25


def times(o: dict) -> tuple[float, float, float, float]:
    """(leap switch = the last run-up stride, take-off, first far touch, end) for filming; the
    end is POST + TAIL after the first touch (or the trial's own end, e.g. a fall into the pit)."""
    t_sw = lm.t_first(o, lambda s: s["phase"] == "leap", o["t_sprint"])
    t_to = o["t_to"] if o["t_to"] is not None else t_sw
    t_touch = o["t_touch"] if o["t_touch"] is not None else t_to + 0.3
    return t_sw, t_to, t_touch, min(t_touch + POST + TAIL, lm.t_last(o))


# --- the landing rank (landing_rank.py): each current's best landing per width ---------------
RANK = PKG / "landing_rank.json"
RULE = "landing rule: first touch a foot, trunk tilt < 45° for 2 s"


@lru_cache
def ranking() -> dict:
    if not RANK.exists():
        raise SystemExit(
            "missing data/package/landing_rank.json "
            "(uv run python -m experiments.jump.landing_rank)"
        )
    return json.loads(RANK.read_text())["groups"]


def best(key: str, w: float) -> dict:
    """The ranked winner of one current and width, with its group's rule outcome."""
    g = ranking()[f"{key}_w{w:.2f}"]
    return dict(g["winner"], met_rule=g["met_rule"], n_stayed=g["candidates"])


def landing_lines(b: dict) -> tuple[str, str]:
    a = f"first touch {b['first_body']} · max tilt {b['max_tilt']:.0f}° in 2 s"
    if b["met_rule"]:
        return a, f"best landing of {b['n_stayed']} stayed trials"
    return a, f"rule not met by any of {b['n_stayed']} stayed; lowest tilt"


def ranked_trial(key: str, b: dict, *, start: str = "stand") -> dict:
    """The filmed run of a ranked trial: it must be the trial landing_rank.py measured."""
    o = trial(key, b["width"], b["runup"], b["seed"], start=start)
    assert o["row"].get("first_body") == b["first_body"], (key, b["seed"], b["runup"])
    assert abs(o["summary"]["jq_rise"] - b["rise"]) < 1e-9, (key, b["seed"], b["runup"])
    assert times(o)[3] - times(o)[2] >= POST, (key, b["seed"], b["runup"])
    return o


# --- cameras: the whole duck stays in frame (checked on every physics step a shot shows) -----
MARGIN = 0.05  # of the frame height: every robot geom centre stays this far inside the frame
CAM_Z = 0.09


def gpos(o: dict) -> np.ndarray:
    """World positions of the robot's geoms at every recorded physics step."""
    if "gpos" not in o:
        import mujoco

        m = o["film"].model
        d = mujoco.MjData(m)
        ids = np.nonzero(m.geom_bodyid != 0)[0]
        g = np.empty((len(o["film"].qpos), len(ids), 3))
        for i, q in enumerate(o["film"].qpos):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            g[i] = d.geom_xpos[ids]
        o["gpos"] = g
    return o["gpos"]


def project(fovy: float, cam: dict, pts: np.ndarray, size) -> np.ndarray:
    """Pixel (u, v) of world points in MuJoCo's free camera (mjv_updateCamera's frame)."""
    az, el = np.radians(cam["azimuth"]), np.radians(cam["elevation"])
    fwd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    up = np.array([-np.sin(el) * np.cos(az), -np.sin(el) * np.sin(az), np.cos(el)])
    right = np.cross(fwd, up)
    v = pts - (np.asarray(cam["lookat"], float) - cam["distance"] * fwd)
    z = v @ fwd
    f = size[0] / 2 / np.tan(np.radians(fovy) / 2)
    return np.stack([size[1] / 2 + (v @ right) / z * f, size[0] / 2 - (v @ up) / z * f], -1)


def cam_at(cam: dict, i: int) -> dict:
    """The camera at physics step i (a tracked camera's lookat follows the smoothed trunk)."""
    if "xs" not in cam:
        return cam
    from ducks import microduck as md

    k = min(i // md.DECIMATION, len(cam["xs"]) - 1)
    return dict(cam["base"], lookat=(cam["xs"][k], cam["ys"][k], cam["base"]["lookat"][2]))


def fits(o: dict, cam: dict, t0: float, t1: float, size) -> bool:
    from ducks import microduck as md

    g = gpos(o)
    fovy = float(o["film"].model.vis.global_.fovy)
    i0, i1 = max(int(t0 / md.SIM_DT), 0), min(int(np.ceil(t1 / md.SIM_DT)) + 1, len(g))
    mx = MARGIN * size[0]
    for i in range(i0, i1):
        uv = project(fovy, cam_at(cam, i), g[i], size)
        if (uv[:, 0].min() < mx or uv[:, 0].max() > size[1] - mx or uv[:, 1].min() < mx
                or uv[:, 1].max() > size[0] - mx):  # fmt: skip
            return False
    return True


def fixed_cam(o: dict, t0: float, t1: float, size, x0: float | None = None,
              x1: float | None = None) -> dict:  # fmt: skip
    """A fixed side camera over [x0, x1] and the duck's own x range in [t0, t1], at the duck's
    mean y, widened until the whole duck stays in frame through the shot."""
    from ducks import microduck as md

    g = gpos(o)[max(int(t0 / md.SIM_DT), 0) : int(np.ceil(t1 / md.SIM_DT)) + 1]
    lo, hi = float(g[..., 0].min()), float(g[..., 0].max())
    lo, hi = min(lo, x0) if x0 is not None else lo, max(hi, x1) if x1 is not None else hi
    y = float(g[..., 1].mean())
    for pad in np.arange(0.25, 2.0, 0.05):
        cam = lm.view_cam(lo - pad, hi + pad, CAM_Z, size)
        cam["lookat"] = (cam["lookat"][0], y, CAM_Z)
        if fits(o, cam, t0, t1, size):
            return cam
    raise SystemExit(f"no fixed camera holds the duck in [{t0:.2f}, {t1:.2f}] s")


def track_cam(o: dict, t0: float, t1: float, size, span: float = 0.8) -> dict:
    """A side camera following the trunk (0.4 s moving average of the 20 ms steps' base x and
    y), widened until the whole duck stays in frame through [t0, t1]."""
    b = np.array([s["base"][:2] for s in o["steps"]], float)
    k = max(1, round(0.4 / lm.DT))
    pad = np.pad(b, ((k // 2, k - k // 2 - 1), (0, 0)), mode="edge")
    xy = np.stack([np.convolve(pad[:, j], np.ones(k) / k, "valid") for j in (0, 1)], -1)
    for sp in span * 1.1 ** np.arange(12):
        cam = dict(base=lm.view_cam(0.0, float(sp), CAM_Z, size), xs=xy[:, 0], ys=xy[:, 1])
        if fits(o, cam, t0, t1, size):
            return cam
    raise SystemExit(f"no tracked camera holds the duck in [{t0:.2f}, {t1:.2f}] s")


def frames(o: dict, t0: float, t1: float, size, cam: dict, speed: float = 1.0,
           attrib: bool = True):  # fmt: skip
    """Frames of sim time [t0, t1) at `speed` (true slow motion: denser physics states) from a
    fixed or tracked camera; the camera must hold the duck (fits) over the shot."""
    assert fits(o, cam, t0, t1, size), (o["key"], o["seed"], t0, t1)
    film, ov = o["film"], lm.edge_marks(o["scene"])
    if "xs" not in cam:
        yield from film.frames(t0, t1, size, cam, speed=speed, overlay=ov, attrib=attrib)
        return
    from common import render

    import mujoco

    d = mujoco.MjData(film.model)
    c = render.free_camera(**cam["base"])
    with render.Renderer(film.model, size, camera=c) as r:
        for i in phys_of(o, t0, t1, speed):
            d.qpos[:] = film.qpos[i]
            mujoco.mj_forward(film.model, d)
            c.lookat[:] = cam_at(cam, i)["lookat"]
            r.update(d)
            img = m02.draw2d(r._r.render().copy(), r.scene, ov(i), size)
            yield m02.attribute(img) if attrib else img


def phys_of(o: dict, t0: float, t1: float, speed: float) -> list[int]:
    from ducks import microduck as md

    n = max(1, round((t1 - t0) / speed * FPS))
    last = len(o["film"].qpos) - 1
    return [min(max(int(round((t0 + j * speed / FPS) / md.SIM_DT)), 0), last) for j in range(n)]


def clip(o: dict, t0: float, t1: float, cam: dict, speed: float, size=None) -> st.Clip:
    """A story chapter's duck side (st.film_clip, with the in-frame check and tracking)."""
    size = size or st.DUCK
    idx = phys_of(o, t0, t1, speed)
    tag = "real time" if speed == 1 else f"slow motion {speed:g}x"
    return st.Clip(frames(o, t0, t1, size, cam, speed), len(idx),
                   lambda j: idx[min(j, len(idx) - 1)], tag)  # fmt: skip


def seg_frames(o: dict, segs: list, size, text):
    """(t0, t1, speed, cam) shots of one trial; text(frame, t, speed) labels each frame."""
    for t0, t1, sp, cam in segs:
        for j, f in enumerate(frames(o, t0, t1, size, cam, sp)):
            yield text(f, t0 + j * sp / FPS, sp)


# --- hero ------------------------------------------------------------------------------------
HERO = lm.HERO_SIZE
HT = lm.HERO_TEXT


def hero(key: str, b: dict, name: str, *, lines: tuple[str, str] | None = None,
         start: str = "stand", shots=None, head: str | None = None) -> Path:  # fmt: skip
    """The whole run-jump in real time on a fixed wide camera (start to touch + 2 s), then the
    last stride to touch + 2 s again in 4x slow motion on a tracked camera. Keyword-only
    overrides (defaults: the above): lines = the two landing lines, start = chain.Trial's,
    shots(o) -> the (t0, t1, speed, cam) shots, head = the top line."""
    o = ranked_trial(key, b, start=start)
    t_sw, t_to, t_touch, t_end = times(o)
    sc = o["scene"]
    if shots is None:
        wide = fixed_cam(o, o["t_sprint"], t_end, HERO, sc["edge_x"] - o["runup"] - 0.1,
                         sc["far_x"] + 0.45)  # fmt: skip
        close = track_cam(o, t_sw, t_end, HERO)
        segs = [(o["t_sprint"], t_end, 1.0, wide), (t_sw, t_end, SLOW, close)]
    else:
        segs = shots(o)
    print(f"  {name}: {key} seed {b['seed']} R {b['runup']} {lm.seconds_of(segs):.1f} s",
          flush=True)  # fmt: skip
    head = head or (f"{RUNS[key]['name']} · gap {b['width'] * 100:g} cm · run-up "
                    f"{b['runup']:g} m · seed {b['seed']}")  # fmt: skip
    s_ = o["summary"]
    done = (f"jumped · stayed{' · at rest' if s_['at_rest'] else ''} · rise "
            f"{s_['jq_rise'] * 100:.1f} cm")  # fmt: skip
    l1, l2 = lines or landing_lines(b)

    def text(f, t, sp):
        s = lm.step_at(o, t)
        f = compose.label(f, head, pos="tl", size=HT, caps=True, color=theme.MUTED, margin=12)
        y = 12 + HT * 2
        if RUNS[key]["amps"] > 2.0:
            f = compose.label(f, DEMO, pos=(12, y), size=HT, caps=True, color=theme.MUTED)
            y += HT * 2
        slow = "" if sp == 1.0 else f" · {sp:g}x"
        live = (f"{lm.PHASE[s['phase']]}{slow}  vx {s['vx']:+.2f} m/s  COM z "
                f"{s['com'][2] * 100:4.1f} cm  tilt {s['tilt']:3.0f}°")  # fmt: skip
        f = compose.label(f, live, pos=(12, y), size=HT + 1, mono=True)
        if t >= t_touch:
            f = compose.label(f, f"touch {t - t_touch:+.2f} s", pos=(12, y + HT * 2),
                              size=HT + 1, mono=True, color=theme.MUTED)  # fmt: skip
            yb = HERO[0] - 12 - HT
            # over the light platform: backed, else unreadable
            f = compose.label(f, l2, pos=(12, yb), size=HT, color=theme.MUTED, backing=True)
            f = compose.label(f, l1, pos=(12, yb - HT * 2), size=HT, mono=True, backing=True)
            f = compose.label(f, done, pos=(12, yb - HT * 4), size=HT, caps=True,
                              color=theme.ACCENT, backing=True)  # fmt: skip
        return f

    OUT.mkdir(parents=True, exist_ok=True)
    return st.write_gif(OUT / name, lambda: seg_frames(o, segs, HERO, text), width=HERO[1],
                        gif_fps=12)  # fmt: skip


# --- long: each current's best landing at 20 / 25 / 30 cm ------------------------------------
TILE = (540, 639)
LONG = (720, 1280)
LT = 18  # >= 1/40 of the 720 px frame


def tile_frames(o: dict, b: dict, shots: list, sec: float) -> list:
    """One tile: (t0, t1, speed, cam) shots padded to `sec`, the verdict and landing labelled."""
    fr = [f for t0, t1, sp, cam in shots for f in frames(o, t0, t1, TILE, cam, sp)]
    n = round(sec * FPS)
    fr = fr[:n] + [fr[-1]] * max(0, n - len(fr))
    r = grid_row(o["key"], o["w"], o["runup"], o["seed"])
    assert L.classify(r) == L.classify({**o["summary"], **o["row"]}), (o["key"], r["seed"])
    txt, col = verdict(r)
    l1, l2 = landing_lines(b)
    out = []
    for f in fr:
        f = compose.label(f, txt, pos=(12, 44), size=LT, caps=True, color=col)
        # above the bottom-right attribution, backed over the light platform
        f = compose.label(f, l1, pos=(12, TILE[0] - 40 - 3 * LT), size=LT, mono=True,
                          backing=True)  # fmt: skip
        out.append(compose.label(f, l2, pos=(12, TILE[0] - 40 - LT), size=LT, color=theme.MUTED,
                                 backing=True))  # fmt: skip
    return out


def long_mp4() -> Path:
    def gen():
        yield from st.cards.title_card(st.NN, "each current's best landing",
                                       "Fresh seeds; per gap, the stayed trial with the least "
                                       f"trunk tilt in the 2 s after touch. {DEMO}.", size=LONG,
                                       fps=FPS, seconds=3.0)  # fmt: skip
        for w in WIDTHS:
            pair = []
            for k in ("e3", "e4"):
                b = best(k, w)
                o = ranked_trial(k, b)
                t_sw, _, _, t_end = times(o)
                sc = o["scene"]
                wide = fixed_cam(o, o["t_sprint"], t_end, TILE, sc["edge_x"] - o["runup"] - 0.1,
                                 sc["far_x"] + 0.45)  # fmt: skip
                close = track_cam(o, t_sw, t_end, TILE)
                pair.append((o, b, [(o["t_sprint"], t_end, 1.0, wide)],
                             [(t_sw, t_end, SLOW, close)]))  # fmt: skip
            for mode in ("real", "slow"):
                i = 2 if mode == "real" else 3
                sec = max(lm.seconds_of(p[i]) for p in pair)
                tiles = [tile_frames(p[0], p[1], p[i], sec) for p in pair]
                how = ("real time, run-up to touch + 2 s" if mode == "real"
                       else f"{1 / SLOW:g}x slow, last stride to touch + 2 s")  # fmt: skip
                labels = [f"{RUNS[p[0]['key']]['name']} · seed {p[1]['seed']} · run-up "
                          f"{p[1]['runup']:g} m" for p in pair]  # fmt: skip
                head = f"gap {w * 100:g} cm · {how}"
                sa, na = pooled("e3", w)
                sb, nb = pooled("e4", w)
                foot = (
                    f"fresh seeds at {w * 100:g} cm: 1.75 A stayed {sa}/{na}, 2.5 A demo {sb}/{nb}"
                )
                for f in compose.side_by_side(tiles, labels=labels, label_size=LT):
                    c = compose.letterbox(f, LONG)
                    c = compose.label(c, head, pos=(24, 28), size=20, caps=True)
                    c = compose.label(c, DEMO, pos=(24, 62), size=LT, caps=True,
                                      color=theme.MUTED)  # fmt: skip
                    c = compose.label(c, foot, pos=(24, LONG[0] - 80), size=LT, mono=True,
                                      color=theme.MUTED)  # fmt: skip
                    c = compose.label(c, RULE, pos=(24, LONG[0] - 48), size=LT, mono=True,
                                      color=theme.MUTED)  # fmt: skip
                    yield c
            print(f"  long.mp4: {w * 100:g} cm", flush=True)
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
    for old in (OUT / "stills").glob("*.png"):
        old.unlink()
    for key, b in heroes.items():
        o = ranked_trial(key, b)
        t_sw, t_to, t_touch, t_end = times(o)
        com = np.array([s["com"] for s in o["steps"]])
        ts = np.array([s["t"] for s in o["steps"]])
        fl = (ts >= t_to) & (ts <= t_touch)
        t_apex = float(ts[fl][np.argmax(com[fl, 2])]) if fl.any() else t_to
        close = track_cam(o, t_sw, t_end, STILL)
        for nm, t in (("takeoff", t_to), ("flight", t_apex), ("touch", t_touch),
                      ("after_landing", t_touch + POST)):  # fmt: skip
            f = next(frames(o, t, t + 0.05, STILL, close))
            s = lm.step_at(o, t)
            when = (f"t {t - t_to:+.2f} s from take-off" if nm != "after_landing"
                    else f"touch + {POST:g} s")  # fmt: skip
            f = compose.label(f, f"{RUNS[key]['name']} · {nm.replace('_', ' ')} · {when}",
                              pos="tl", size=22, caps=True, margin=20)  # fmt: skip
            f = compose.label(f, f"COM z {s['com'][2] * 100:.1f} cm   vx {s['vx']:+.2f} m/s   "
                              f"tilt {s['tilt']:.0f}°", pos=(20, 60), size=22,
                              mono=True)  # fmt: skip
            if RUNS[key]["amps"] > 2.0:
                f = compose.label(f, DEMO, pos=(20, 100), size=18, caps=True, color=theme.MUTED)
            if nm == "after_landing":
                l1, l2 = landing_lines(b)
                f = compose.label(f, l1, pos=(20, STILL[0] - 80), size=22, mono=True,
                                  backing=True)  # fmt: skip
                f = compose.label(f, l2, pos=(20, STILL[0] - 44), size=20, color=theme.MUTED,
                                  backing=True)  # fmt: skip
            out.append(video.write_png(OUT / f"stills/{key}_{nm}.png", f))
    return out


# --- training film ---------------------------------------------------------------------------
TRAIN_CKPT = (("e3", 0), ("e3", 500), ("e3", 1000), ("e3", 1500), ("e4", 0), ("e4", 300),
              ("e4", 700))  # fmt: skip
TRAIN_SPEED = 0.5


def train_trial() -> tuple[float, int]:
    """(run-up, seed) of the training film: the 2.5 A demo's best 25 cm landing."""
    b = best("e4", 0.25)
    return b["runup"], b["seed"]


def train_clip(key: str, it: int, size, sec: float | None = None) -> list[np.ndarray]:
    runup, seed = train_trial()
    o = trial(key, 0.25, runup, seed, it=it)
    t_sw, _, _, t_end = times(o)
    fr = list(frames(o, t_sw, t_end, size, track_cam(o, t_sw, t_end, size), TRAIN_SPEED))
    if sec is not None:
        n = round(sec * FPS)
        fr = fr[:n] + [fr[-1]] * max(0, n - len(fr))
    sel = select(key)[it]
    stayed, n = sum(v["stayed"] for v in sel.values()), sum(v["n"] for v in sel.values())
    rise = float(np.mean([v["rise"] for v in sel.values()]))
    txt, col = verdict({**o["summary"], **o["row"]})  # this checkpoint's own run of the trial
    lab1 = f"{RUNS[key]['name']} · iteration {it}"
    lab2 = f"selection grid: stayed {stayed}/{n} · median rise {rise:.2f} cm"
    big, small = max(18, size[0] // 22), max(18, size[0] // 26)
    out = []
    for f in fr:
        f = compose.label(f, lab1, pos="tl", size=big, caps=True, margin=14)
        f = compose.label(f, lab2, pos=(14, 14 + size[0] // 11), size=small, mono=True)
        f = compose.label(f, f"this trial: {txt}", pos="bl", size=small, caps=True, color=col,
                          margin=14, backing=True)  # fmt: skip
        if RUNS[key]["amps"] > 2.0:
            f = compose.label(f, DEMO, pos=(14, 14 + 2 * size[0] // 11), size=small,
                              color=theme.MUTED)  # fmt: skip
        out.append(f)
    return out


def training_films() -> tuple[Path, Path]:
    runup, seed = train_trial()
    b = best("e4", 0.25)
    pick_ = ("best landing" if b["met_rule"] else
             f"least-tilted landing; no stayed trial met the {RULE}")  # fmt: skip

    def gen():
        yield from st.cards.title_card(st.NN, "how the leap learned",
                                       f"One 25 cm trial (seed {seed}, run-up {runup:g} m: the "
                                       f"2.5 A demo's {pick_}) at each checkpoint, "
                                       f"{1 / TRAIN_SPEED:g}x slow, last stride to touch + "
                                       f"{POST:g} s.", size=LONG, fps=FPS,
                                       seconds=3.0)  # fmt: skip
        for k, it in TRAIN_CKPT:
            for f in train_clip(k, it, LONG):
                yield m02.attribute(f)
            print(f"  training.mp4: {k} it {it}", flush=True)
        yield from st.cards.end_card(st.NN, size=LONG, fps=FPS, seconds=1.5)

    mp4 = video.write_mp4(OUT / "training.mp4", gen(), fps=FPS)
    quad = [("e3", 0), ("e3", 1500), ("e4", 0), ("e4", 700)]

    def make():
        clips = [train_clip(k, it, (360, 640)) for k, it in quad]
        return iter(compose.grid(clips, cols=2, highlight=3))

    gif = st.write_gif(OUT / "training.gif", make, width=960, gif_fps=12)
    return mp4, gif


# --- the explainer: one 2.5 A attempt, stage by stage ----------------------------------------
def explainer_data() -> dict:
    b = HEROES["e4"]
    o = trial("e4", b["width"], b["runup"], b["seed"], currents=True)
    assert o["row"].get("first_body") == b["first_body"], b
    m = o["film"].model
    import mujoco

    d = mujoco.MjData(m)
    trunk = m.body("trunk_base").id
    com, tilt = [], []
    for q in o["film"].qpos:
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        com.append(d.subtree_com[trunk].copy())
        tilt.append(float(np.degrees(np.arccos(np.clip(d.xmat[trunk][8], -1, 1)))))
    com = np.asarray(com)
    from ducks import microduck as md

    vel = np.gradient(com, md.SIM_DT, axis=0)
    cur = o["cur"]
    n = min(len(com), len(cur))
    return dict(o=o, b=b, com=com[:n], vel=vel[:n], tilt=np.asarray(tilt)[:n], cur=cur[:n],
                lim=RUNS["e4"]["amps"], edge=o["scene"]["edge_x"],
                far=o["scene"]["far_x"])  # fmt: skip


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
                  f"{(d['com'][i, 0] - d['edge']) * 100:+6.1f} cm"),
                 ("trunk tilt", f"{d['tilt'][i]:5.0f}°")]  # fmt: skip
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
    o, b = d["o"], d["b"]
    row = o["row"]
    t_sw, t_to, t_touch, t_end = times(o)
    size = st.DUCK
    wide = fixed_cam(o, o["t_sprint"], t_sw, size, o["scene"]["edge_x"] - o["runup"] - 0.1,
                     o["scene"]["far_x"] + 0.3)  # fmt: skip
    close = track_cam(o, t_sw, t_end, size)
    kick = "one attempt · 2.5 A demo"

    def cl(t0, t1, cam, sp):
        return lambda: clip(o, t0, t1, cam, sp, size)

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
        st.txt(ax, 24, y + 26, f"max trunk tilt in the {POST:g} s after: {b['max_tilt']:.0f}°",
               13, theme.FG, mono=True)  # fmt: skip
        r1, r2 = RULE.split(", ")
        st.txt(ax, 24, y + 52, r1 + ",", 13, theme.MUTED, mono=True)
        st.txt(ax, 24, y + 78, "  " + r2, 13, theme.MUTED, mono=True)
        met = "met" if b["met_rule"] else f"met by none of the {b['n_stayed']} stayed trials"
        st.txt(ax, 24, y + 104, met, 13, theme.MUTED, mono=True)

    key = lambda c: c.p  # noqa: E731
    gc = EXP / "core/chain.py"
    return [
        st.Chapter("Run-up", f"The 1.75 A sprint policy runs from {o['runup']:g} m. At a live "
                   f"distance of {lg.D_SWITCH:g} m the leap policy takes over; it sees that "
                   "distance in its command slot every step.", [sf.fn_ref(gc, "run")],
                   cl(o["t_sprint"], t_sw, wide, 1.0), body_live(), key=key, kicker=kick),
        st.Chapter("Last stride", "The leap policy crouches into its last stride and throws the "
                   "head up and forward; the hips push at the current limit.",
                   [sf.fn_ref(MDP, "jump_takeoff")],
                   cl(t_sw, t_to, close, SLOW), body_live(), key=key, kicker=kick),
        st.Chapter("Take-off", "The last run-up contact: COM moving up, from a spot just past the "
                   "edge (the take-off-spot reward pays for 2-5 cm).",
                   [sf.fn_ref(MDP, "jump_spot")], cl(t_to - 0.06, t_to + 0.06, close, 0.1),
                   body_live(spot), key=key, kicker=kick),
        st.Chapter("Flight", "Every part off the ground. The owner's jump needs at least 10 ms of "
                   "contact-free flight and the first touch on the far top.",
                   [sf.fn_ref(gc, "jump_quality")], cl(t_to, t_touch, close, SLOW),
                   body_live(flight), key=key, kicker=kick),
        st.Chapter("Landing", f"First touch on the far top ({row['first_body']}). The leap policy "
                   f"keeps control; in the next {POST:g} s the trunk tilts to "
                   f"{b['max_tilt']:.0f}°. It stays on the platform, but not upright.",
                   [sf.fn_ref(gc, "summarise"), "landing_rank.py"],
                   cl(t_touch - 0.04, t_end, close, 0.5), body_live(land), key=key,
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
        EXP / "jump/current_test.py").read_text())  # fmt: skip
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
    o4, o3 = ranked_trial("e4", HEROES["e4"]), ranked_trial("e3", HEROES["e3"])
    fail = next(r for r in rows("v2", 0.25, FRESH[0]) if L.classify(r)[0] == "f")
    ov_ = trial("v2", 0.25, fail["runup"], fail["seed"])
    size = st.DUCK

    def slow(o):  # the last stride to touch + 2 s (or the trial's end), 2x slow, tracked
        t_sw, _, _, t_end = times(o)
        return lambda: clip(o, t_sw, t_end, track_cam(o, t_sw, t_end, size), 0.5, size)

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
                   [sf.fn_ref(EXP / "core/chain.py", "jump_quality")], slow(o4),
                   text_body([f"this 2.5 A demo trial: take-off vz {s4['jq_vz_to']:+.2f} m/s, "
                              f"flight {s4['jq_flight_s'] * 1000:.0f} ms, first touch "
                              f"{s4['jq_first']}, rise {s4['jq_rise'] * 100:.2f} cm, stayed "
                              f"{bool(s4['jq_stayed'])}", *landing_lines(HEROES["e4"]), DEMO],
                             mono_from=0),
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
                              f"it {RUNS['e3']['it']}; fresh seeds {e3_25[0]}/{e3_25[1]}",
                              "this 1.75 A trial: " + "; ".join(landing_lines(HEROES["e3"]))]),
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
                              f"1.75 A {e3_25[0]}/{e3_25[1]}",
                              "this 2.5 A trial: " + "; ".join(landing_lines(HEROES["e4"])),
                              DEMO]),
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
    gc, rr = EXP / "core/chain.py", EXP / "leap/leap_research.py"
    sel = HERE / "scripts/jump_spot_select.sh"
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
        + [(p, p.relative_to(HERE).as_posix()) for p in logs + reps + research if p.exists()]
        + [(RANK, "data/package/landing_rank.json"),
           (EXP / "jump/landing_rank.py", "landing_rank.py")],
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


# --- contact sheets (review only) -----------------------------------------------------------
def sheets(per: int = 24, cols: int = 6, thumb: int = 320) -> list[Path]:
    from PIL import Image, ImageSequence

    films = ["hero.gif", "hero_1a75.gif", "long.mp4", "training.mp4", "training.gif",
             "how_it_works.mp4", "explainer.mp4"]  # fmt: skip
    out_dir = PKG / "sheets"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for name in films:
        p = OUT / name
        if p.suffix == ".gif":
            im = Image.open(p)
            fr, dur = [], []
            for f in ImageSequence.Iterator(im):
                fr.append(np.asarray(f.convert("RGB")))
                dur.append(f.info.get("duration", 100) / 1000)
            ts = np.cumsum([0.0, *dur[:-1]])
        else:
            fr = list(video.read_video(p))
            ts = np.arange(len(fr)) / FPS
        n_sheets = max(1, int(np.ceil(ts[-1] / 20.0)))
        idx = np.linspace(0, len(fr) - 1, per * n_sheets).round().astype(int)
        for k in range(n_sheets):
            tiles = []
            for i in idx[k * per : (k + 1) * per]:
                h, w = fr[i].shape[:2]
                t_ = compose.resize(fr[i], (round(h * thumb / w), thumb))
                tiles.append([compose.label(t_, f"{ts[i]:.1f} s", pos="br", size=14, mono=True,
                                            backing=True)])  # fmt: skip
            g = compose.grid(tiles, cols=cols)[0]
            q = out_dir / f"{p.stem}_{p.suffix[1:]}_{k + 1}.png"
            out.append(video.write_png(q, g))
    return out


HEROES: dict = {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="hero,long,chart,stills,training,how,explainer,stack,"
                    "package")  # fmt: skip
    want = set(ap.parse_args().only.split(","))
    OUT.mkdir(parents=True, exist_ok=True)
    HEROES["e4"], HEROES["e3"] = best("e4", 0.25), best("e3", 0.25)
    for k, b in HEROES.items():
        print(f"hero {k}: seed {b['seed']} run-up {b['runup']} m, first touch {b['first_body']}, "
              f"max tilt {b['max_tilt']:.1f} deg, landing rule met {b['met_rule']} "
              "(landing_rank.json)", flush=True)  # fmt: skip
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
    if "sheets" in want:
        print(len(sheets()), "contact sheets in", PKG / "sheets", flush=True)


if __name__ == "__main__":
    main()
