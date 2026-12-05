"""Review films of step 0 of the real jump (jump_ceiling.py part C, the open-loop standing leap
at a real gap edge), into media/jump0/:

  standing_leap_1a75.gif  the 1.75 A feet-only standing long-jump program, head free, 22.5 cm
                          gap, toe at the edge, in true slow motion (0.25x)
  standing_compare.mp4    head free vs head locked (the lit tile: head free): 1.75 A at 20 cm,
                          then 1.0 A at 15 cm; real time, then the take-off again at 0.25x
  frames_1a0_15cm.png     a contact sheet of the 1.0 A head-free leap at 15 cm

Every trial is jump_ceiling.gap_trial's, step for step (same scene, sim, current limit, reset,
settle and program; `trial` below is its body plus a qpos record per physics step and a themed
scene, which is colour-only). Before anything is rendered, each trial's chain.jump_quality
outcome is recomputed and compared with its stored row in
data/jump0/standgap_rise_feet_distance_feet.json; mismatches are printed, not hidden.
Every number drawn on a frame comes from that recomputed row or from the replay on screen.

  uv run --no-sync python -m experiments.jump.jump0_media [--only sheet,gif,compare] [--check-only]
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import common  # noqa: F401  (MUJOCO_GL before mujoco)
from common import compose, paths, render, theme, video

import numpy as np
from ducks import microduck as md

from ..core import chain
from ..core.kit02 import media as m02
from ..core.kit02 import story as st
from ..leap import leap_media as lm
from . import jump_ceiling as jc

OUT = paths.media_dir(__file__) / "jump0"
STORED = jc.OUT / "standgap_rise_feet_distance_feet.json"
OBJ = "distance_feet"
FPS = st.FPS
SLOW = 0.25
GIF_SIZE = lm.HERO_SIZE  # (360, 640)
GIF_TEXT = lm.HERO_TEXT  # 15 px > 1/40 of 360
TILE = (720, 638)  # two tiles + a 1 px hairline, letterboxed onto render.WIDE
TILE_TEXT = 18  # 1/40 of 720
SHEET_TILE = (360, 480)
SHEET_COLS = 4
ARM_TXT = {"head": "head free", "locked": "head locked", "still": "head held at stance",
           "02": "02's legs-only jump"}  # fmt: skip
FIRST_TXT = {"top": "far top", "face": "pit face", "pit": "pit floor", "none": "nothing"}
TRIALS = {  # name: (arm, limit, width, toe)
    "gif": ("head", 1.75, 0.225, 0.0),
    "c175_head": ("head", 1.75, 0.20, 0.0),
    "c175_locked": ("locked", 1.75, 0.20, 0.0),
    "c100_head": ("head", 1.0, 0.15, 0.0),
    "c100_locked": ("locked", 1.0, 0.15, 0.0),
}


def amps(a: float) -> str:
    return lm.amps_txt(a)


def cm(w: float) -> str:
    return lm.cm(w)


# --- the trial --------------------------------------------------------------------------------
@dataclass
class Leap:
    arm: str
    lim: float
    width: float
    toe: float
    row: dict  # gap_trial's out dict, recomputed
    ph: dict  # per-physics-step probe arrays (program time >= 0)
    qpos: np.ndarray  # per physics step, the settle included
    n_pre: int  # settle physics steps: probe index j is qpos index n_pre + j
    base_q: int
    scene: dict  # edge_x, far_x
    film: m02.Film
    i_to: int | None  # take-off probe index (jump_quality's)
    i_first: int | None  # first landing / pit contact probe index

    def ft(self, j: int) -> float:
        """Film time (Film.frames' t) of probe index j."""
        return (self.n_pre + j) * md.SIM_DT

    def pt(self, t_film: float) -> float:
        """Program time of a film time."""
        return t_film - self.n_pre * md.SIM_DT

    @property
    def t_end(self) -> float:
        return len(self.qpos) * md.SIM_DT

    def j_first(self, mask: np.ndarray) -> int | None:
        k = np.flatnonzero(mask)
        return int(k[0]) if len(k) else None

    @property
    def j_pit(self) -> int | None:
        """gap_trial's pit test: the trunk root below -0.03 m (leap_geometry.PIT_MARGIN)."""
        return self.j_first(self.qpos[self.n_pre :, self.base_q + 2] < -0.03)

    @property
    def j_cross(self) -> int | None:
        """gap_trial's crossed test: the COM 5 cm past the far edge (CROSS_MARGIN)."""
        return self.j_first(self.ph["com"][:, 0] >= self.scene["far_x"] + 0.05)

    @property
    def title(self) -> str:
        return f"{amps(self.lim)} · {ARM_TXT[self.arm]} · {cm(self.width)} gap"


def trial(arm: str, lim: float, width: float, toe: float, themed: bool = True, *,
          params: dict | None = None, backlash: bool = False) -> Leap:  # fmt: skip
    """jump_ceiling.gap_trial's body (themed scene, qpos recorded): same outcome dict.
    Keyword-only: params = the program (default: jc.best_stand(OBJ, lim, arm)); backlash =
    the +/-1 deg backlash scene and sim (leap_research._standgap_bl's reference setting)."""
    import gap_scene as gs

    params = jc.best_stand(OBJ, lim, arm)["params"] if params is None else params
    C, HeadJump = jc._head_jump_cls()
    if C.Program.lo is None:
        C.make_bench()  # sets the joint ranges Program.pose clips to
    scene = gs.build(width, toe, takeoff_len=1.0, backlash=backlash, landing_len=1.5,
                     platform_width=0.6 * 2, themed=themed)  # fmt: skip
    sim = gs.make_sim(scene, md.Config(backlash=backlash, ort_threads=1))
    m, d = sim.model, sim.data
    b = C.Bench(sim, m.dof_frictionloss.copy(), m.dof_damping.copy(), np.array(sim.qpos_idx),
                list(sim.foot_geoms), sim.floor_geom, m.geom_bodyid != 0, [])  # fmt: skip
    C.set_current(b, lim)
    C.reset(b)
    prog = HeadJump(params)
    box = {scene.takeoff_geom: "takeoff", scene.landing_geom: "landing", scene.floor_geom: "pit"}
    robot = m.geom_bodyid != 0
    hulls = chain.hull_points(m)
    ph = {k: [] for k in chain.PROBE_KEYS}
    n_settle = round(C.SETTLE_S / C.CTRL_DT)
    n_end = round((prog.end + jc.GAP_AFTER_S) / C.CTRL_DT)
    pit = False
    qpos = []
    for k in range(-n_settle, n_end):
        sim.bam_ctrl.q_target[:] = prog.targets(k * C.CTRL_DT)
        for _ in range(md.DECIMATION):
            sim._physics_step(None)
            qpos.append(d.qpos.copy())
            if k < 0:
                continue
            c = chain.probe_sample(m, d, box, robot, hulls, track_low=True)
            ph["t"].append(len(ph["t"]) * md.SIM_DT)
            ph["com"].append(d.subtree_com[sim.trunk_id].copy())
            for key, v in c.items():
                ph[key].append(v)
            pit = pit or d.qpos[sim.base_q + 2] < -0.03  # leap_geometry.PIT_MARGIN
    arr = {key: np.asarray(v) for key, v in ph.items()}
    out = chain.jump_quality(arr, scene.edge_x, scene.far_x, md.SIM_DT)
    com = arr["com"]
    crossed = bool((com[:, 0] >= scene.far_x + 0.05).any())  # leap_geometry.CROSS_MARGIN
    out = {k: jc._f(v) if not isinstance(v, str) else v for k, v in out.items()}
    out.update(fell_in_pit=bool(pit), com_end_past_far=float(com[-1, 0] - scene.far_x),
               com_max_past_far=float(com[:, 0].max() - scene.far_x),
               com_end_z=float(com[-1, 2]))  # fmt: skip
    out.update(width=width, toe=toe, limit=lim, crossed=crossed, stayed=crossed and not pit,
               jq_crossed=bool(out["jq_clean"] and crossed),
               jq_stayed=bool(out["jq_clean"] and crossed and not pit))  # fmt: skip
    # jump_quality's own take-off / first-contact indices (it does not return them)
    n = len(arr["t"])
    far = arr["land_top"] | arr["land_face"] | arr["pit"]
    first = int(np.argmax(far)) if far.any() else None
    near = np.nonzero((arr["to_top"] | arr["to_face"])[: first if first is not None else n])[0]
    i_to = int(near[-1]) if len(near) else None
    sc = dict(edge_x=scene.edge_x, far_x=scene.far_x)
    return Leap(arm, lim, width, toe, out, arr, np.asarray(qpos), n_settle * md.DECIMATION,
                sim.base_q, sc, m02.Film(scene.model, np.asarray(qpos)), i_to, first)  # fmt: skip


# --- the check against the stored rows ----------------------------------------------------------
def stored_row(arm: str, lim: float, width: float, toe: float) -> dict | None:
    rows = json.loads(STORED.read_text())
    hit = [r for r in rows if r["objective"] == OBJ and r["arm"] == arm
           and abs(r["limit"] - lim) < 1e-9 and abs(r["width"] - width) < 1e-9
           and abs(r["toe"] - toe) < 1e-9]  # fmt: skip
    if len(hit) > 1:
        raise SystemExit(f"{len(hit)} stored rows for {(OBJ, arm, lim, width, toe)}")
    return hit[0] if hit else None


def _same(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or isinstance(b, str):
        return a == b
    if a is None or b is None:
        return a is None and b is None
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def check(name: str, L: Leap) -> list[str]:
    old = stored_row(L.arm, L.lim, L.width, L.toe)
    r = L.row
    print(f"{name}: {OBJ} · {L.arm} · {L.lim} A · {L.width * 100:g} cm · toe {L.toe * 100:g} cm",
          flush=True)  # fmt: skip
    print(f"  recomputed: up {r['jq_up']}, take-off on top {r.get('jq_takeoff_top')}, valid "
          f"{r['jq_valid']}, clean {r['jq_clean']}, first touch {r['jq_first']}, flight "
          f"{r['jq_flight_s'] * 1000:.0f} ms, vz {r['jq_vz_to']:.3f} m/s, rise "
          f"{r['jq_rise'] * 100:.2f} cm, x_clear {r['jq_x_clear'] * 100:.1f} cm | crossed "
          f"{r['crossed']}, fell in pit {r['fell_in_pit']}, stayed {r['stayed']}, jq_stayed "
          f"{r['jq_stayed']}, COM end {r['com_end_past_far'] * 100:+.1f} cm past the far edge",
          flush=True)  # fmt: skip
    if old is None:
        msg = [f"{name}: NO stored row"]
        print("  " + msg[0], flush=True)
        return msg
    keys = sorted((set(old) | set(r)) - {"objective", "arm"})
    bad = [k for k in keys if not _same(r.get(k, "<missing>"), old.get(k, "<missing>"))]
    if bad:
        for k in bad:
            print(f"  MISMATCH {k}: recomputed {r.get(k, '<missing>')!r} vs stored "
                  f"{old.get(k, '<missing>')!r}", flush=True)  # fmt: skip
    else:
        print(f"  matches the stored row on all {len(keys)} keys", flush=True)
    return [f"{name}: {k}" for k in bad]


# --- shared drawing ---------------------------------------------------------------------------
def cam_for(leaps: list[Leap], size, z: float = 0.11) -> dict:
    """One fixed side camera (leap_media.view_cam) spanning both platform edges and every
    position the trunk reaches in the given replays."""
    xs = np.concatenate([L.qpos[:, L.base_q] for L in leaps])
    x0 = min(min(L.scene["edge_x"] for L in leaps) - 0.25, float(xs.min()) - 0.18)
    x1 = max(max(L.scene["far_x"] for L in leaps) + 0.35, float(xs.max()) + 0.25)
    return lm.view_cam(x0, x1, z, size, 0.95, -10.0)


def outcome_lines(L: Leap, t_film: float) -> list[tuple[str, str]]:
    """The measured outcome, each line once the replay has shown its event."""
    r, out = L.row, []
    if L.i_first is not None and t_film >= L.ft(L.i_first):
        f = r["jq_first"]
        out.append((f"first touch: {FIRST_TXT[f]}", theme.FG if f == "top" else theme.BAD))
    jp, jx = L.j_pit, L.j_cross
    if jx is not None and t_film >= L.ft(jx):
        out.append(("crossed", theme.FG))
    if jp is not None and t_film >= L.ft(jp):
        out.append(("trunk in the pit", theme.BAD))
    return out


def com_end(r: dict) -> str:
    x = r["com_end_past_far"] * 100
    return f"{abs(x):.1f} cm " + ("past the far edge" if x >= 0 else "short of the far edge")


# --- 1. the GIF -------------------------------------------------------------------------------
def gif(L: Leap, *, path: Path | None = None, sub: str | None = None) -> Path:
    """Keyword-only: path (default OUT / standing_leap_1a75.gif); sub = a second MUTED line
    under the title."""
    cam = cam_for([L], GIF_SIZE)
    t0 = L.ft(0) - 0.1
    t1 = min(L.ft(L.i_first) + 1.1, L.t_end) if L.i_first is not None else L.t_end
    head = f"{amps(L.lim)} · {ARM_TXT[L.arm]} · {cm(L.width)} gap · standing leap"
    ov = lm.edge_marks(L.scene)
    y0 = 12 + GIF_TEXT * (2 if sub else 0)  # the time line's row moves down under `sub`

    def make() -> Iterator[np.ndarray]:
        for j, f in enumerate(L.film.frames(t0, t1, GIF_SIZE, cam, speed=SLOW, overlay=ov)):
            t = t0 + j * SLOW / FPS
            f = compose.label(f, head, pos="tl", size=GIF_TEXT, caps=True, margin=12)
            if sub:
                f = compose.label(f, sub, pos=(12, 12 + GIF_TEXT * 2), size=GIF_TEXT, caps=True,
                                  color=theme.MUTED)  # fmt: skip
            f = compose.label(f, f"{SLOW:g}x   t {L.pt(t):+.2f} s", pos=(12, y0 + GIF_TEXT * 2),
                              size=GIF_TEXT, mono=True, color=theme.MUTED)  # fmt: skip
            for i, (txt, col) in enumerate(outcome_lines(L, t)):
                f = compose.label(f, txt, pos=(12, y0 + GIF_TEXT * (4 + 2 * i)), size=GIF_TEXT,
                                  caps=True, color=col)  # fmt: skip
            yield f

    print(f"  gif: film t {t0:.2f}-{t1:.2f} s at {SLOW:g}x = {(t1 - t0) / SLOW:.1f} s",
          flush=True)  # fmt: skip
    path = path or OUT / "standing_leap_1a75.gif"
    path.parent.mkdir(parents=True, exist_ok=True)
    return st.write_gif(path, make, width=GIF_SIZE[1], gif_fps=12)


# --- 2. the comparison --------------------------------------------------------------------------
def tile_text(L: Leap, f: np.ndarray, t: float, lit: bool) -> np.ndarray:
    x = 16 if lit else 10  # clear of the accent bar
    f = compose.label(f, ARM_TXT[L.arm], pos=(x, 10), size=TILE_TEXT, caps=True)
    f = compose.label(f, f"t {L.pt(t):+.2f} s", pos=(x, 10 + TILE_TEXT * 2), size=TILE_TEXT,
                      mono=True, color=theme.MUTED)  # fmt: skip
    for i, (txt, col) in enumerate(outcome_lines(L, t)):
        f = compose.label(f, txt, pos=(x, 10 + TILE_TEXT * (4 + 2 * i)), size=TILE_TEXT,
                          caps=True, color=col)  # fmt: skip
    return f


def pair_frames(pair: list[Leap], quick: bool = False, *,
                card: bool = True) -> Iterator[np.ndarray]:  # fmt: skip
    """Head free (lit) | head locked, each on its own clock aligned at take-off: real time from
    before the program starts to well after landing, then the take-off again at 0.25x.
    Keyword-only: card = the opening title card (default on)."""
    a = pair[0]
    cam = cam_for(pair, TILE, z=0.0)  # tall tiles: down to the pit floor (a duck may fall in)
    t_to = [L.ft(L.i_to if L.i_to is not None else 0) for L in pair]
    pre = max(tt - L.ft(0) for tt, L in zip(t_to, pair, strict=True)) + 0.3
    post = min(L.t_end - tt for tt, L in zip(t_to, pair, strict=True)) - 0.05
    post = min(post, 1.0 if quick else 2.2)
    slow = (0.25, 0.5 if quick else 0.75)  # before / after take-off, in film seconds
    lines = [
        f"the feet-only standing long-jump program at {amps(a.lim)} (jump_ceiling.py, best of "
        f"{len(jc.STAND_SEEDS)} CMA-ES seeds per arm)",
        f"toe at the take-off edge · gap {cm(a.width)} · 02's sim: reference BAM, no backlash",
        "head free: neck and head follow their own crouch / push / landing poses",
        "head locked: neck and head held at stance",
        f"real time, then the take-off again at {SLOW:g}x · tiles aligned at take-off",
    ]
    if card:
        img = st.text_frame(f"{amps(a.lim)} · {cm(a.width)} gap: head free vs head locked", lines,
                            kicker="03 · STEP 0 OF THE REAL JUMP · STANDING LEAP")  # fmt: skip
        yield from [m02.attribute(img)] * round((1.5 if quick else 4.0) * FPS)
    ov = [lm.edge_marks(L.scene) for L in pair]
    for sp, (b0, b1) in ((1.0, (pre, post)), (SLOW, slow)):
        gens = [L.film.frames(tt - b0, tt + b1, TILE, cam, speed=sp, overlay=o, attrib=False)
                for L, tt, o in zip(pair, t_to, ov, strict=True)]  # fmt: skip
        foot = (f"{amps(a.lim)} · {cm(a.width)} gap · toe 0 cm · "
                + ("real time" if sp == 1.0 else f"slow motion {sp:g}x"))  # fmt: skip
        for j, cells in enumerate(zip(*gens, strict=True)):
            trip = zip(pair, cells, t_to, strict=True)
            cells = [tile_text(L, c, tt - b0 + j * sp / FPS, k == 0)
                     for k, (L, c, tt) in enumerate(trip)]  # fmt: skip
            g = compose.grid([[c] for c in cells], cols=2, highlight=0)[0]
            f = compose.letterbox(g, render.WIDE)
            f = compose.label(
                f,
                foot,
                pos="bl",
                size=TILE_TEXT,
                caps=True,
                color=theme.MUTED,
                margin=10,
                backing=True,
            )  # over the platform top: unreadable bare
            yield m02.attribute(f)


def compare(leaps: dict[str, Leap], quick: bool = False) -> Path:
    def gen() -> Iterator[np.ndarray]:
        yield from pair_frames([leaps["c175_head"], leaps["c175_locked"]], quick)
        yield from pair_frames([leaps["c100_head"], leaps["c100_locked"]], quick)

    OUT.mkdir(parents=True, exist_ok=True)
    return video.write_mp4(OUT / "standing_compare.mp4", gen(), fps=FPS)


# --- 3. the contact sheet -----------------------------------------------------------------------
def sheet(L: Leap) -> Path:
    z = L.ph["com"][:, 2]
    i_to = L.i_to if L.i_to is not None else 0
    i_f = L.i_first if L.i_first is not None else len(z) - 1
    k = round(0.02 / md.SIM_DT)
    events = [
        ("program start", 0),
        ("crouch: lowest COM", int(np.argmin(z[: max(i_to, 1)]))),
        ("take-off", i_to),
        ("flight: highest COM", i_to + int(np.argmax(z[i_to : i_f + 1]))),
        ("first touch", i_f),
        ("first touch + 0.2 s", min(i_f + 10 * k, len(z) - 1)),
        ("first touch + 0.6 s", min(i_f + 30 * k, len(z) - 1)),
        ("last recorded state", len(z) - 1),
    ]
    cam = cam_for([L], SHEET_TILE)
    ov = lm.edge_marks(L.scene)
    text = theme.min_text(SHEET_TILE[0] * 2 + 1 + 96) + 1
    tiles = []
    for n, (name, j) in enumerate(events):
        t = L.ft(j)
        f = next(L.film.frames(t, t + 1e-6, SHEET_TILE, cam, overlay=ov, attrib=False))
        lit = n == len(events) - 1
        x = 16 if lit else 10
        f = compose.label(f, f"{n + 1} · {name}", pos=(x, 10), size=text, caps=True)
        f = compose.label(f, f"t {j * md.SIM_DT:+.3f} s", pos=(x, 10 + text * 2), size=text,
                          mono=True, color=theme.MUTED)  # fmt: skip
        tiles.append([f])
    g = compose.grid(tiles, cols=SHEET_COLS, highlight=len(events) - 1)[0]
    r = L.row
    top = compose.solid((96, g.shape[1]))
    top = compose.label(top, f"{L.title} · toe at the edge · feet-only standing leap",
                        pos=(16, 14), size=30)  # fmt: skip
    sub = (f"first touch: {FIRST_TXT[r['jq_first']]} · flight {r['jq_flight_s'] * 1000:.0f} ms · "
           f"crossed: {'yes' if r['crossed'] else 'no'} · pit: "
           f"{'yes' if r['fell_in_pit'] else 'no'} · COM at the end: {com_end(r)}")  # fmt: skip
    top = compose.label(top, sub, pos=(16, 56), size=text, mono=True, color=theme.MUTED)
    img = np.vstack([top, compose.solid((1, g.shape[1]), theme.LINE), g])
    OUT.mkdir(parents=True, exist_ok=True)
    return video.write_png(OUT / "frames_1a0_15cm.png", m02.attribute(img))


# --- main ---------------------------------------------------------------------------------------
def main(only: str | None = None, check_only: bool = False, quick: bool = False) -> None:
    want = set(only.split(",")) if only else {"sheet", "gif", "compare"}
    need = {"sheet": ["c100_head"], "gif": ["gif"],
            "compare": ["c175_head", "c175_locked", "c100_head", "c100_locked"]}  # fmt: skip
    names = list(dict.fromkeys(n for w in ("sheet", "gif", "compare") if w in want
                               for n in need[w]))  # fmt: skip
    if check_only:
        names = list(TRIALS)
    leaps, bad = {}, []
    for n in names:
        leaps[n] = trial(*TRIALS[n])
        bad += check(n, leaps[n])
    print("CHECK: " + ("all trials match their stored rows" if not bad else
                       f"{len(bad)} MISMATCHES: " + "; ".join(bad)), flush=True)  # fmt: skip
    if check_only:
        return
    if "sheet" in want:
        p = sheet(leaps["c100_head"])
        print(f"{p} ({p.stat().st_size / 1e6:.2f} MB)", flush=True)
    if "gif" in want:
        p = gif(leaps["gif"])
        print(f"{p} ({p.stat().st_size / 1e6:.2f} MB)", flush=True)
    if "compare" in want:
        p = compare(leaps, quick)
        print(f"{p} ({p.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--only", help="comma list: sheet,gif,compare")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    main(a.only, a.check_only, a.quick)
