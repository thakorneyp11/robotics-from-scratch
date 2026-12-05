"""Why the 25 cm leap fails (CPU, no training): a failure decomposition and a ballistic budget.

`decompose`: chain trials (as-trained sim, backlash) of every take-off we have (the sprint alone,
the trained leaps, the imitation pilot, the scripted take-off) at 20 / 25 / 30 cm, 10 fresh
seeds. Each trial is replayed from its per-physics-step qpos to record, beyond chain's
jump_quality: the first far-box contact's robot body, the COM state at take-off (height above
the tops, vx, vz, trunk pitch and pitch rate) and at that first touch (COM x past the far edge,
z, vx, vz), then classified by the FIRST condition of the owner's jump it fails.

`budget`: from those take-off states, the COM's ballistic height over the far edge at 25 cm and
what each lever buys (d z / d vx, d vz, d take-off x).

`standbl`: the standing head-throw search (jump_ceiling Part A, objective distance_feet) on the
backlash robot, and the no-backlash best re-scored on it.

  uv run --no-sync python -m experiments.leap.leap_research decompose [--procs 16]
  uv run --no-sync python -m experiments.leap.leap_research budget
  uv run --no-sync python -m experiments.leap.leap_research standbl [--procs 16]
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

sys.path.insert(0, str(HERE.parent / "02-duck-jump"))
OUT = HERE / "data/research"
G = 9.81
SEEDS = tuple(range(300, 310))
WIDTHS = (0.20, 0.25, 0.30)
S175 = "data/training/sprint_any_1a75/iter_1499.onnx"

# name -> Trial keyword arguments (width / seed added per trial). All 1.75 A, as-trained.
CONFIGS = {
    "sprint_R1.2": dict(runup=1.2, sprint=S175),
    "leap_v2_R1.2": dict(runup=1.2, sprint=S175, leap="data/training/leap_any_1a75/iter_1499.onnx"),
    "pilot3_R1.2": dict(
        runup=1.2, sprint=S175, leap="data/training/leapjump_1a75_pilot3/iter_0299.onnx"
    ),
    "imit_R0.5": dict(
        runup=0.5, sprint=S175, leap="data/training/leapjump_1a75_imit_pilot/iter_0299.onnx"
    ),
    "ff_replace_R0.6_d0.06": dict(runup=0.6, sprint=S175, ff="replace", d_ff=0.06),
    "ff_replace_R0.6_d0.15": dict(runup=0.6, sprint=S175, ff="replace", d_ff=0.15),
    "ff_residual_R0.6_d0.06": dict(runup=0.6, sprint=S175, ff="residual", d_ff=0.06),
    "partB_head_R1.2": dict(runup=1.2, sprint=S175, partb="any_1a75"),
}


def _trial_of(cfg: dict, width: float, seed: int) -> chain.Trial:
    kw = {k: v for k, v in cfg.items() if k not in ("runup", "sprint", "partb", "max_current")}
    if "partb" in cfg:
        from ..jump import jump_ceiling as J

        best = J.best_run(cfg["partb"], "head")["best"]
        kw.update(residual=tuple(best["params"]), trigger=J.TRIGGER)
    amps = cfg.get("max_current", 1.75)  # E4 (demo-only 2.5 A) passes it; default unchanged
    return chain.Trial(width, cfg["runup"], cfg["sprint"], max_current=amps, seed=seed,
                       probe=True, record=True, **kw)  # fmt: skip


def _pitch(quat) -> float:
    w, x, y, z = quat
    return math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))


def replay(out: dict, t: chain.Trial) -> dict:
    """First far-box contact body, COM and trunk state at take-off and at that touch."""
    import mujoco

    scene = chain.scene_for(t)
    m = scene.model
    d = mujoco.MjData(m)
    qs = out["qpos"]
    box = {scene.takeoff_geom: "takeoff", scene.landing_geom: "landing", scene.floor_geom: "pit"}
    robot = m.geom_bodyid != 0
    trunk = m.body("trunk_base").id
    edge, far = scene.edge_x, scene.far_x
    com, pitch, near, farc = [], [], [], []
    for q in qs:
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        com.append(d.subtree_com[trunk].copy())
        pitch.append(_pitch(d.xquat[trunk]))
        n_hit, f_hit = False, None
        for i in range(d.ncon):
            c = d.contact[i]
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if a in box and robot[b]:
                    if box[a] == "takeoff":
                        n_hit = True
                    elif f_hit is None:
                        top = c.pos[2] >= -chain.TOP_TOL
                        kind = "pit" if box[a] == "pit" else ("top" if top else "face")
                        f_hit = (kind, m.body(m.geom_bodyid[b]).name, float(c.pos[0]))
        near.append(n_hit)
        farc.append(f_hit)
    com = np.asarray(com)
    pitch = np.asarray(pitch)
    from ducks import microduck as md

    dt = md.SIM_DT
    vel = np.gradient(com, dt, axis=0)
    prate = np.gradient(pitch, dt)
    fi = next((i for i, f in enumerate(farc) if f is not None), None)
    end = fi if fi is not None else len(qs)
    ni = [i for i in range(end) if near[i]]
    r = {}
    if ni:
        i = ni[-1]
        r.update(to_com_x=float(com[i, 0] - edge), to_com_z=float(com[i, 2]),
                 to_vx=float(vel[i, 0]), to_vz=float(vel[i, 2]), to_pitch=float(pitch[i]),
                 to_pitch_rate=float(prate[i]))  # fmt: skip
    if fi is not None:
        kind, body, x = farc[fi]
        r.update(first_kind=kind, first_body=body, first_x=float(x - far),
                 ft_com_x=float(com[fi, 0] - far), ft_com_z=float(com[fi, 2]),
                 ft_vx=float(vel[fi, 0]), ft_vz=float(vel[fi, 2]), ft_pitch=float(pitch[fi]),
                 ft_pitch_rate=float(prate[fi]))  # fmt: skip
    r["com_max_past_far"] = float(com[:, 0].max() - far)
    return r


KEYS = ("jq_takeoff", "jq_takeoff_top", "jq_up", "jq_vz_to", "jq_vx_to", "jq_takeoff_x",
        "jq_flight_s", "jq_first", "jq_rise", "jq_first_x", "jq_x_clear", "jq_valid", "jq_clean",
        "jq_crossed", "jq_stayed", "crossed", "stayed", "fell_in_gap", "fell_off_side")  # fmt: skip


def one(job) -> dict:
    name, width, seed = job
    t = _trial_of(CONFIGS[name], width, seed)
    out = chain.run(t)
    s = out["summary"]
    row = dict(config=name, width=width, seed=seed)
    for k in KEYS:
        v = s.get(k)
        row[k] = v.item() if isinstance(v, np.generic) else v
    row.update(replay(out, t))
    out = None
    gc.collect()
    return row


def classify(r: dict) -> str:
    """The first condition of the owner's jump the trial fails."""
    if not r.get("jq_takeoff"):
        return "a no take-off"
    if not r.get("jq_takeoff_top"):
        return "b near face (fall)"
    if not r.get("jq_up"):
        return "c vz <= 0"
    if (r.get("jq_flight_s") or 0) < 0.01 - 1e-9:
        return "d flight < 10 ms"
    f = r.get("jq_first")
    if f == "pit":
        return "e first touch pit"
    if f == "face":
        return "f first touch far face"
    if f in (None, "none"):
        return "g no far touch"
    if not r.get("crossed"):
        return "h far top first, COM not across"
    if r.get("fell_in_gap"):
        return "i across, then fell in"
    return "j STAYED"


def decompose(procs: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "decompose.jsonl"
    done = set()
    if path.exists():
        done = {(r["config"], r["width"], r["seed"]) for r in map(json.loads, path.open())}
    jobs = [(n, w, s) for n in CONFIGS for w in WIDTHS for s in SEEDS if (n, w, s) not in done]
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=8) as pool, path.open("a") as f:
        for r in pool.imap_unordered(one, jobs):
            f.write(json.dumps(r, default=str) + "\n")
            f.flush()
    table()


def _rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.open()] if path.exists() else []


def table() -> None:
    rows = _rows(OUT / "decompose.jsonl")
    for w in WIDTHS:
        print(f"\n=== {int(w * 100)} cm: first failed condition, of {len(SEEDS)} ===")
        for n in CONFIGS:
            rr = [r for r in rows if r["config"] == n and r["width"] == w]
            c = collections.Counter(classify(r)[0] for r in rr)
            print(f"  {n:24s} " + " ".join(f"{k}:{c.get(k, 0)}" for k in "abcdefghij"))
    print("\nlegend: " + "; ".join(classify_legend()))
    print("\n=== at the first far touch, trials with a valid take-off (class f / h / i / j) ===")
    for w in WIDTHS:
        for cl in ("f", "h", "i", "j"):
            rr = [r for r in rows if r["width"] == w and classify(r)[0] == cl and "ft_com_x" in r]
            if not rr:
                continue
            bodies = collections.Counter(r["first_body"] for r in rr)
            med = {k: float(np.median([r[k] for r in rr])) for k in
                   ("ft_com_x", "ft_com_z", "ft_vx", "ft_vz", "ft_pitch", "ft_pitch_rate",
                    "first_x")}  # fmt: skip
            print(
                f"  {int(w * 100)} cm class {cl} (n {len(rr)}): touch x past far edge "
                f"{med['first_x'] * 100:+.1f} cm, COM x {med['ft_com_x'] * 100:+.1f} cm, "
                f"COM z {med['ft_com_z'] * 100:+.1f} cm, vx {med['ft_vx']:.2f}, "
                f"vz {med['ft_vz']:+.2f}, pitch {med['ft_pitch']:+.0f} deg, "
                f"pitch rate {med['ft_pitch_rate']:+.0f} deg/s; bodies {dict(bodies)}"
            )


def classify_legend() -> list[str]:
    return ["a no take-off", "b take-off strikes the near face", "c take-off vz <= 0",
            "d flight < 10 ms", "e first touch pit floor", "f first touch far face",
            "g no far touch", "h far top first, COM never across", "i across, then fell in",
            "j STAYED (the owner's jump, crossed, stayed)"]  # fmt: skip


def budget() -> None:
    """COM ballistic height over the far edge of a 25 cm gap from each measured take-off."""
    rows = [r for r in _rows(OUT / "decompose.jsonl") if "to_vx" in r and r.get("jq_takeoff_top")]
    print("COM ballistic from the measured take-off (no contact after it): z at x = far edge")
    print(
        f"{'config':24s} {'n':>3s} {'COM x0':>7s} {'z0':>6s} {'vx':>5s} {'vz':>6s} "
        f"{'z@25':>7s} {'dz/dvx':>7s} {'dz/dvz':>7s} {'dz/dx0':>7s}"
    )
    for n in CONFIGS:
        rr = [r for r in rows if r["config"] == n]
        if not rr:
            continue
        x0 = np.median([r["to_com_x"] for r in rr])
        z0 = np.median([r["to_com_z"] for r in rr])
        vx = np.median([r["to_vx"] for r in rr])
        vz = np.median([r["to_vz"] for r in rr])
        w = 0.25

        def z_at(x0=x0, vx=vx, vz=vz, z0=z0, w=w):
            t = (w - x0) / vx
            return z0 + vz * t - 0.5 * G * t * t

        e = 1e-4
        print(f"{n:24s} {len(rr):3d} {x0 * 100:6.1f}c {z0 * 100:5.1f}c {vx:5.2f} {vz:+6.2f} "
              f"{z_at() * 100:6.1f}c {(z_at(vx=vx + e) - z_at()) / e * 100:6.1f}c "
              f"{(z_at(vz=vz + e) - z_at()) / e * 100:6.1f}c "
              f"{(z_at(x0=x0 + e) - z_at()) / e:6.2f}")  # fmt: skip
    print("units: c = cm; dz/dvx and dz/dvz in cm of COM height per 1 m/s; dz/dx0 cm per cm")


# --- standing head-throw on the backlash robot ------------------------------------------------
BL_SEEDS = (1, 2, 3)
BL_LIMITS = (1.75, 1.0)


def _bl_init():
    import ceiling as C

    from ..jump import jump_ceiling as J

    make = C.make_bench
    C.make_bench = lambda backlash=False: make(backlash=True)
    J._stand_init()
    C.make_bench = make


def standbl(procs: int, *, arm: str = "head") -> None:
    """arm "locked" (keyword-only): the same search with neck and head held at stance (the
    head params 0, jump_ceiling.stand_run's locked arm); its files get the "locked_" tag."""
    from ..jump import jump_ceiling as J

    J.OUT = OUT / "standbl"
    tasks = [dict(limit=lim, seed=s, objective="distance_feet", arm=arm)
             for lim in BL_LIMITS for s in BL_SEEDS]  # fmt: skip
    with mp.get_context("fork").Pool(min(procs, len(tasks)), initializer=_bl_init) as pool:
        res = pool.map(J.stand_run, tasks, chunksize=1)
        # the no-backlash bests (jump0) re-scored on the backlash robot (head arm only)
        trans = pool.map(_rescore, BL_LIMITS) if arm == "head" else []
    for lim in BL_LIMITS:
        rr = [r["best"] for r in res if r["limit"] == lim]
        top = max(rr, key=lambda b: b["fitness"])
        tr = next((t for t in trans if t["limit"] == lim), None)
        print(f"{lim} A backlash{'' if arm == 'head' else ', ' + arm}: best distance_feet "
              f"{top['fitness'] * 100:.1f} cm (trunk "
              f"{top['dist_trunk'] * 100:.1f}, rise {top['com_rise'] * 100:.2f} cm, vz_to "
              f"{top['com_vz_takeoff']:.2f}, flight {top['flight_time'] * 1000:.0f} ms); per seed "
              + " ".join(f"{b['fitness'] * 100:.1f}" for b in rr)
              + (f" | no-backlash best re-scored here: {tr['fitness'] * 100:.1f} cm "
                 f"(vz_to {tr['com_vz_takeoff']:.2f})" if tr else ""), flush=True)  # fmt: skip


def _rescore(lim: float) -> dict:
    import ceiling as C

    from ..jump import jump_ceiling as J

    src = J.OUT
    J.OUT = HERE / "data/jump0"
    p = J.best_stand("distance_feet", lim, "head")["params"]
    J.OUT = src
    _, HeadJump = J._head_jump_cls()
    b = J._BENCH
    C.set_current(b, lim)
    b.reset_log()
    r = C.simulate(b, HeadJump(p))
    r["kneel"] = bool(r["flight"] and any(t < r["t_takeoff"] for t in J._CONTACTS))
    return dict(
        limit=lim,
        fitness=J.stand_fitness(C, "distance_feet", r),
        com_vz_takeoff=float(r["com_vz_takeoff"]),
    )


# --- flight tuck: the trained leap + a fixed leg offset while airborne ------------------------
TUCK_LEAP = "data/training/leap_any_1a75/iter_1499.onnx"
TUCK_LEVELS = (-0.8, 0.0, 0.8)  # rad, hip_pitch / knee / ankle offsets (right = -left, as HOME)
_CAP: dict = {}


class TuckSession:
    """The leap ONNX; while no robot geom touches any box (airborne) once the trunk root is past
    the take-off edge, + the tuck offset on hip_pitch / knee / ankle of both legs (mirrored)."""

    def __init__(self, base, off):
        self.base, self.row = base, np.zeros(14, np.float32)
        hip, knee, ankle = off
        self.row[[2, 3, 4]] = hip, knee, ankle
        self.row[[11, 12, 13]] = -hip, -knee, -ankle
        self.n_air = 0

    def get_inputs(self):
        return self.base.get_inputs()

    def get_outputs(self):
        return self.base.get_outputs()

    def run(self, names, feeds):
        out = self.base.run(names, feeds)
        sim, sc = _CAP["sim"], _CAP["scene"]
        d, m = sim.data, sim.model
        boxes = (sc.takeoff_geom, sc.landing_geom, sc.floor_geom)
        touching = False
        for i in range(d.ncon):
            g1, g2 = d.contact[i].geom1, d.contact[i].geom2
            if (g1 in boxes and m.geom_bodyid[g2] != 0) or (g2 in boxes and m.geom_bodyid[g1] != 0):
                touching = True
                break
        near = d.qpos[sim.base_q] > sc.edge_x  # the trunk root past the take-off edge
        self.n_air = self.n_air + 1 if (near and not touching) else (0 if touching else self.n_air)
        if self.n_air >= 1:
            out = [out[0] + self.row[None, :]]
        return out


def _tuck_one(job) -> dict:
    import gap_scene as gs

    off, width, seed = job
    build, make, sess = gs.build, gs.make_sim, chain._session

    def b(*a, **kw):
        _CAP["scene"] = build(*a, **kw)
        return _CAP["scene"]

    def mk(*a, **kw):
        _CAP["sim"] = make(*a, **kw)
        return _CAP["sim"]

    def se(path):
        s = sess(path)
        return TuckSession(s, off) if str(path) == TUCK_LEAP else s

    gs.build, gs.make_sim, chain._session = b, mk, se
    try:
        t = chain.Trial(width, 1.2, S175, TUCK_LEAP, max_current=1.75, seed=seed, probe=True,
                        record=True)  # fmt: skip
        out = chain.run(t)
        s = out["summary"]
        row = dict(off=list(off), width=width, seed=seed)
        for k in KEYS:
            v = s.get(k)
            row[k] = v.item() if isinstance(v, np.generic) else v
        row.update(replay(out, t))
    finally:
        gs.build, gs.make_sim, chain._session = build, make, sess
        _CAP.clear()
    gc.collect()
    return row


def tuck(procs: int) -> None:
    import itertools

    path = OUT / "tuck.jsonl"
    offs = list(itertools.product(TUCK_LEVELS, repeat=3))
    jobs = [(o, 0.25, s) for o in offs for s in SEEDS]
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=8) as pool:
        rows = pool.map(_tuck_one, jobs)
    rank = []
    for o in offs:
        rr = [r for r in rows if tuple(r["off"]) == o]
        c = collections.Counter(classify(r)[0] for r in rr)
        rank.append((c["j"], -c["f"], o, c))
    rank.sort(reverse=True)
    top = [o for *_, o, _ in rank[:3]] + [(0.0, 0.0, 0.0)]
    rows += pool_rows(procs, [(o, w, s) for o in dict.fromkeys(top) for w in (0.20, 0.30)
                              for s in SEEDS])  # fmt: skip
    path.write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))
    print(
        "25 cm, leap_v2 + flight tuck (hip, knee, ankle rad): stayed j / far face f / top not "
        "across h, of 10"
    )
    for j, _, o, c in rank:
        print(f"  {o}: j {j} f {c['f']} h {c['h']} c {c['c']}")
    for o in dict.fromkeys(top):
        for w in (0.20, 0.25, 0.30):
            rr = [r for r in rows if tuple(r["off"]) == o and r["width"] == w]
            c = collections.Counter(classify(r)[0] for r in rr)
            print(
                f"  {o} {int(w * 100)} cm: stayed {c['j']}/10, far face {c['f']}, "
                f"top-not-across {c['h']}"
            )


def pool_rows(procs: int, jobs: list) -> list[dict]:
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=8) as pool:
        return pool.map(_tuck_one, jobs)


# --- where the last foot lands: the trained leap, run-up start shifted in 5 mm steps ----------
LIP_R = tuple(round(1.20 + 0.005 * i, 3) for i in range(13))  # 1.200 .. 1.260 m
RUNUP_FALL_DEG = 60.0  # trunk tilt while sprinting counted as a run-up fall (E3 report)


def _lip_one(job) -> dict:
    runup, seed, onnx, width, *amps = job
    cfg = {**CONFIGS["leap_v2_R1.2"], "runup": runup}
    if onnx:
        cfg["leap"] = onnx
    if amps:  # --current (E4, demo-only): the motor current limit, A
        cfg["max_current"] = amps[0]
    t = _trial_of(cfg, width, seed)
    out = chain.run(t)
    s = out["summary"]
    row = dict(runup=runup, seed=seed, width=width)
    if onnx:
        row["onnx"] = onnx
    if amps:
        row["max_current"] = amps[0]
    for k in KEYS:
        v = s.get(k)
        row[k] = v.item() if isinstance(v, np.generic) else v
    # E3 report extras: at rest after landing, and the run-up before the switch (a fall there =
    # never switched, or the trunk tilted past RUNUP_FALL_DEG while sprinting)
    run = [st["tilt"] for st in out["steps"] if st["phase"] == "sprint"]
    row.update(at_rest=bool(s.get("at_rest")), switched=bool(s.get("switched")),
               runup_max_tilt=float(max(run)) if run else math.nan)  # fmt: skip
    row.update(replay(out, t))
    gc.collect()
    return row


def lip(procs: int, onnx: str | None = None, width: float = 0.25, seed0: int = 300,
        name: str = "lip", current: float | None = None) -> None:  # fmt: skip
    """The phase-mixed grid (E1 / E2 gates): run-up LIP_R x seeds seed0..seed0+4, one width.
    Defaults = the leap_v2 research run (data/research/lip.jsonl); `onnx` swaps the leap."""
    seeds = tuple(range(seed0, seed0 + 5))
    jobs = [(r, s, onnx, width) + ((current,) if current else ()) for r in LIP_R for s in seeds]
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=8) as pool:
        rows = pool.map(_lip_one, jobs)
    (OUT / f"{name}.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))
    rr = [r for r in rows if "to_com_x" in r and r.get("jq_takeoff_top")]
    who = onnx or "leap_v2"
    print(
        f"{who} at {width * 100:g} cm, run-up {LIP_R[0]}-{LIP_R[-1]} m x seeds {seeds[0]}-"
        f"{seeds[-1]} ({len(rows)} trials): stayed share by take-off COM x past the edge"
    )
    for lo, hi in ((-1, 0.01), (0.01, 0.02), (0.02, 0.03), (0.03, 0.04), (0.04, 0.05),
                   (0.05, 0.06), (0.06, 1)):  # fmt: skip
        g = [r for r in rr if lo <= r["to_com_x"] < hi]
        if g:
            n = sum(classify(r)[0] == "j" for r in g)
            vz = np.median([r["to_vz"] for r in g])
            print(
                f"  COM x0 [{max(lo, -0.0) * 100:4.1f}, {min(hi, 0.1) * 100:4.1f}) cm: stayed "
                f"{n}/{len(g)}, median vz {vz:+.2f}"
            )
    print(f"  all: stayed {sum(classify(r)[0] == 'j' for r in rows)}/{len(rows)}")
    spot = sum(0.02 <= r["to_com_x"] < 0.05 and r["to_vz"] > 0 for r in rr)
    vz = [r["jq_vz_to"] for r in rows if r.get("jq_vz_to") is not None]
    rise = [r["jq_rise"] for r in rows if r.get("jq_rise") is not None]
    nan = sum(not math.isfinite(v) for v in vz + rise)
    vz, rise = [v for v in vz if math.isfinite(v)], [v for v in rise if math.isfinite(v)]
    print(
        f"  GATE stayed {sum(classify(r)[0] == 'j' for r in rows)}/{len(rows)}, up take-offs "
        f"with x0 in [2, 5) cm {spot}/{len(rows)}, median take-off vz "
        f"{np.median(vz) if vz else math.nan:+.3f} m/s, median rise "
        f"{np.median(rise) * 100 if rise else math.nan:.2f} cm, non-finite vz/rise {nan}"
    )
    fall = sum(not r.get("switched", True) or r.get("runup_max_tilt", 0.0) > RUNUP_FALL_DEG
               for r in rows)  # fmt: skip
    cls = collections.Counter(classify(r)[0] for r in rows)
    print(f"  at rest {sum(bool(r.get('at_rest')) for r in rows)}/{len(rows)}, run-up falls "
          f"(no switch or tilt > {RUNUP_FALL_DEG:g} deg before it) {fall}/{len(rows)}; first "
          "failed condition " + " ".join(f"{k}:{cls.get(k, 0)}" for k in "abcdefghij"))  # fmt: skip


# --- the backlash-searched standing program at a real gap edge --------------------------------
def _standgap_bl(job) -> dict:
    """KNOWN BROKEN for as-trained (at=True): identical outcomes at 1.0 and 1.75 A (vz -0.77),
    so the program does not reach the servos there; only the reference rows are meaningful."""
    import gap_scene as gs
    from ducks import microduck as md

    from ..jump import jump_ceiling as J

    params, lim, width, toe, at = job
    build, cfg = gs.build, md.Config
    gs.build = lambda *a, **kw: build(*a, **{**kw, "backlash": True})
    extra = dict(integrator="implicitfast", solver_iterations=(30, 50), cmd_delay=(3, 6),
                 joint_vel_lag=1, seed=int(toe * 1000)) if at else {}  # fmt: skip
    md.Config = lambda **kw: cfg(**{**kw, "backlash": True, **extra})
    try:
        return dict(J.gap_trial((params, lim, width, toe)), as_trained=at)
    finally:
        gs.build, md.Config = build, cfg


def standgap_bl(procs: int) -> None:
    from ..jump import jump_ceiling as J

    J.OUT = OUT / "standbl"
    jobs = []
    for lim in BL_LIMITS:
        p = J.best_stand("distance_feet", lim, "head")["params"]
        for at in (False, True):
            for w in (0.15, 0.20, 0.25, 0.30) if lim > 1.5 else (0.10, 0.125, 0.15):
                for toe in J.GAP_TOES:
                    jobs.append((p, lim, w, toe, at))
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=8) as pool:
        rows = pool.map(_standgap_bl, jobs)
    (OUT / "standgap_bl.json").write_text(json.dumps(rows, indent=1, default=str))
    print("backlash-searched standing head-throw at a real gap edge (3 toe offsets):")
    for (_p, lim, w, toe, at), r in zip(jobs, rows, strict=True):
        print(
            f"  {lim} A {'as-trained' if at else 'reference '} {int(w * 1000) / 10:5.1f} cm toe "
            f"{toe:.2f}: vz {r.get('jq_vz_to') or math.nan:+.2f} first {r.get('jq_first')} "
            f"x_clear {r.get('jq_x_clear') or math.nan:.3f} jq_stayed {r.get('jq_stayed')}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("decompose", "table", "budget", "standbl", "tuck",
                                     "standgap_bl", "lip"))  # fmt: skip
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--onnx", help="lip: the leap ONNX (default the v2 leap any_1a75 1499)")
    ap.add_argument("--width", type=float, default=0.25, help="lip: gap width (m)")
    ap.add_argument("--seed0", type=int, default=300, help="lip: first of 5 seeds")
    ap.add_argument("--name", default="lip", help="lip: output data/research/<name>.jsonl")
    ap.add_argument("--current", type=float, help="lip: motor current limit, A (default 1.75)")
    ap.add_argument("--arm", default="head", choices=("head", "locked"), help="standbl: arm")
    a = ap.parse_args()
    if a.mode == "decompose":
        decompose(a.procs)
    elif a.mode == "table":
        table()
    elif a.mode == "budget":
        budget()
    elif a.mode == "tuck":
        tuck(a.procs)
    elif a.mode == "standgap_bl":
        standgap_bl(a.procs)
    elif a.mode == "lip":
        lip(a.procs, a.onnx, a.width, a.seed0, a.name, a.current)
    else:
        standbl(a.procs, arm=a.arm)


if __name__ == "__main__":
    main()
