"""Part 4 step 1b-F (CPU only): are the 1.75 A, 25 cm landings recoverable into a forward roll
at all, or is the roll policy to blame? (data/STATE.md, "owner: FEASIBILITY CHECK".)

The trials are the 1b gate's: E3 (landing_bank.E3), the stand-start report trials at 25 cm on the
tuning seeds 315-324 (landing_gate1a.trial), jumped and stayed (data/landroll/step1b/
e3_arm_a.jsonl, 57 rows). Each evaluation is landing_gate1a's arm C, the same CPU chain: the leap
runs as trained up to the hand-off at the touch's control step + HANDOFF (touch + 0.1 s: the
trial is identical up to there; every evaluation asserts the same first far touch), then the
post window (W = 3 s) is driven by a searched controller, then Pollen's velstand.onnx stands
(1 s at zero) and walks on (3 s at vx 0.3), exactly as the gate. Scored with
landing_roll.score(axis="pollen"), the gate itself.

Controllers in the post window (chain.Trial.post_wrap):
  a  residual   roulade.onnx's action + a time-indexed residual: KNOTS_S knots (dense in the first
                second) x 14 joints, linear between knots, RES_MAX x params in [-1, 1]; the summed
                target is clipped to the joint range (never tighter than roulade's own action, so
                params = 0 is roulade exactly). The policy sees its own previous action in the
                obs's last-action slot (FeedforwardSession's residual way), not the summed one.
  b  program    an open-loop joint-target program alone: the same knots, centred on roulade's own
                actions at the knot times in this landing's x = 0 run, + PROG_MAX x params.

Search: CMA-ES (pycma, bounds [-1, 1], x0 = 0, SIGMA0), IPOP restarts RESTARTS (population
multiplier, evaluation budget), a deterministic seed per landing and restart (crc32). A landing
stops at the first evaluation that passes the gate (x = 0 included: the baseline). Fitness
(ranks the gate; recovered always on top):
    30 min(rot_pollen, 270)/270          own-frame, support-gated rotation toward 270 deg
  + 10 latch_pollen                      Pollen's head latch
  + 15 ok(end of the post window)        nearly upright when velstand takes over
  + 20 up (x 0.25 without the roll)      best 1 s mean of ok over windows starting after the
                                         270 deg point and within 4 s of the touch (the gate's)
  + 15 walk (x 0.3 unless upright)       min(walk dx / 0.3 m, 1), 0 if the walk tilts > 45 deg
  + 5 clip(COM x past the far edge at the end of the window / 0.1 m, -1, 1)
  + 100 recovered
  - (60 - 10 min(t_pit / 7 s, 1)) if it fell in the pit (t_pit: from the hand-off)
  ok = clip((45 - tilt) / 25, 0, 1) x clip((z - zt/2) / (zt/2), 0, 1), zt = 0.9 x stand height
  (1 where the gate's upright test holds).

Landings (picks, fixed before any search: picks.json): the 57 grouped into touchdown clusters
(same seed and first-touch step: run-ups 5 mm apart with near-identical states), stratified by
first touching body (ALLOC) and, within a body, evenly over own-frame roll at touch, one landing
per cluster; the two recovered controls (CONTROLS) are forced in.

Outputs data/landroll/feas/ (resumable: evals_<v>.jsonl caches every evaluation by key; a
restarted search replays CMA-ES deterministically and reuses them):
  picks.json, baseline.jsonl (x = 0 at hand-off touch and touch + 0.1), evals_<v>.jsonl,
  best_<v>.jsonl (each new best per landing, with params), result_<v>.json, summary.json,
  neighbours.jsonl (extra: a winner replayed on its cluster's other run-ups), sheets/.

  uv run --no-sync python -m experiments.landing.landing_feas picks
  uv run --no-sync python -m experiments.landing.landing_feas baseline [--procs 6]
  uv run --no-sync python -m experiments.landing.landing_feas search --variant a [--procs 6] \
      [--ids ...]
  uv run --no-sync python -m experiments.landing.landing_feas search --variant b --failed-of a
  uv run --no-sync python -m experiments.landing.landing_feas summary
  uv run --no-sync python -m experiments.landing.landing_feas neighbours
  uv run --no-sync python -m experiments.landing.landing_feas sheet --variant a --id e3|318|1.2 \
      --name recovered
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import hashlib
import json
import math
import multiprocessing as mp
import os
import time
import zlib
from pathlib import Path

import common  # noqa: F401  (MUJOCO_GL before mujoco)

import numpy as np

from ..core import chain
from ..core.paths import HERE
from . import landing_bank as B
from . import landing_gate1a as G
from . import landing_roll as LR

OUT = HERE / "data/landroll/feas"
ARM_A = HERE / "data/landroll/step1b/e3_arm_a.jsonl"
CONTROLS = ("e3|317|1.205", "e3|318|1.2")
ALLOC = {"hip_l": 11, "ankle_left": 4, "trunk_base": 3, "leg": 2}  # 20, ~ the 38/7/7/5 shares
HANDOFF = 5  # control steps after k_touch: touch + 0.1 s
W = G.W  # 3 s
NSTEP = round(W / 0.02)  # post-window control steps
KNOTS_S = (0.0, 0.1, 0.2, 0.35, 0.5, 0.7, 0.95, 1.3, 1.9, 3.0)
NJ = 14
NPARAM = len(KNOTS_S) * NJ
RES_MAX = 1.0  # rad
PROG_MAX = 1.0  # rad
SIGMA0 = 0.3
RESTARTS = ((1, 600), (2, 900), (4, 1200))  # (population x default, evaluation budget)
LAST = chain.FF_LAST
PIT_T_NORM = 7.0  # s: the whole post-leap phase (3 + 1 + 3)


# --- the controllers ----------------------------------------------------------------------------
def _ranges(sim) -> tuple[np.ndarray, np.ndarray]:
    """The joint range in action space (target - default pose), actuator order."""
    m = sim.model
    jr = m.jnt_range[m.actuator_trnid[:, 0]]
    d = np.asarray(sim.default_pose, float)
    return jr[:, 0] - d, jr[:, 1] - d


def knot_table(vals: np.ndarray) -> np.ndarray:
    """(NSTEP, 14) per control step from (len(KNOTS_S), 14) knot values, linear between knots."""
    ts = np.arange(NSTEP) * 0.02
    return np.stack([np.interp(ts, KNOTS_S, vals[:, j]) for j in range(vals.shape[1])], 1)


class PostResidual:
    """roulade.onnx + a residual table (variant a): looks like an onnxruntime session to
    MicroduckSim.control. Its first step sees the obs as built (the leap's last action); from then
    on the last-action slot holds the policy's own raw action. The summed action is clipped to
    the joint range, widened to roulade's own action where that lies outside it."""

    def __init__(self, base, sim, table: np.ndarray):
        self.base, self.table, self.k = base, np.asarray(table, np.float32), 0
        self.lo, self.hi = (r.astype(np.float32) for r in _ranges(sim))
        self.last_raw = None

    def get_inputs(self):
        return self.base.get_inputs()

    def get_outputs(self):
        return self.base.get_outputs()

    def run(self, names, feeds):
        (key,) = feeds
        obs = np.array(feeds[key], np.float32, copy=True)
        if self.last_raw is not None:
            obs[0, LAST] = self.last_raw
        raw = self.base.run(names, {key: obs})[0][0].astype(np.float32)
        self.last_raw = raw.copy()
        r = self.table[self.k] if self.k < len(self.table) else None
        self.k += 1
        if r is None or not r.any():
            return [raw[None, :]]
        act = np.clip(raw + r, np.minimum(self.lo, raw), np.maximum(self.hi, raw))
        return [act[None, :].astype(np.float32)]


class PostProgram:
    """An open-loop program (variant b): action = table[k] clipped to the joint range."""

    def __init__(self, base, sim, table: np.ndarray):
        self.base, self.table, self.k = base, np.asarray(table, np.float32), 0
        self.lo, self.hi = (r.astype(np.float32) for r in _ranges(sim))

    def get_inputs(self):
        return self.base.get_inputs()

    def get_outputs(self):
        return self.base.get_outputs()

    def run(self, names, feeds):
        a = self.table[min(self.k, len(self.table) - 1)]
        self.k += 1
        return [np.clip(a, self.lo, self.hi)[None, :].astype(np.float32)]


def make_wrap(variant: str, params, base_knots=None):
    """The chain.Trial.post_wrap factory for params in [-1, 1] (NPARAM)."""
    p = np.clip(np.asarray(params, float), -1, 1).reshape(len(KNOTS_S), NJ)
    if variant == "a":
        return functools.partial(_wrap_a, table=knot_table(RES_MAX * p))
    if variant == "b":
        return functools.partial(_wrap_b, table=knot_table(np.asarray(base_knots) + PROG_MAX * p))
    raise ValueError(variant)


def _wrap_a(base, sim, *, table):
    return PostResidual(base, sim, table)


def _wrap_b(base, sim, *, table):
    return PostProgram(base, sim, table)


# --- one evaluation -----------------------------------------------------------------------------
_SZ = None


def _stand_z() -> float:
    global _SZ
    if _SZ is None:
        _SZ = LR.stand_z()
    return _SZ


def trial(A: dict, *, offset: int = HANDOFF, wrap=None, full: bool = False,
          themed: bool = False) -> chain.Trial:  # fmt: skip
    """landing_gate1a._arm_c's trial (roulade, W, velstand, step trigger) + the wrapper."""
    t = G.trial(B.E3, A["runup"], A["seed"])
    return dataclasses.replace(t, post="roulade", post_w=W, post_walk_onnx=LR.VELSTAND_POLLEN,
                               post_trigger="step", post_k=A["k_touch"] + offset, post_wrap=wrap,
                               full=full, themed=themed)  # fmt: skip


def fitness(a: dict, sc: dict, s: dict, n: int, sz: float, far_x: float) -> dict:
    """The surrogate (module docstring) and its parts."""
    sg = LR.signed(a["R"])
    tilt, z = sg["tilt"], a["base"][:, 2]
    zt = LR.UPRIGHT_Z_FRAC * sz
    ok = np.clip((45.0 - tilt) / 25.0, 0, 1) * np.clip((z - zt / 2) / (zt / 2), 0, 1)
    ref = a["fi"]
    p0 = LR.DECIM * s["post_k0"] - 1  # the state the first post step observes
    pe = LR.DECIM * s["stand_k0"] - 1 if s.get("stand_k0") is not None else n - 1
    pe = min(pe, n - 1)
    hold = round(LR.UPRIGHT_HOLD_S / LR.SIM_DT)
    within = ref + round(LR.UPRIGHT_WITHIN_S / LR.SIM_DT)
    i270 = ref + round(sc["t_roll_s"] / LR.SIM_DT) if sc["roll"] else None
    lo = max(ref, i270) if i270 is not None else ref
    c = np.r_[0.0, np.cumsum(ok)]
    starts = np.arange(lo, min(within, n - hold) + 1)
    up = float(((c[starts + hold] - c[starts]) / hold).max()) if len(starts) else 0.0
    walk = 0.0
    if sc.get("walk_dx") is not None:
        walk = float(np.clip(sc["walk_dx"] / LR.WALK_M, 0, 1)) * (
            sc["walk_max_tilt"] <= LR.WALK_MAX_TILT
        )
    comx = float(a["com"][pe, 0] - far_x)
    pit = bool(s["fell_in_pit"])
    t_pit = (n - 1 - p0) * LR.SIM_DT if pit else None
    parts = dict(f_rot=30 * min(sc["rot_pollen"], LR.ROLL_DEG) / LR.ROLL_DEG,
                 f_latch=10.0 * sc["latch_pollen"], f_end=15 * float(ok[pe]),
                 f_up=20 * up * (1.0 if i270 is not None else 0.25),
                 f_walk=15 * walk * (1.0 if sc["upright"] else 0.3),
                 f_edge=5 * float(np.clip(comx / 0.1, -1, 1)),
                 f_rec=100.0 * sc["recovered"],
                 f_pit=-(60 - 10 * min(t_pit / PIT_T_NORM, 1)) if pit else 0.0)  # fmt: skip
    phase = None
    if pit:
        k_end = (n - 1) // LR.DECIM
        phase = (
            "walkon"
            if s.get("walkon_k0") is not None and k_end >= s["walkon_k0"]
            else "stand"
            if s.get("stand_k0") is not None and k_end >= s["stand_k0"]
            else "post"
        )
    return dict(fit=float(sum(parts.values())), **parts, up=up, end_tilt=float(tilt[pe]),
                end_z=float(z[pe]), comx_end=comx, pit=pit, t_pit=t_pit, pit_phase=phase,
                max_x_past=float(a["com"][p0:, 0].max() - far_x),
                tilt_last=float(tilt[-1]))  # fmt: skip


GATE_KEYS = ("rot_pollen", "latch_pollen", "roll", "head_top", "upright", "upright_any",
             "up_start_s", "walkon", "walk_dx", "walk_max_tilt", "recovered", "rot")  # fmt: skip


def evaluate(job: dict) -> dict:
    """One arm C trial with the job's controller; the gate and the surrogate."""
    A = job["a"]
    wrap = None
    if job.get("params") is not None:
        wrap = make_wrap(job["variant"], job["params"], job.get("base_knots"))
    t = trial(A, offset=job.get("offset", HANDOFF), wrap=wrap, full=job.get("full", False))
    out = chain.run(t)
    s, qs = out["summary"], out["qpos"]
    scene = chain.scene_for(t)
    a = LR.extract(qs, scene)
    row = dict(key=job["key"], id=A["id"], same_touch=a["fi"] == A["fi"],
               post_fired=s["post_fired"])  # fmt: skip
    assert row["same_touch"] and s["post_fired"], (job["key"], a["fi"], A["fi"])
    walk = (LR.DECIM * s["walkon_k0"] - 1, len(qs) - 1) if s["walkon_k0"] is not None else None
    sc = LR.score(a, a["i_to"], a["fi"], _stand_z(), walk, axis="pollen")
    row.update({k: sc[k] for k in GATE_KEYS})
    row.update(fitness(a, sc, s, len(qs), _stand_z(), scene.far_x))
    if job.get("full"):  # the policy's own actions over the post window (variant b's centre)
        acts = [st["action"] for st in out["steps"] if st["phase"] == "post"]
        row["post_actions"] = np.asarray(acts, float).round(6).tolist()
    return row


# --- the landings -------------------------------------------------------------------------------
def _jsonl(p: Path) -> list[dict]:
    return LR._jsonl(p)


def stayed() -> dict[str, dict]:
    return {r["id"]: r for r in _jsonl(ARM_A) if r["cls"] == "j"}


def pick() -> list[dict]:
    """The rule in the module docstring; returns the picked arm A rows."""
    rows = list(stayed().values())
    out = []
    for body, k in ALLOC.items():
        g = [r for r in rows if r["first_body"] == body]
        forced = [r for r in g if r["id"] in CONTROLS]
        fc = {(r["seed"], r["fi"]) for r in forced}
        clusters: dict = {}
        for r in g:
            if (r["seed"], r["fi"]) not in fc:
                clusters.setdefault((r["seed"], r["fi"]), []).append(r)
        reps = []
        for c in clusters.values():
            c = sorted(c, key=lambda r: r["runup"])
            reps.append(c[(len(c) - 1) // 2])
        reps.sort(key=lambda r: (r["td_roll_h"], r["seed"], r["runup"]))
        m = k - len(forced)
        n = len(reps)
        assert m <= n, (body, m, n)
        idx = [min(n - 1, int(round((i + 0.5) * n / m - 0.5))) for i in range(m)]
        assert len(set(idx)) == m, (body, idx)
        out += forced + [reps[i] for i in idx]
    return out


def picks_mode() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "picks.json"
    if p.exists():
        raise SystemExit(f"{p} exists (fixed before the search); delete it by hand to re-pick")
    ps = pick()
    keep = ("id", "seed", "runup", "first_body", "fi", "k_touch", "td_roll_h", "td_pitch_h",
            "td_yaw", "td_vx", "td_vz", "td_com_x_past_far", "first_x")  # fmt: skip
    rule = __doc__.split("Landings")[1].split("Outputs")[0].strip()
    p.write_text(json.dumps(dict(rule=rule, alloc=ALLOC, controls=CONTROLS, handoff=HANDOFF,
                                 picks=[{k: r[k] for k in keep} for r in ps]),
                            indent=1))  # fmt: skip
    for r in ps:
        print(f"{r['id']:15s} {r['first_body']:11s} roll_h {r['td_roll_h']:6.1f} "
              f"yaw {r['td_yaw']:6.1f}")  # fmt: skip


def picked() -> list[dict]:
    st = stayed()
    return [st[r["id"]] for r in json.loads((OUT / "picks.json").read_text())["picks"]]


# --- the pool ------------------------------------------------------------------------------------
def _pool(procs: int):
    return mp.get_context("spawn").Pool(procs, maxtasksperchild=40)


def run_jobs(jobs: list[dict], path: Path, pool) -> dict[str, dict]:
    """Evaluate the jobs not cached in `path` (by "key"), appending rows as they arrive."""
    cache = {r["key"]: r for r in _jsonl(path)}
    todo = [j for j in jobs if j["key"] not in cache]
    if todo:
        with path.open("a") as f:
            for r in pool.imap_unordered(evaluate, todo):
                f.write(json.dumps(r) + "\n")
                f.flush()
                cache[r["key"]] = r
    return cache


def baseline_mode(procs: int) -> None:
    """x = 0 (roulade alone) at the hand-offs touch (offset 0, the 1b gate's) and touch + 0.1
    (offset HANDOFF, this search's), with the policy's actions (variant b's centre)."""
    P = picked()
    jobs = [dict(key=f"base|{A['id']}|o{o}", a=A, offset=o, full=True) for A in P
            for o in (0, HANDOFF)]  # fmt: skip
    with _pool(procs) as pool:
        rows = run_jobs(jobs, OUT / "baseline.jsonl", pool)
    ref = {r["id"]: r for r in _jsonl(HERE / "data/landroll/step1a/e3_arm_c.jsonl")}
    for A in P:
        b = rows[f"base|{A['id']}|o{HANDOFF}"]
        r0 = rows[f"base|{A['id']}|o0"]
        c = ref[A["id"]]
        same = (abs(b["rot_pollen"] - c["rot_pollen"]) < 1e-9 and b["recovered"] == c["recovered"]
                and b["pit"] == c["fell_in_pit"])  # fmt: skip
        print(f"{A['id']:15s} +0.1: rot {b['rot_pollen']:5.0f} rec {int(b['recovered'])} pit "
              f"{int(b['pit'])} fit {b['fit']:6.1f} (= step1a arm C: {same}) | touch: rot "
              f"{r0['rot_pollen']:5.0f} rec {int(r0['recovered'])} "
              f"pit {int(r0['pit'])}")  # fmt: skip


# --- the search ----------------------------------------------------------------------------------
def _h(x: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(x, float).tobytes()).hexdigest()[:16]


def _seed(variant: str, lid: str, r: int) -> int:
    return zlib.crc32(f"{variant}|{lid}|r{r}".encode()) % (2**31 - 1) + 1


class Landing:
    """One landing's IPOP-CMA-ES state (driven in lockstep by search_mode)."""

    def __init__(self, variant: str, A: dict, base_knots=None):
        self.v, self.A, self.base_knots = variant, A, base_knots
        self.r, self.g, self.used, self.total = -1, 0, 0, 0
        self.es = None
        self.best = None
        self.passed = None
        self.done = False
        self.next_restart()

    def next_restart(self) -> None:
        import cma

        self.r += 1
        if self.r >= len(RESTARTS):
            self.done = True
            return
        mult, _ = RESTARTS[self.r]
        pop = mult * (4 + int(3 * math.log(NPARAM)))
        self.es = cma.CMAEvolutionStrategy(np.zeros(NPARAM), SIGMA0, {
            "popsize": pop, "bounds": [-1, 1], "seed": _seed(self.v, self.A["id"], self.r),
            "verbose": -9})  # fmt: skip
        self.g, self.used = 0, 0

    def ask(self) -> list[dict]:
        self.xs = self.es.ask()
        return [dict(key=f"{self.v}|{self.A['id']}|r{self.r}|g{self.g}|{i}", h=_h(x), a=self.A,
                     variant=self.v, params=np.asarray(x).tolist(), base_knots=self.base_knots)
                for i, x in enumerate(self.xs)]  # fmt: skip

    def tell(self, rows: list[dict], best_f) -> None:
        f = np.array([r["fit"] for r in rows])
        self.es.tell(self.xs, list(-f))
        self.used += len(rows)
        self.total += len(rows)
        i = int(f.argmax())
        if self.best is None or f[i] > self.best["fit"]:
            self.best = dict(rows[i], params=np.asarray(self.xs[i]).tolist(), r=self.r, g=self.g,
                             total=self.total)  # fmt: skip
            best_f.write(json.dumps(self.best) + "\n")
            best_f.flush()
        rec = [k for k, r in enumerate(rows) if r["recovered"]]
        if rec:
            k = rec[0]
            self.passed = dict(rows[k], params=np.asarray(self.xs[k]).tolist(), r=self.r,
                               g=self.g, total=self.total)  # fmt: skip
            self.done = True
            return
        self.g += 1
        if self.used >= RESTARTS[self.r][1] or self.es.stop():
            self.next_restart()


def search_mode(variant: str, procs: int, ids=None, failed_of: str | None = None) -> None:
    P = picked()
    if ids:
        P = [A for A in P if A["id"] in ids]
    base = {r["key"]: r for r in _jsonl(OUT / "baseline.jsonl")}
    if failed_of:
        res = json.loads((OUT / f"result_{failed_of}.json").read_text())["landings"]
        P = [A for A in P if not res[A["id"]]["passed"]]
    path, best_p = OUT / f"evals_{variant}.jsonl", OUT / f"best_{variant}.jsonl"
    lands = []
    for A in P:
        b = base[f"base|{A['id']}|o{HANDOFF}"]
        bk = None
        if variant == "b":  # roulade's own actions at the knot times (its x = 0 run)
            acts = np.asarray(b["post_actions"])
            ks = [min(round(t / 0.02), len(acts) - 1) for t in KNOTS_S]
            bk = acts[ks].tolist()
        L = Landing(variant, A, bk)
        if variant == "a" and b["recovered"]:  # x = 0 is in the family: the baseline passes
            L.passed = dict(b, params=[0.0] * NPARAM, r=-1, g=-1, total=0, from_baseline=True)
            L.done = True
        lands.append(L)
    cache = {r["key"]: r for r in _jsonl(path)}
    t0 = time.time()
    with _pool(procs) as pool, path.open("a") as f, best_p.open("a") as bf:
        rnd = 0
        while any(not L.done for L in lands):
            act = [L for L in lands if not L.done]
            asks = {id(L): L.ask() for L in act}
            todo = [j for js in asks.values() for j in js
                    if not (j["key"] in cache and cache[j["key"]].get("h") == j["h"])]  # fmt: skip
            for r in pool.imap_unordered(evaluate, todo):
                r["h"] = next(j["h"] for j in todo if j["key"] == r["key"])
                f.write(json.dumps(r) + "\n")
                f.flush()
                cache[r["key"]] = r
            for L in act:
                L.tell([cache[j["key"]] for j in asks[id(L)]], bf)
            rnd += 1
            n_pass = sum(L.passed is not None for L in lands)
            print(f"round {rnd}: active {len(act)}, evaluated {len(todo)}, passed {n_pass}/"
                  f"{len(lands)}, {time.time() - t0:.0f} s", flush=True)  # fmt: skip
    write_result(variant, lands)


def write_result(variant: str, lands: list[Landing]) -> dict:
    p = OUT / f"result_{variant}.json"
    prev = json.loads(p.read_text())["landings"] if p.exists() else {}
    for L in lands:
        w = L.passed or L.best
        prev[L.A["id"]] = dict(passed=L.passed is not None, evals=L.total, restarts=L.r + 1,
                               from_baseline=bool(L.passed and L.passed.get("from_baseline")),
                               **{k: w.get(k) for k in ("fit", "r", "g", "total", *GATE_KEYS,
                                                        "pit", "t_pit", "pit_phase", "end_tilt",
                                                        "end_z", "comx_end", "max_x_past",
                                                        "tilt_last", "up", "params")})  # fmt: skip
    res = dict(variant=variant, handoff=HANDOFF, knots_s=KNOTS_S, restarts=RESTARTS,
               landings=prev)  # fmt: skip
    p.write_text(json.dumps(res, indent=1))
    return res


# --- the report ----------------------------------------------------------------------------------
TD_KEYS = ("td_yaw", "td_roll_h", "td_pitch_h", "td_vx", "td_vz", "td_com_x_past_far", "first_x",
           "td_roll_rate_b", "td_pitch_rate_b")  # fmt: skip


def joint_names() -> list[str]:
    m = chain.scene_for(trial(picked()[0])).model
    return [m.joint(int(j)).name for j in m.actuator_trnid[:, 0]]


def residual_story(params, names: list[str]) -> dict:
    """Variant a: the residual's largest joints (mean |offset| rad) per stretch of the window."""
    tab = knot_table(RES_MAX * np.clip(np.asarray(params), -1, 1).reshape(len(KNOTS_S), NJ))
    out = {}
    for lo, hi in ((0.0, 0.5), (0.5, 1.5), (1.5, 3.0)):
        seg = tab[round(lo / 0.02) : round(hi / 0.02)]
        mean = seg.mean(0)
        top = np.argsort(-np.abs(mean))[:4]
        out[f"{lo:g}-{hi:g}s"] = {names[j]: round(float(mean[j]), 2) for j in top}
    return out


def summary_mode() -> dict:
    P = picked()
    base = {r["key"]: r for r in _jsonl(OUT / "baseline.jsonl")}
    res = {v: json.loads((OUT / f"result_{v}.json").read_text())["landings"]
           for v in ("a", "b") if (OUT / f"result_{v}.json").exists()}  # fmt: skip
    names = joint_names()
    rows = []
    for A in P:
        b1, b0 = base[f"base|{A['id']}|o{HANDOFF}"], base[f"base|{A['id']}|o0"]
        row = dict(id=A["id"], first_body=A["first_body"], **{k: A[k] for k in TD_KEYS},
                   base_rec=b1["recovered"], base_rot=b1["rot_pollen"], base_pit=b1["pit"],
                   base_fit=b1["fit"], base_touch_rec=b0["recovered"],
                   base_touch_rot=b0["rot_pollen"], base_touch_pit=b0["pit"])  # fmt: skip
        for v, R in res.items():
            if A["id"] in R:
                r = R[A["id"]]
                row[v] = {k: r.get(k) for k in r if k != "params"}
                if v == "a" and r["passed"] and not r["from_baseline"]:
                    row[v]["story"] = residual_story(r["params"], names)
        row["recoverable"] = any(row.get(v, {}).get("passed") for v in ("a", "b"))
        rows.append(row)
    k = sum(r["recoverable"] for r in rows)
    corr = {}
    for key in TD_KEYS:
        g1 = [r[key] for r in rows if r["recoverable"]]
        g0 = [r[key] for r in rows if not r["recoverable"]]
        corr[key] = dict(rec_median=float(np.median(g1)) if g1 else None,
                         fail_median=float(np.median(g0)) if g0 else None,
                         rec=[round(x, 3) for x in sorted(g1)],
                         fail_range=([round(min(g0), 3), round(max(g0), 3)] if g0
                                     else None))  # fmt: skip
    bodies = {}
    for r in rows:
        bb = bodies.setdefault(r["first_body"], [0, 0])
        bb[0] += r["recoverable"]
        bb[1] += 1
    out = dict(k=k, n=len(rows), handoff=HANDOFF, by_first_body=bodies, touchdown=corr, rows=rows)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    print(f"recoverable {k}/{len(rows)}; by first body {bodies}")
    for r in rows:
        line = (f"{r['id']:15s} {r['first_body']:10s} roll {r['td_roll_h']:6.1f} yaw "
                f"{r['td_yaw']:6.1f} comx {r['td_com_x_past_far']:+.3f} | base +0.1 rot "
                f"{r['base_rot']:4.0f} pit {int(r['base_pit'])} rec {int(r['base_rec'])}, touch "
                f"rec {int(r['base_touch_rec'])}")  # fmt: skip
        for v in ("a", "b"):
            x = r.get(v)
            if x:
                line += (f" | {v}: {'PASS' if x['passed'] else 'fail'} n {x['evals']} fit "
                         f"{x['fit']:6.1f} rot {x['rot_pollen']:4.0f} latch "
                         f"{int(x['latch_pollen'])} pit {int(x['pit'])}"
                         f"{'@' + x['pit_phase'] if x['pit'] else ''} up "
                         f"{int(x['upright'])} ({x['up']:.2f}) walk "
                         f"{int(x['walkon'])}")  # fmt: skip
        print(line)
    for key, c in corr.items():
        print(f"  {key:18s} recoverable median {c['rec_median']}  others median "
              f"{c['fail_median']}")  # fmt: skip
    return out


def neighbours_mode(procs: int) -> None:
    """Extra (not the gate): each winning sequence replayed on its cluster's other run-ups (same
    seed and first-touch step; run-ups 5 mm apart), with the same controller."""
    st = stayed()
    jobs = []
    for v in ("a", "b"):
        p = OUT / f"result_{v}.json"
        if not p.exists():
            continue
        R = json.loads(p.read_text())["landings"]
        bk = {}
        if v == "b":
            base = {r["key"]: r for r in _jsonl(OUT / "baseline.jsonl")}
        for lid, r in R.items():
            if not r["passed"]:
                continue
            A0 = st[lid]
            if v == "b":
                acts = np.asarray(base[f"base|{lid}|o{HANDOFF}"]["post_actions"])
                bk = [acts[min(round(t / 0.02), len(acts) - 1)].tolist() for t in KNOTS_S]
            for n in st.values():
                if n["id"] != lid and (n["seed"], n["fi"]) == (A0["seed"], A0["fi"]):
                    jobs.append(dict(key=f"nb|{v}|{lid}|{n['id']}", a=n, variant=v,
                                     params=r["params"], base_knots=bk or None))  # fmt: skip
    with _pool(procs) as pool:
        rows = run_jobs(jobs, OUT / "neighbours.jsonl", pool)
    for j in jobs:
        r = rows[j["key"]]
        print(f"{j['key']:45s} rec {int(r['recovered'])} rot {r['rot_pollen']:4.0f} pit "
              f"{int(r['pit'])} up {int(r['upright'])} walk {int(r['walkon'])}")  # fmt: skip


def sheet_mode(variant: str, lid: str, name: str) -> None:
    """A contact sheet (landing_roll.sheet) of a landing's result row (passed or best) of
    `variant`, or of roulade alone (variant "base"). Render with LIBGL_ALWAYS_SOFTWARE=1 (CPU)."""
    from ..core.kit02 import media as m02

    A = stayed()[lid]
    params, bk = None, None
    if variant != "base":
        r = json.loads((OUT / f"result_{variant}.json").read_text())["landings"][lid]
        params = r["params"]
        if variant == "b":
            base = {x["key"]: x for x in _jsonl(OUT / "baseline.jsonl")}
            acts = np.asarray(base[f"base|{lid}|o{HANDOFF}"]["post_actions"])
            bk = [acts[min(round(t / 0.02), len(acts) - 1)].tolist() for t in KNOTS_S]
    wrap = make_wrap(variant, params, bk) if params is not None else None
    t = trial(A, wrap=wrap, themed=True)
    o = chain.run(t)
    a = LR.extract(o["qpos"], chain.scene_for(t))
    s = o["summary"]
    walk = ((LR.DECIM * s["walkon_k0"] - 1, len(o["qpos"]) - 1)
            if s["walkon_k0"] is not None else None)  # fmt: skip
    sc = LR.score(a, a["i_to"], a["fi"], _stand_z(), walk, axis="pollen")
    sc["_i0"] = a["i_to"]
    pol = {"a": "roulade + residual", "b": "open-loop program", "base": "roulade.onnx"}[variant]
    ks = [("leap", 0)] + [(k.replace("post", "roll"), s[f"{k}_k0"])
                          for k in ("post", "stand", "walkon")
                          if s[f"{k}_k0"] is not None]  # fmt: skip

    def phases(i, ks=ks):
        k = (i + 1) // LR.DECIM
        return next((n for n, k0 in reversed(ks) if k >= k0), ks[0][0])

    title = (f"feasibility {name}: {lid}, 1.75 A, 25 cm; touch: yaw {A['td_yaw']:.0f}, own roll "
             f"{A['td_roll_h']:.0f} deg, first {A['first_body']}; {pol} at touch + 0.1 s for "
             f"W {W:g} s, then velstand; t from the first far touch")  # fmt: skip
    path = LR.sheet(f"feas_{name}", m02.Film(o["model"], o["qpos"]), o["scene"], a, sc, a["fi"],
                    phases, title, out=OUT)  # fmt: skip
    print(
        json.dumps(
            dict(
                file=str(path.relative_to(HERE)),
                **{
                    k: sc[k]
                    for k in ("rot_pollen", "latch_pollen", "upright", "walkon", "recovered")
                },
            ),
            default=str,
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("mode", choices=("picks", "baseline", "search", "summary", "neighbours",
                                     "sheet"))  # fmt: skip
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--variant", default="a", choices=("a", "b", "base"))
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--failed-of", default=None)
    ap.add_argument("--id")
    ap.add_argument("--name")
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if a.mode == "picks":
        picks_mode()
    elif a.mode == "baseline":
        baseline_mode(a.procs)
    elif a.mode == "search":
        search_mode(a.variant, a.procs, a.ids, a.failed_of)
    elif a.mode == "summary":
        summary_mode()
    elif a.mode == "neighbours":
        neighbours_mode(a.procs)
    else:
        sheet_mode(a.variant, a.id, a.name)


if __name__ == "__main__":
    main()
