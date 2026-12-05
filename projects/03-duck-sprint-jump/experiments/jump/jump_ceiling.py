"""Step 0 of the real jump: does swinging the head and trunk buy lift and distance? (CPU, no RL)

The owner's jump (2026-11-30): up at take-off (COM vz > 0 at the last run-up contact), every
robot part off the ground (a contact-free flight >= 10 ms), the first touch on the far
platform's TOP (any part: head or body landings are fine), not a fall that strikes the pit's
near or far face and gets across. chain.jump_quality measures it per physics step.

The head (neck subtree) is 0.280 of the duck's 0.737 kg (38 %). No search so far moved it for
lift: 02's ceiling.py jump program holds it at STANCE, and leap_ceiling.py's residual had
neck_pitch only and maximised reach while the COM was high (it found the dive).

Part A, `stand`: 02's scripted standing jump (ceiling.Jump, 14 params, same sim: reference,
groundcontact robot, no backlash) plus 7 head params (HEAD_PARAMS: crouch / push / landing
poses of neck_pitch and head_pitch, the push's timing relative to the hip). Objective: 02's
"rise" (COM rise above its take-off height in flight), same budget as 02 (6 seeds x 80 gens x
16). Head-locked = 02's stored runs (data/ceiling.parquet, objective rise): the head-free
search space contains them (head params 0 = 02's program).

Part B, `run`: off the sprint (chain.py, as-trained sim, standing at R = 1.2 m, the switch at
D_SWITCH): the sprint + chain.residual_table_v2 (19 params: start, gather / push / flight
lengths, per phase hip / knee / ankle mirrored + neck_pitch + head_pitch). Head-locked: the
head entries are 0 (13 searched). Score on a 50 cm probe gap, mean of SEEDS: the robot's
first point to drop below the platform-top plane after take-off, metres past the edge
(jq_x_clear: the widest far top it would touch first), minus PENALTY when the take-off is not
the owner's jump (not up, not off the top, or no flight).

`check`: each run's best program at real gap widths on fresh seeds: jq_clean (the owner's
jump, first touch on the far top), jq_crossed (+ COM past the far edge), jq_stayed (+ never in
the pit). Ceiling (fixed before the run) = the widest width with jq_stayed >= 3/5.
`baseline`: the trained leaps (iteration 1499) and the sprint alone, same widths and seeds:
how many of their crossings are jumps by this definition.

  uv run --no-sync python -m experiments.jump.jump_ceiling stand [--procs 16]
  uv run --no-sync python -m experiments.jump.jump_ceiling run --sprint any_1a0 --arm head \
      [--procs 16]
  uv run --no-sync python -m experiments.jump.jump_ceiling check --sprint any_1a0 --arm head
  uv run --no-sync python -m experiments.jump.jump_ceiling baseline
  uv run --no-sync python -m experiments.jump.jump_ceiling report
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing as mp
import sys
import time

import numpy as np

from ..core import chain
from ..core.paths import HERE

sys.path.insert(0, str(HERE.parent / "02-duck-jump"))
OUT = HERE / "data/jump0"
SPRINTS = {
    "any_1a0": ("data/training/sprint_any_1a0/iter_0700.onnx", 1.0),
    "any_1a75": ("data/training/sprint_any_1a75/iter_1499.onnx", 1.75),
    "upright_1a0": ("data/training/sprint_upright_1a0/iter_0800.onnx", 1.0),
}
LEAPS = {
    "any_1a0": "data/training/leap_any_1a0/iter_1499.onnx",
    "any_1a75": "data/training/leap_any_1a75/iter_1499.onnx",
    "upright_1a0": "data/training/leap_upright_1a0/iter_1499.onnx",
}
RUNUP = 1.2
SEEDS = (0, 1, 2, 3)
# v3: the program starts at the first left-foot touchdown inside D_SWITCH, not at D_SWITCH.
# v2 (distance trigger, data/jump0/v2_distance_trigger/) scored 21 cm on its search seeds at
# 1.0 A head-free but took off upward in 2/5 fresh seeds: the open-loop program met the gait
# in a different phase each seed.
TRIGGER = "touchdown"
CMA_SEEDS = (1, 2, 3)  # restarts per arm; check / report use the best of them
CHECK_SEEDS = (300, 301, 302, 303, 304)
W_PROBE = 0.50
PENALTY = 0.15  # not the owner's jump: scored from -PENALTY down (score())
VZ_W, VZ_FLOOR, X_W = 0.1, -2.0, 0.1  # its slope: take-off vz (m/s) and a little x_clear
NO_CLEAR = -0.30  # no point ever dropped below the tops past take-off (stopped on the run-up)
POP, GENS = 16, 120
CHECK_W = {1.0: (0.10, 0.15, 0.20, 0.25, 0.30), 1.75: (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)}
BASE_W = (0.10, 0.15, 0.20, 0.25)
STAYED_MIN = 3  # of 5: the ceiling rule
HEAD_IDX = [7, 8, 12, 13, 17, 18]  # residual_table_v2 params of neck / head (3 phases)


# --- Part A: the standing jump with a head --------------------------------------------------
HEAD_PARAMS = [  # (name, low, high, start): offsets from STANCE (rad); 0 = 02's program
    ("c_neck", -1.2, 1.2, 0.0),
    ("c_head", -1.2, 1.2, 0.0),
    ("e_neck", -1.2, 1.2, 0.0),
    ("e_head", -1.2, 1.2, 0.0),
    ("d_head", -0.20, 0.10, 0.0),  # head push switch - hip push switch (s)
    ("l_neck", -1.2, 1.2, 0.0),
    ("l_head", -1.2, 1.2, 0.0),
]
STAND_SEEDS = (1, 2, 3, 4, 5, 6)
STAND_GENS = 80
STAND_LIMITS = (1.0, 1.75)


def _head_jump_cls():
    import ceiling as C

    class HeadJump(C.Jump):
        """02's Jump; neck_pitch (5) and head_pitch (6) follow their own crouch / push / land
        poses: ramped with the crouch, a step at the hip push + d_head, a step at landing."""

        def __init__(self, p: dict):
            super().__init__(p)
            S = C.STANCE[[5, 6]]
            lo, hi = self.lo[[5, 6]], self.hi[[5, 6]]
            self.hC = np.clip(S + [p["c_neck"], p["c_head"]], lo, hi)
            self.hE = np.clip(S + [p["e_neck"], p["e_head"]], lo, hi)
            self.hL = np.clip(S + [p["l_neck"], p["l_head"]], lo, hi)
            self.hS = S
            self.s_head = self.t_push + p["d_head"]

        def targets(self, t: float) -> np.ndarray:
            x = super().targets(t).copy()
            if t < 0:
                return x
            a = min(t / self.p["t_crouch"], 1.0)
            h = self.hS + (self.hC - self.hS) * a
            h = h + (self.hE - h) * float(C._u(t, self.s_head))
            h = h + (self.hL - h) * float(C._u(t, self.s_land))
            x[[5, 6]] = h
            return x

    return C, HeadJump


_BENCH = None


_CONTACTS: list[float] = []  # program times of non-foot floor contacts in the last simulate


def _stand_init():
    """One bench per worker; its physics step also logs non-foot floor contacts (the feet-only
    objectives: every head-free program found with 02's objectives crouches onto its head and
    shins and pushes off from them, which at a pit edge rests the head across the gap)."""
    global _BENCH
    import ceiling as C
    from ducks import microduck as md

    b = C.make_bench()
    sim = b.sim
    step = sim._physics_step
    n = [0]
    settle = round(C.SETTLE_S / C.CTRL_DT) * md.DECIMATION

    def logged(cb):
        step(cb)
        n[0] += 1
        d = sim.data
        for i in range(d.ncon):
            g1, g2 = d.contact.geom[i]
            o = g2 if g1 == b.floor else (g1 if g2 == b.floor else -1)
            if o >= 0 and o not in b.feet:
                _CONTACTS.append((n[0] - settle) * md.SIM_DT)
                break

    def reset_log():
        n[0] = 0
        _CONTACTS.clear()

    sim._physics_step = logged
    b.reset_log = reset_log
    _BENCH = b


def stand_run(task) -> dict:
    import cma

    C, HeadJump = _head_jump_cls()
    obj = task.get("objective", "rise")
    arm = task.get("arm", "head")
    spec = C.JUMP_PARAMS + (HEAD_PARAMS if arm == "head" else [])
    tag = "" if obj == "rise" else f"{obj}_"
    tag += "" if arm == "head" else "locked_"
    path = OUT / f"stand_{tag}{task['limit']:.2f}A_s{task['seed']}.json"
    if path.exists():
        return json.loads(path.read_text())
    b = _BENCH
    C.set_current(b, task["limit"])
    opts = {"bounds": [0, 1], "popsize": POP, "seed": task["seed"], "maxiter": STAND_GENS,
            "verbose": -9}  # fmt: skip
    es = cma.CMAEvolutionStrategy(C.x0_of(spec), C.SIGMA0, opts)
    best = None
    t0 = time.perf_counter()
    for _ in range(STAND_GENS):
        X = es.ask()
        fs = []
        for u in X:
            p = C.denorm(spec, u)
            if arm != "head":
                p.update({n: 0.0 for n, *_ in HEAD_PARAMS})
            b.reset_log()
            r = C.simulate(b, HeadJump(p))
            r["kneel"] = bool(r["flight"] and any(t < r["t_takeoff"] for t in _CONTACTS))
            f = stand_fitness(C, obj, r)
            fs.append(-f)
            if best is None or f > best["fitness"]:
                best = dict(fitness=f, params=p, **{k: _f(r.get(k)) for k in STAND_KEYS})
        es.tell(X, fs)
    out = dict(limit=task["limit"], seed=task["seed"], objective=obj, arm=arm,
               wall_s=time.perf_counter() - t0, best=best)  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    return out


def stand_fitness(C, obj: str, r: dict) -> float:
    """rise: 02's. distance: 02's flight distance of the trunk, counted only for the owner's jump
    (COM vz > 0 at take-off); otherwise 02's no-flight shaping (-5 cm + ballistic range).
    *_feet: the same, but a jump with any non-foot floor contact before take-off (kneel) scores
    -5 cm: the push must come from the feet, the head and trunk only swing."""
    base = obj.removesuffix("_feet")
    if obj.endswith("_feet") and r.get("kneel"):
        return -0.05
    if base == "rise":
        return C.fitness("rise", r)
    if r["flight"] and r["com_vz_takeoff"] > 0:
        return float(r["dist_trunk"])
    return float(-0.05 + r["ballistic_range_max"])


STAND_KEYS = ("flight", "com_rise", "flight_time", "com_vz_takeoff", "apex_gain", "dist_trunk",
              "dist_feet", "max_tilt_after", "peak_current", "kneel", "t_takeoff")  # fmt: skip


def _f(v):
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def stand(procs: int, objective: str = "rise", arms=("head",)) -> None:
    tasks = [dict(limit=lim, seed=s, objective=objective, arm=arm) for arm in arms
             for lim in STAND_LIMITS for s in STAND_SEEDS]  # fmt: skip
    with mp.get_context("fork").Pool(procs, initializer=_stand_init) as pool:
        res = pool.map(stand_run, tasks, chunksize=1)
    for arm, lim in [(a, lim) for a in arms for lim in STAND_LIMITS]:
        rr = [r["best"] for r in res if r["limit"] == lim and r.get("arm", "head") == arm]
        top = max(rr, key=lambda b: b["fitness"])
        print(f"stand {objective} {arm} {lim} A: best fitness {top['fitness'] * 100:.2f} cm, "
              f"rise {top['com_rise'] * 100:.2f} cm, trunk distance {top['dist_trunk'] * 100:.1f} "
              f"cm, vz_to {top['com_vz_takeoff']:.2f}, flight {top['flight_time'] * 1000:.0f} ms; "
              "per seed " + " ".join(f"{b['fitness'] * 100:.2f}" for b in rr),
              flush=True)  # fmt: skip


def stand_locked() -> dict:
    """02's head-locked rise runs (same code, sim and budget): best per limit."""
    import pandas as pd

    df = pd.read_parquet(HERE.parent / "02-duck-jump/data/ceiling.parquet")
    out = {}
    for lim in STAND_LIMITS:
        s = df[(df.objective == "rise") & (df.limit == lim)]
        i = s.fitness.idxmax()
        out[lim] = dict(com_rise=float(s.loc[i, "com_rise"]),
                        flight_time=float(s.loc[i, "flight_time"]), n=len(s))  # fmt: skip
    return out


# --- Part C: the standing head leap at a real gap edge ---------------------------------------
GAP_TOES = (0.0, 0.01, 0.02)  # toe behind the take-off edge (m): the three "seeds"
GAP_W = {1.0: (0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20),
         1.75: (0.10, 0.125, 0.15, 0.175, 0.20, 0.225, 0.25, 0.30)}  # fmt: skip
GAP_AFTER_S = 2.0  # simulated after the program's end
GAP_MIN = 2  # of 3 toe offsets: the standing-leap ceiling rule


def best_stand(objective: str, lim: float, arm: str = "head") -> dict:
    tag = "" if objective == "rise" else f"{objective}_"
    tag += "" if arm == "head" else "locked_"
    bb = [json.loads(f.read_text())["best"] for f in OUT.glob(f"stand_{tag}{lim:.2f}A_s*.json")]
    return max(bb, key=lambda b: b["fitness"])


def locked_stand(objective: str, lim: float) -> dict:
    """02's best head-locked program for `objective` whose take-off is up (owner's jump)."""
    import pandas as pd

    df = pd.read_parquet(HERE.parent / "02-duck-jump/data/ceiling.parquet")
    s = df[(df.objective == objective) & (df.limit == lim)]
    s = s[s.flight.astype(bool) & (s.com_vz_takeoff > 0)]
    i = s[METRIC[objective]].idxmax()
    p = json.loads(s.loc[i, "params"])
    return dict(params={**p, **{n: 0.0 for n, *_ in HEAD_PARAMS}})


METRIC = {"rise": "com_rise", "distance": "dist_trunk"}


def gap_trial(job) -> dict:
    """The standing program (HeadJump, 02's sim: reference BAM, groundcontact robot, no
    backlash) from STANCE with the toe `toe` behind the edge of a `width` gap (03's leap
    geometry: 1.5 m landing box, 1.2 m wide, 0.30 m pit). chain.jump_quality's outcome."""
    import gap_scene as gs
    from ducks import microduck as md

    params, lim, width, toe = job
    C, HeadJump = _head_jump_cls()
    if C.Program.lo is None:
        C.make_bench()  # sets the joint ranges Program.pose clips to
    scene = gs.build(width, toe, takeoff_len=1.0, backlash=False, landing_len=1.5,
                     platform_width=0.6 * 2)  # fmt: skip
    sim = gs.make_sim(scene, md.Config(backlash=False, ort_threads=1))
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
    n_end = round((prog.end + GAP_AFTER_S) / C.CTRL_DT)
    pit = False
    for k in range(-n_settle, n_end):
        sim.bam_ctrl.q_target[:] = prog.targets(k * C.CTRL_DT)
        for _ in range(md.DECIMATION):
            sim._physics_step(None)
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
    out = {k: _f(v) if not isinstance(v, str) else v for k, v in out.items()}
    out.update(fell_in_pit=bool(pit), com_end_past_far=float(com[-1, 0] - scene.far_x),
               com_max_past_far=float(com[:, 0].max() - scene.far_x),
               com_end_z=float(com[-1, 2]))  # fmt: skip
    out.update(width=width, toe=toe, limit=lim, crossed=crossed, stayed=crossed and not pit,
               jq_crossed=bool(out["jq_clean"] and crossed),
               jq_stayed=bool(out["jq_clean"] and crossed and not pit))  # fmt: skip
    sim = b = scene = None
    gc.collect()
    return out


def standgap(procs: int, objectives=("distance", "rise")) -> None:
    progs = {}
    for lim in STAND_LIMITS:
        for obj in objectives:
            for arm in ("head", "locked"):
                if obj.endswith("_feet"):
                    progs[(lim, obj, arm)] = best_stand(obj, lim, arm)["params"]
                else:  # 02's objectives: the head-free search here, head-locked = 02's runs
                    best = best_stand(obj, lim) if arm == "head" else locked_stand(obj, lim)
                    progs[(lim, obj, arm)] = best["params"]
    jobs, keys = [], []
    for (lim, obj, arm), p in progs.items():
        for w in GAP_W[lim]:
            for toe in GAP_TOES:
                jobs.append((p, lim, w, toe))
                keys.append((lim, obj, arm))
    # a fresh scene + sim per trial: recycle workers (8 GB OOM-killed without it)
    with mp.get_context("fork").Pool(procs, maxtasksperchild=8) as pool:
        rows = pool.map(gap_trial, jobs, chunksize=1)
    for r, (_lim, obj, arm) in zip(rows, keys, strict=True):
        r.update(objective=obj, arm=arm)
    (OUT / f"standgap_{'_'.join(objectives)}.json").write_text(
        json.dumps(rows, indent=1, default=_f)
    )
    for lim, obj, arm in progs:
        rr = [r for r in rows if (r["limit"], r["objective"], r["arm"]) == (lim, obj, arm)]
        top = max((w for w in GAP_W[lim]
                   if sum(r["jq_stayed"] for r in rr if r["width"] == w) >= GAP_MIN),
                  default=0)  # fmt: skip
        print(f"standing {obj} program, {arm}, {lim} A: leap ceiling (jump, stayed >= "
              f"{GAP_MIN}/3) {top * 100:.1f} cm", flush=True)  # fmt: skip
        for w in GAP_W[lim]:
            ww = [r for r in rr if r["width"] == w]
            print(f"    {w * 100:5.1f} cm: up {sum(r['jq_up'] for r in ww)}, clean "
                  f"{sum(r['jq_clean'] for r in ww)}, crossed {sum(r['jq_crossed'] for r in ww)}, "
                  f"stayed {sum(r['jq_stayed'] for r in ww)}/3, first touch "
                  f"{[r['jq_first'] for r in ww]}", flush=True)  # fmt: skip


# --- Part B: off the sprint ------------------------------------------------------------------
def _full(params, arm: str) -> np.ndarray:
    """The 19 residual_table_v2 params; head-locked arms search 13 and get zeros."""
    if arm == "head":
        return np.asarray(params, float)
    x = np.zeros(chain.RES_V2)
    x[[i for i in range(chain.RES_V2) if i not in HEAD_IDX]] = params
    return x


def _trial(job) -> dict:
    params, sprint, width, seed = job
    path, amps = SPRINTS[sprint]
    t = chain.Trial(width, RUNUP, path, None, "stand", amps, seed, probe=True, trigger=TRIGGER,
                    residual=tuple(float(v) for v in params))  # fmt: skip
    s = chain.run(t)["summary"]
    return {k: _f(v) if not isinstance(v, str) else v for k, v in s.items()}


def score(s: dict) -> float:
    """Valid jump: x_clear (m). Not a jump: below every valid one, graded so the search can
    climb toward one: VZ_W x the take-off vz (<= 0 counts; up but no flight or off the face
    sits at 0), plus a little x_clear. v1 (a flat -PENALTY) gave no slope: at 1.0 A no
    candidate in 52 generations took off upward, the search only grew the dive."""
    x = s.get("jq_x_clear")
    x = x if x is not None and math.isfinite(x) else NO_CLEAR
    if s.get("jq_valid"):
        return float(x)
    vz = s.get("jq_vz_to")
    vz = vz if vz is not None and math.isfinite(vz) else VZ_FLOOR
    return float(-PENALTY + VZ_W * max(min(vz, 0.0), VZ_FLOOR) + X_W * min(x, 0.3))


def run(sprint: str, arm: str, procs: int) -> None:
    for c in CMA_SEEDS:
        run_one(sprint, arm, procs, c)


def run_one(sprint: str, arm: str, procs: int, cma_seed: int) -> None:
    import cma

    name = f"run_{sprint}_{arm}_c{cma_seed}"
    if (OUT / f"{name}.json").exists():
        return
    n = chain.RES_V2 if arm == "head" else chain.RES_V2 - len(HEAD_IDX)
    pool = mp.get_context("fork").Pool(procs)
    base = pool.map(_trial, [(np.zeros(chain.RES_V2), sprint, W_PROBE, s) for s in SEEDS])
    base_score = float(np.mean([score(b) for b in base]))
    print(f"{name}: sprint alone score {base_score * 100:.1f} cm", flush=True)
    es = cma.CMAEvolutionStrategy(np.zeros(n), 0.4, {"popsize": POP, "bounds": [-1, 1],
                                  "seed": cma_seed, "verbose": -9})  # fmt: skip
    best = dict(score=base_score, params=np.zeros(chain.RES_V2).tolist())
    hist = []
    t0 = time.perf_counter()
    for g in range(GENS):
        xs = es.ask()
        full = [_full(x, arm) for x in xs]
        rows = pool.map(_trial, [(f, sprint, W_PROBE, s) for f in full for s in SEEDS])
        sc = np.array([score(r) for r in rows]).reshape(len(xs), len(SEEDS))
        m = sc.mean(1)
        valid = np.array([r["jq_valid"] for r in rows]).reshape(len(xs), len(SEEDS)).mean(1)
        es.tell(xs, list(-m))
        i = int(m.argmax())
        if m[i] > best["score"]:
            best = dict(score=float(m[i]), params=full[i].tolist(), gen=g,
                        rows=rows[i * len(SEEDS) : (i + 1) * len(SEEDS)])  # fmt: skip
        hist.append(dict(gen=g, max=float(m.max()), median=float(np.median(m)),
                         valid_share=float(valid.mean())))  # fmt: skip
        print(f"  gen {g:2d}: best {m.max() * 100:5.1f} cm (overall {best['score'] * 100:5.1f}), "
              f"valid take-offs {valid.mean():.2f}", flush=True)  # fmt: skip
    pool.close()
    OUT.mkdir(parents=True, exist_ok=True)
    out = dict(sprint=sprint, arm=arm, cma_seed=cma_seed, base=base, base_score=base_score,
               best=best, hist=hist, wall_s=time.perf_counter() - t0)  # fmt: skip
    (OUT / f"{name}.json").write_text(json.dumps(out, indent=1, default=_f))


def best_run(sprint: str, arm: str) -> dict:
    rs = [json.loads(f.read_text()) for f in sorted(OUT.glob(f"run_{sprint}_{arm}_c*.json"))]
    return max(rs, key=lambda r: r["best"]["score"])


def check(sprint: str, arm: str, procs: int) -> None:
    r = best_run(sprint, arm)
    p = np.asarray(r["best"]["params"])
    amps = SPRINTS[sprint][1]
    widths = CHECK_W[amps]
    with mp.get_context("fork").Pool(procs) as pool:
        rows = pool.map(_trial, [(p, sprint, w, s) for w in widths for s in CHECK_SEEDS])
    for row, (w, s) in zip(rows, [(w, s) for w in widths for s in CHECK_SEEDS], strict=True):
        row.update(width=w, seed=s)
    (OUT / f"check_{sprint}_{arm}.json").write_text(json.dumps(rows, indent=1, default=_f))
    _print_rows(f"check {sprint} {arm}", rows, widths)


def baseline(procs: int) -> None:
    jobs = []
    for sp in SPRINTS:
        for kind in ("leap", "sprint"):
            for w in BASE_W:
                for s in CHECK_SEEDS:
                    jobs.append((sp, kind, w, s))
    with mp.get_context("fork").Pool(procs) as pool:
        rows = pool.map(_base_trial, jobs)
    (OUT / "baseline.json").write_text(json.dumps(rows, indent=1, default=_f))
    for sp in SPRINTS:
        for kind in ("leap", "sprint"):
            _print_rows(
                f"baseline {sp} {kind}",
                [r for r in rows if r["sprint_name"] == sp and r["kind"] == kind],
                BASE_W,
            )


def _base_trial(job) -> dict:
    sp, kind, w, seed = job
    path, amps = SPRINTS[sp]
    t = chain.Trial(w, RUNUP, path, LEAPS[sp] if kind == "leap" else None, "stand", amps, seed,
                    probe=True)  # fmt: skip
    s = chain.run(t)["summary"]
    out = {k: _f(v) if not isinstance(v, str) else v for k, v in s.items()}
    out.update(sprint_name=sp, kind=kind, width=w, seed=seed)
    return out


OUTCOMES = ("crossed", "stayed", "jq_up", "jq_valid", "jq_clean", "jq_crossed", "jq_stayed")


def _print_rows(title: str, rows: list[dict], widths) -> None:
    print(title, flush=True)
    for w in widths:
        rr = [r for r in rows if abs(r["width"] - w) < 1e-6]
        k = {key: sum(bool(r.get(key)) for r in rr) for key in OUTCOMES}
        rises = [r["jq_rise"] for r in rr if r.get("jq_rise") is not None]
        rise = float(np.nanmedian(rises)) * 100 if rises else math.nan
        fl = np.median([r.get("jq_flight_s") or 0.0 for r in rr]) * 1000
        print(f"  {int(round(w * 100)):2d} cm: crossed {k['crossed']}/{len(rr)}, stayed "
              f"{k['stayed']} | jump: up {k['jq_up']}, valid {k['jq_valid']}, clean "
              f"{k['jq_clean']}, crossed {k['jq_crossed']}, stayed {k['jq_stayed']} | median "
              f"rise {rise:.1f} cm, flight {fl:.0f} ms", flush=True)  # fmt: skip


def ceiling_of(rows: list[dict], key: str = "jq_stayed") -> float:
    """The widest width with >= STAYED_MIN of the trials passing `key` (0 if none)."""
    ok = [
        w
        for w in {r["width"] for r in rows}
        if sum(bool(r.get(key)) for r in rows if r["width"] == w) >= STAYED_MIN
    ]
    return max(ok, default=0.0)


def report() -> None:
    lock = stand_locked()
    print("Part A, standing jump, best COM rise above take-off (02's sim and budget):")
    for lim in STAND_LIMITS:
        fs = sorted(OUT.glob(f"stand_{lim:.2f}A_s*.json"))
        if not fs:
            continue
        bb = [json.loads(f.read_text())["best"] for f in fs]
        top = max(bb, key=lambda b: b["fitness"])
        lk = lock[lim]
        print(f"  {lim} A: head locked (02) {lk['com_rise'] * 100:.2f} cm "
              f"({lk['flight_time'] * 1000:.0f} ms) | head free {top['com_rise'] * 100:.2f} cm "
              f"({top['flight_time'] * 1000:.0f} ms), {len(fs)} seeds")  # fmt: skip
    print("Part B, off the sprint (R 1.2 m, as-trained sim):")
    for sp in SPRINTS:
        for arm in ("locked", "head"):
            if not list(OUT.glob(f"run_{sp}_{arm}_c*.json")):
                continue
            r = best_run(sp, arm)
            _report_run(r)


def _report_run(r: dict) -> None:
    c = OUT / f"check_{r['sprint']}_{r['arm']}.json"
    line = (
        f"  {r['sprint']:11s} {r['arm']:6s}: probe score sprint alone "
        f"{r['base_score'] * 100:5.1f} -> best {r['best']['score'] * 100:5.1f} cm "
        f"(restart c{r['cma_seed']})"
    )
    if c.exists():
        rows = json.loads(c.read_text())
        line += (
            f" | ceiling (jump, stayed >= {STAYED_MIN}/5) {ceiling_of(rows) * 100:.0f} cm,"
            f" (jump, crossed) {ceiling_of(rows, 'jq_crossed') * 100:.0f} cm"
        )
    print(line)


def headstill(backlash: bool = False) -> list[dict]:
    """The head ablation: each best feet-only standing program, replayed as found and with its
    head entries zeroed (the same leg program, neck and head held at stance). backlash=False:
    02's bench, the programs of data/jump0; True: the +/-1 deg backlash bench, the programs
    leap_research.py standbl searched on it (data/research/standbl, distance_feet only).
    Writes headstill[_bl].json next to the programs."""
    global OUT
    import ceiling as C

    out0, make = OUT, C.make_bench
    if backlash:
        OUT = HERE / "data/research/standbl"
        C.make_bench = lambda backlash=False: make(backlash=True)
    try:
        _stand_init()
        _, HeadJump = _head_jump_cls()
        b, rows = _BENCH, []
        objs = ("distance_feet",) if backlash else ("rise_feet", "distance_feet")
        for obj in objs:
            for lim in STAND_LIMITS:
                best = best_stand(obj, lim, "head")
                C.set_current(b, lim)
                for arm in ("head", "still"):
                    p = dict(best["params"])
                    if arm == "still":
                        p.update({n: 0.0 for n, *_ in HEAD_PARAMS})
                    b.reset_log()
                    r = C.simulate(b, HeadJump(p))
                    r["kneel"] = bool(r["flight"] and any(t < r["t_takeoff"] for t in _CONTACTS))
                    row = dict(objective=obj, limit=lim, arm=arm, backlash=backlash,
                               fitness=stand_fitness(C, obj, r),
                               head_params={n: p[n] for n, *_ in HEAD_PARAMS},
                               **{k: _f(r.get(k)) for k in STAND_KEYS})  # fmt: skip
                    rows.append(row)
                    print(f"{'backlash' if backlash else '02 bench'} {obj:13s} {lim:4.2f} A "
                          f"{arm:5s}: flight {row['flight']}, rise {row['com_rise'] * 100:5.2f} "
                          f"cm, vz_to {row['com_vz_takeoff']:+.2f}, flight "
                          f"{(row['flight_time'] or 0) * 1000:3.0f} ms, trunk "
                          f"{row['dist_trunk'] * 100:5.1f} cm, kneel {row['kneel']}, score "
                          f"{row['fitness'] * 100:5.1f} cm | d_head {p['d_head'] * 1000:+.0f} ms",
                          flush=True)  # fmt: skip
        (OUT / f"headstill{'_bl' if backlash else ''}.json").write_text(json.dumps(rows, indent=1))
        return rows
    finally:
        OUT, C.make_bench = out0, make


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("mode", choices=("stand", "standgap", "run", "check", "baseline", "report",
                                     "headstill"))  # fmt: skip
    ap.add_argument("--backlash", action="store_true", help="headstill on the backlash bench")
    ap.add_argument("--sprint", choices=sorted(SPRINTS))
    ap.add_argument("--arm", choices=("head", "locked"), default="head")
    ap.add_argument("--procs", type=int, default=16)
    objs = ("rise", "distance", "rise_feet", "distance_feet")
    ap.add_argument("--objective", choices=objs, default="rise")
    ap.add_argument("--objectives", nargs="+", choices=objs, default=["distance", "rise"])
    ap.add_argument("--arms", nargs="+", choices=("head", "locked"), default=["head"])
    a = ap.parse_args()
    if a.mode == "stand":
        stand(a.procs, a.objective, tuple(a.arms))
    elif a.mode == "standgap":
        standgap(a.procs, tuple(a.objectives))
    elif a.mode == "run":
        run(a.sprint, a.arm, a.procs)
    elif a.mode == "check":
        check(a.sprint, a.arm, a.procs)
    elif a.mode == "baseline":
        baseline(a.procs)
    elif a.mode == "headstill":
        headstill(a.backlash)
    else:
        report()


if __name__ == "__main__":
    main()
