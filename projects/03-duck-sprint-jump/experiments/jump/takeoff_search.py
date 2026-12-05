"""E2: a running take-off that pushes UP during the last stride (CPU, no RL).

leap_research.py found that the trained leaps leave the ground at ~0.14 m/s upward, and that
30 cm needs the COM ~6 cm above the tops at the far edge: from the lip at 1.5 m/s that is
~0.37 m/s. Part B's body program (chain.residual_table_v2) was mirrored (both legs the same
offset) so it could not express a one-leg push with a swing-leg tuck.

Program (TakeoffSession, chain.Trial.takeoff): the sprint ONNX plus a per-leg open-loop residual
from the first foot touchdown at live d <= d_trig; that foot is the PUSH leg, the other the
SWING leg. After a delay k0, two phases: push (push-leg and swing-leg hip_pitch / knee / ankle,
neck_pitch / head_pitch) and flight (the same 8). Offsets are in the left leg's sign; a right
leg gets the negated offset (HOME's mirror, as residual_table_v2). Then the sprint alone.

Score (per trial, a 50 cm probe gap, as-trained sim, 1.75 A): for the owner's jump (take-off on
the top, vz > 0, flight >= 10 ms) the COM height (m, tops at z = 0) when the COM reaches
edge + 0.30 m, read off the control-step COM track; a valid jump whose COM never gets there
scores below every one that does; a non-jump scores below every jump, graded by its take-off vz
(slope for CMA). Not vz or rise: the scripted take-off had the highest vz and the lowest height.
Each candidate: the mean over K run-ups from 1.200-1.260 m (phase-mixed), seeds outside the gate.

  uv run --no-sync python -m experiments.jump.takeoff_search search [--procs 16] [--restarts 3] \
      [--gens 60]
  uv run --no-sync python -m experiments.jump.takeoff_search gate [--procs 16]
  uv run --no-sync python -m experiments.jump.takeoff_search film WIDTH SEED
"""

from __future__ import annotations

import argparse
import collections
import gc
import json
import math
import multiprocessing as mp
import os
import time
from dataclasses import replace

import numpy as np

from ..core import chain
from ..core.paths import HERE

# TAKEOFF_WIDE=1: offsets up to 1.4 rad (legs) / 2.0 rad (head), restarts seeded from the narrow
# search's best (rescaled): were the narrow runs' push offsets pinned at their bounds limiting?
WIDE = os.environ.get("TAKEOFF_WIDE") == "1"
OUT = HERE / ("data/research/takeoff/wide" if WIDE else "data/research/takeoff")
S175 = "data/training/sprint_any_1a75/iter_1499.onnx"
AMPS = 1.75
W_PROBE = 0.50
X_SCORE = 0.30  # m past the take-off edge
RUNUPS = tuple(round(1.20 + 0.005 * i, 3) for i in range(13))  # the gate's run-ups
K = 6  # trials per candidate
LEG_MAX = 1.4 if WIDE else 0.8  # rad (chain.RES_MAX)
HEAD_MAX = 2.0 if WIDE else 1.2  # rad (chain.HEAD_MAX)
N = 20
LEG = ((2, 3, 4), (11, 12, 13))  # hip_pitch, knee, ankle of the left / right leg
NECK, HEAD = 5, 6
PEN = 0.20
# initial guess (params in [-1, 1]): d_trig ~0.2 m, push at once for ~5 steps then ~8 steps of
# flight; the push leg extends in the backlash standing program's direction (ext_hip +, knee -,
# ankle +, data/research/standbl), the swing leg tucks, the head throws up (e_neck +, e_head -)
# in the push and comes back in flight (l_head +)
X0 = np.array([0.0, -1.0, 0.0, -0.1,
               0.5, -0.5, 0.5, -0.3, 0.5, -0.3, 0.7, -0.7,
               0.0, 0.0, 0.0, -0.3, 0.5, -0.3, -0.2, 0.7])  # fmt: skip


def d_trig(p) -> float:
    return 0.05 + (float(np.clip(p[0], -1, 1)) + 1) / 2 * 0.30


def takeoff_table(params, push: int) -> np.ndarray:
    """(steps, 14) residual from 20 params in [-1, 1] (params[0] = d_trig, used by the Trial),
    push = 0 (left foot) / 1 (right foot)."""
    p = np.clip(np.asarray(params, float), -1, 1)
    k0 = int(round((p[1] + 1) * 1.5))  # 0..3
    n_push = 1 + int(round((p[2] + 1) * 3.5))  # 1..8
    n_flight = 1 + int(round((p[3] + 1) * 7.5))  # 1..16
    tab = np.zeros((k0 + n_push + n_flight, 14))
    sign = (1.0, -1.0)  # right leg = -left
    a = k0
    for phase, n in enumerate((n_push, n_flight)):
        q = p[4 + 8 * phase : 12 + 8 * phase]
        row = np.zeros(14)
        for leg, off in ((push, q[0:3]), (1 - push, q[3:6])):
            row[list(LEG[leg])] = sign[leg] * LEG_MAX * off
        row[NECK], row[HEAD] = HEAD_MAX * q[6], HEAD_MAX * q[7]
        tab[a : a + n] = row
        a += n
    return tab


class TakeoffSession:
    """The sprint ONNX + takeoff_table from the switch on; chain.run sets .push (the foot that
    touched down) right after freezing it, before its first run."""

    def __init__(self, base, params):
        self.base, self.params, self.k = base, tuple(params), 0
        self.push, self.table = None, None

    def get_inputs(self):
        return self.base.get_inputs()

    def get_outputs(self):
        return self.base.get_outputs()

    def run(self, names, feeds):
        out = self.base.run(names, feeds)
        if self.table is None:
            assert self.push in (0, 1), self.push
            self.table = takeoff_table(self.params, self.push)
        if self.k < len(self.table):
            out = [out[0] + self.table[self.k][None, :].astype(np.float32)]
        self.k += 1
        return out


def trial(params, width: float, runup: float, seed: int, record: bool = False) -> chain.Trial:
    return chain.Trial(width, runup, S175, None, max_current=AMPS, seed=seed, probe=True,
                       trigger="touchdown", d_switch=d_trig(params), takeoff=tuple(params),
                       record=record)  # fmt: skip


def z_at(steps: list[dict], x: float) -> tuple[float | None, float]:
    """COM z where the COM first reaches world x (linear between control steps), and the
    farthest COM x reached."""
    xs = [r["com"][0] for r in steps]
    for i in range(1, len(steps)):
        if xs[i - 1] < x <= xs[i]:
            a = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
            return float(
                steps[i - 1]["com"][2] + a * (steps[i]["com"][2] - steps[i - 1]["com"][2])
            ), max(xs)
    return None, max(xs)


def score_of(out: dict) -> dict:
    s = out["summary"]
    edge = out["scene"]["edge_x"]
    z, xmax = z_at(out["steps"], edge + X_SCORE)
    vz = s.get("jq_vz_to")
    vz = vz if vz is not None and math.isfinite(vz) else -2.0
    if s.get("jq_valid"):
        sc = max(z, -0.12) if z is not None else -0.12 + 0.1 * min(xmax - edge - X_SCORE, 0.0)
    else:
        sc = -PEN + 0.1 * max(min(vz, 0.0), -2.0)
    return dict(score=float(sc), z30=z, valid=bool(s.get("jq_valid")), vz=float(vz),
                vx=s.get("jq_vx_to"), x0=s.get("jq_takeoff_x"), rise=s.get("jq_rise"),
                switched=bool(s.get("switched")))  # fmt: skip


def _eval(job) -> dict:
    params, runup, seed = job
    out = chain.run(trial(params, W_PROBE, runup, seed))
    r = score_of(out)
    out = None
    gc.collect()
    return r


def search(procs: int, restarts: int, gens: int, pop: int) -> None:
    import cma

    OUT.mkdir(parents=True, exist_ok=True)
    pool = mp.get_context("spawn").Pool(procs, maxtasksperchild=40)
    for c in range(1, restarts + 1):
        path = OUT / f"search_c{c}.json"
        if path.exists():
            continue
        rng = np.random.default_rng(1000 + c)
        x0 = X0 if c == 1 else np.clip(X0 + rng.normal(0, 0.3, N), -1, 1)
        if WIDE:  # the narrow best, same radians
            nb = json.loads((OUT.parent / "search_c3.json").read_text())["best"]["params"]
            x0 = np.array(nb, float)
            x0[4:10] *= 0.8 / LEG_MAX
            x0[12:18] *= 0.8 / LEG_MAX
            x0[[10, 11, 18, 19]] *= 1.2 / HEAD_MAX
            x0 = np.clip(x0 + (rng.normal(0, 0.1, N) if c > 1 else 0.0), -1, 1)
        es = cma.CMAEvolutionStrategy(x0, 0.35, {"popsize": pop, "bounds": [-1, 1],
                                                 "seed": c, "verbose": -9})  # fmt: skip
        best = dict(score=-math.inf)
        hist = []
        t0 = time.perf_counter()
        for g in range(gens):
            xs = es.ask()
            # phase-mixed: K run-ups and seeds per generation (same for every candidate in it;
            # seeds 1000+ never overlap the gate's 300-314)
            idx = rng.choice(len(RUNUPS), K, replace=False)
            cond = [(RUNUPS[i], 1000 + 97 * c + K * g + j) for j, i in enumerate(idx)]
            rows = pool.map(_eval, [(tuple(x), r, s) for x in xs for r, s in cond])
            sc = np.array([r["score"] for r in rows]).reshape(len(xs), K)
            m = sc.mean(1)
            es.tell(xs, list(-m))
            i = int(m.argmax())
            if m[i] > best["score"]:
                best = dict(score=float(m[i]), params=[float(v) for v in xs[i]], gen=g,
                            rows=rows[i * K : (i + 1) * K])  # fmt: skip
            v = np.array([r["valid"] for r in rows]).mean()
            zz = [r["z30"] for r in rows if r["valid"] and r["z30"] is not None]
            hist.append(dict(gen=g, max=float(m.max()), median=float(np.median(m)), valid=float(v),
                             best=best["score"]))  # fmt: skip
            print(f"c{c} gen {g:3d}: max {m.max() * 100:6.1f} median {np.median(m) * 100:6.1f} "
                  f"best {best['score'] * 100:6.1f} cm; valid {v:.2f}; median z30 of valid "
                  f"{(np.median(zz) * 100 if zz else math.nan):5.1f} cm", flush=True)  # fmt: skip
        path.write_text(json.dumps(dict(cma_seed=c, best=best, hist=hist,
                                        wall_s=time.perf_counter() - t0), indent=1))  # fmt: skip
    pool.close()


def best_params() -> dict:
    rs = [json.loads(f.read_text()) for f in sorted(OUT.glob("search_c*.json"))]
    return max(rs, key=lambda r: r["best"]["score"])


# --- the gate: the phase-mixed CPU grid at 25 / 30 cm ------------------------------------------
def _gate_one(job) -> dict:
    from ..leap import leap_research as L

    params, width, runup, seed = job
    t = trial(params, width, runup, seed, record=True)
    out = chain.run(t)
    s = out["summary"]
    row = dict(width=width, runup=runup, seed=seed)
    for k in L.KEYS:
        v = s.get(k)
        row[k] = v.item() if isinstance(v, np.generic) else v
    row.update(L.replay(out, t))
    row["cls"] = L.classify(row)
    out = None
    gc.collect()
    return row


def gate(procs: int) -> None:
    b = best_params()
    p = tuple(b["best"]["params"])
    jobs = [(p, w, r, s) for w in (0.25, 0.30) for r in RUNUPS for s in range(300, 315)]
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=8) as pool:
        rows = pool.map(_gate_one, jobs)
    (OUT / "gate.json").write_text(json.dumps(dict(params=p, cma_seed=b["cma_seed"],
                                                   rows=rows), indent=1, default=str))  # fmt: skip
    sc = b["best"]["score"] * 100
    print(f"best program: restart c{b['cma_seed']}, search score {sc:.1f} cm, "
          f"d_trig {d_trig(p):.3f} m")  # fmt: skip
    for w in (0.25, 0.30):
        for name, seeds in (("gate seeds 300-304", range(300, 305)),
                            ("fresh seeds 310-314", range(310, 315)),
                            ("seeds 305-309", range(305, 310))):  # fmt: skip
            rr = [r for r in rows if r["width"] == w and r["seed"] in seeds]
            c = collections.Counter(r["cls"][0] for r in rr)
            up = [r for r in rr if r.get("jq_takeoff_top")]
            vz = np.median([r["jq_vz_to"] for r in up if r.get("jq_vz_to") is not None])
            rise = np.median([r["jq_rise"] for r in rr if r.get("jq_rise") is not None
                              and math.isfinite(r["jq_rise"])])  # fmt: skip
            print(f"  {int(w * 100)} cm {name}: stayed {c['j']}/{len(rr)}, median take-off vz "
                  f"{vz:+.2f} m/s, median rise {rise * 100:.2f} cm; first failed "
                  + " ".join(f"{k}:{c.get(k, 0)}" for k in "abcdefghij"))  # fmt: skip


def film(width: float, seed_runup: str) -> None:
    import common  # noqa: F401  (MUJOCO_GL before mujoco)
    from common import compose, video

    from ..core.kit02 import media as m02
    from ..leap import leap_media as lm
    from ..leap import leap_research as L

    runup, seed = seed_runup.split(":")
    p = tuple(best_params()["best"]["params"])
    t = trial(p, width, float(runup), int(seed), record=True)
    out = chain.run(t)
    s = out["summary"]
    row = L.replay(out, t)
    themed = chain.run(replace(t, themed=True, probe=False))
    f = m02.Film(themed.pop("model"), themed.pop("qpos"))
    edge, far = out["scene"]["edge_x"], out["scene"]["far_x"]
    t_to = next(r["t"] for r in out["steps"] if r["com"][0] >= edge + row["to_com_x"])
    size = (960, 540)
    cam = lm.view_cam(edge - 0.35, far + 0.35, 0.02, size, elevation=-12.0)
    frames = list(f.frames(max(t_to - 0.3, 0.0), t_to + 0.7, size, cam, speed=0.25))
    cap = (f"{int(width * 100)} cm gap, searched take-off: vz {s['jq_vz_to']:+.2f} m/s, rise "
           f"{s['jq_rise'] * 100:.1f} cm, 4x slow")  # fmt: skip
    frames = compose.label_clip(frames, cap)
    name = f"takeoff{int(width * 100)}_R{runup}_s{seed}"
    path = video.write_gif(OUT / f"{name}.gif", frames, fps=30, gif_fps=20, width=720)
    print(path, path.stat().st_size // 1024, "kB", L.classify(row), s.get("jq_vz_to"),
          s.get("jq_rise"))  # fmt: skip


def current(runups=RUNUPS[:6], seed: int = 300) -> None:
    """Is the push current-limited? For the best program and the sprint alone (zero residual),
    from the switch to the take-off (chain.jump_quality's take-off step): the share of physics
    steps each leg joint of the push / swing leg spends at >= 98 % of the 1.75 A limit."""
    import gap_scene as gs

    p = tuple(best_params()["best"]["params"])
    names = ("hip_pitch", "knee", "ankle")
    for label, params in (("best", p), ("sprint alone", (p[0],) + (0.0,) * (N - 1))):
        share = collections.defaultdict(list)
        for r in runups:
            cap: dict = {}
            make = gs.make_sim

            def mk(*a, cap=cap, make=make, **kw):
                sim = make(*a, **kw)
                step, log = sim._physics_step, []

                def logged(cb, step=step, sim=sim, log=log):
                    step(cb)
                    log.append(np.abs(np.asarray(sim.current, float)).copy())

                sim._physics_step, cap["sim"], cap["log"] = logged, sim, log
                return sim

            gs.make_sim = mk
            try:
                out = chain.run(trial(params, W_PROBE, r, seed))
            finally:
                gs.make_sim = make
            s, log = out["summary"], np.asarray(cap["log"])
            sess = cap["sim"].skills.session
            push = getattr(sess, "push", None)
            dt = cap["sim"].control_dt
            n_dec = round(dt / 0.005)
            k_sw = next((r_["k"] for r_ in out["steps"] if r_["phase"] == "leap"), None)
            if k_sw is None or push is None:
                continue
            assert len(log) == len(out["steps"]) * n_dec, (len(log), len(out["steps"]))
            # the take-off: the last control step before the COM is 1 cm past its take-off x
            edge = out["scene"]["edge_x"]
            k_to = next(
                (r_["k"] for r_ in out["steps"] if r_["com"][0] >= edge + s["jq_takeoff_x"]),
                None,
            )
            if k_to is None or k_to <= k_sw:
                continue
            seg = log[k_sw * n_dec : (k_to + 1) * n_dec]
            for leg_name, leg in (("push", push), ("swing", 1 - push)):
                for j, jn in zip(LEG[leg], names, strict=True):
                    share[f"{leg_name} {jn}"].append(float((seg[:, j] >= 0.98 * AMPS).mean()))
            share["vz"].append(s["jq_vz_to"])
        print(f"{label}: share of push-stance physics steps at the 1.75 A limit (mean of "
              f"{len(share['vz'])} run-ups), take-off vz {np.mean(share['vz']):+.2f}")  # fmt: skip
        print("  " + ", ".join(f"{k} {np.mean(v):.2f}" for k, v in share.items() if k != "vz"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("search", "gate", "film", "current"))
    ap.add_argument("args", nargs="*")
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--gens", type=int, default=60)
    ap.add_argument("--pop", type=int, default=16)
    a = ap.parse_args()
    if a.mode == "search":
        search(a.procs, a.restarts, a.gens, a.pop)
    elif a.mode == "gate":
        gate(a.procs)
    elif a.mode == "current":
        current()
    else:
        film(float(a.args[0]), a.args[1])


if __name__ == "__main__":
    main()
