"""Open Duck Mini v2 vs Pollen Microduck, side by side: the project's contract media.

uv run python compare.py               -> media/hero.gif, media/long.mp4, media/chart.png, and
                                          every number of the README's "Two ducks" table
uv run python compare.py --no-media    -> the numbers only (~1 min)
uv run python compare.py --only walk shove ...
                                       -> just those long.mp4 sections, each to
                                          media/compare_<section>.mp4, to check them

demo.py calls main() after the Open Duck set. Inputs, all produced by the per-duck scripts
(gitignored, so a fresh clone needs those scripts run first; main() names what is missing):
  data/open/{experiments,training_eval,training_push}.parquet, data/open/training/
  data/micro/experiments.parquet, data/micro/training_{eval,push}_{walk,velstand}.parquet,
  data/micro/training_getup_velstand.parquet, data/micro/training/{walk,velstand}/,
  media/micro/skills.mp4 (skills.py)

What is compared, and how (every number below is printed by table()):
  walk   each duck's walk test (training_eval.py): stand 1 s, then forward for 11 s, 5 starts.
         Open Duck at 0.15 m/s with accel +0 (as trained); Microduck at 0.3 m/s in as_trained
         physics (each policy on its own training robot, ducks/microduck.trained_robot).
         Speed = net world-x displacement / time from 2 s; turn = mean |heading change|.
  shove  the same protocol for both: walking, the base gets 0.3-1.0 m/s added to its xy
         velocity at 4 s and 8 s, from 8 directions, 12 s. One fall test for both: the trunk
         tilts past 70 deg (mjlab's fell_over; on the Microduck's 70-geom VelStand robot a duck
         lying on its side rests at 70-90 deg). Microduck "up again": fell, and upright at
         12 s (tilt < 25 deg, trunk above 9 cm). Open Duck can't get up in this sim: only its
         soles collide, so a fallen duck sinks through the floor (n/a, not 0 %). The Open Duck
         shoves are rerun here to record the tilt; the past-horizontal falls must equal
         data/open/training_push.parquet's, which checks the rerun is the same test.
  Policies: Open Duck retrain iteration 1000 and the published BEST_WALK_ONNX_2; Microduck
  walk retrain 3999 and shipped alpha_walking (5-geom walk robot), VelStand retrain 2999
  and shipped velstand (70-geom VelStand robot).
"""

import argparse
import itertools
import re
import subprocess
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import common  # noqa: F401  (headless GL + ffmpeg setup; import before mujoco)
from common import cards, compose, paths, render, theme, video

import experiments
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import pandas as pd
import report
import training_eval as te
import viz
from ducks import get_duck
from ducks import microduck as md
from ducks import open_duck as od
from PIL import Image, ImageDraw

FPS = 25
NN = paths.project_number(__file__)
MEDIA_ROOT = paths.media_dir(__file__)
PROJECT = Path(__file__).resolve().parent
W, H = render.WIDE[1], render.WIDE[0]  # 1280 x 720
OPEN_VX, MICRO_VX = te.VX, viz.MICRO_VX  # each duck's working command: 0.15, 0.3 m/s
FALL_TILT = 70.0
SHOVES = te.PUSH_MAGNITUDES  # 0.3 .. 1.0 m/s, both ducks
SKILLS_MP4 = PROJECT / "media" / "micro" / "skills.mp4"
# skills.mp4 (skills.py): 2.5 s title + 7 s intro, then the chapters it prints (walk 15.0 s,
# alpha 13.6, sit 16.3, pick 10.5, kick_left 9.2, kick_right 9.2, roulade 14.0, roller 15.7,
# crouch 14.5). (start s, length s) of the cuts, inside the chapters' real-time runs.
SKILL_CUTS = (("sit and stand", 39.5, 4.0), ("ground pick", 55.4, 4.0),
              ("kick", 65.9, 3.5), ("roller skates", 98.5, 4.0))  # fmt: skip
HERO_T = (3.0, 9.5)  # s of the hero walk: 6.5 s, walking towards the camera
FRONT_CAM = dict(distance=0.8, azimuth=200, elevation=-10)  # demo.HERO_CAM, both ducks
SIDE_CAM = dict(distance=0.95, azimuth=120, elevation=-12)
MONO = "JetBrains Mono"


@dataclass(frozen=True)
class Pol:
    key: str
    duck: str
    label: str
    it: int
    run: str | None = None  # Microduck training run whose parquets hold its tests
    color: str = theme.FG
    ls: str = "-"

    @property
    def onnx(self) -> Path:
        if self.duck == "open":
            return get_duck("open").policy if self.it == te.PUBLISHED else \
                dict(te.checkpoints("open"))[self.it]  # fmt: skip
        return dict(te.micro_policies(self.run))[self.it]


POLICIES = (
    Pol("open_final", "open", "Open Duck retrain, iter 1000", 1000, color=theme.ACCENT),
    Pol("open_pub", "open", "Open Duck published BEST_WALK_ONNX_2", te.PUBLISHED,
        color=theme.MUTED, ls="--"),
    Pol("micro_walk", "micro", "Microduck walk retrain, iter 3999", 3999, "walk", theme.FG),
    Pol("micro_alpha", "micro", "Microduck shipped alpha_walking", -2, "walk", theme.MUTED, "--"),
    Pol("micro_vs", "micro", "Microduck VelStand retrain, iter 2999", 2999, "velstand",
        theme.ACCENT),
    Pol("micro_vs_pub", "micro", "Microduck shipped velstand", -1, "velstand", theme.ACCENT_2,
        "--"),
)  # fmt: skip
P = {p.key: p for p in POLICIES}


def require_inputs() -> None:
    need = [
        *(PROJECT / "data" / "open" / f for f in ("experiments.parquet", "training_eval.parquet",
                                                    "training_push.parquet")),
        PROJECT / "data" / "micro" / "experiments.parquet", te.getup_path("velstand"),
        *(te.out_path("micro", r) for r in te.MICRO_RUNS),
        *(te.push_path("micro", r) for r in te.MICRO_RUNS),
        te.run_dir("open") / "metrics.jsonl",
        *(te.run_dir("micro", r) / "metrics.jsonl" for r in te.MICRO_RUNS),
        te.run_dir("open") / "iter_1000.onnx", te.run_dir("open") / "iter_0100.onnx",
        te.run_dir("open") / "iter_0400.onnx", te.run_dir("micro", "walk") / "iter_0250.onnx",
        te.run_dir("micro", "walk") / "iter_0500.onnx",
        te.run_dir("micro", "walk") / "iter_3999.onnx",
        te.run_dir("micro", "velstand") / "iter_2999.onnx",
        SKILLS_MP4,
    ]  # fmt: skip
    missing = [str(p.relative_to(PROJECT)) for p in need if not p.exists()]
    if missing:
        raise SystemExit("compare.py needs the per-duck outputs first (experiments.py, "
                         "training_eval.py, train_progress.py for both ducks); missing: "
                         + ", ".join(missing))  # fmt: skip


# --- measurements ----------------------------------------------------------------------------
def tilt_deg(quat: np.ndarray) -> float:
    """Angle between the trunk's z axis and world up."""
    w, x, y, z = quat
    return float(np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1))))


@cache
def open_shove(key: str) -> pd.DataFrame:
    """training_eval.push_test, played on past the fall, with the tilt recorded."""
    pol, model = P[key], od.load_model()
    rows = []
    for mag in SHOVES:
        for d in range(te.PUSH_DIRECTIONS):
            cfg = od.Config(command=te.command, seed=0, onnx=str(pol.onnx), accel_offset=0.0)
            sim = od.DuckSim(cfg, model=model)
            recs = sim.run(te.SECONDS, on_physics=te.shove(te.push_kick(mag, d)),
                           stop_on_fall=False)  # fmt: skip
            tilt = np.array([tilt_deg(r["qpos"][3:7]) for r in recs])
            rows.append({"magnitude": mag, "direction": d,
                         "fell_90": any(r["fallen"] for r in recs),
                         "fell": bool((tilt > FALL_TILT).any()), "up": False,
                         "max_tilt": tilt.max()})  # fmt: skip
    df = pd.DataFrame(rows)
    stored = pd.read_parquet(te.push_path("open"))
    stored = stored[stored.iteration == pol.it].sort_values(["magnitude", "direction"])
    assert (stored.fell.to_numpy() == df.fell_90.to_numpy()).all(), f"{key}: not the same test"
    return df


@cache
def micro_push(run: str) -> pd.DataFrame:
    return pd.read_parquet(te.push_path("micro", run))


def shove(key: str) -> pd.DataFrame:
    """One row per shove: magnitude, direction, fell (tilt > 70 deg), up (fell, then upright)."""
    pol = P[key]
    if pol.duck == "open":
        return open_shove(key)
    p = micro_push(pol.run)
    p = p[(p["mode"] == "as_trained") & (p.vx == MICRO_VX) & (p.iteration == pol.it)]
    return pd.DataFrame({"magnitude": p.magnitude, "direction": p.direction, "fell": p.fell_70,
                         "up": p.fell_70 & p.upright_end, "max_tilt": p.max_tilt})  # fmt: skip


def walk(key: str) -> pd.DataFrame:
    pol = P[key]
    if pol.duck == "open":
        e = pd.read_parquet(te.out_path("open"))
        return e[e.iteration == pol.it].rename(columns={"mode": "verdict"})
    e = pd.read_parquet(te.out_path("micro", pol.run))
    return e[(e["mode"] == "as_trained") & (e.vx == MICRO_VX) & (e.iteration == pol.it)]


def mode_of(s: pd.Series) -> str:
    vc = s.value_counts()
    return vc.index[0] + ("" if vc.iloc[0] == len(s) else f" ({vc.iloc[0]}/{len(s)})")


def first_where(df: pd.DataFrame, pred) -> int:
    """First checkpoint (iteration >= 0) whose most common walk-test verdict passes pred."""
    g = df[df.iteration >= 0].groupby("iteration").verdict.agg(lambda s: s.value_counts().index[0])
    return int(next(i for i, v in g.items() if pred(v)))


def learned_first() -> dict:
    out = {}
    oe = pd.read_parquet(te.out_path("open")).rename(columns={"mode": "verdict"})
    me = pd.read_parquet(te.out_path("micro", "walk"))
    me = me[(me["mode"] == "as_trained") & (me.vx == MICRO_VX)]
    for name, e, rew in (
        ("open", oe, te.training_metrics("open")["eval/episode_reward"]),
        ("micro", me, te.training_metrics("micro", "walk")["Train/mean_reward"]),
    ):
        stand = first_where(e, lambda v: v.startswith("stands"))
        walks = first_where(e, lambda v: v.startswith("walks"))
        out[name] = dict(stand=stand, walk=walks, r0=float(rew.loc[0]),
                         r_stand=float(rew.loc[stand]))  # fmt: skip
    g = pd.read_parquet(te.getup_path("velstand"))
    g = g[(g["mode"] == "as_trained") & (g.iteration >= 0)].groupby("iteration").upright_end
    n = int(g.size().iloc[0])
    up = g.sum()
    out["getup"] = dict(it=int(next(i for i, v in up.items() if v == n)), n=n,
                        up=n, it0=int(up.loc[0]))  # fmt: skip
    return out


def training() -> dict:
    """Steps and wall-clock of the three retrains, from their own logs."""
    tm = te.training_metrics("open")
    loc = next(PROJECT.glob("vendor/Open_Duck_Playground/.venv/lib/python*/site-packages/"
                            "mujoco_playground/config/locomotion_params.py"), None)  # fmt: skip
    envs = int(re.search(r"num_envs=(\d+)", loc.read_text()).group(1)) if loc else None
    out = {"open": dict(steps=int(tm.env_steps.iloc[-1]), wall_s=float(tm.wall_s.iloc[-1]),
                        iterations=int(tm.index[-1]), envs=envs,
                        per_iter=int(tm.env_steps.iloc[-1] / tm.index[-1]),
                        stack="Open_Duck_Playground: MJX (JAX) + Brax PPO")}  # fmt: skip
    for run in te.MICRO_RUNS:
        lg = report.micro_log(run)
        out[run] = dict(steps=lg["total_steps"], wall_s=lg["elapsed_s"], elapsed=lg["elapsed"],
                        iterations=lg["iterations"], envs=lg["num_envs"],
                        per_iter=lg["total_steps"] // lg["iterations"], overflow=lg["overflow"],
                        stack="microduck_rl: mjlab (MuJoCo Warp) + rsl_rl PPO")  # fmt: skip
    return out


def curves() -> dict:
    """Episode length (of 1,000 steps) against env steps and wall-clock, per run. VelStand
    starts where the walk run ended: it is warm-started from the walk's last checkpoint."""
    tm = te.training_metrics("open")
    out = {"open": (tm.env_steps.to_numpy(), tm.wall_s.to_numpy(),
                    tm["eval/avg_episode_length"].to_numpy())}  # fmt: skip
    off_steps = off_wall = 0.0
    for run in ("walk", "velstand"):
        tm = te.training_metrics("micro", run)
        per = report.micro_log(run)["total_steps"] / len(tm)
        steps = (tm.index.to_numpy() + 1) * per + off_steps
        wall = tm.wall_s.to_numpy() + off_wall
        out[run] = (steps, wall, tm["Train/mean_episode_length"].to_numpy())
        off_steps, off_wall = steps[-1], wall[-1]
    return out


def policy_facts() -> dict:
    import how_it_works
    import micro_story

    o, m = how_it_works.Policy(), micro_story.Policy()
    return {
        "open": dict(widths=o.widths, params=sum(o.layer_params), act="SiLU",
                     out=f"{o.widths[-1]} outputs, tanh on the first {o.n_act}"),
        "micro": dict(widths=m.widths, params=sum(m.layer_params), act="ELU",
                      out=f"{m.widths[-1]} outputs, used raw (no tanh, no clip)"),
    }  # fmt: skip


def actuator_facts() -> dict:
    om = od.load_model()
    mm = md.load_model(collisions="velstand", backlash=True)
    bl = [mm.joint(j).range for j in range(mm.njnt) if "backlash" in mm.joint(j).name]
    return {
        "open_kp": float(om.actuator_gainprm[0, 0]),
        "open_tau": float(om.actuator_forcerange[0, 1]),
        "micro_backlash_deg": float(np.degrees(bl[0][1])), "micro_backlash_n": len(bl),
        "micro_tau": float(mm.actuator_forcerange[0, 1]),
        "open_mass": float(om.body_mass[1:].sum()),
        "micro_mass": float(md.load_model().body_mass[1:].sum()),
    }  # fmt: skip


def mismatch_facts() -> dict:
    oe = pd.read_parquet(experiments.out_path("open")).groupby("config").speed.mean()
    me = pd.read_parquet(experiments.out_path("micro"))
    me = me[me.vx == MICRO_VX].groupby("config").speed.mean()
    base = me["reference (infer_policy.py)"]
    return {
        "open_offset": oe["accel offset 0"] / oe["baseline (vendor sim)"] - 1,
        "open_base": oe["baseline (vendor sim)"], "open_off0": oe["accel offset 0"],
        "micro_deployed": me["as_deployed"] / base - 1,
        "micro_scale": me["action scale 0.9"] / base - 1,
        "micro_lowpass": me["low-pass 0.5 / 0.7"] / base - 1,
        "micro_trained": me["as_trained"] / base - 1,
        "micro_base": base,
    }  # fmt: skip


def knee_lag(df: pd.DataFrame, t0: float = 4.0, t1: float = 9.0) -> tuple[int, float]:
    """(control steps, amplitude ratio) of the left knee behind its target (report.knee_lag,
    on the target column, which both ducks record)."""
    w = df[(df.t >= t0) & (df.t < t1)]
    c, q = w["target.left_knee"].to_numpy(), w["joint_pos.left_knee"].to_numpy()
    c, q = c - c.mean(), q - q.mean()
    corr = [np.dot(c[: len(c) - L], q[L:]) for L in range(15)]
    return int(np.argmax(corr)), float(q.std() / c.std())


def table(f: dict | None = None) -> dict:
    """Print every number of the README's "Two ducks" section; returns them."""
    f = f or facts()
    print("== Two ducks (compare.py)")
    a, pf, tr = f["act"], f["policy"], f["train"]
    print(
        f"mass in the MJCF: Open Duck {a['open_mass']:.3f} kg, Microduck {a['micro_mass']:.3f} kg"
    )
    for d in ("open", "micro"):
        g = get_duck(d)
        print(f"{g.title}: sensors {', '.join(g.sensors)}; actuator {g.actuator}")
        print(f"  obs {g.obs_dim}: " + " · ".join(f"{n} {k}" for n, k in g.obs_slices))
        p = pf[d]
        print(f"  network {' -> '.join(map(str, p['widths']))}, {p['act']}, {p['out']}; "
              f"{p['params']:,} weights + biases")  # fmt: skip
    print(f"actuators: Open Duck MuJoCo position kp {a['open_kp']:.2f}, |tau| <= "
          f"{a['open_tau']:.2f} N m; Microduck BAM, |tau| <= {a['micro_tau']:.3f} N m at 7.4 V, "
          f"{a['micro_backlash_n']} backlash hinges of +/-{a['micro_backlash_deg']:.1f} deg "
          "(as_trained)")  # fmt: skip
    for d, (lag, amp) in f["lag"].items():
        print(f"  {d}: left knee lags its target {lag} control steps = {lag * 20} ms, "
              f"amplitude {amp:.2f} (hero walk, 4-9 s)")  # fmt: skip
    for k, t in tr.items():
        wall = t.get("elapsed") or f"{t['wall_s'] / 60:.1f} min"
        print(
            f"training {k}: {t['stack']}; {t['envs']} envs, {t['iterations']} iterations x "
            f"{t['per_iter']:,} = {t['steps']:,} env steps; wall-clock {wall} "
            f"({t['steps'] / t['wall_s']:,.0f} env steps/s)"
            + (f"; contact-sensor overflow lines {t['overflow']}" if "overflow" in t else "")
        )
    lf = f["first"]
    for d in ("open", "micro"):
        x = lf[d]
        print(f"learned first ({d}): stands by iteration {x['stand']} (reward {x['r0']:.1f} -> "
              f"{x['r_stand']:.1f}), walks by {x['walk']}")  # fmt: skip
    g = lf["getup"]
    print(
        f"VelStand get-up (as_trained): iteration 0 {g['it0']}/{g['n']}, first "
        f"{g['n']}/{g['n']} at iteration {g['it']}"
    )
    print(f"\nwalk test: Open Duck {OPEN_VX} m/s (accel +0), Microduck {MICRO_VX} m/s as_trained; "
          "5 starts, 12 s")  # fmt: skip
    for p in POLICIES:
        w = f["walk"][p.key]
        print(
            f"  {p.label:40s} falls {int(w.fell.sum())}/{len(w)}  speed {w.speed.mean():.3f} "
            f"m/s ({w.speed.mean() / (OPEN_VX if p.duck == 'open' else MICRO_VX):.0%} of "
            f"command)  |turn| {w.yaw_deg.abs().mean():5.1f} deg  {mode_of(w.verdict)}"
        )
    print(f"\nshove test: 4 s and 8 s, 8 directions, fall = tilt > {FALL_TILT:g} deg; "
          f"common magnitudes {', '.join(f'{m:g}' for m in SHOVES)} m/s")  # fmt: skip
    for p in POLICIES:
        s = f["shove"][p.key]
        c = s[s.magnitude.isin(SHOVES)]
        by = c.groupby("magnitude").fell.sum().astype(int)
        up = f"{int(c.up.sum())}/{int(c.fell.sum())}" if p.duck == "micro" else "n/a"
        extra = (f"  (past horizontal: {int(s.fell_90.sum())}/{len(s)})"
                 if "fell_90" in s else "")  # fmt: skip
        print(
            f"  {p.label:40s} fell {int(c.fell.sum())}/{len(c)} = {c.fell.mean():.0%}, up "
            f"again {up}; per magnitude {by.tolist()}{extra}"
        )
    gu = pd.read_parquet(te.getup_path("velstand"))
    gu = gu[gu["mode"] == "as_trained"].groupby("iteration").upright_end
    print("get-up test (velstand robot, as_trained, 24 lying starts): " + ", ".join(
        f"{te.micro_label(i)} {int(gu.sum().loc[i])}/{int(gu.size().loc[i])}"
        for i in (2999, -1, -2, te.OUR_WALK)))  # fmt: skip
    mf = f["mismatch"]
    print(f"mismatches: Open Duck accel x +1.3 (mujoco_infer.py) vs +0: {mf['open_base']:.4f} vs "
          f"{mf['open_off0']:.4f} m/s ({mf['open_offset']:+.0%} without it); Microduck at "
          f"{MICRO_VX} m/s vs reference {mf['micro_base']:.4f}: as_deployed "
          f"{mf['micro_deployed']:+.0%}, scale 0.9 {mf['micro_scale']:+.0%}, low-pass "
          f"{mf['micro_lowpass']:+.0%}, as_trained {mf['micro_trained']:+.0%}")  # fmt: skip
    n_onnx = sum(1 for x in md.MICRO_HF_FILES if x.endswith(".onnx"))
    print(f"published policies: Open Duck 1 (BEST_WALK_ONNX_2.onnx), Microduck {n_onnx}")
    return f


@cache
def facts() -> dict:
    hero = hero_runs()
    return {
        "act": actuator_facts(), "policy": policy_facts(), "train": training(),
        "first": learned_first(), "mismatch": mismatch_facts(),
        "walk": {p.key: walk(p.key) for p in POLICIES},
        "shove": {p.key: shove(p.key) for p in POLICIES},
        "lag": {d: knee_lag(hero[d]["df"]) for d in ("open", "micro")},
    }  # fmt: skip


# --- simulation runs for the films -----------------------------------------------------------
@cache
def themed(duck: str, collisions: str = "groundcontact", backlash: bool = False):
    if duck == "open":
        return od.load_model(themed=True)
    return md.load_model(themed=True, collisions=collisions, backlash=backlash)


def open_sim(onnx=None, accel_offset: float | None = None, on_physics=None, seconds=12.0,
             stop_on_fall=True, seed=0) -> dict:  # fmt: skip
    kw = {} if accel_offset is None else {"accel_offset": accel_offset}
    cfg = od.Config(command=te.command, seed=seed, onnx=str(onnx) if onnx else None, **kw)
    model = themed("open")
    recs = od.DuckSim(cfg, model=model).run(seconds, on_physics=on_physics,
                                             stop_on_fall=stop_on_fall)  # fmt: skip
    return {"duck": "open", "model": model, "df": od.to_frame(recs)}


def micro_sim(onnx=None, mode="reference", on_physics=None, seconds=12.0, seed=0) -> dict:
    cfg = md.Config(mode=mode, onnx=str(onnx) if onnx else None, seed=seed, ort_threads=1,
                    command=experiments.micro_command(MICRO_VX))  # fmt: skip
    model = themed("micro", cfg.get("collisions"), cfg.get("backlash"))
    recs = md.MicroduckSim(cfg, model=model).run(seconds, on_physics=on_physics,
                                                 stop_on_fall=False)  # fmt: skip
    return {"duck": "micro", "model": model, "df": md.to_frame(recs)}


@cache
def hero_runs() -> dict:
    """Each vendor's own sim loop: mujoco_infer.py (accel +1.3) and infer_policy.py."""
    return {"open": open_sim(seconds=HERO_T[1] + 0.5, seed=None),
            "micro": micro_sim(seconds=HERO_T[1] + 0.5, seed=None)}  # fmt: skip


def qpos(run: dict) -> np.ndarray:
    return od.cols(run["df"], "qpos_")


def render_run(run: dict, idx, size, cam: dict, track: bool = False) -> Iterator[np.ndarray]:
    """Frames of control steps idx. Fixed camera (cam has lookat), or tracking the trunk
    along a straight-line fit of its path (track=True)."""
    m, q = run["model"], qpos(run)
    idx = np.asarray(idx)
    if track:
        fx, fy = (np.polyfit(idx, q[idx, c], 1) for c in (0, 1))
    d = mujoco.MjData(m)
    z = 0.14 if run["duck"] == "open" else 0.11
    with render.Renderer(m, size, camera=render.free_camera(**cam) if "lookat" in cam
                         else None) as r:  # fmt: skip
        for i in idx:
            d.qpos[:] = q[i]
            mujoco.mj_forward(m, d)
            c = None
            if track:
                look = (float(np.polyval(fx, i)), float(np.polyval(fy, i)), z)
                c = render.free_camera(**dict(cam, lookat=look))
            img = r.render(d, camera=c)
            yield viz.attribute(img, "br") if run["duck"] == "micro" else img


# --- drawing helpers (PIL) -------------------------------------------------------------------
def canvas(size=(W, H), color=theme.BG):
    img = Image.new("RGB", size, theme.rgb(color))
    return img, ImageDraw.Draw(img)


def text(draw, xy, s, size=18, color=theme.FG, mono=False, weight="regular", anchor="la"):
    draw.text(xy, s, font=theme.font(size, mono=mono, weight=weight), fill=theme.rgb(color),
              anchor=anchor)  # fmt: skip


def wrap(draw, s: str, size: int, width: int, mono=False) -> list[str]:
    fnt = theme.font(size, mono=mono)
    out, line = [], ""
    for word in s.split(" "):
        trial = f"{line} {word}".strip()
        if draw.textlength(trial, font=fnt) <= width or not line:
            line = trial
        else:
            out.append(line)
            line = word
    return out + [line]


def paragraph(draw, x, y, s, size=18, width=560, color=theme.FG, mono=False, gap=1.38) -> int:
    for line in wrap(draw, s, size, width, mono):
        text(draw, (x, y), line, size, color, mono)
        y += round(size * gap)
    return y


def header(draw, title: str, sub: str = "") -> None:
    text(draw, (48, 40), title, 34, theme.FG, weight="bold")
    if sub:
        paragraph(draw, 48, 92, sub, 18, W - 96, theme.MUTED)


def two_columns(title: str, sub: str, left: tuple, right: tuple, foot: str = "",
                top: int = 160, size: int = 19) -> np.ndarray:  # fmt: skip
    """A card: (heading, [lines]) per column. A line starting with "!" is drawn in ACCENT."""
    img, dr = canvas()
    header(dr, title, sub)
    for x, (head, lines) in ((48, left), (W // 2 + 16, right)):
        text(dr, (x, top), head, 24, theme.FG, weight="semibold")
        dr.line((x, top + 38, x + W // 2 - 80, top + 38), fill=theme.rgb(theme.MUTED), width=1)
        y = top + 56
        for line in lines:
            hot = line.startswith("!")
            y = paragraph(dr, x, y, line.lstrip("!"), size, W // 2 - 80,
                          theme.ACCENT if hot else theme.FG) + 10  # fmt: skip
    if foot:
        paragraph(dr, 48, H - 56, foot, 14, W - 96, theme.MUTED)
    return np.asarray(img)


def fig_array(fig) -> np.ndarray:
    return compose.figure_to_array(fig)


def fade_gen(frames, n_in: int = 6, n_out: int = 6) -> Iterator[np.ndarray]:
    """video.fade for a stream: blends the first n_in and last n_out frames from BG."""
    bg = np.empty(0)
    buf: deque = deque()
    for i, f in enumerate(frames):
        if bg.shape != f.shape:
            bg = np.full_like(f, theme.rgb(theme.BG))
        if i < n_in:
            f = video.blend(bg, f, (i + 1) / (n_in + 1))
        buf.append(f)
        if len(buf) > n_out:
            yield buf.popleft()
    n = len(buf)
    for j, f in enumerate(buf):
        yield video.blend(bg, f, (n - j) / (n + 1))


def hold(frame: np.ndarray, seconds: float) -> Iterator[np.ndarray]:
    return fade_gen(itertools.repeat(frame, round(seconds * FPS)))


def letterbox(img: np.ndarray, size=(H, W)) -> np.ndarray:
    return compose.letterbox(img, size)


# --- the compact live stack (hero and intro) -------------------------------------------------
def stack_panel(run: dict, k: int, size: tuple[int, int], big: bool = False) -> np.ndarray:
    """One control step k of a run, as the policy sees it: IMU, feet / clock, the network,
    the left knee's target and angle over the last second."""
    df, micro = run["df"], run["duck"] == "micro"
    w, h = size
    img, dr = canvas((w, h), theme.PANEL)
    s = 15 if big else 12
    lh = round(s * 1.7)
    x0, x1 = 12, 12 + (110 if big else 84)
    row = df.iloc[k]
    y = 10
    text(dr, (x0, y), f"t {row.t:5.2f} s   cmd vx {row.command_0:+.2f} m/s", s, theme.MUTED,
         mono=True)  # fmt: skip
    y += lh
    g = [row[f"gyro_{i}"] for i in range(3)]
    text(dr, (x0, y), "gyro", s, theme.MUTED)
    text(dr, (x1, y), " ".join(f"{v:+.2f}" for v in g) + " rad/s", s, theme.FG, mono=True)
    y += lh
    if micro:
        a = [row[f"gravity_{i}"] for i in range(3)]
        text(dr, (x0, y), "gravity", s, theme.MUTED)
        text(dr, (x1, y), " ".join(f"{v:+.2f}" for v in a) + "  (SFLP)", s, theme.FG, mono=True)
    else:
        a = [row[f"accel_raw_{i}"] for i in range(3)]
        text(dr, (x0, y), "accel", s, theme.MUTED)
        text(dr, (x1, y), " ".join(f"{v:+.1f}" for v in a) + " m/s²", s, theme.FG, mono=True)
    y += lh
    text(dr, (x0, y), "feet", s, theme.MUTED)
    if micro:
        text(dr, (x1, y), "no foot switches, no gait clock", s, theme.MUTED)
    else:
        for j, lab in enumerate("LR"):
            cx = x1 + 8 + j * 46
            on = row[f"contacts_{j}"] > 0.5
            r = s // 2
            dr.ellipse(
                (cx - r, y + 2, cx + r, y + 2 + 2 * r),
                fill=theme.rgb(theme.ACCENT) if on else None,
                outline=theme.rgb(theme.ACCENT if on else theme.MUTED),
                width=2,
            )
            text(dr, (cx + r + 4, y), lab, s, theme.FG)
        ph = np.arctan2(row.obs_100, row.obs_099)  # phase [cos, sin], the last two obs
        cx, cy, r = x1 + 130, y + s // 2 + 2, s // 2 + 2
        dr.ellipse((cx - r, cy - r, cx + r, cy + r), outline=theme.rgb(theme.MUTED), width=2)
        dr.line((cx, cy, cx + r * np.cos(ph), cy - r * np.sin(ph)), fill=theme.rgb(theme.ACCENT),
                width=2)  # fmt: skip
        text(dr, (cx + r + 6, y), "phase clock", s, theme.FG)
    y += lh
    g = get_duck(run["duck"])
    pf = facts_policy()[run["duck"]]
    text(dr, (x0, y), "policy", s, theme.MUTED)
    text(dr, (x1, y), f"obs {g.obs_dim} → {'·'.join(map(str, pf['widths'][1:-1]))} → "
         f"{len(g.joints)} targets", s, theme.FG, mono=True)  # fmt: skip
    y += lh + 2
    # left knee: target (MUTED) and angle (ACCENT), last 1 s
    lo = max(0, k - 50)
    tg = df["target.left_knee"].to_numpy()[lo : k + 1]
    q = df["joint_pos.left_knee"].to_numpy()[lo : k + 1]
    allv = np.concatenate([df["target.left_knee"], df["joint_pos.left_knee"]])
    vmin, vmax = np.quantile(allv, 0.01), np.quantile(allv, 0.99)
    sx0, sx1, sy0, sy1 = x1, w - 14, y, h - 10
    text(dr, (x0, y), "knee", s, theme.MUTED)
    text(dr, (x0, y + lh), "1 s", s - 2, theme.MUTED)
    dr.rectangle((sx0, sy0, sx1, sy1), outline=theme.rgb(theme.BG))
    for series, col, wd in ((tg, theme.MUTED, 2), (q, theme.ACCENT, 2)):
        if len(series) < 2:
            continue
        xs = sx0 + (np.arange(len(series)) + 50 - (len(series) - 1)) / 50 * (sx1 - sx0)
        ys = sy1 - (np.clip(series, vmin, vmax) - vmin) / (vmax - vmin + 1e-9) * (sy1 - sy0)
        dr.line(list(zip(xs.tolist(), ys.tolist(), strict=True)), fill=theme.rgb(col), width=wd)
    text(dr, (sx1 - 4, sy0 + 2), "target", s - 2, theme.MUTED, anchor="ra")
    text(dr, (sx1 - 4, sy0 + 2 + lh - 4), "angle", s - 2, theme.ACCENT, anchor="ra")
    return np.asarray(img)


@cache
def facts_policy() -> dict:
    return policy_facts()


def duck_tag(duck: str) -> str:
    return "Open Duck Mini v2" if duck == "open" else "Pollen Microduck"


def walking_pair(size_duck, size_stack, t0, t1, cam_kind="front", big=False):
    """Both hero walks, side by side: duck render over its live stack, per control step pair."""
    runs = hero_runs()
    ks = np.arange(round(t0 / 0.02), round(t1 / 0.02), 2)  # 25 fps
    gens = []
    for d in ("open", "micro"):
        run = runs[d]
        q = qpos(run)
        if cam_kind == "front":
            look = (float(q[ks[-1], 0]) + 0.1, float(q[ks, 1].mean()), 0.14 if d == "open" else
                    0.11)  # fmt: skip
            gens.append(render_run(run, ks, size_duck, dict(FRONT_CAM, lookat=look)))
        else:
            gens.append(render_run(run, ks, size_duck, SIDE_CAM, track=True))
    vx = {"open": OPEN_VX, "micro": MICRO_VX}
    src = {"open": "BEST_WALK_ONNX_2 · mujoco_infer.py loop", "micro": "velstand · infer_policy.py"}
    for i, (a, b) in enumerate(zip(*gens, strict=True)):
        halves = []
        for d, img in (("open", a), ("micro", b)):
            img = compose.label(img, f"{duck_tag(d)} · {vx[d]:g} m/s", pos="tl",
                                size=18 if big else 15)  # fmt: skip
            img = compose.label(img, src[d], pos=(8, 44 if big else 36), size=13 if big else 11,
                                color=theme.MUTED, weight="regular")  # fmt: skip
            halves.append(np.concatenate([img, stack_panel(runs[d], ks[i], size_stack, big)]))
        gap = np.full((halves[0].shape[0], 4, 3), theme.rgb(theme.BG), np.uint8)
        yield np.concatenate([halves[0], gap, halves[1]], axis=1)


def make_hero(path: Path) -> None:
    frames = walking_pair((400, 398), (398, 176), *HERO_T)
    video.write_gif(path, fade_gen(frames, 5, 5), fps=FPS, gif_fps=20, width=800)


# --- chart -----------------------------------------------------------------------------------
def make_chart(path: Path) -> np.ndarray:
    f = facts()
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), dpi=100)
    groups = (("open", "Open Duck: falls (tilt > 70°)", "fell"),
              ("micro", "Microduck: falls (tilt > 70°)", "fell"),
              ("micro", "Microduck: back up at 12 s, % of falls", "up"))  # fmt: skip
    for ax, (duck, title, col) in zip(axes[0], groups, strict=True):
        for p in (p for p in POLICIES if p.duck == duck):
            s = f["shove"][p.key]
            g = s.groupby("magnitude")
            y = g.fell.mean() * 100 if col == "fell" else \
                g.up.sum() / g.fell.sum().replace(0, np.nan) * 100  # fmt: skip
            ax.plot(y.index, y.values, marker="o", ls=p.ls, color=p.color, lw=2, label=p.label)
        ax.set_ylim(-5, 105)
        ax.set_xlabel("shove (m/s), at 4 s and 8 s, 8 directions")
        ax.set_ylabel("% of shoves" if col == "fell" else "% of the falls")
        ax.set_title(title, loc="left")
        ax.legend(fontsize=8.5, loc="lower right" if col == "fell" else "center left")
    axes[0, 0].text(0.02, 0.96, f"walking {OPEN_VX:g} m/s · no get-up possible:\nonly the soles "
                    "collide, so the test ends at the fall", transform=axes[0, 0].transAxes,
                    ha="left", va="top", fontsize=9, color=theme.MUTED)  # fmt: skip
    axes[0, 1].text(0.02, 0.96, f"walking {MICRO_VX:g} m/s · as_trained physics,\neach policy "
                    "on its own training robot", transform=axes[0, 1].transAxes, ha="left",
                    va="top", fontsize=9, color=theme.MUTED)  # fmt: skip

    short = {"open_final": "Open\nretrain", "open_pub": "Open\npublished",
             "micro_walk": "Micro\nwalk", "micro_alpha": "Micro\nalpha_walk",
             "micro_vs": "Micro\nVelStand", "micro_vs_pub": "Micro\nvelstand"}  # fmt: skip
    for ax, what in zip(axes[1, :2], ("speed", "turn"), strict=True):
        vals = []
        for p in POLICIES:
            w = f["walk"][p.key]
            vx = OPEN_VX if p.duck == "open" else MICRO_VX
            vals.append(100 * w.speed.mean() / vx if what == "speed" else w.yaw_deg.abs().mean())
        x = np.arange(len(POLICIES))
        ax.bar(x, vals, color=[p.color for p in POLICIES], width=0.65)
        for xi, v in zip(x, vals, strict=True):
            ax.text(xi, v, f"{v:.0f}%" if what == "speed" else f"{v:.0f}°", ha="center",
                    va="bottom", fontsize=9.5, family=MONO, color=theme.FG)  # fmt: skip
        if what == "speed":
            ax.set_ylabel("net forward speed, % of the command")
            ax.set_title(f"Walk test: speed (Open {OPEN_VX:g}, Micro {MICRO_VX:g} m/s "
                         "commanded)", loc="left")  # fmt: skip
        else:
            ax.set_ylabel("mean |heading change| by 12 s (°)")
            ax.set_title("Walk test: heading drift (command: straight)", loc="left")
        ax.set_xticks(x, [short[p.key] for p in POLICIES], fontsize=9)
        ax.set_ylim(0, max(vals) * 1.25)

    ax = axes[1, 2]
    cv = curves()
    for key, col, lab in (
        ("open", theme.FG, "Open Duck (Brax PPO, MJX)"),
        ("walk", theme.ACCENT_2, "Microduck walk (rsl_rl, mjlab)"),
        ("velstand", theme.ACCENT, "Microduck VelStand (warm start)"),
    ):
        steps, _, ep = cv[key]
        ax.plot(steps / 1e6, ep, color=col, lw=1.8 if key == "open" else 1.0,
                marker="o" if key == "open" else None, ms=4, label=lab)  # fmt: skip
    ax.set_xlabel("simulated env steps (millions)")
    ax.set_ylabel("training episode length (of 1,000 steps)")
    ax.set_ylim(0, 1050)
    ax.set_title("Training: episode length", loc="left")
    ax.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    img = fig_array(fig)
    plt.close(fig)
    return img


# --- long.mp4 sections -----------------------------------------------------------------------
def s_title():
    yield from cards.title_card(NN, "duck-brain: two ducks", "Open Duck Mini v2 and Pollen's "
                                "Microduck: same question, two robots, measured the same way.",
                                size=render.WIDE, fps=FPS, seconds=3.5)  # fmt: skip


def s_intro():
    """Both ducks walking (side camera), each with its live stack."""
    frames = walking_pair((440, 638), (638, 276), 2.0, 9.5, cam_kind="side", big=True)
    yield from fade_gen(frames)


def s_sensors():
    o, m = get_duck("open"), get_duck("micro")
    f = facts()
    card = two_columns(
        "What each duck senses", "The policy's only inputs, besides the command.",
        (o.title, ["IMU: BNO055 gyro + accelerometer (the raw acceleration, gravity included)",
                   "!Foot switches: two GPIO buttons under the soles, 1 or 0",
                   "!Gait phase clock: [cos, sin], advanced one tick per control step",
                   "14 joint encoders (Feetech STS3215), position and velocity",
                   f"{o.control_hz:g} Hz policy, {o.sim_dt * 1000:g} ms physics in sim"]),
        (m.title, ["IMU: LSM6DSV16X gyro + its on-chip SFLP fusion, read as projected gravity "
                   "(the direction of down in the trunk frame), not raw acceleration",
                   "!No foot switches",
                   "!No clock: the stepping rhythm comes from feedback alone",
                   "14 joint encoders (Dynamixel XL330), position and velocity",
                   f"{m.control_hz:g} Hz policy, {m.sim_dt * 1000:g} ms physics in sim"]),
        foot=f"Sensors as each project's code reads them (ducks/open_duck.py, ducks/microduck.py "
             f"stack maps). Mass in the MJCF: {f['act']['open_mass']:.2f} kg vs "
             f"{f['act']['micro_mass']:.2f} kg.",
    )  # fmt: skip
    yield from hold(card, 8.0)


def obs_bar(dr, y, duck, scale, hot: set) -> None:
    x = 48
    for name, n in get_duck(duck).obs_slices:
        w = n * scale
        col = theme.ACCENT if name in hot else theme.MUTED
        dr.rectangle((x, y, x + w - 2, y + 44), fill=theme.rgb(col))
        if w > 34:
            text(dr, (x + w / 2, y + 22), str(n), 15, theme.BG, mono=True, weight="bold",
                 anchor="mm")  # fmt: skip
        x += w


def s_obs():
    o, m = get_duck("open"), get_duck("micro")
    img, dr = canvas()
    header(dr, f"The observation: {o.obs_dim} numbers vs {m.obs_dim}",
           "Each block is one slice, width = its size, in the order the policy reads it. "
           "Orange: what only that duck has.")  # fmt: skip
    scale = (W - 96) / o.obs_dim
    hot_o = {"accel", "last_last_action", "last_last_last_action", "motor_targets", "contacts",
             "phase"}  # fmt: skip
    hot_m = {"projected_gravity", "command"}
    for y, d, hot in ((190, "open", hot_o), (450, "micro", hot_m)):
        g = get_duck(d)
        text(dr, (48, y - 40), f"{g.title} · {g.obs_dim}", 22, theme.FG, weight="semibold")
        obs_bar(dr, y, d, scale, hot)
        legend = " · ".join(f"{n} {k}" for k, n in g.obs_slices)
        paragraph(dr, 48, y + 62, legend, 16, W - 96, theme.FG, mono=True)
    text(dr, (48, H - 56), "Open Duck's command is 7 (twist + head); the Microduck's 13 (twist + "
         "head 4 + body pose 6).", 15, theme.MUTED)  # fmt: skip
    yield from hold(np.asarray(img), 8.0)


def net_diagram(dr, x, y, w, h, widths, act, color) -> None:
    n = len(widths)
    xs = [x + i * (w / (n - 1)) for i in range(n)]
    top = max(widths)
    for i, (cx, k) in enumerate(zip(xs, widths, strict=True)):
        bh = 24 + (h - 24) * np.sqrt(k / top)
        y0 = y + (h - bh) / 2
        dr.rectangle(
            (cx - 22, y0, cx + 22, y0 + bh),
            fill=theme.rgb(theme.PANEL),
            outline=theme.rgb(color if 0 < i < n - 1 else theme.FG),
            width=2,
        )
        text(dr, (cx, y + h + 26), str(k), 18, theme.FG, mono=True, anchor="mm")
        if 0 < i < n - 1:
            text(dr, (cx, y + h + 52), act, 14, theme.MUTED, anchor="mm")
        if i:
            dr.line((xs[i - 1] + 22, y + h / 2, cx - 22, y + h / 2), fill=theme.rgb(theme.MUTED),
                    width=2)  # fmt: skip


def s_networks():
    pf = facts_policy()
    img, dr = canvas()
    header(dr, "The network", "Read from each ONNX file's graph and weights. Same hidden sizes, "
           "different activations and outputs.")  # fmt: skip
    for x, d, col in ((48, "open", theme.ACCENT), (W // 2 + 16, "micro", theme.ACCENT_2)):
        p = pf[d]
        text(dr, (x, 160), get_duck(d).title, 24, theme.FG, weight="semibold")
        net_diagram(dr, x + 30, 220, W // 2 - 140, 230, p["widths"], p["act"], col)
        y = 540
        for line in (" → ".join(map(str, p["widths"])), f"{p['act']} activations",
                     p["out"], f"{p['params']:,} weights + biases"):  # fmt: skip
            text(dr, (x, y), line, 18, theme.FG, mono=line[0].isdigit())
            y += 30
    yield from hold(np.asarray(img), 8.0)


def knee_plot(runs: dict) -> np.ndarray:
    lag = facts()["lag"]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 2.7), dpi=100, sharey=False)
    for ax, d in zip(axes, ("open", "micro"), strict=True):
        df = runs[d]["df"]
        w = (df.t >= 6.0) & (df.t < 7.5)
        ax.plot(df.t[w], df["target.left_knee"][w], color=theme.MUTED, lw=1.4, label="target")
        ax.plot(df.t[w], df["joint_pos.left_knee"][w], color=theme.ACCENT, lw=1.8, label="angle")
        L, amp = lag[d]
        ax.set_title(f"{duck_tag(d)}: left knee lags {L * 20} ms, amplitude ×{amp:.2f}",
                     loc="left", fontsize=11)  # fmt: skip
        ax.set_xlabel("time (s)")
        ax.set_ylabel("rad")
        ax.legend(fontsize=9, loc="upper right", ncol=2)
    fig.tight_layout()
    img = fig_array(fig)
    plt.close(fig)
    return img


def s_actuators():
    a = facts()["act"]
    card = two_columns(
        "The actuators", "How each sim turns a target angle into torque.",
        ("Open Duck Mini v2", [f"MuJoCo <position> actuator: torque = kp·(target − q), kp "
                               f"{a['open_kp']:.2f} N·m/rad, clipped to ±{a['open_tau']:.2f} N·m",
                               "target = home + 0.25 · action"]),
        ("Pollen Microduck", ["BAM model of the XL330: firmware P loop (gain 200) → PWM → DC "
                              f"motor with back-EMF, ≤ {a['micro_tau']:.2f} N·m at 7.4 V; "
                              "friction rewritten every 5 ms step",
                              f"!Training adds {a['micro_backlash_n']} backlash hinges of "
                              f"±{a['micro_backlash_deg']:.0f}°; target = home + 1.0 · action"]),
        top=150, size=18,
    )  # fmt: skip
    plot = knee_plot(hero_runs())
    ph, pw = plot.shape[:2]
    frame = card.copy()
    y0 = H - ph - 16
    x0 = (W - pw) // 2
    frame[y0 : y0 + ph, x0 : x0 + pw] = plot
    yield from hold(frame, 9.0)


def info_strip(lines: list[tuple[str, str]], size=(240, 638)) -> np.ndarray:
    h, w = size
    img, dr = canvas((w, h), theme.PANEL)
    y = 14
    for s, col in lines:
        y = paragraph(dr, 16, y, s, 16, w - 32, col) + 4
    return np.asarray(img)


def pair_frames(left: Iterator, right: Iterator, strip_l, strip_r) -> Iterator[np.ndarray]:
    gap = None
    for i, (a, b) in enumerate(zip(left, right, strict=True)):
        la = np.concatenate([a, strip_l(i)])
        lb = np.concatenate([b, strip_r(i)])
        if gap is None:
            gap = np.full((la.shape[0], 4, 3), theme.rgb(theme.BG), np.uint8)
        yield np.concatenate([la, gap, lb], axis=1)


def s_walk():
    f = facts()
    o, m = P["open_pub"], P["micro_vs_pub"]
    wo, wm = f["walk"][o.key], f["walk"][m.key]
    so = int(wo.seed[wo.verdict == wo.verdict.value_counts().index[0]].iloc[0])
    sm = int(wm.seed[wm.verdict == wm.verdict.value_counts().index[0]].iloc[0])
    ro = open_sim(o.onnx, accel_offset=0.0, seed=so)
    rm = micro_sim(m.onnx, mode="as_trained", seed=sm)
    ks = np.arange(0, min(len(ro["df"]), len(rm["df"])), 2)
    size = (480, 638)
    gens = [render_run(r, ks, size, SIDE_CAM, track=True) for r in (ro, rm)]

    def strip(run, w, vx, lab):
        df = run["df"]
        head = [(f"{lab}: walk test, {vx:g} m/s, 12 s", theme.FG),
                (f"5 starts: falls {int(w.fell.sum())}/5, speed {w.speed.mean():.3f} m/s "
                 f"({w.speed.mean() / vx:.0%} of the command), mean |turn| "
                 f"{w.yaw_deg.abs().mean():.0f}°", theme.ACCENT),
                (f"most common: {mode_of(w.verdict)}", theme.MUTED)]  # fmt: skip
        cache_ = {}

        def at(i):
            k = ks[i]
            t = df.t.iloc[k]
            key = round(t, 1)
            if key not in cache_:
                x = df.qpos_00.iloc[k]
                cache_[key] = info_strip(head + [(f"this start (seed): t {t:5.2f} s, x "
                                                  f"{x:+.3f} m", theme.FG)])  # fmt: skip
            return cache_[key]

        return at

    frames = pair_frames(
        (compose.label(x, "Open Duck · published BEST_WALK_ONNX_2 · accel +0 (as trained)",
                       size=14) for x in gens[0]),
        (compose.label(x, "Microduck · shipped velstand · as_trained (70-geom robot)", size=14)
         for x in gens[1]),
        strip(ro, wo, OPEN_VX, "Open Duck"), strip(rm, wm, MICRO_VX, "Microduck"))  # fmt: skip
    yield from fade_gen(frames)


def pick_shove() -> tuple[float, int]:
    """The first shove (largest magnitude first) that fells both shipped walks, and from which
    shipped velstand is up again at 12 s."""
    f = facts()
    so, sm = f["shove"]["open_pub"], f["shove"]["micro_vs_pub"]
    for mag in sorted(SHOVES, reverse=True):
        for d in range(te.PUSH_DIRECTIONS):
            a = so[(so.magnitude == mag) & (so.direction == d)]
            b = sm[(sm.magnitude == mag) & (sm.direction == d)]
            if a.fell.iloc[0] and b.up.iloc[0]:
                return mag, d
    raise RuntimeError("no shove fells both")


def s_shove():
    mag, d = pick_shove()
    o, m = P["open_pub"], P["micro_vs_pub"]
    ro = open_sim(o.onnx, accel_offset=0.0, on_physics=te.shove(te.push_kick(mag, d)),
                  stop_on_fall=False)  # fmt: skip
    rm = micro_sim(m.onnx, mode="as_trained", on_physics=experiments.micro_shove(mag, d))
    qo = qpos(ro)
    tilt_o = np.array([tilt_deg(q[3:7]) for q in qo])
    fall_k = int(np.argmax(tilt_o > FALL_TILT)) if (tilt_o > FALL_TILT).any() else len(qo) - 1
    ks = np.arange(0, min(len(qo), len(rm["df"])), 2)
    ko = np.minimum(ks, fall_k)  # Open Duck freezes at the fall: the test ends there
    size = (480, 638)
    go = render_run(ro, ko, size, SIDE_CAM, track=True)
    gm = render_run(rm, ks, size, SIDE_CAM, track=True)
    f = facts()

    def summary(key):
        s = f["shove"][key]
        c = s[s.magnitude == mag]
        up = f", up again {int(c.up.sum())}" if P[key].duck == "micro" else ""
        return f"at {mag:g} m/s, all 8 directions: fell {int(c.fell.sum())}/8{up}"

    tm = rm["df"].tilt.to_numpy()

    def strip_o(i):
        k = ks[i]
        t = k * 0.02
        lines = [
            (f"Open Duck: shoved {mag:g} m/s at 4 s and 8 s, walking {OPEN_VX:g} m/s", theme.FG),
            (summary("open_pub"), theme.ACCENT),
        ]
        if k >= fall_k:
            lines.append(
                (
                    f"tilt past {FALL_TILT:g}° at {fall_k * 0.02:.2f} s: frozen here. Only "
                    "the soles collide, so it can't get up in this sim",
                    theme.BAD,
                )
            )
        else:
            lines.append((f"t {t:5.2f} s   tilt {tilt_o[k]:5.1f}°", theme.FG))
        return info_strip(lines)

    def strip_m(i):
        k = ks[i]
        return info_strip(
            [
                (f"Microduck: the same shoves, walking {MICRO_VX:g} m/s", theme.FG),
                (summary("micro_vs_pub"), theme.ACCENT),
                (f"t {k * 0.02:5.2f} s   tilt {tm[k]:5.1f}°", theme.FG),
            ]
        )

    frames = pair_frames((compose.label(x, "Open Duck · published · accel +0", size=14)
                          for x in go),
                         (compose.label(x, "Microduck · shipped velstand · as_trained", size=14)
                          for x in gm), strip_o, strip_m)  # fmt: skip
    yield from fade_gen(frames)


def s_training():
    cv, tr = curves(), facts()["train"]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.6), dpi=100)
    spec = (("open", theme.FG, "Open Duck"), ("walk", theme.ACCENT_2, "Microduck walk"),
            ("velstand", theme.ACCENT, "Microduck VelStand"))  # fmt: skip
    lines = []
    for ax, (xi, xlab, sc) in zip(axes, ((0, "simulated env steps (millions)", 1e6),
                                         (1, "wall-clock on the RTX 4080 (hours)", 3600)),
                                  strict=True):  # fmt: skip
        for key, col, lab in spec:
            (ln,) = ax.plot([], [], color=col, lw=2 if key == "open" else 1.2, label=lab,
                            marker="o" if key == "open" else None, ms=4)  # fmt: skip
            lines.append((ln, cv[key][xi] / sc, cv[key][2]))
        ax.set_xlim(0, max(cv[k][xi][-1] for k, _, _ in spec) / sc * 1.03)
        ax.set_ylim(0, 1050)
        ax.set_xlabel(xlab)
        ax.set_ylabel("training episode length (of 1,000 steps)")
        ax.legend(loc="lower right", fontsize=10)
    axes[0].set_title("Same axis: simulated steps", loc="left")
    axes[1].set_title("Same axis: wall-clock", loc="left")
    fig.tight_layout(rect=(0, 0.1, 1, 0.9))
    o, w, v = tr["open"], tr["walk"], tr["velstand"]
    fig.suptitle("Training progress", x=0.03, y=0.97, ha="left", fontsize=20, color=theme.FG)
    fig.text(0.03, 0.03, f"Open Duck: {o['steps'] / 1e6:.0f} M steps ({o['envs']} envs) in "
             f"{o['wall_s'] / 60:.1f} min · Microduck walk: {w['steps'] / 1e6:.0f} M "
             f"({w['envs']} envs) in {w['elapsed']} · VelStand: {v['steps'] / 1e6:.0f} M in "
             f"{v['elapsed']} (h:mm:ss)", fontsize=11, color=theme.MUTED)  # fmt: skip
    n = round(9 * FPS)
    xmax = [ln.axes.get_xlim()[1] for ln, _, _ in lines]

    def frames():
        for i in range(n + round(4 * FPS)):
            p = min(1.0, (i + 1) / n)
            for (ln, x, y), xm in zip(lines, xmax, strict=True):
                sel = x <= p * xm
                ln.set_data(x[sel], y[sel])
            yield letterbox(fig_array(fig))

    yield from fade_gen(frames())
    plt.close(fig)


def first_run(duck: str, it: int, kind: str):
    """A seed of checkpoint `it` whose walk-test verdict is its most common one."""
    if duck == "open":
        e = pd.read_parquet(te.out_path("open")).rename(columns={"mode": "verdict"})
        e = e[e.iteration == it]
        seed = int(e.seed[e.verdict == e.verdict.value_counts().index[0]].iloc[0])
        return open_sim(dict(te.checkpoints("open"))[it], accel_offset=0.0, seed=seed), \
            mode_of(e.verdict)  # fmt: skip
    e = pd.read_parquet(te.out_path("micro", "walk"))
    e = e[(e.iteration == it) & (e["mode"] == "as_trained") & (e.vx == MICRO_VX)]
    seed = int(e.seed[e.verdict == e.verdict.value_counts().index[0]].iloc[0])
    return micro_sim(dict(te.checkpoints("micro", "walk"))[it], mode="as_trained",
                     seed=seed), mode_of(e.verdict)  # fmt: skip


def s_learned():
    lf = facts()["first"]
    size = (480, 638)
    for phase in ("stand", "walk"):
        io, im = lf["open"][phase], lf["micro"][phase]
        (ro, vo), (rm, vm) = first_run("open", io, phase), first_run("micro", im, phase)
        ks = np.arange(round(2.0 / 0.02), round(7.0 / 0.02), 2)
        go = render_run(ro, ks, size, SIDE_CAM, track=True)
        gm = render_run(rm, ks, size, SIDE_CAM, track=True)
        title = "First it learns to stand" if phase == "stand" else "Then it learns to walk"
        so = info_strip([(f"{title}: Open Duck iteration {io}", theme.FG),
                         (f"walk test: {vo}", theme.ACCENT),
                         (f"training reward {lf['open']['r0']:.1f} at 0 -> "
                          f"{lf['open']['r_stand']:.1f} at {lf['open']['stand']}"
                          if phase == "stand" else "", theme.MUTED)])  # fmt: skip
        sm = info_strip([(f"{title}: Microduck walk run iteration {im}", theme.FG),
                         (f"walk test (as_trained): {vm}", theme.ACCENT),
                         (f"training reward {lf['micro']['r0']:.1f} at 0 -> "
                          f"{lf['micro']['r_stand']:.1f} at {lf['micro']['stand']}"
                          if phase == "stand" else "VelStand (warm-started) gets up from "
                          f"{lf['getup']['up']} of {lf['getup']['n']} lying starts by iteration "
                          f"{lf['getup']['it']}", theme.MUTED)])  # fmt: skip
        frames = pair_frames((compose.label(x, f"Open Duck · iteration {io}", size=14)
                              for x in go),
                             (compose.label(x, f"Microduck walk · iteration {im}", size=14)
                              for x in gm), lambda i, s=so: s, lambda i, s=sm: s)  # fmt: skip
        yield from fade_gen(frames)


def read_segment(path: Path, start: float, seconds: float) -> Iterator[np.ndarray]:
    """Frames of [start, start + seconds) of a video, one at a time (never the whole file)."""
    cmd = [video.FFMPEG, "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{seconds:.3f}",
           "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]  # fmt: skip
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        n = W * H * 3
        while True:
            buf = proc.stdout.read(n)
            if len(buf) < n:
                break
            yield np.frombuffer(buf, np.uint8).reshape(H, W, 3)


def s_skills():
    n_onnx = sum(1 for x in md.MICRO_HF_FILES if x.endswith(".onnx"))
    img, dr = canvas()
    header(dr, "Skills", f"Open Duck publishes one walking policy. Pollen publishes {n_onnx} "
           "for the Microduck: walk + stand, sit, ground pick, kicks, roulade, roller skates. "
           "A few seconds of each, from skills.mp4 (skills.py).")  # fmt: skip
    yield from hold(np.asarray(img), 3.0)
    if not SKILLS_MP4.exists():
        raise SystemExit(f"missing {SKILLS_MP4.relative_to(PROJECT)}: run skills.py --duck micro")
    for _name, t0, sec in SKILL_CUTS:  # frames as skills.py drew them (attribution included)
        yield from fade_gen(read_segment(SKILLS_MP4, t0, sec), 4, 4)


def s_mismatch():
    mf = facts()["mismatch"]
    card = two_columns(
        "Where sim and robot disagree", "One known mismatch per project, measured in its own sim "
        "(experiments.py, 5 seeds each).",
        ("Open Duck Mini v2", ["mujoco_infer.py adds +1.3 m/s² to the accelerometer's x axis. The "
                               "training env and the robot code add nothing.",
                               f"!Without it the sim duck walks {mf['open_offset']:+.0%} faster "
                               f"({mf['open_off0']:.3f} vs {mf['open_base']:.3f} m/s at 0.15)."]),
        ("Pollen Microduck", ["robotd scales actions by 0.9 and low-passes the targets (head 0.5, "
                              "legs 0.7); infer_policy.py and training do neither.",
                              f"!The robot's action path changes speed {mf['micro_deployed']:+.0%} "
                              f"at {MICRO_VX:g} m/s (scale 0.9 alone {mf['micro_scale']:+.0%}, "
                              f"low-pass alone {mf['micro_lowpass']:+.0%})."]),
        foot="Numbers: experiments.py --duck open|micro; the README's diff table lists every "
             "stage.",
    )  # fmt: skip
    yield from hold(card, 8.0)


def s_chart():
    img = np.asarray(Image.open(MEDIA_ROOT / "chart.png").convert("RGB"))
    k = min(H / img.shape[0], W / img.shape[1], 1.0)
    img = compose.resize(img, (int(img.shape[0] * k), int(img.shape[1] * k)))
    yield from hold(letterbox(img), 9.0)


def s_end():
    yield from cards.end_card(NN, size=render.WIDE, fps=FPS)


SECTIONS = {
    "title": s_title, "intro": s_intro, "sensors": s_sensors, "obs": s_obs,
    "networks": s_networks, "actuators": s_actuators, "walk": s_walk, "shove": s_shove,
    "training": s_training, "learned": s_learned, "skills": s_skills, "mismatch": s_mismatch,
    "chart": s_chart, "end": s_end,
}  # fmt: skip


def framed(gen) -> Iterator[np.ndarray]:
    """Every frame letterboxed to 1280 x 720."""
    for f in gen:
        yield f if f.shape[:2] == (H, W) else letterbox(f)


def main(only: tuple[str, ...] = (), media: bool = True) -> None:
    require_inputs()
    table()
    if not media:
        return
    if not only or "chart" in only:
        make_chart(MEDIA_ROOT / "chart.png")
        print("wrote chart.png", flush=True)
    if not only or "hero" in only:
        make_hero(MEDIA_ROOT / "hero.gif")
        print(f"wrote hero.gif ({(MEDIA_ROOT / 'hero.gif').stat().st_size / 1e6:.2f} MB)")
    names = [n for n in SECTIONS if n in only] if only else list(SECTIONS)
    if not names:
        return
    if only:
        for n in names:
            path = MEDIA_ROOT / f"compare_{n}.mp4"
            video.write_mp4(path, framed(SECTIONS[n]()), fps=FPS)
            print(f"wrote {path.name}", flush=True)
        return
    n_frames = [0]

    def film():
        for n in names:
            print(f"  section {n:9s} from {n_frames[0] / FPS:6.1f} s", flush=True)
            for f in framed(SECTIONS[n]()):
                n_frames[0] += 1
                yield f

    video.write_mp4(MEDIA_ROOT / "long.mp4", film(), fps=FPS)
    print(f"wrote long.mp4 ({n_frames[0] / FPS:.1f} s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", default=(), help=f"any of hero chart {' '.join(SECTIONS)}")
    ap.add_argument("--no-media", action="store_true", help="print the numbers only")
    a = ap.parse_args()
    main(tuple(a.only), media=not a.no_media)
