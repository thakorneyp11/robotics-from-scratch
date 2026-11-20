"""Score every training checkpoint the same way, and say how it fails.

uv run python training_eval.py [--duck open]   (after train_progress.py)
  -> data/<duck>/training_eval.parquet, data/<duck>/training_push.parquet
uv run python training_eval.py --duck micro [--run walk]   (after train_progress.py --export)
  -> data/micro/training_eval_<run>.parquet, data/micro/training_push_<run>.parquet
     (the Microduck protocol is below, after the Open Duck code)

Each checkpoint data/<duck>/training/iter_NNNN.onnx drives DuckSim (the verified port of the
vendor loop) with the observation as the training env builds it (accelerometer +0): stand
1 s, then walk forward at 0.15 m/s, 12 s, five seeds (+/-0.05 m/s base jitter at reset).

Failure mode, from the trajectory alone:
  falls forward / backward / sideways   up-vector z < 0 (the training termination); the
                                        direction is where the trunk's up axis tipped,
                                        relative to the trunk's heading
  stands, never steps                   upright, but the left foot never leaves the floor
                                        for >= 80 ms
  steps but barely moves                upright and stepping, forward speed < 0.03 m/s
  walks, drifts off course              speed >= 0.03 m/s, but > 0.3 m sideways or > 45 deg
                                        of heading change by the end
  walks                                 everything else
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from duck import Config, DuckSim, load_model
from ducks import add_duck_arg, data_dir, get_duck
from experiments import count_touchdowns

SECONDS, STAND, VX = 12.0, 1.0, 0.15
SEEDS = range(5)


def command(t: float) -> np.ndarray:
    return np.array([VX if t >= STAND else 0.0, 0, 0, 0, 0, 0, 0])


def train_dir(duck: str = "open") -> Path:
    """data/<duck>/training/: train_progress.py's checkpoints and metrics.jsonl"""
    return data_dir(duck) / "training"


def run_dir(duck: str = "open", run: str | None = None) -> Path:
    """Open Duck: data/open/training/. Microduck: one folder per run, data/micro/training/<run>/"""
    return train_dir(duck) / run if run else train_dir(duck)


def out_path(duck: str = "open", run: str | None = None) -> Path:
    return data_dir(duck) / (f"training_eval_{run}.parquet" if run else "training_eval.parquet")


def push_path(duck: str = "open", run: str | None = None) -> Path:
    return data_dir(duck) / (f"training_push_{run}.parquet" if run else "training_push.parquet")


def checkpoints(duck: str = "open", run: str | None = None) -> list[tuple[int, Path]]:
    files = run_dir(duck, run).glob("iter_*.onnx")
    return sorted((int(p.stem.split("_")[1]), p) for p in files)


def training_metrics(duck: str = "open", run: str | None = None) -> pd.DataFrame:
    lines = (run_dir(duck, run) / "metrics.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    return pd.DataFrame(rows).set_index("iteration")


def _yaw(quat: np.ndarray) -> float:
    w, x, y, z = quat
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def classify(sim: DuckSim, recs: list[dict]) -> dict:
    q = np.array([r["qpos"] for r in recs])
    t = np.array([r["t"] for r in recs])
    fell = bool(recs[-1]["fallen"])
    walk = t >= STAND + 1.0
    span = t[walk][-1] - t[walk][0] if walk.sum() >= 2 else 0.0
    speed = (q[walk][-1, 0] - q[walk][0, 0]) / span if span > 0 else np.nan
    left = np.array([r["contacts"][0] for r in recs])
    steps = count_touchdowns(left[walk], t[walk]) if walk.sum() >= 2 else 0
    yaw = np.degrees(_yaw(q[-1, 3:7]) - _yaw(q[0, 3:7]))
    yaw = (yaw + 180) % 360 - 180
    lateral = abs(q[-1, 1] - q[0, 1])
    act = np.array([r["action"] for r in recs])
    jerk = float(np.abs(np.diff(act, axis=0)).mean()) if len(act) > 1 else np.nan
    if fell:
        d, m = sim.data, sim.model
        up = d.sensordata[m.sensor_adr[m.sensor("upvector").id] :][:3]
        fwd = d.sensordata[m.sensor_adr[m.sensor("forwardvector").id] :][:3]
        tip, head = (
            up[:2] / (np.linalg.norm(up[:2]) + 1e-9),
            fwd[:2] / (np.linalg.norm(fwd[:2]) + 1e-9),
        )
        along = float(np.dot(tip, head))
        if along > 0.5:
            mode = "falls forward"
        elif along < -0.5:
            mode = "falls backward"
        else:
            mode = "falls sideways"
    elif steps == 0:
        mode = "stands, never steps"
    elif speed < 0.03:
        mode = "steps but barely moves"
    elif lateral > 0.3 or abs(yaw) > 45:
        mode = "walks, drifts off course"
    else:
        mode = "walks"
    return {
        "survived_s": float(t[-1] + 0.02) if fell else SECONDS,
        "fell": fell,
        "mode": mode,
        "speed": float(speed),
        "distance": float(q[-1, 0] - q[0, 0]),
        "lateral": float(lateral),
        "yaw_deg": float(yaw),
        "steps": int(steps),
        "action_jerk": jerk,
    }


def evaluate(onnx: Path, seed: int, model=None) -> tuple[DuckSim, list[dict], dict]:
    cfg = Config(command=command, seed=seed, onnx=str(onnx), accel_offset=0.0)
    sim = DuckSim(cfg, model=model if model is not None else load_model())
    recs = sim.run(SECONDS)
    return sim, recs, classify(sim, recs)


PUSH_MAGNITUDES = (0.3, 0.45, 0.6, 0.75, 1.0)  # m/s, inside the training range 0.1-1.0
PUSH_STEPS = (2000, 4000)  # physics steps: shoves at t = 4 s and 8 s
PUSH_DIRECTIONS = 8
PUBLISHED = -1  # iteration label for BEST_WALK_ONNX_2.onnx, the reference


def shove(kick: np.ndarray):
    """on_physics hook: add `kick` to the base's xy velocity at PUSH_STEPS, as training does."""

    def hook(s: DuckSim) -> None:
        if s.counter in PUSH_STEPS:
            s.data.qvel[0:2] += kick

    return hook


def push_kick(magnitude: float, direction: int) -> np.ndarray:
    ang = direction / PUSH_DIRECTIONS * 2 * np.pi
    return magnitude * np.array([np.cos(ang), np.sin(ang)])


def push_test(onnx: Path, model) -> list[dict]:
    rows = []
    for mag in PUSH_MAGNITUDES:
        for d in range(PUSH_DIRECTIONS):
            cfg = Config(command=command, seed=0, onnx=str(onnx), accel_offset=0.0)
            sim = DuckSim(cfg, model=model)
            recs = sim.run(SECONDS, on_physics=shove(push_kick(mag, d)))
            fell = bool(recs[-1]["fallen"])
            rows.append({"magnitude": mag, "direction": d, "fell": fell,
                         "fall_t": recs[-1]["t"] if fell else np.nan})  # fmt: skip
    return rows


def main(duck: str = "open") -> None:
    d = get_duck(duck)
    d.require("training_eval")
    model = load_model()
    rows, push_rows = [], []
    for it, path in [*checkpoints(duck), (PUBLISHED, d.policy)]:
        for seed in SEEDS:
            _, _, m = evaluate(path, seed, model)
            rows.append({"iteration": it, "seed": seed, **m})
        push_rows += [{"iteration": it, **r} for r in push_test(path, model)]
    df = pd.DataFrame(rows)
    tm = training_metrics(duck)
    df["train_reward"] = df.iteration.map(tm["eval/episode_reward"])
    df["train_ep_len"] = df.iteration.map(tm["eval/avg_episode_length"])
    df.to_parquet(out_path(duck))
    push = pd.DataFrame(push_rows)
    push.to_parquet(push_path(duck))
    print(summarize(df).to_string())
    print("\nshove test: falls out of 8 directions (shoves at 4 s and 8 s)")
    print(push_table(push).to_string())


def push_table(push: pd.DataFrame) -> pd.DataFrame:
    t = push.groupby(["iteration", "magnitude"]).fell.sum().unstack().astype(int)
    t.columns = [f"{c:g} m/s" for c in t.columns]
    return t.rename(index={PUBLISHED: "published"})


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("iteration")
    return pd.DataFrame(
        {
            "train_reward": g.train_reward.first().round(1),
            "train_ep_len": g.train_ep_len.first().round(0),
            "falls": g.fell.sum().astype(int).astype(str) + "/" + g.fell.size().astype(str),
            "survived_s": g.survived_s.mean().round(2),
            "speed": g.speed.mean().round(3),
            "steps": g.steps.mean().round(1),
            "mode": g["mode"].agg(lambda s: s.value_counts().index[0]),
            "modes": g["mode"].agg(
                lambda s: ", ".join(f"{k} x{v}" for k, v in s.value_counts().items())
            ),
        }
    )


# --- Microduck (--duck micro --run walk|velstand) -----------------------------------------------
# The Open Duck protocol above, at two speeds and in two physics modes (MicroduckSim):
#   walk test   stand 1 s, then vx forward, 12 s, five seeds (+/-0.05 m/s base jitter at reset):
#               vx 0.3 m/s (the Microduck's working speed: from standing, the shipped velstand
#               does not step at 0.15) and 0.15 m/s (Open Duck's speed, for the cross-duck table)
#   shove test  0.3-1.2 m/s added to the base's xy velocity at t = 4 s and 8 s, 8 directions,
#               seed 0, 12 s, walking at 0.15 and at 0.3 m/s (experiments.micro_shove)
#   modes       reference   infer_policy.py's loop (groundcontact robot, no backlash, Euler)
#               as_trained  the run's training robot: +/-1 deg backlash with the encoder behind
#                           it, implicitfast with 30/50 solver iterations, a 3-6 physics-step
#                           command delay, joint_vel one control step late; collision geoms as
#                           mjlab builds that task's robot (MICRO_RUNS). Not matched: rough
#                           terrain, domain randomization, observation noise.
# Every run is the policy alone (no robotd filtering), onnxruntime on one thread, and goes on
# after a fall (12 s), so the end state is known.
#
# Failure modes as for Open Duck, with these differences:
#   falls forward / ...       projected gravity z > 0 (trunk past horizontal); the direction is
#                             where gravity points in the trunk frame (the Microduck model has no
#                             upvector sensor). yaw_deg stops once the tilt passes 60 deg.
#   stands, never steps       no left-sole touchdown, from MuJoCo contacts (the Microduck has no
#                             foot switch; its policy never sees contacts)
#   steps but barely moves    speed ALONG THE TRUNK'S HEADING < 0.03 m/s (Open Duck: net world
#                             x). A duck walking in a curve has little net x but is walking.
#   walks, drifts off course  > 0.3 m sideways or > 45 deg of heading change by the end
# Classification uses the run up to the first fall, as for Open Duck. Extra columns:
# upright_end = tilt < 25 deg and trunk z > 0.09 m at 12 s (velstand's "recovery complete");
# fell_70 = tilt past 70 deg at any time (mjlab's fell_over termination).

MICRO_RUNS = {
    # robot = the collision model mjlab gives that task (ducks/microduck.py scene_spec)
    "walk": dict(task="Mjlab-Velocity-Rough-Backlash-MicroDuck", collisions="walk",
                 show=(0, 250, 500, 1000, 2000, 3000, 3999)),
    # NOTE: the port's "allcollisions" model is feet-only; mjlab's VelStand robot collides with
    # 70 geoms (see the phase-5b notes). Fix scene_spec before evaluating this run.
    "velstand": dict(task="Mjlab-VelStand-Rough-Backlash-MicroDuck", collisions="allcollisions",
                     show=(0, 250, 500, 1000, 1500, 2000, 2999)),
}  # fmt: skip
MICRO_MODES = ("reference", "as_trained")
MICRO_REFS = {-1: "velstand.onnx", -2: "alpha_walking.onnx"}  # shipped policies, as iterations
MICRO_SPEED_MIN = 0.03  # m/s along the heading: below this, "barely moves"
RECOVERED_TILT, RECOVERED_Z = 25.0, 0.09  # experiments.py's (velstand's) definition


def micro_label(it: int) -> str:
    return f"shipped {MICRO_REFS[it]}" if it in MICRO_REFS else str(it)


def micro_order(it: int) -> int:
    """Checkpoints by iteration, then the shipped references."""
    return it if it >= 0 else 100_000 - it


def micro_policies(run: str) -> list[tuple[int, Path]]:
    from fetch_vendor import MICRO_POLICIES

    refs = [(i, MICRO_POLICIES / f) for i, f in MICRO_REFS.items()]
    return [*checkpoints("micro", run), *refs]


def micro_config(onnx, run: str, mode: str, vx: float, seed: int):
    from ducks import microduck as md
    from experiments import micro_command

    coll = MICRO_RUNS[run]["collisions"] if mode == "as_trained" else None
    return md.Config(mode=mode, onnx=str(onnx), command=micro_command(vx), seed=seed,
                     ort_threads=1, collisions=coll)  # fmt: skip


def classify_micro(recs: list[dict]) -> dict:
    from ducks.microduck import _quat_rotate_inverse

    n = next((i + 1 for i, r in enumerate(recs) if r["fallen"]), len(recs))
    pre = recs[:n]
    q = np.array([r["qpos"] for r in pre])
    t = np.array([r["t"] for r in pre])
    fell = bool(pre[-1]["fallen"])
    walk = t >= STAND + 1.0
    span = t[walk][-1] - t[walk][0] if walk.sum() >= 2 else 0.0
    speed = (q[walk][-1, 0] - q[walk][0, 0]) / span if span > 0 else np.nan
    if walk.sum() >= 2:
        qv = np.array([r["qvel"] for r in pre])[walk]
        fwd_v = [_quat_rotate_inverse(a[3:7], v[:3])[0] for a, v in zip(q[walk], qv, strict=True)]
        speed_fwd = float(np.mean(fwd_v))
        left = np.array([r["contacts"][0] for r in pre])
        steps = count_touchdowns(left[walk], t[walk])
    else:
        speed_fwd, steps = np.nan, 0
    # heading change up to the last moment the trunk was below 60 deg of tilt: past horizontal
    # the body x axis's ground projection flips, so a fallen trunk's yaw means nothing
    ok = [i for i, r in enumerate(pre) if r["tilt"] < 60]
    yaw = np.degrees(_yaw(q[ok[-1] if ok else 0, 3:7]) - _yaw(q[0, 3:7]))
    yaw = (yaw + 180) % 360 - 180
    lateral = abs(q[-1, 1] - q[0, 1])
    act = np.array([r["action"] for r in pre])
    jerk = float(np.abs(np.diff(act, axis=0)).mean()) if len(act) > 1 else np.nan
    if fell:
        # gravity in the trunk frame: +x = tipped nose-down (forward). The trunk's up axis vs
        # its heading would swap forward and backward once the trunk is past horizontal.
        g = _quat_rotate_inverse(q[-1, 3:7], np.array([0.0, 0.0, -1.0]))
        along = float(g[0] / (np.linalg.norm(g[:2]) + 1e-9))
        mode = ("falls forward" if along > 0.5 else "falls backward" if along < -0.5
                else "falls sideways")  # fmt: skip
    elif steps == 0:
        mode = "stands, never steps"
    elif not speed_fwd >= MICRO_SPEED_MIN:
        mode = "steps but barely moves"
    elif lateral > 0.3 or abs(yaw) > 45:
        mode = "walks, drifts off course"
    else:
        mode = "walks"
    end = recs[-1]
    return {
        "survived_s": float(t[-1]) if fell else SECONDS,
        "fell": fell,
        "mode": mode,
        "speed": float(speed),
        "speed_fwd": speed_fwd,
        "distance": float(q[-1, 0] - q[0, 0]),
        "lateral": float(lateral),
        "yaw_deg": float(yaw),
        "steps": int(steps),
        "action_jerk": jerk,
        "fell_70": any(r["tilt"] > 70 for r in recs),
        "max_tilt": max(r["tilt"] for r in recs),
        "tilt_end": float(end["tilt"]),
        "z_end": float(end["qpos"][2]),
        "upright_end": bool(end["tilt"] < RECOVERED_TILT and end["qpos"][2] > RECOVERED_Z),
    }


def micro_run(
    onnx, run: str, mode: str, vx: float, seed: int, templates, on_physics=None
) -> list[dict]:
    """One 12 s test run's records. A MicroduckSim (model copy + onnxruntime session) sits in
    reference cycles, so it is collected here: left to the cyclic GC, a worker process grows
    by ~100 MB a run until a gen-2 pass (6 GB after a few hundred runs)."""
    import gc

    from ducks import microduck as md

    cfg = micro_config(onnx, run, mode, vx, seed)
    sim = md.MicroduckSim(cfg, model=templates(cfg))
    recs = sim.run(SECONDS, on_physics=on_physics, stop_on_fall=False)
    del sim
    gc.collect()
    return recs


def _micro_job(job: tuple[int, Path, str]) -> tuple[list[dict], list[dict]]:
    """Every test of one policy (one worker process)."""
    from experiments import MICRO_PUSH_MAGNITUDES, MICRO_SPEEDS, _Templates, micro_shove

    it, onnx, run = job
    tpl = _Templates()
    rows, push = [], []
    for mode in MICRO_MODES:
        for vx in MICRO_SPEEDS:
            for seed in SEEDS:
                m = classify_micro(micro_run(onnx, run, mode, vx, seed, tpl))
                m["verdict"] = m.pop("mode")  # "mode" is the physics mode here
                rows.append({"iteration": it, "mode": mode, "vx": vx, "seed": seed, **m})
            for mag in MICRO_PUSH_MAGNITUDES:
                for d in range(PUSH_DIRECTIONS):
                    recs = micro_run(onnx, run, mode, vx, 0, tpl, micro_shove(mag, d))
                    m = classify_micro(recs)
                    push.append({
                        "iteration": it, "mode": mode, "vx": vx, "magnitude": mag,
                        "direction": d, "fell": m["fell"],
                        "fall_t": m["survived_s"] if m["fell"] else np.nan,
                        "fall_mode": m["mode"], "fell_70": m["fell_70"],
                        "upright_end": m["upright_end"], "tilt_end": m["tilt_end"],
                        "z_end": m["z_end"], "max_tilt": m["max_tilt"],
                    })  # fmt: skip
    print(f"  {micro_label(it):28s} done", flush=True)
    return rows, push


def main_micro(run: str = "walk", workers: int = 2) -> None:
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    get_duck("micro").require("training_eval")
    if run not in MICRO_RUNS:
        raise SystemExit(f"unknown run {run!r}; choose from {tuple(MICRO_RUNS)}")
    jobs = [(it, p, run) for it, p in micro_policies(run)]
    if len(jobs) == len(MICRO_REFS):
        raise SystemExit(f"no checkpoints in {run_dir('micro', run)}")
    print(f"{len(jobs)} policies x {len(MICRO_MODES)} modes, {workers} workers", flush=True)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        results = list(ex.map(_micro_job, jobs))
    df = pd.DataFrame([r for rows, _ in results for r in rows])
    push = pd.DataFrame([r for _, p in results for r in p])
    tm = training_metrics("micro", run)
    df["train_reward"] = df.iteration.map(tm["Train/mean_reward"])
    df["train_ep_len"] = df.iteration.map(tm["Train/mean_episode_length"])
    df.to_parquet(out_path("micro", run))
    push.to_parquet(push_path("micro", run))
    print(f"wrote {out_path('micro', run).name} ({len(df)} runs), "
          f"{push_path('micro', run).name} ({len(push)} runs)")  # fmt: skip
    print_micro(df, push)


def summarize_micro(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (mode, vx, checkpoint): the walk test over five seeds."""
    g = df.groupby(["mode", "vx", "iteration"])
    s = pd.DataFrame(
        {
            "train_reward": g.train_reward.first().round(1),
            "falls": g.fell.sum().astype(int).astype(str) + "/" + g.fell.size().astype(str),
            "survived_s": g.survived_s.mean().round(2),
            "speed": g.speed.mean().round(3),
            "speed_fwd": g.speed_fwd.mean().round(3),
            "yaw_deg": g.yaw_deg.mean().round(1),
            "abs_yaw": g.yaw_deg.agg(lambda v: v.abs().mean()).round(1),
            "lateral": g.lateral.mean().round(2),
            "steps": g.steps.mean().round(1),
            "upright_end": g.upright_end.sum().astype(int),
            "verdict": g.verdict.agg(lambda s: s.value_counts().index[0]),
            "modes": g.verdict.agg(
                lambda s: ", ".join(f"{k} x{v}" for k, v in s.value_counts().items())
            ),
        }
    )
    s.index = s.index.set_names(["physics", "vx", "iteration"])
    order = sorted(s.index, key=lambda k: (MICRO_MODES.index(k[0]), -k[1], micro_order(k[2])))
    return s.loc[order]


def micro_push_table(push: pd.DataFrame, col: str = "fell") -> pd.DataFrame:
    """Counts of `col` out of 8 directions, per (mode, vx, checkpoint) x shove magnitude.
    col "recovered": fell, and upright again at 12 s."""
    push = push.assign(recovered=push.fell & push.upright_end)
    t = push.groupby(["mode", "vx", "iteration", "magnitude"])[col].sum().unstack().astype(int)
    t.columns = [f"{c:g}" for c in t.columns]
    order = sorted(t.index, key=lambda k: (MICRO_MODES.index(k[0]), -k[1], micro_order(k[2])))
    return t.loc[order]


def print_micro(df: pd.DataFrame, push: pd.DataFrame) -> None:
    s = summarize_micro(df)
    with pd.option_context("display.width", 250, "display.max_colwidth", 70):
        for (mode, vx), part in s.groupby(level=[0, 1], sort=False):
            print(f"\n== walk test, {mode}, {vx} m/s (5 starts, 12 s; speed = net x from 2 s; "
                  "speed_fwd = along the heading)")  # fmt: skip
            part = part.droplevel([0, 1]).rename(index=micro_label)
            print(part.drop(columns=["modes"]).to_string())
            print("   " + "\n   ".join(f"{i}: {m}" for i, m in part.modes.items()))
        fell = micro_push_table(push)
        rec = micro_push_table(push, "recovered").sort_index()
        for (mode, vx), part in fell.groupby(level=[0, 1], sort=False):
            u = rec.loc[(mode, vx)]
            print(f"\n== shove test, {mode}, walking {vx} m/s: falls / recovered (upright at "
                  "12 s after the fall), of 8 directions, per shove (m/s)")  # fmt: skip
            part = part.droplevel([0, 1])
            part = part.loc[sorted(part.index, key=micro_order)]
            cells = part.astype(str) + " / " + u.loc[part.index].astype(str)
            print(cells.rename(index=micro_label).to_string())
        f = push[push.fell]
        print(f"\nshove falls {len(f)}/{len(push)}; upright again at 12 s after a fall: "
              f"{int(f.upright_end.sum())}/{len(f)}")  # fmt: skip
        for mode in MICRO_MODES:
            fm = f[f["mode"] == mode]
            g = fm.groupby("iteration").upright_end.agg(["sum", "size"])
            ours = g[g.index >= 0]
            by = ", ".join(f"{micro_label(i)} {r['sum']}/{r['size']}" for i, r in g.iterrows())
            print(
                f"  {mode}: {int(fm.upright_end.sum())}/{len(fm)}; our checkpoints "
                f"{ours['sum'].sum()}/{ours['size'].sum()}; recovered/falls by policy: {by}"
            )


if __name__ == "__main__":
    ap = add_duck_arg(argparse.ArgumentParser())
    ap.add_argument("--run", default="walk", help="Microduck training run (walk, velstand)")
    ap.add_argument("--workers", type=int, default=2, help="Microduck: parallel processes")
    a = ap.parse_args()
    if a.duck == "micro":
        main_micro(a.run, a.workers)
    else:
        main(a.duck)
