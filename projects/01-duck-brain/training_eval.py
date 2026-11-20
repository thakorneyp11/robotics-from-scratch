"""Score every training checkpoint the same way, and say how it fails.

uv run python training_eval.py [--duck open]   (after train_progress.py)
  -> data/<duck>/training_eval.parquet, data/<duck>/training_push.parquet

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


def out_path(duck: str = "open") -> Path:
    return data_dir(duck) / "training_eval.parquet"


def push_path(duck: str = "open") -> Path:
    return data_dir(duck) / "training_push.parquet"


def checkpoints(duck: str = "open") -> list[tuple[int, Path]]:
    return sorted((int(p.stem.split("_")[1]), p) for p in train_dir(duck).glob("iter_*.onnx"))


def training_metrics(duck: str = "open") -> pd.DataFrame:
    lines = (train_dir(duck) / "metrics.jsonl").read_text().splitlines()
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


if __name__ == "__main__":
    main(add_duck_arg(argparse.ArgumentParser()).parse_args().duck)
