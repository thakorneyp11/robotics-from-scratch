"""The four grid films: each dance in every test setting, and at every stage of training.

    uv run --no-sync python -m experiments.review.grids street-tests    # or temple-tests,
                                                          # street-training, temple-training

The dance to copy is on the left. Orange is what the test does to the robot: an arrow for each shove
or lift, words for the rest. A white streak is the robot's own loaded foot sliding.
"""

import json
import sys

import common  # noqa: F401  (headless GL; import before mujoco)
from common import compose, render, theme, video

import mujoco
import numpy as np

from ..core.feet import yaw
from ..core.paths import HERE, RESULTS, use_kit
from ..measure.progress import ROUNDS
from .film import KIT_FPS, RUNS, build_model, draw

FPS = 25
WIDTH, HEIGHT = 1280, 720
SMALL, TITLE = 20, 22
SLIDING = 0.03  # m/s: the evaluator takes points off above this
LOADED = 50  # N on the foot, about a sixth of the weight: lighter brushes are just steps
SHOWN = 32  # ticks an arrow stays, 0.8 s
STREAK = 60  # ticks a slide stays on the floor, 1.5 s
METRES = 3.0  # arrow length per m/s of shove
GLOW = np.array(theme.rgba01(theme.ACCENT), np.float32)
PLAIN = np.array(theme.rgba01(theme.FG), np.float32)
# first and last tick shown: Street's shoves all the way, Temple's altered start to its crossed feet
WINDOW = {
    "street-tests": (100, 580),
    "temple-tests": (0, 600),
    "street-training": (0, 480),
    "temple-training": (0, 600),
}


def load(name: str) -> dict:
    path = RUNS / f"{name}.npz"
    if not path.exists():
        raise SystemExit(f"missing {path}: see README, 'What is not here'")
    run = dict(np.load(path))
    if "scenario" in run:
        run["scenario"] = json.loads(str(run["scenario"]))
    return run


def shape(scene, kind, start, end, width: float, colour=GLOW) -> None:
    """One flat arrow or line in the scene."""
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, kind, np.zeros(3), np.zeros(3), np.eye(3).ravel(), colour)
    mujoco.mjv_connector(geom, kind, width, np.asarray(start, float), np.asarray(end, float))
    geom.emission, geom.specular, geom.shininess = 0.35, 0.0, 0.0
    scene.ngeom += 1


def depth(dv, camera) -> float:
    """How much a shove points at the viewer: 1 straight at them, -1 straight away."""
    azimuth = np.radians(camera.azimuth)
    return float(-(dv[0] * np.cos(azimuth) + dv[1] * np.sin(azimuth)) / np.hypot(*dv))


def marks(run: dict, first: int, camera):
    """What pushes the robot and where its feet slide, for film.draw."""
    arrow, line = mujoco.mjtGeom.mjGEOM_ARROW, mujoco.mjtGeom.mjGEOM_CAPSULE
    sliding = (run["slip"] > SLIDING) & (run["force"] > LOADED)
    lift = run["scenario"].get("support_fraction", 0)

    def add(scene, data, t: float) -> None:
        tick = first + int(t)
        chest = data.qpos[:3] + [0, 0, 0.25]
        for k, *dv in run["kicks"]:
            if k <= tick < k + SHOWN:
                size = np.hypot(*dv)
                way = np.array([*dv, 0.0]) / size
                long = (0.1 + METRES * size) * way
                # the body would hide it, so a shove from behind is drawn leaving in front
                behind = depth(dv, camera) > 0.6
                tail = chest + 0.16 * way if behind else chest - 0.16 * way - long
                shape(scene, arrow, tail, tail + long, 0.035)
        if lift and tick < 20:  # fades to nothing over the first half second
            turn = np.radians(yaw(data.qpos[None, 3:7])[0])
            side = data.qpos[:3] + 0.42 * np.array([np.sin(turn), -np.cos(turn), 0])
            shape(scene, arrow, side, side + [0, 0, 0.45 * (1 - tick / 20) + 0.12], 0.035)
        for k in range(max(1, tick - STREAK), min(tick, len(sliding))):
            for side in np.flatnonzero(sliding[k]):
                a, b = run["soles"][k - 1][side], run["soles"][k][side]
                shape(
                    scene,
                    line,
                    [*a, 0.006],
                    [*b, 0.006],
                    0.008,
                    PLAIN * [1, 1, 1, 0.8 * (1 - (tick - k) / STREAK)],
                )

    return add


def view(states: np.ndarray, distance: float = 3.15):
    """A fixed camera that sees the robot from the front, a little to one side."""
    middle = states[:, :2].mean(0)
    azimuth = float(np.mean(yaw(states[:, 3:7]))) + 152
    return render.free_camera((*middle, 0.75), distance, azimuth, -8)


def world_words(s: dict) -> str:
    """The test's fixed differences, in two short lines."""
    if s["label"] == "Baseline":
        return "flat floor, full grip\nnothing disturbs it"
    if s.get("entry_scale", 0) >= 1:
        return "flat floor, full grip\nstarts in another pose"
    floor = f"tiles to {1000 * s['roughness']:.0f} mm" if s["roughness"] else "flat floor"
    return (
        f"grip {s['friction']:.2f}, {floor}\n"
        f"motors {100 * s['gain']:.0f} %, weight {100 * s['mass']:.0f} %"
    )


def event(run: dict, tick: int, camera) -> str:
    """What is being done to the robot right now."""
    s = run["scenario"]
    for k, *dv in run["kicks"]:
        if k <= tick < k + SHOWN:
            size, toward = f"{np.hypot(*dv):.3g} m/s", depth(dv, camera)
            if abs(toward) > 0.6:  # the arrow is seen end on, so say it
                return f"{size} from {'behind' if toward > 0 else 'the front'}"
            return f"{'shoved' if s['push'] else 'nudged'} {size}"
    if s.get("support_fraction") and tick < 20:  # the pull lasts half a second
        return f"lifted, {100 * s['support_fraction']:.0f} % of weight"
    if s.get("entry_scale", 0) >= 1 and tick < 100:
        return "starts out of pose"
    if s.get("sensor_lag"):
        return "sensors 25 ms late"
    return ""


def foot(run: dict, tick: int) -> str:
    up = run["force"][min(tick, len(run["force"]) - 1)][1] <= 5
    return "right foot UP" if up else "right foot down"


def panel(run: dict, title: str, words: str, size, camera, name: str) -> list[np.ndarray]:
    """One tile's frames. A run that ended keeps its last pose and says when it fell."""
    from g1dance import kit

    first, last = WINDOW[name]
    model = build_model(kit.asset(), run["tiles"], run["scenario"]["friction"])
    ticks, frames = draw(
        model,
        run["states"][first:last],
        size,
        camera,
        FPS,
        marks(run, first, camera),
        bool(run["fell"]),
    )
    tests = name.endswith("tests")
    out = []
    for i in range(len(np.arange(0, last - first - 1, KIT_FPS / FPS))):
        tick = first + int(ticks[min(i, len(ticks) - 1)])
        over = bool(run["fell"]) and i >= len(ticks) - 1
        f = compose.label(frames[min(i, len(frames) - 1)], title, caps=True, size=TITLE)
        f = compose.label(f, words, pos=(11, 45), size=SMALL, color=theme.MUTED, weight="regular")
        if over:
            fell = f"FELL at {len(run['states']) / KIT_FPS:.1f} s"
            f = compose.label(f, fell, pos="bl", mono=True, size=SMALL, color=theme.BAD)
        else:
            if name.startswith("temple"):
                f = compose.label(f, foot(run, tick), pos="bl", mono=True, size=SMALL)
            now = event(run, tick, camera) if tests or name.startswith("street") else ""
            if now:
                at = (10, size[0] - (62 if name.startswith("temple") else 36))
                f = compose.label(f, now, pos=at, mono=True, size=SMALL, color=theme.ACCENT)
        out.append(f)
    return out


def film(name: str) -> list[np.ndarray]:
    """Left: the dance. Right: one tile per test setting, or per stage of training."""
    from g1dance import kit

    routine, what = name.split("-")
    first, last = WINDOW[name]
    if what == "tests":
        order = {
            "street": ["baseline", "practice-a", "practice-b", "harder-than-b"],
            "temple": ["baseline", "practice-a", "practice-b", "entry-stance", "sensor-delay",
                       "support-transfer"],
        }[routine]  # fmt: skip
        runs = [load(f"{routine}-test-{key}") for key in order]
        heads = [(r["scenario"]["label"], world_words(r["scenario"])) for r in runs]
    else:
        runs = [load(f"train-{key}") for key in ROUNDS[routine]]
        heads = training_heads(routine)
    columns = len(runs) // 2
    height, width = HEIGHT // 2, 400 if columns == 2 else 300
    left = WIDTH - columns * width

    ref = load(f"{routine}-dance")["states"][first:last]
    plain = build_model(kit.asset(), np.zeros((0, 6)))
    moments, dance = draw(plain, ref, (HEIGHT, left), view(ref), FPS)
    # training: every tile from the spot that suits the last policy, so they compare directly
    seen = [runs[-1] if what == "training" else r for r in runs]
    panels = [
        panel(r, *h, (height, width), view(s["states"][first:last]), name)
        for r, h, s in zip(runs, heads, seen, strict=True)
    ]
    out = []
    for i, t in enumerate(moments):
        sheet = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        f = compose.label(dance[i], "the dance to copy", caps=True, size=TITLE)
        sheet[:, :left] = compose.label(
            f, f"{(first + int(t)) / KIT_FPS:4.1f} s", pos="bl", mono=True, size=26
        )
        for k, tile in enumerate(panels):
            row, col = divmod(k, columns)
            f = compose.hairline(tile[i].copy(), x=0, y=0 if row else None)
            if what == "training" and k == len(panels) - 1:
                compose.accent_bar(f)
            x = left + col * width
            sheet[row * height : (row + 1) * height, x : x + width] = f
        out.append(sheet)
    return out


def training_heads(routine: str) -> list[tuple[str, str]]:
    """Title and measured result (results/progress.json) of each stage."""
    scores = json.loads((RESULTS / "progress.json").read_text())[routine]
    out = []
    for name, rounds in ROUNDS[routine].items():
        title = "joined policy" if rounds is None else f"round {rounds:,}"
        score = scores[name]
        if routine == "street":
            title = title if rounds else "before training"
            falls, runs = score["falls"]
            words = f"finished {runs - falls} of {runs}"
        else:
            title = title if rounds != 0 else "Street's policy"
            (done, runs), (held, _) = score["finished"], score["held_the_stand"]
            words = f"finished {done} of {runs}\none-leg stand {held} of {runs}"
        out.append((title, words))
    return out


def write(name: str, frames: list[np.ndarray]) -> None:
    """The film in full as .mp4 and small enough for the README as .gif."""
    path = HERE / "media" / f"{name}.gif"
    video.write_mp4(path.with_suffix(".mp4"), frames, fps=FPS)
    video.write_gif(path, frames, fps=FPS, gif_fps=10, width=880, colors=64, dither="none")
    print(f"media/{name}.gif {path.stat().st_size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    for which in sys.argv[1:]:
        use_kit("temple")  # both kits have the same robot; the runs carry everything else
        write(which, film(which))
