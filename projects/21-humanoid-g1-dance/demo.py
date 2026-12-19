"""21 · humanoid-g1-dance: can one small network get a Unitree G1 through a whole dance, shoves
and all?

Writes into media/:
  hero.gif   12 s: the one-leg part of Temple, a policy that skips it beside the joined one
  long.mp4   Street before and after, Temple, and the three findings as charts
  chart.png  how often the one-leg stand is held, per setting
  street.png, robust.png, hold.png, heading.png   the README's other charts

Films are drawn from recorded runs (data/runs, written by experiments/review/record.py) and charts
from results/*.json. The runs need the organizers' kits in vendor/ and our saved policies in
data/policies/, which are not in the repo (README, "What is not here").

Run:  make demo P=21-humanoid-g1-dance
"""

import common  # noqa: F401  (headless GL + ffmpeg setup; import before mujoco)
from common import cards, compose, paths, render, video

import numpy as np
from experiments.core.paths import KITS, use_kit
from experiments.review import charts, film

NN = paths.project_number(__file__)
MEDIA = paths.media_dir(__file__)
TITLE = "humanoid-g1-dance"
QUESTION = "Can one small network get a Unitree G1 through a whole dance, shoves and all?"
FPS, TICKS = 25, 40  # film frames and control ticks per second
SIZE = (720, 640)  # one tile of two
TEMPLE = (120, 600)  # ticks in the film: the weight shift, the one-leg stand, the crossed feet


def load(name: str) -> dict:
    path = film.RUNS / f"{name}.npz"
    if not path.exists() or not KITS["temple"].exists():
        raise SystemExit(f"missing {path} or vendor/kit-R2: see README, 'What is not here'")
    return dict(np.load(path))


def tile(run: dict, first: int, last: int, camera, caption) -> list[np.ndarray]:
    """One run between two ticks, with a live caption; a run that ended holds its last pose."""
    from g1dance import kit

    world = {
        "friction": 0.9,
        "roughness": float(run["roughness"]),
        "terrain_seed": int(run["terrain_seed"]),
    }
    model = film.build_model(kit.asset(), kit.runner().scene(kit.asset(), world))
    moments, frames = film.draw(model, run["states"][first:last], SIZE, camera, FPS)
    texts = [caption(run, first + int(t)) for t in moments]
    return [
        compose.label(f, text, pos="bl", mono=True, size=22)
        for f, text in zip(frames, texts, strict=True)
    ]


def foot(run: dict, tick: int) -> str:
    force = float(run["right_force"][min(tick, len(run["right_force"]) - 1)])
    return f"{tick / TICKS:4.1f} s   right foot {'ON THE FLOOR' if force > 5 else 'UP'}"


def pelvis(run: dict, tick: int) -> str:
    height = float(run["states"][min(tick, len(run["states"]) - 1)][2])
    down = bool(run["fell"]) and tick >= len(run["states"]) - 4
    return f"{tick / TICKS:4.1f} s   pelvis {height:.2f} m{'   FELL' if down else ''}"


def pair(names: tuple, labels: list[str], ticks: tuple, camera, caption) -> list[np.ndarray]:
    clips = [tile(load(n), *ticks, camera, caption) for n in names]
    return compose.side_by_side(clips, labels=labels, highlight=1)


def still(name: str, size: tuple[int, int], seconds: float) -> list[np.ndarray]:
    """A finished chart, centred on the film's canvas."""
    import mediapy

    image = mediapy.read_image(MEDIA / f"{name}.png")[..., :3]
    scale = min((size[0] - 80) / image.shape[0], (size[1] - 120) / image.shape[1])
    fitted = compose.resize(image, (int(image.shape[0] * scale), int(image.shape[1] * scale)))
    return video.hold(compose.letterbox(fitted, size), seconds, FPS)


def main() -> None:
    use_kit("temple")
    charts.main()
    temple = pair(
        ("temple-two-feet", "temple-joined"),
        ["two-feet policy", "joined policy"],
        TEMPLE,
        render.free_camera((0.05, 0, 0.72), 2.5, 30, -8),
        foot,
    )
    street = pair(
        ("street-before", "street-after"),
        ["experiment 1", "experiment 2"],
        (0, 320),
        render.free_camera((0, 0, 0.65), 3.0, 30, -14),
        pelvis,
    )
    video.write_gif(
        MEDIA / "hero.gif", video.loop_crossfade(temple, 8), fps=FPS, gif_fps=12.5, width=720
    )
    size = temple[0].shape[:2]
    video.write_mp4(
        MEDIA / "long.mp4",
        video.concat(
            cards.title_card(NN, TITLE, QUESTION, size=size, seconds=3, fps=FPS),
            street,
            still("street", size, 4),
            still("robust", size, 4),
            temple,
            still("hold", size, 4),
            still("chart", size, 5),
            still("heading", size, 5),
            cards.end_card(NN, size=size, seconds=2, fps=FPS),
        ),
        fps=FPS,
    )


if __name__ == "__main__":
    main()
