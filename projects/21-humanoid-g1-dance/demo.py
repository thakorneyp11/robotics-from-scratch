"""21 · humanoid-g1-dance: can one small network get a Unitree G1 through a whole dance, shoves
and all?

Writes into media/:
  hero.gif             the final Temple policy in the six test settings, beside the dance
  street-tests.gif     the final Street policy in its four
  street-training.gif  Street before training and at five stages of it
  temple-training.gif  the same for Temple
  long.mp4             the four films, then the chart
  chart.png            how often the one-leg stand is held, per setting
  street.png, robust.png, hold.png, heading.png   the README's other charts

Films are drawn from recorded runs (data/runs, written by experiments/review/record.py) and charts
from results/*.json. The runs need the organizers' kits in vendor/ and our saved policies in
data/policies/, which are not in the repo (README, "What is not here").

Run:  make demo P=21-humanoid-g1-dance
"""

import common  # noqa: F401  (headless GL + ffmpeg setup; import before mujoco)
from common import cards, compose, paths, video

import mediapy
import numpy as np
from experiments.core.paths import KITS, use_kit
from experiments.review import charts, grids

NN = paths.project_number(__file__)
MEDIA = paths.media_dir(__file__)
TITLE = "humanoid-g1-dance"
QUESTION = "Can one small network get a Unitree G1 through a whole dance, shoves and all?"
FPS = grids.FPS
SIZE = (grids.HEIGHT, grids.WIDTH)
HERO = "temple-tests"


def still(name: str, seconds: float) -> list[np.ndarray]:
    """A finished chart, centred on the film's canvas."""
    image = mediapy.read_image(MEDIA / f"{name}.png")[..., :3]
    scale = min((SIZE[0] - 80) / image.shape[0], (SIZE[1] - 120) / image.shape[1])
    fitted = compose.resize(image, (int(image.shape[0] * scale), int(image.shape[1] * scale)))
    return video.hold(compose.letterbox(fitted, SIZE), seconds, FPS)


def main() -> None:
    if not KITS["temple"].exists():
        raise SystemExit("missing vendor/kit-R2: see README, 'What is not here'")
    use_kit("temple")  # both kits have the same robot; the recorded runs carry everything else
    charts.main()
    films = {}
    for name in grids.WINDOW:
        films[name] = grids.film(name)
        grids.write("hero" if name == HERO else name, films[name])
    video.write_mp4(
        MEDIA / "long.mp4",
        video.concat(
            cards.title_card(NN, TITLE, QUESTION, size=SIZE, seconds=2.5, fps=FPS),
            films["street-training"][: 10 * FPS],
            films["street-tests"][: 10 * FPS],
            films["temple-training"][: 14 * FPS],
            films["temple-tests"],
            still("chart", 4),
            cards.end_card(NN, size=SIZE, seconds=2, fps=FPS),
        ),
        fps=FPS,
    )


if __name__ == "__main__":
    main()
