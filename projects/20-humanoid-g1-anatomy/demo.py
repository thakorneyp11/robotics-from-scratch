"""20 · humanoid-g1-anatomy: what is the Unitree G1 made of, and which joint runs out first?

Writes into media/:
  hero.gif    every kind of joint moving through its range, the part it moves lit
  effort.gif  Unitree's own dance, each part glowing with the load on its joint
  long.mp4    the joints, then the dance, then the chart
  chart.png   how close every joint comes to its limit in six walks and dances

No robot needed. The first run downloads the robot model (MuJoCo Menagerie) and Unitree's published
controllers (unitree_rl_lab) into vendor/. The chart is drawn from results/, which
experiments/strength/measure.py writes.

Run:  make demo P=20-humanoid-g1-anatomy
"""

import common  # noqa: F401  (headless GL + ffmpeg setup; import before mujoco)
from common import cards, compose, paths, video

import matplotlib.pyplot as plt
from experiments.review import charts, film

FPS = film.FPS
NN = paths.project_number(__file__)
MEDIA = paths.media_dir(__file__)
TITLE = "humanoid-g1-anatomy"
QUESTION = "What is the Unitree G1 made of, and which joint runs out of strength first?"
WIDE = (720, 1280)
DANCE, START_S = "Gangnam Style", 4.0


def main() -> None:
    hero = film.tour((720, 720), seconds_each=0.9)
    video.write_gif(MEDIA / "hero.gif", hero, fps=FPS, gif_fps=15, width=600, colors=64,
                    dither="none")  # fmt: skip
    effort = film.effort(DANCE, START_S, 14.0, WIDE)
    video.write_gif(MEDIA / "effort.gif", effort[: 10 * FPS], fps=FPS, gif_fps=12, width=800,
                    colors=64, dither="none")  # fmt: skip

    fig = charts.headroom()
    fig.savefig(MEDIA / "chart.png")
    frame = compose.resize(compose.figure_to_array(fig), WIDE)
    plt.close(fig)
    video.write_mp4(
        MEDIA / "long.mp4",
        video.concat(
            cards.title_card(NN, TITLE, QUESTION, size=WIDE, fps=FPS),
            film.tour(WIDE, seconds_each=1.4),
            effort,
            video.hold(frame, 4.0, FPS),
            cards.end_card(NN, size=WIDE, fps=FPS),
        ),
        fps=FPS,
    )


if __name__ == "__main__":
    main()
