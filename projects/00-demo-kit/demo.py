"""00 · demo-kit: the series sting and a showcase of the shared kit.

Writes into media/:
  hero.gif   ~6 s series sting: title card -> spinning gear -> end card (SQUARE)
  sting.mp4  the same sting as MP4, for posting on X
  long.mp4   kit showcase: three damped pendulums side by side, energy chart strip
             growing in sync, a slow-motion replay, title and end cards (WIDE)
  chart.png  the final energy chart

Run:  make demo P=00-demo-kit
"""

import time

import common  # noqa: F401  (headless GL + ffmpeg setup; import before mujoco)
from common import cards, compose, paths, render, scene, theme, video

import matplotlib.pyplot as plt
import mujoco
import numpy as np

FPS = 30
NN = paths.project_number(__file__)
MEDIA = paths.media_dir(__file__)
TITLE = "demo-kit"
QUESTION = "30 robotics projects in 12 weeks. None of them cartpole."


# ------------------------------------------------------------------ sting


def gear_xml(teeth: int = 10, radius: float = 0.28) -> str:
    """An accent gear on a hinge, sitting on a muted turntable."""
    tooth = []
    for k in range(teeth):
        a = 2 * np.pi * k / teeth
        x, y = (radius + 0.04) * np.cos(a), (radius + 0.04) * np.sin(a)
        tooth.append(
            f'<geom type="box" size="0.05 0.035 0.06" pos="{x:.4f} {y:.4f} 0" '
            f'euler="0 0 {np.degrees(a):.2f}" material="accent"/>'
        )
    spokes = "".join(
        f'<geom type="box" size="{radius * 0.8:.3f} 0.018 0.035" pos="0 0 0.0" '
        f'euler="0 0 {deg}" material="fg"/>'
        for deg in (0, 60, 120)
    )
    return f"""
    <body name="turntable" pos="0 0 0.04">
      <geom type="cylinder" size="0.55 0.04" material="muted"/>
    </body>
    <body name="gear" pos="0 0 0.25">
      <joint name="spin" type="hinge" axis="0 0 1" damping="0"/>
      <geom type="cylinder" size="{radius:.3f} 0.06" material="accent"/>
      <geom type="cylinder" size="{radius * 0.72:.3f} 0.065" material="panel"/>
      {spokes}
      <geom type="cylinder" size="0.07 0.09" material="fg"/>
      {"".join(tooth)}
    </body>
    """


def make_sting() -> list[np.ndarray]:
    model = mujoco.MjModel.from_xml_string(
        scene.themed(gear_xml(), option='<option timestep="0.002" gravity="0 0 0"/>')
    )
    data = mujoco.MjData(model)
    data.qvel[0] = 2.2  # rad/s, no damping: constant spin
    # A fixed camera keeps the GIF small: only the gear's pixels change between
    # frames, so the GIF encoder's frame diffing does most of the compression.
    cam = render.free_camera(lookat=(0, 0, 0.22), distance=1.9, azimuth=120, elevation=-28)
    spin = render.rollout(model, data, seconds=3.5, fps=FPS, size=render.SQUARE, camera=cam)
    spin = video.fade(spin, n_in=6, n_out=6)
    spin = compose.label_clip(spin, f"{NN} · {TITLE}", pos="bl", mono=True, size=30)
    return video.concat(
        cards.title_card(NN, TITLE, QUESTION, size=render.SQUARE, seconds=1.5, fps=FPS),
        spin,
        cards.end_card(NN, size=render.SQUARE, seconds=1.0, fps=FPS),
    )


# ------------------------------------------------------------- showcase

DAMPINGS = (0.0, 0.05, 0.2)
PANEL = (440, 416)  # (h, w) per pendulum view
SECONDS = 8.0


def pendulum_xml(damping: float) -> str:
    # The pivot is welded to the world, so MuJoCo's parent/child contact filter does
    # not cover it: without contype=0 the arm grinds against the pivot and an
    # "undamped" pendulum loses ~98 % of its energy in 8 s.
    return f"""
    <body name="pivot" pos="0 0 1.25">
      <geom type="cylinder" size="0.03 0.03" euler="90 0 0" material="muted"
            contype="0" conaffinity="0"/>
      <body name="arm">
        <joint name="swing" type="hinge" axis="0 1 0" damping="{damping}"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.7" size="0.012" material="fg"/>
        <geom name="bob" type="sphere" pos="0 0 -0.75" size="0.07" material="accent"/>
      </body>
    </body>
    """


def simulate_pendulum(
    damping: float, seconds: float = SECONDS, speed: float = 1.0
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Frames, time and normalised energy (1 = start, 0 = at rest) for one pendulum."""
    model = mujoco.MjModel.from_xml_string(
        scene.themed(
            pendulum_xml(damping),
            option='<option timestep="0.001"><flag energy="enable"/></option>',
        )
    )
    rest = mujoco.MjData(model)
    mujoco.mj_forward(model, rest)
    e_rest = float(rest.energy.sum())

    data = mujoco.MjData(model)
    data.qpos[0] = 1.3  # rad from vertical
    mujoco.mj_forward(model, data)
    e0 = float(data.energy.sum())
    t, e = [], []

    def log(d, _i):
        t.append(d.time)
        e.append((float(d.energy.sum()) - e_rest) / (e0 - e_rest))

    cam = render.free_camera(lookat=(0, 0, 0.85), distance=2.5, azimuth=90, elevation=-14)
    frames = render.rollout(
        model, data, seconds=seconds, fps=FPS, size=PANEL, camera=cam, on_frame=log,
        speed=speed,
    )  # fmt: skip
    return frames, np.array(t), np.array(e)


def make_showcase() -> tuple[list[np.ndarray], plt.Figure]:
    runs = [simulate_pendulum(b) for b in DAMPINGS]
    t = runs[0][1]
    energies = [r[2] for r in runs]
    names = [f"damping {b:g}" for b in DAMPINGS]
    colors = [theme.MUTED, theme.FG, theme.ACCENT]

    def with_readout(frames, e):
        # Live energy readout, in the mono font so the digits don't jitter.
        return compose.label_clip(
            frames, lambda i: f"E = {e[i]:.2f}", pos="br", mono=True, size=22, weight="regular"
        )

    row = compose.side_by_side(
        [with_readout(f, e) for f, _, e in runs], labels=names, label_size=20, highlight=2
    )

    def draw(ax, i):
        for e, c, n in zip(energies, colors, names, strict=True):
            ax.plot(t[: i + 1], e[: i + 1], color=c, lw=2.2 if c == theme.ACCENT else 1.6)
            ax.plot(t[i], e[i], "o", color=c, ms=5)
            theme.end_label(ax, t[i], e[i], n, c)  # the label rides the line's tip
        ax.set_xlim(0, SECONDS * 1.18)  # room for the end labels
        ax.set_ylim(-0.05, 1.1)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("energy / E₀")
        theme.style_axes(ax)

    body = compose.chart_strip(row, draw, height=232)
    body = [compose.letterbox(f, render.WIDE) for f in body]
    final_hold = video.hold(body[-1], 1.5, FPS)

    # True slow motion: re-simulate the first 1.2 s rendered 4x denser in sim time.
    slow = [simulate_pendulum(b, seconds=1.2, speed=0.25) for b in DAMPINGS]
    replay = compose.side_by_side(
        [with_readout(f, e) for f, _, e in slow], labels=names, label_size=20, highlight=2
    )
    replay = [compose.letterbox(f, render.WIDE) for f in replay]
    replay = compose.label_clip(replay, "0.25× speed", pos="tr", size=22, caps=True,
                                color=theme.MUTED)  # fmt: skip

    long_cut = video.concat(
        cards.title_card(NN, "the kit, on a toy sim", "Same pendulum, three dampings: "
                         "where does the energy go?", size=render.WIDE, seconds=2.0, fps=FPS),
        body,
        final_hold,
        video.fade(replay, n_in=8),
        cards.end_card(NN, size=render.WIDE, seconds=1.5, fps=FPS),
    )  # fmt: skip

    # Static chart for README / posts.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for e, c, n in zip(energies, colors, names, strict=True):
        ax.plot(t, e, color=c, lw=2.4 if c == theme.ACCENT else 1.8)
        theme.end_label(ax, t[-1], e[-1], n, c)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("energy / E₀")
    ax.set_title("Where the energy goes: one pendulum, three dampings", loc="left")
    ax.set_ylim(-0.05, 1.08)
    theme.style_axes(ax)
    return long_cut, fig


def main() -> None:
    t0 = time.time()
    sting = make_sting()
    video.write_gif(MEDIA / "hero.gif", sting, fps=FPS, gif_fps=20, width=600)
    video.write_mp4(MEDIA / "sting.mp4", sting, fps=FPS)
    print(f"sting: {len(sting) / FPS:.1f} s  ({time.time() - t0:.1f} s wall)")

    t1 = time.time()
    long_cut, fig = make_showcase()
    video.write_mp4(MEDIA / "long.mp4", long_cut, fps=FPS)
    fig.savefig(MEDIA / "chart.png")
    plt.close(fig)
    print(f"long cut: {len(long_cut) / FPS:.1f} s  ({time.time() - t1:.1f} s wall)")
    for name in ("hero.gif", "sting.mp4", "long.mp4", "chart.png"):
        p = MEDIA / name
        print(f"  {p.relative_to(paths.REPO_ROOT)}  {p.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
