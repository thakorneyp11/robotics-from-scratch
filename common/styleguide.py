"""The series' design guideline on one sheet, rendered straight from common/.

uv run python -m common.styleguide   (make styleguide)  ->  common/assets/styleguide.png

Every component the kit draws: tokens, the object materials (props only), type, a title
card, labels over a themed MuJoCo scene, a HUD panel column (one panel lit), grid tiles (one
tile lit), a line chart with end labels, a sequential heatmap. The numbers on it are
illustrative placeholders for layout, labelled as such; no project's measurement appears here.
"""

from pathlib import Path

import common  # noqa: F401  (headless GL before mujoco)

import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from . import cards, compose, scene, theme

OUT = Path(__file__).parent / "assets" / "styleguide.png"
W = 2400
PAD = 64


def _scene_frame(h: int, w: int) -> np.ndarray:
    xml = scene.themed(
        '<body pos="0 0 0.12"><freejoint/>'
        '<geom type="sphere" size="0.12" material="accent"/></body>'
        '<body pos="-0.45 0.25 0.08"><geom type="box" size="0.08 0.08 0.08" material="fg"/></body>'
    )
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    with mujoco.Renderer(m, h, w) as r:
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0, 0, 0.1]
        cam.distance, cam.azimuth, cam.elevation = 1.6, 120, -18
        r.update_scene(d, camera=cam)
        return r.render()


def _section(draw: ImageDraw.ImageDraw, x: int, y: int, text: str) -> int:
    f = theme.font(24, mono=True, weight="medium")
    compose.draw_tracked(draw, (x, y), text.upper(), f, theme.rgb(theme.MUTED), anchor="lt")
    return y + 48


def _hud(h: int, w: int) -> np.ndarray:
    """A HUD column: mono uppercase headers, a hairline above each, mono values, one lit."""
    img = Image.fromarray(compose.solid((h, w)))
    d = ImageDraw.Draw(img)
    hf = theme.font(22, mono=True, weight="medium")
    vf = theme.font(22, mono=True)
    panels = [
        ("sensor", ["value  +0.00 unit", "value  +0.00 unit"]),
        ("model", ["input -> output", "slot  +0.000"]),
        ("command", ["target  0.000", "clip -> 0.000"]),
    ]
    y = 24
    for k, (name, rows) in enumerate(panels):
        d.line((24, y, w - 24, y), fill=theme.rgb(theme.LINE), width=1)
        lit = k == 2
        if lit:
            d.rectangle(
                (24, y + 8, 24 + 5, y + 8 + 26 + 30 * len(rows)), fill=theme.rgb(theme.ACCENT)
            )
        compose.draw_tracked(d, (44, y + 12), name.upper(), hf, theme.rgb(theme.FG), anchor="lt")
        for j, row in enumerate(rows):
            d.text((44, y + 46 + 30 * j), row, font=vf, fill=theme.rgb(theme.FG))
        y += 56 + 30 * len(rows) + 18
    return np.asarray(img)


def _chart(h: int, w: int) -> np.ndarray:
    fig, ax = plt.subplots(figsize=(w / 100, h / 100), dpi=100, layout="constrained")
    t = np.linspace(0, 8, 200)
    for k, (c, n) in enumerate(
        [
            (theme.DIM, "baseline b"),
            (theme.MUTED, "baseline a"),
            (theme.FG, "variant"),
            (theme.ACCENT, "result"),
        ]
    ):
        y = np.exp(-0.08 * (k + 1) * t)
        ax.plot(t, y, color=c, lw=2.6 if c == theme.ACCENT else 1.6)
        theme.end_label(ax, t[-1], y[-1], n, c, fontsize=13)
    ax.set_xlim(0, 9.6)
    ax.set_title("A chart title states the finding (placeholder curves)", fontsize=16)
    ax.set_xlabel("x (unit)", fontsize=13)
    ax.tick_params(labelsize=13)
    theme.style_axes(ax)
    arr = compose.figure_to_array(fig)
    plt.close(fig)
    return compose.resize(arr, (h, w))


def _heatmap(h: int, w: int) -> np.ndarray:
    fig, ax = plt.subplots(figsize=(w / 100, h / 100), dpi=100, layout="constrained")
    z = np.add.outer(np.linspace(0, 1, 6), np.linspace(0, 1, 8)) / 2
    ax.imshow(z, cmap="rfs_seq", aspect="auto")
    for (i, j), v in np.ndenumerate(z):
        ax.text(
            j,
            i,
            f"{v:.1f}",
            ha="center",
            va="center",
            fontsize=12,
            fontfamily=theme.MONO_FAMILY,
            color=theme.BG if v > 0.6 else theme.FG,
        )
    ax.grid(False)
    ax.set_title("Sequential heatmap: PANEL -> ACCENT (placeholder values)", fontsize=16)
    ax.tick_params(labelsize=13)
    theme.style_axes(ax)
    arr = compose.figure_to_array(fig)
    plt.close(fig)
    return compose.resize(arr, (h, w))


def build() -> np.ndarray:
    H = 3500
    img = Image.fromarray(compose.solid((H, W)))
    d = ImageDraw.Draw(img)
    x, y = PAD, PAD
    compose.draw_tracked(
        d,
        (x, y),
        "#ROBOTICSFROMSCRATCH · DESIGN GUIDELINE",
        theme.font(28, mono=True, weight="medium"),
        theme.rgb(theme.ACCENT),
        tracking=0.1,
        anchor="lt",
    )
    d.text(
        (x, y + 48),
        "The demo kit, one sheet",
        font=theme.font(64, weight="semibold"),
        fill=theme.rgb(theme.FG),
    )
    d.text(
        (x, y + 136),
        "Neutral black, hairlines, square corners, one orange accent per frame.",
        font=theme.font(30),
        fill=theme.rgb(theme.MUTED),
    )
    y += 220

    # tokens
    y = _section(d, x, y, "Tokens")
    sw = (W - 2 * PAD - 7 * 24) // 8
    for k, name in enumerate(("BG", "PANEL", "LINE", "DIM", "FG", "MUTED", "ACCENT", "BAD")):
        cx = x + k * (sw + 24)
        d.rectangle(
            (cx, y, cx + sw, y + 110),
            fill=theme.rgb(getattr(theme, name)),
            outline=theme.rgb(theme.LINE),
        )
        d.text(
            (cx, y + 124),
            name,
            font=theme.font(24, mono=True, weight="medium"),
            fill=theme.rgb(theme.FG),
        )
        d.text(
            (cx, y + 156),
            getattr(theme, name),
            font=theme.font(22, mono=True),
            fill=theme.rgb(theme.MUTED),
        )
    y += 220

    # object materials: props in a 3D scene only
    y = _section(d, x, y, "Object materials · props in a 3D scene only, never overlays or text")
    mats = list(theme.OBJECT_MATERIALS.items())
    mw = (W - 2 * PAD - (len(mats) - 1) * 12) // len(mats)
    for k, (name, c) in enumerate(mats):
        cx = x + k * (mw + 12)
        d.rectangle((cx, y, cx + mw, y + 80), fill=theme.rgb(c), outline=theme.rgb(theme.LINE))
        for j, word in enumerate(name.split("_")):  # "steel_dark" on two lines
            d.text((cx, y + 92 + 26 * j), word, font=theme.font(20, mono=True),
                   fill=theme.rgb(theme.FG))  # fmt: skip
        d.text((cx, y + 148), c, font=theme.font(20, mono=True), fill=theme.rgb(theme.MUTED))
    y += 200

    # type
    y = _section(d, x, y, "Type")
    d.text(
        (x, y),
        "IBM Plex Sans · titles and sentences",
        font=theme.font(44, weight="semibold"),
        fill=theme.rgb(theme.FG),
    )
    d.text(
        (x, y + 64),
        "IBM Plex Mono · live numbers  t 3.50 s   x +0.021 m",
        font=theme.font(34, mono=True),
        fill=theme.rgb(theme.FG),
    )
    compose.draw_tracked(
        d,
        (x, y + 124),
        "MONO UPPERCASE · SMALL LABELS, TICKS, HEADERS",
        theme.font(26, mono=True, weight="medium"),
        theme.rgb(theme.MUTED),
        anchor="lt",
    )
    y += 200

    # card + scene with labels
    y = _section(d, x, y, "Title card · scene with labels")
    card = cards.title_frame(
        "00", "project-slug", "The one-line question the project answers?", size=(760, 760)
    )
    img.paste(Image.fromarray(card), (x, y))
    sh, swid = 760, W - 2 * PAD - 760 - 32
    frame = _scene_frame(sh, swid)
    frame = compose.label(
        frame, "camera · scene caption", pos="tl", caps=True, color=theme.MUTED, size=22
    )
    frame = compose.label(frame, "t  3.50 s", pos="bl", mono=True, weight="regular", size=26)
    frame = compose.label(frame, "backing only when needed", pos="br", size=24, backing=True)
    img.paste(Image.fromarray(frame), (x + 760 + 32, y))
    d.rectangle((x, y, x + 759, y + 759), outline=theme.rgb(theme.LINE))
    y += 760 + 56

    # HUD + tiles
    y = _section(d, x, y, "HUD panels (one lit) · grid tiles (one lit)")
    hud = _hud(560, 520)
    img.paste(Image.fromarray(hud), (x, y))
    d.line((x + 520, y, x + 520, y + 560), fill=theme.rgb(theme.LINE))
    tile = _scene_frame(270, 420)
    tiles = compose.grid(
        [[tile]] * 8,
        cols=4,
        labels=[f"iteration {k * 100}" for k in range(8)],
        highlight=5,
        label_size=20,
    )[0]
    tiles = compose.resize(tiles, (560, W - 2 * PAD - 520 - 32))
    img.paste(Image.fromarray(tiles), (x + 520 + 32, y))
    y += 560 + 56

    # chart + heatmap
    y = _section(d, x, y, "Line chart (end labels, horizontal grid) · heatmap")
    cw = (W - 2 * PAD - 32) // 2
    img.paste(Image.fromarray(_chart(620, cw)), (x, y))
    img.paste(Image.fromarray(_heatmap(620, cw)), (x + cw + 32, y))
    y += 620 + 48

    d.line((x, y, W - PAD, y), fill=theme.rgb(theme.LINE))
    d.text((x, y + 24), cards.REPO_URL, font=theme.font(26, mono=True), fill=theme.rgb(theme.MUTED))
    d.text(
        (W - PAD, y + 24),
        "common/styleguide.py",
        font=theme.font(26, mono=True),
        fill=theme.rgb(theme.MUTED),
        anchor="ra",
    )
    y += 90
    return np.asarray(img)[:y]


def main() -> None:
    sheet = build()
    Image.fromarray(sheet).save(OUT, optimize=True)
    print(f"styleguide -> {OUT} ({sheet.shape[1]}x{sheet.shape[0]})")


if __name__ == "__main__":
    main()
