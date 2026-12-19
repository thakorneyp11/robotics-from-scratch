"""The charts, drawn from results/*.json only: one finding each.

uv run --no-sync python -m experiments.review.charts
"""

import json

import common  # noqa: F401  (theme's fonts and colours)
from common import theme

import matplotlib.pyplot as plt

from ..core.paths import HERE, RESULTS

MEDIA = HERE / "media"


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def bars(ax, labels: list[str], values: list[float], texts: list[str], hit: list[int]) -> None:
    """Horizontal bars with the number at the end; `hit` rows carry the accent."""
    rows = range(len(values))[::-1]
    colors = [theme.ACCENT if i in hit else theme.MUTED for i in range(len(values))]
    ax.barh(rows, values, color=colors, height=0.55, linewidth=0)
    for row, value, text, i in zip(rows, values, texts, range(len(values)), strict=True):
        ax.annotate(
            text, (value, row), xytext=(8, 0), textcoords="offset points", va="center",
            color=theme.ACCENT if i in hit else theme.FG, fontfamily=theme.MONO_FAMILY, fontsize=10,
        )  # fmt: skip
    ax.set_yticks(list(rows), labels)
    ax.grid(False)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    theme.style_axes(ax)
    for tick in ax.get_yticklabels():
        tick.set_color(theme.FG)


def finish(fig, ax, title: str, note: str, name: str) -> None:
    ax.set_title(title, loc="left", pad=14)
    fig.text(0.0, -0.03, note, color=theme.MUTED, fontsize=9, transform=ax.transAxes, va="top")
    fig.savefig(MEDIA / f"{name}.png")
    plt.close(fig)
    print(f"media/{name}.png")


def stand() -> None:
    data = load("stand")
    settings = list(data["pair7"])
    rows = [("temple-lagb-r2900", "two-feet policy"), ("pair7", "joined policy")]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels, values, texts, hit = [], [], [], []
    for setting in settings:
        for name, short in rows:
            held, runs = data[name][setting]
            labels.append(f"{setting} · {short}")
            values.append(held / runs)
            texts.append(f"{held}/{runs}")
            if name == "pair7":
                hit.append(len(labels) - 1)
    bars(ax, labels, values, texts, hit)
    ax.set_xlim(0, 1.12)
    finish(
        fig, ax,
        "The joined policy lifts its foot in calm settings, never under pushes",
        "Standing starts that reach tick 430, right foot never loaded; 48 worlds, 1 in Baseline",
        "chart",
    )  # fmt: skip


def street() -> None:
    data = load("street")["compare"]["policies"]
    names = {
        "street-01-r1600": "1: settings drawn apart",
        "street-02-r300": "2a: harder together",
        "street-03-r300": "2b: off-balance starts",
        "street-04-r300": "2c: stepping pattern",
        "street-04-r1000": "2c, 700 rounds later",
    }
    falls = [data[n]["Harder than B"] for n in names]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bars(ax, list(names.values()), [f["falls"] for f in falls],
         [f"{f['falls']}/{f['runs']} fell" for f in falls], [len(falls) - 1])  # fmt: skip
    ax.set_xlim(0, 96 * 0.75)
    finish(
        fig, ax,
        "Training on the worlds it would be tested in cut the falls",
        "Street, our 'Harder than B' setting, the same 96 runs for every policy",
        "street",
    )  # fmt: skip


def robust() -> None:
    data = load("robust")
    names = {
        "street-04-r3000": "before",
        "control-r0": "control",
        "bias-r1900": "+ sensor bias",
        "bias-delay-r2400": "+ bias and late actions",
        "bias-delay-seed2-r1500": "the same, second seed",
        "bias-delay-starts-r1700": "+ disturbed starts too",
    }
    falls = [data[n]["biased_and_late"] for n in names]
    fig, ax = plt.subplots(figsize=(8, 4.0))
    bars(ax, list(names.values()), [f[0] for f in falls],
         [f"{a}/{b} fell" for a, b in falls], [3, 4, 5])  # fmt: skip
    ax.set_xlim(0, 180)
    finish(
        fig, ax,
        "Practising with late actions cut the falls; sensor bias alone did not",
        "Street with a constant sensor bias and actions 1-2 ticks late, starts in mid-dance",
        "robust",
    )  # fmt: skip


def heading() -> None:
    data = load("heading")["policies"]
    names = {
        "temple-noturn-r2700": "first Temple policy",
        "temple-lagb-r2900": "two-feet policy",
        "wide-r1000": "wide",
        "pair7": "joined policy",
    }
    fig, ax = plt.subplots(figsize=(8, 4.0))
    for row, name in enumerate(reversed(names)):
        a, b = data[name]["tilt_as_run"], data[name]["tilt_facing_the_dance"]
        ax.plot([a, b], [row, row], color=theme.LINE, linewidth=2, zorder=1)
        ax.scatter([a], [row], color=theme.MUTED, s=60, zorder=2)
        ax.scatter([b], [row], color=theme.ACCENT, s=60, zorder=2)
        above = {"xytext": (0, 10), "textcoords": "offset points", "ha": "center", "fontsize": 10}
        for x, color in ((a, theme.MUTED), (b, theme.ACCENT)):
            mono = theme.MONO_FAMILY
            ax.annotate(f"{x:.2f}", (x, row), color=color, fontfamily=mono, **above)
        if row == len(names) - 1:
            for x, text, color in ((a, "as it faced", theme.MUTED),
                                   (b, "facing as the dance does", theme.ACCENT)):  # fmt: skip
                ax.annotate(text, (x, row), xytext=(0, 26), textcoords="offset points",
                            ha="center", color=color, fontsize=10)  # fmt: skip
    ax.set_yticks(range(len(names)), list(reversed(names.values())))
    ax.set_ylim(-0.5, len(names) - 0.1)
    ax.set_xlim(11.8, 15.1)
    ax.grid(False)
    ax.set_xlabel("tilt points, of 15")
    theme.style_axes(ax)
    ax.set_title(
        "Turned to face as the dance does, every policy's lean scores higher", loc="left", pad=22
    )
    fig.savefig(MEDIA / "heading.png")
    plt.close(fig)
    print("media/heading.png")


def hold() -> None:
    data = load("hold")
    runs = sorted((int(k.split("/")[1]), v["215"]) for k, v in data.items() if "hold-1/" in k)
    fig, ax = plt.subplots(figsize=(8, 4.0))
    rounds = [r for r, _ in runs]
    for key, text, color in (
        ("exact pose", "exact pose", theme.ACCENT),
        ("jittered", "disturbed", theme.FG),
        ("jittered x2", "disturbed twice as much", theme.MUTED),
    ):
        share = [100 * v[key][0] / v[key][1] for _, v in runs]
        ax.plot(rounds, share, color=color)
        theme.end_label(ax, rounds[-1], share[-1], text, color)
    ax.set_xlim(0, 1280)
    ax.set_xticks(range(0, 1001, 200))
    ax.set_ylim(0, 100)
    ax.set_xlabel("training round")
    ax.set_ylabel("one-leg stands held, %")
    theme.style_axes(ax)
    ax.set_title("The stand came quickly, but mostly from the pose it practised", loc="left")
    fig.savefig(MEDIA / "hold.png")
    plt.close(fig)
    print("media/hold.png")


ALL = {"stand": stand, "street": street, "robust": robust, "heading": heading, "hold": hold}


def main() -> None:
    MEDIA.mkdir(exist_ok=True)
    for draw in ALL.values():
        draw()


if __name__ == "__main__":
    main()
