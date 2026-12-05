"""The README's summary charts and numbers that no other script draws. Reads data files only (no
simulation); every count is recomputed from stored trial rows and checked against the log line
the producing script printed, where there is one.

  media/leap/walkback_chart.png  Part 2's leap from the walk-back (review_candidates.py round 2,
                                 the A grid: 20 / 22.5 / 25 cm x 1.75 / 2.5 A, 4 run-ups x 24
                                 seeds = 96 trials per cell): jumped and stayed, foot-first, clean
  media/jump0/head_chart.png     the standing head throw, head free vs head locked, best trunk
                                 distance per search (jump_ceiling.py stand on 02's bench,
                                 leap_research.py standbl [--arm locked] on the training robot)
  media/jump/landing_chart.png   Part 3 at 25 cm, per current: jumped and stayed, foot-first,
                                 clean (landing_rank.edge_strike), upright (landing_rank's rule),
                                 stand-start (130) + walk-back (65) trials

It also prints the numbers the README quotes from these files, and each GPU training run's
iterations and wall time (data/training/<run>/metrics.jsonl, wall_s at the last iteration).

  uv run --no-sync python -m experiments.review.readme_charts [--only walkback,head,landing,numbers]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import common  # noqa: F401
from common import theme

import matplotlib.pyplot as plt

from ..core.paths import HERE

DATA = HERE / "data"
CAND = DATA / "review/candidates"
MEDIA = HERE / "media"
DEMO = "2.5 A demo, sim only; the real XL330 may not take it"
UPRIGHT_DEG = 45.0  # landing_rank.MAX_TILT
FIG = (12.8, 7.2)
VALUE_PT = 12  # value labels on bars (mono)


def amp(a: float) -> str:
    """1.0, 1.75, 2.5 (as the README writes currents)."""
    return f"{a:.1f}" if round(a, 1) == a else f"{a:.2f}"


def rows(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.open() if x.strip()]


def save(fig, p: Path) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, facecolor=theme.BG)
    plt.close(fig)
    print(f"wrote {p.relative_to(HERE)}", flush=True)
    return p


def bar_values(ax, xs, ys, color: str, fmt="{:g}") -> None:
    for x, y in zip(xs, ys, strict=True):
        ax.annotate(fmt.format(y), (x, y), xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", color=color, fontsize=VALUE_PT,
                    fontfamily=theme.MONO_FAMILY)  # fmt: skip


# --- Part 2: the leap from the walk-back -----------------------------------------------------
def walkback_counts() -> dict[tuple[float, float], dict]:
    """Per (width, amps): review_candidates.counts() on the A sweep (stayed = jq_stayed)."""
    out: dict[tuple[float, float], dict] = {}
    for r in rows(CAND / "round2/cache/A_sweep.jsonl"):
        c = out.setdefault((r["width"], r["amps"]), dict(tried=0, stayed=0, foot=0, clean=0))
        c["tried"] += 1
        st = bool(r["jq_stayed"])
        c["stayed"] += st
        c["foot"] += st and bool(r["foot_first"])
        c["clean"] += bool(r["clean"])
        # clean (edge_strike) implies stayed and a foot first on the top: the bars nest
        assert not r["clean"] or (st and r["foot_first"]), r
    # the cell lines review_candidates.py printed (round2/run.log)
    log = (CAND / "round2/run.log").read_text()
    for (w, a), c in out.items():
        line = (f"A cell {w * 100:g} cm {a:g} A: clean {c['clean']}/{c['tried']}, "
                f"foot-first {c['foot']}/{c['stayed']} stayed")  # fmt: skip
        assert line in log, f"not in run.log: {line}"
    return out


def walkback_chart() -> Path:
    cnt = walkback_counts()
    widths = sorted({w for w, _ in cnt})
    amps = sorted({a for _, a in cnt})
    n = {c["tried"] for c in cnt.values()}
    assert len(n) == 1
    n = n.pop()
    fig, ax = plt.subplots(figsize=FIG, dpi=100)
    bw = 0.34
    xs, ticks = [], []
    for i, w in enumerate(widths):
        for j, a in enumerate(amps):
            x = i + (j - 0.5) * (bw + 0.06)
            c = cnt[(w, a)]
            ax.bar(x, c["stayed"], bw, color=theme.DIM, edgecolor="none")
            ax.bar(x, c["foot"], bw * 0.62, color=theme.FG, edgecolor="none")
            ax.bar(x, c["clean"], bw * 0.30, color=theme.ACCENT, edgecolor="none")
            ax.annotate(f"{c['stayed']} / {c['foot']} / {c['clean']}", (x, c["stayed"]),
                        xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                        color=theme.FG, fontsize=VALUE_PT,
                        fontfamily=theme.MONO_FAMILY)  # fmt: skip
            xs.append(x)
            ticks.append(f"{w * 100:g} cm\n{amp(a)} A" + (" *" if a > 2 else ""))
    # the three nested series, labelled at the end of the last bar instead of a legend
    last = cnt[(widths[-1], amps[-1])]
    x_end = xs[-1] + bw / 2
    for key, col, lab, dy in (("stayed", theme.MUTED, "jumped and stayed", 10),
                              ("foot", theme.FG, "of those, a foot first", 0),
                              ("clean", theme.ACCENT, "clean landing", 12)):  # fmt: skip
        theme.end_label(ax, x_end, last[key], lab, col, dx=10, dy=dy, fontsize=VALUE_PT)
    ax.set_xticks(xs, ticks)
    theme.style_axes(ax)
    ax.set_ylabel(f"trials of {n}")
    ax.set_ylim(0, max(c["stayed"] for c in cnt.values()) * 1.25)
    ax.set_xlim(-0.6, len(widths) + 0.45)
    ax.set_axisbelow(True)
    best = max(c["clean"] for c in cnt.values())
    w_last = widths[-1]
    none_last = all(cnt[(w_last, a)]["clean"] == 0 for a in amps)
    ax.set_title(f"From the walk-back, at most {best} of {n} leaps land clean, even at "
                 f"{amps[-1]:g} A" + (f"; none at {w_last * 100:g} cm" if none_last else ""),
                 loc="left")  # fmt: skip
    fig.text(0.01, 0.01,
             f"Part 2 leap (leap_any_1a75 it 1499), walk back to 4 run-ups (0.3-1.2 m) x 24 seeds "
             f"= {n} trials per bar, CPU training-like sim (review_candidates.py round 2).\n"
             f"* trained at 1.75 A, run at 2.5 A ({DEMO}). Clean: foot first on the far top, no "
             "far-face contact, no other part within 3 cm of the far edge.",
             color=theme.MUTED, fontsize=11)  # fmt: skip
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return save(fig, MEDIA / "leap/walkback_chart.png")


# --- the standing head throw -----------------------------------------------------------------
def best_cm(folder: Path, arm: str, amps: float) -> tuple[float, int]:
    tag = "_locked" if arm == "locked" else ""
    files = sorted(folder.glob(f"stand_distance_feet{tag}_{amps:.2f}A_s*.json"))
    assert files, (folder, arm, amps)
    fits = []
    for f in files:
        d = json.loads(f.read_text())
        assert d["objective"] == "distance_feet" and d["arm"] == arm and d["limit"] == amps, f
        fits.append(d["best"]["fitness"])
    return 100 * max(fits), len(files)


def head_values() -> dict[tuple[str, float, str], tuple[float, int]]:
    benches = {"02's bench": DATA / "jump0", "training robot": DATA / "research/standbl"}
    return {(b, a, arm): best_cm(p, arm, a) for b, p in benches.items() for a in (1.0, 1.75)
            for arm in ("locked", "head")}  # fmt: skip


def head_chart() -> Path:
    v = head_values()
    groups = [(b, a) for b in ("02's bench", "training robot") for a in (1.0, 1.75)]
    fig, ax = plt.subplots(figsize=FIG, dpi=100)
    bw = 0.36
    gain = {}
    for i, (b, a) in enumerate(groups):
        lo, hi = v[(b, a, "locked")][0], v[(b, a, "head")][0]
        gain[(b, a)] = hi - lo
        ax.bar(i - bw / 2 - 0.02, lo, bw, color=theme.DIM, edgecolor="none")
        ax.bar(i + bw / 2 + 0.02, hi, bw, color=theme.ACCENT, edgecolor="none")
        bar_values(ax, [i - bw / 2 - 0.02], [lo], theme.MUTED, "{:.1f}")
        bar_values(ax, [i + bw / 2 + 0.02], [hi], theme.ACCENT, "{:.1f}")
    # series names inside the first group (no legend)
    for dx, col, lab in ((-bw / 2 - 0.02, theme.MUTED, "head\nlocked"),
                         (bw / 2 + 0.02, theme.ACCENT, "head\nfree")):  # fmt: skip
        ax.annotate(lab, (dx, 1.0), ha="center", va="bottom", color=theme.BG if col ==
                    theme.ACCENT else theme.FG, fontsize=VALUE_PT,
                    fontfamily=theme.MONO_FAMILY)  # fmt: skip
    n02 = v[("02's bench", 1.0, "head")][1]
    nbl = v[("training robot", 1.0, "head")][1]
    ax.set_xticks(range(len(groups)), [f"{b}\n{amp(a)} A" for b, a in groups])
    ax.set_axisbelow(True)
    theme.style_axes(ax)
    ax.set_ylabel("best trunk distance (cm)")
    ax.set_ylim(0, 27)
    g = {k: f"{x:+.1f}" for k, x in gain.items()}
    ax.set_title(f"The head throw adds standing distance at 1.75 A ({g[groups[1]]} cm, "
                 f"{g[groups[3]]} cm), not at 1.0 A ({g[groups[0]]}, {g[groups[2]]} cm)",
                 loc="left")  # fmt: skip
    fig.text(0.01, 0.01,
             f"Standing jump, feet only before take-off, upward take-off; best of {n02} CMA-ES "
             f"seeds on 02's bench (no backlash, jump_ceiling.py stand) and of {nbl} on the "
             "training robot\n(±1° backlash, leap_research.py standbl [--arm locked]). "
             "Head locked: neck and head held at stance; same budget per arm.",
             color=theme.MUTED, fontsize=11)  # fmt: skip
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return save(fig, MEDIA / "jump0/head_chart.png")


# --- Part 3: the landing at 25 cm ------------------------------------------------------------
RUNS = {"e3": ("leapspot2_1a75_it1500", "1.75 A"), "e4": ("leapspot2_2a5_demo_it700", "2.5 A demo")}


def landing_funnel() -> dict[str, dict]:
    out = {}
    for k, (rep, name) in RUNS.items():
        stand = [r for s in (315, 320)
                 for r in rows(DATA / f"research/rep_{rep}_w0.25_s{s}.jsonl")]  # fmt: skip
        walk = rows(CAND / f"cache/walk_{k}.jsonl")
        pool = rows(CAND / f"round2/cache/C_pool_{k}.jsonl")
        assert all(r["width"] == 0.25 for r in stand + walk + pool)
        # the pool is every class-j trial of the two starts (leap_research.classify == "j")
        n_j = sum(bool(r["jq_stayed"]) for r in stand) + sum(r["cls"][0] == "j" for r in walk)
        assert len(pool) == n_j and all(r["cls"][0] == "j" for r in pool), (k, len(pool), n_j)
        foot = [r for r in pool if r["foot_first"]]
        clean = [r for r in pool if r["clean"]]
        assert all(r["foot_first"] for r in clean)
        upright = [r for r in foot if r["full_window"] and r["max_tilt"] < UPRIGHT_DEG]
        by = {s: [r for r in pool if r["start"] == s] for s in ("stand", "walk")}
        out[k] = dict(name=name, trials=len(stand) + len(walk), n_stand=len(stand),
                      n_walk=len(walk), stayed=len(pool), foot=len(foot), clean=len(clean),
                      upright=len(upright), min_tilt=min(r["max_tilt"] for r in pool),
                      by_start={s: dict(stayed=len(rr), foot=sum(r["foot_first"] for r in rr),
                                        clean=sum(r["clean"] for r in rr))
                                for s, rr in by.items()})  # fmt: skip
    return out


def landing_chart() -> Path:
    f = landing_funnel()
    stages = [("stayed", "jumped and\nstayed"), ("foot", "first touch\na foot"),
              ("clean", "clean: no\nedge strike"),
              ("upright", f"upright\n< {UPRIGHT_DEG:g}° for 2 s")]  # fmt: skip
    n = {v["trials"] for v in f.values()}
    assert len(n) == 1
    n = n.pop()
    fig, ax = plt.subplots(figsize=FIG, dpi=100)
    bw = 0.36
    cols = {"e3": theme.FG, "e4": theme.DIM}
    for j, k in enumerate(RUNS):
        xs = [i + (j - 0.5) * (bw + 0.04) for i in range(len(stages))]
        ys = [f[k][s] for s, _ in stages]
        ax.bar(xs, ys, bw, color=cols[k], edgecolor="none")
        for x, y in zip(xs, ys, strict=True):
            col = theme.ACCENT if y == 0 else (theme.FG if k == "e3" else theme.MUTED)
            bar_values(ax, [x], [y], col)
        ax.annotate(f[k]["name"], (xs[0], ys[0] / 2), ha="center", va="center",
                    rotation=90, color=theme.BG if k == "e3" else theme.FG,
                    fontsize=VALUE_PT, fontfamily=theme.MONO_FAMILY)  # fmt: skip
    ax.set_xticks(range(len(stages)), [lab for _, lab in stages])
    ax.set_axisbelow(True)
    theme.style_axes(ax)
    ax.set_ylabel(f"trials of {n} at 25 cm")
    ax.set_ylim(0, max(v["stayed"] for v in f.values()) * 1.15)
    e3, e4 = f["e3"], f["e4"]
    ax.set_title(f"At 25 cm no landing stays upright: {e3['clean']} (1.75 A) and {e4['clean']} "
                 f"(2.5 A demo) of {n} trials land clean, then tip past {UPRIGHT_DEG:g}°",
                 loc="left")  # fmt: skip
    fig.text(0.01, 0.01,
             f"Per current: {e3['n_stand']} stand-start trials (seeds 315-324) + {e3['n_walk']} "
             "walk-back trials (seeds 315-319), x 13 run-ups 1.200-1.260 m, CPU as-trained sim. "
             "Clean: a foot first on the far top,\nno far-face contact, no other part within 3 cm "
             "of the far edge for 0.5 s (landing_rank.edge_strike). Upright: landing_rank's rule. "
             f"{DEMO}.", color=theme.MUTED, fontsize=11)  # fmt: skip
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return save(fig, MEDIA / "jump/landing_chart.png")


# --- numbers ---------------------------------------------------------------------------------
GPU_RUNS = ("sprint_any_1a0_pilot", "sprint_any_1a0", "sprint_upright_1a0", "sprint_any_1a75",
            "leap_upright_1a0_pilot", "leap_upright_1a0_pilot_v2", "leap_upright_1a0",
            "leap_any_1a0", "leap_any_1a75", "leapjump_1a75_pilot", "leapjump_1a75_pilot2",
            "leapjump_1a75_pilot3", "leapjump_1a75_imit_pilot", "leapspot_1a75_pilot",
            "leapspot_1a75_pilot2", "leapspot2_1a75_pilot", "leapspot2_1a75",
            "leapspot2_2a5_demo_pilot", "leapspot2_2a5_demo")  # fmt: skip


def numbers() -> None:
    print("== Part 2, leap from the walk-back (jumped and stayed / foot-first / clean of tried)")
    for (w, a), c in sorted(walkback_counts().items()):
        print(f"  {w * 100:4g} cm {amp(a):>4s} A: {c['stayed']} / {c['foot']} / {c['clean']} of "
              f"{c['tried']}")  # fmt: skip
    print("== standing head throw, best trunk distance (cm), best of n seeds")
    for (b, a, arm), (cm, n) in head_values().items():
        print(f"  {b:15s} {amp(a):>4s} A {arm:6s} {cm:6.2f} (n {n})")
    print("== Part 3, 25 cm landing funnel (all = stand + walk-back)")
    for v in landing_funnel().values():
        print(f"  {v['name']}: of {v['trials']} ({v['n_stand']} stand + {v['n_walk']} walk): "
              f"jumped and stayed {v['stayed']}, foot first {v['foot']}, clean {v['clean']}, "
              f"upright {v['upright']}; lowest max tilt {v['min_tilt']:.0f} deg")  # fmt: skip
        for s, c in v["by_start"].items():
            print(f"    {s}: jumped and stayed {c['stayed']}, foot first {c['foot']}, "
                  f"clean {c['clean']}")  # fmt: skip
    print("== GPU training runs (4096 envs): iterations, wall_s at the last iteration")
    for run in GPU_RUNS:
        m = rows(DATA / "training" / run / "metrics.jsonl")
        last = max(m, key=lambda r: r["iteration"])
        print(f"  {run:28s} {last['iteration'] + 1:5d} it  {last['wall_s']:7.1f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--only", default="walkback,head,landing,numbers")
    want = ap.parse_args().only.split(",")
    theme.apply_mpl()
    jobs = {"walkback": walkback_chart, "head": head_chart, "landing": landing_chart,
            "numbers": numbers}  # fmt: skip
    for k in want:
        jobs[k]()
