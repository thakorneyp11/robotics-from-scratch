# ruff: noqa: E501  (inline CSS and page copy)
"""The owner's review page: one section per finished checkpoint, its clips embedded and its zip
(its zip stays on the desktop: artifact pages can't serve zips). Every number comes from the checkpoint's own json.

  cd projects/91-desk-derby
  uv run --no-sync python -m experiments.review.page

Writes data/zips/desk-derby_ckpt<N>.zip per checkpoint folder in review_clips/ and
data/review_page/index.html plus files.json (published path -> source, for the publish step).
"""

from __future__ import annotations

import html
import json
import zipfile

from common import theme

from ..core import objects
from ..core.paths import DATA, REVIEW

CKPTS = (
    ("1-models", "1 · The five models", "Each object built from primitives, dropped onto the "
     "floor and wiggled with random motor commands for 6 s. No training yet."),
    ("2-pilots", "2 · Pilot training", "200 PPO iterations (19.7M env steps) per racer on "
     "4096 parallel envs, replayed on the CPU for 10 s from the last checkpoint."),
    ("3-full", "3 · Full runs", "1500 iterations per racer. Every 100th checkpoint is "
     "replayed on the CPU at 7 spawn angles; the best one is filmed alone and next to "
     "iteration 0. The filing cabinet's race run (full150) uses ±150 N drawer motors, a "
     "model input changed after its ±60 N run (full_s42) never moved; the box races on its "
     "seed-43 run after the seed-42 run collapsed to standing still."),
    ("4-race", "4 · The race", "All five in their own lanes, each on its best checkpoint. The filing cabinet "
     "runs on ±150 N drawer motors (was ±60 N)."),
    ("5-media", "5 · Project media", "What `make demo P=91-desk-derby` writes to media/: the "
     "hero GIF, the long cut and the chart."),
    ("6-looks", "6 · New look", "Visual-only detail parts, key/fill/rim lights and muted "
     "object materials (theme.OBJECT_MATERIALS); the leader is marked by an orange wedge in "
     "the wide shot and its tile's accent bar. Physics unchanged: the race and the 10 s runs "
     "replay to identical times and distances. compare.png: current, level 1, level 1+2."),
)  # fmt: skip
ZIPS = DATA / "zips"
PAGE = DATA / "review_page"


def title(name: str) -> str:
    return objects.RACERS[name][0].title


def zip_dir(folder: str) -> str:
    n = folder.split("-")[0]
    name = f"desk-derby_ckpt{n}.zip"
    ZIPS.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIPS / name, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted((REVIEW / folder).rglob("*")):
            if f.is_file():
                z.write(f, f"desk-derby_ckpt{n}/{f.relative_to(REVIEW / folder)}")
    return name


def table(head, rows) -> str:
    th = "".join(f"<th>{html.escape(h)}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>"
                 for r in rows)  # fmt: skip
    return (
        f'<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'
    )


def clip(path: str, caption: str) -> str:
    media = (
        f'<img src="{path}" alt="{html.escape(caption)}">'
        if path.endswith((".png", ".gif"))
        else f'<video src="{path}" controls muted loop playsinline preload="metadata"></video>'
    )
    return f"<figure>{media}<figcaption>{html.escape(caption)}</figcaption></figure>"  # fmt: skip


def body(folder: str, files: dict) -> str:
    d = REVIEW / folder
    for f in sorted(d.iterdir()):
        if f.suffix in (".mp4", ".png", ".gif", ".json"):
            files[f"{folder}/{f.name}"] = str(f)
    parts = []
    if folder == "1-models":
        m = json.loads((d / "models.json").read_text())
        parts.append(
            table(
                (
                    "racer",
                    "drop settle (mm)",
                    "upright after drop",
                    "wiggle dx (m)",
                    "upright after wiggle",
                ),
                [
                    (
                        title(k),
                        f"{v['drop_moved_mm']:.1f}",
                        f"{v['drop_up']:+.2f}",
                        f"{v['wiggle_dx_m']:+.2f}",
                        f"{v['wiggle_end_up']:+.2f}",
                    )
                    for k, v in m.items()
                ],
            )
        )
        figs = [clip(f"{folder}/lineup.png", "Lineup")]
        figs += [clip(f"{folder}/{k}_wiggle.mp4", f"{title(k)}: random wiggle") for k in m]
    elif folder == "2-pilots":
        s = json.loads((d / "summary.json").read_text())
        parts.append(
            table(
                (
                    "racer",
                    "dist at 10 s, iteration 0 (m)",
                    "dist at 10 s, iteration 199 (m)",
                    "train time (s)",
                ),
                [
                    (
                        title(k),
                        f"{v['cpu_dist_10s_iter0_m']:+.2f}",
                        f"{v['cpu_dist_10s_last_m']:+.2f}",
                        f"{v['train_wall_s']:.0f}",
                    )
                    for k, v in s.items()
                ],
            )
        )
        figs = []
        if (d / "race_preview_pilots.mp4").exists():
            r = json.loads((d / "race_preview_pilots.json").read_text())
            res = ", ".join(
                f"{title(p['racer'])} "
                + (f"{p['time_s']:.2f} s" if p["time_s"] else f"DNF ({p['dist_end_m']:+.2f} m)")
                for p in r["places"]
            )
            figs.append(
                clip(
                    f"{folder}/race_preview_pilots.mp4",
                    f"Race preview on the pilot policies, finish {r['finish_m']:.1f} m: {res}",
                )
            )
        figs += [clip(f"{folder}/{k}_pilot_last.mp4", f"{title(k)}: iteration 199") for k in s]
    elif folder == "3-full":
        s = json.loads((d / "summary.json").read_text())
        parts.append(
            table(
                (
                    "racer",
                    "run",
                    "best iteration",
                    "mean dist at 10 s (m)",
                    "mean dist at 20 s (m)",
                    "upright share",
                ),
                [
                    (
                        title(k),
                        v["run"],
                        v["best_iteration"],
                        f"{v['best_dist10_mean']:+.2f}",
                        f"{v['best_dist_mean']:+.2f}",
                        f"{v['best_upright_share']:.0%}",
                    )
                    for k, v in s.items()
                ],
            )
        )
        figs = []
        for k in s:
            figs.append(clip(f"{folder}/{k}_before_after.mp4", f"{title(k)}: iteration 0 vs best"))
            figs.append(clip(f"{folder}/{k}_best.mp4", f"{title(k)}: best checkpoint"))
    else:
        if (d / "race.json").exists():
            r = json.loads((d / "race.json").read_text())
            parts.append(table(
                ("place", "racer", "time to " + f"{r['finish_m']:.1f} m", "dist at end (m)",
                 "checkpoint"),
                [(i + 1, title(q["racer"]),
                  f"{q['time_s']:.2f} s" if q["time_s"] is not None else "DNF",
                  f"{q['dist_end_m']:+.2f}", r["checkpoints"][q["racer"]].split("training/")[-1])
                 for i, q in enumerate(r["places"])]))  # fmt: skip
        media = [f for f in sorted(d.iterdir()) if f.suffix in (".gif", ".mp4", ".png")]
        figs = [clip(f"{folder}/{f.name}", f.name) for f in media]
    return "".join(parts) + f'<div class="grid">{"".join(figs)}</div>'  # fmt: skip


def main() -> None:
    PAGE.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    sections = []
    for folder, head, blurb in CKPTS:
        if (
            not (REVIEW / folder).is_dir()
            or folder == "4-race"
            and not any(f.name != "test_pilot.mp4" for f in (REVIEW / folder).glob("*.mp4"))
        ):
            continue
        z = zip_dir(folder)
        sections.append(
            f'<section><div class="head"><h2>{html.escape(head)}</h2>'
            f'<span class="dl">zip on the desktop: data/zips/{z}</span></div>'
            f"<p>{html.escape(blurb)}</p>{body(folder, files)}</section>"
        )
    t = theme
    css = f"""
:root{{color-scheme:dark;--bg:{t.BG};--panel:{t.PANEL};--line:{t.LINE};--fg:{t.FG};--muted:{t.MUTED};--accent:{t.ACCENT}}}
*{{box-sizing:border-box;min-width:0}}
body{{background:var(--bg);color:var(--fg);font:16px/1.55 'IBM Plex Sans',system-ui,sans-serif;margin:0;overflow-x:clip}}
.band{{padding-block:32px;padding-left:max(5vw,16px,env(safe-area-inset-left,0px));padding-right:max(5vw,16px,env(safe-area-inset-right,0px));max-width:1320px;margin:0 auto}}
h1{{font-size:clamp(32px,5vw,48px);line-height:1.05;letter-spacing:-.02em;margin:0 0 8px}}
h2{{font-size:24px;margin:0}}
section{{border-top:1px solid var(--line);padding-top:24px;margin-top:32px}}
.head{{display:flex;flex-wrap:wrap;gap:12px 24px;align-items:baseline;justify-content:space-between}}
.dl{{overflow-wrap:anywhere;color:var(--fg);border:1px solid var(--line);border-left:3px solid var(--accent);padding:8px 14px;text-decoration:none;font:500 14px 'IBM Plex Mono',monospace}}
.dl:hover{{background:var(--panel)}}
p{{color:var(--muted);max-width:70ch}}
.scroll{{overflow-x:auto;margin:16px 0}}
table{{border-collapse:collapse;font:14px 'IBM Plex Mono',monospace;font-variant-numeric:tabular-nums}}
th,td{{border-bottom:1px solid var(--line);padding:6px 14px 6px 0;text-align:left;white-space:nowrap}}
th{{color:var(--muted);font-weight:400}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,300px),1fr));gap:16px;margin-top:16px}}
figure{{margin:0;background:var(--panel);border:1px solid var(--line)}}
figure:first-child{{grid-column:1/-1}}
video,img{{display:block;width:100%;height:auto;background:var(--bg)}}
figcaption{{padding:8px 10px;font-size:14px;color:var(--muted)}}
"""
    page = f"""<title>Desk Derby checkpoints</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;600&display=swap" rel="stylesheet">
<style>{css}</style>
<div class="band">
<h1>Desk Derby checkpoints</h1>
<p>Five office objects (a laptop, an office chair, a stapler, a filing cabinet and a cardboard box) learn to race with PPO in MuJoCo. Each section is one checkpoint of the build, with its clips; a zip of each section sits on the desktop under projects/91-desk-derby/data/zips/ (artifact pages can't serve zip files). Numbers come from the simulation.</p>
{"".join(sections)}
</div>"""
    (PAGE / "index.html").write_text(page)
    (PAGE / "files.json").write_text(json.dumps(files, indent=1) + "\n")
    print(PAGE / "index.html")
    for k in files:
        print(" ", k)


if __name__ == "__main__":
    main()
