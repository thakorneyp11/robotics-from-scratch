"""The race: all five racers in their own lanes (no contact between lanes), each driven by its
best checkpoint, replayed on the CPU. A finish line at `--finish` m; the film runs until every
racer is across or `--seconds` runs out (the rest are DNF).

  cd projects/91-desk-derby
  uv run --no-sync python -m experiments.race.race --finish 3.0 --out review_clips/4-race/race.mp4

Layout (1920x1080): a wide shot that follows the leader over the top, one follow-cam tile per
racer underneath with its live distance; the leader's tile carries the accent. With a `--look`
(world.LOOKS: detail parts, materials) the racers keep their own colours and a small accent
marker over the leader in the wide shot points it out; without one the leader's racer is
painted in the accent (the original film). Every
number on screen is the simulation's own (dist along the lane, finish time). The result,
finish times and the checkpoints used go to data/race/result.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import common  # noqa: F401  (headless GL; import before mujoco)
from common import compose, render, theme, video

import numpy as np
from PIL import Image, ImageDraw

from ..core import objects, world
from ..core.paths import DATA, HERE
from . import films

W, H = 1920, 1080
ORD = ("1ST", "2ND", "3RD", "4TH", "5TH")


def layout(h: int = H, w: int = W) -> tuple[tuple[int, int], tuple[int, int], int]:
    """(tile (h, w), wide (h, w), text px) for an h x w film: five tiles and four hairlines
    under a wide shot (1080p: 383 px tiles, 376 tall); every label at the style floor
    (1/40 of h) or above."""
    tile = (round(h * 376 / 1080), (w - 4) // 5)
    return tile, (h - tile[0] - 1, w), h // 40 + 1


# The run each racer races on: (kind, seed). The box's seed-42 run collapsed to standing still
# (same config); the cabinet races with +/-150 N drawer motors (full150, owner's choice).
RACE_RUNS = {"cardboard_box": ("full", 43), "filing_cabinet": ("full150", 42)}


def race_onnx(racer: str) -> Path:
    kind, seed = RACE_RUNS.get(racer, ("full", 42))
    return best_onnx(racer, kind, seed)


def best_onnx(racer: str, kind: str = "full", seed: int = 42) -> Path:
    """The CPU-eval best checkpoint of a run (data/eval/<run>/best.json), else its last."""
    run = DATA / "training" / f"race_{racer}_{kind}_s{seed}"
    best = DATA / "eval" / run.name / "best.json"
    if best.exists():
        return run / json.loads(best.read_text())["onnx"]
    rows = (run / "exports.jsonl").read_text().splitlines()
    return run / json.loads(rows[-1])["onnx"]


def lines_xml(finish: float, n: int) -> str:
    half = n * world.LANE_W / 2
    fg, dim = theme.rgba01(theme.FG), theme.rgba01(theme.DIM)
    out = []
    for name, x, c, w in (("start_line", 0.0, dim, 0.01), ("finish_line", finish, fg, 0.03)):
        out.append(
            f'<geom name="{name}" type="box" pos="{x} 0 0.0006" size="{w} {half} 0.0005"'
            f' rgba="{" ".join(f"{v:.4f}" for v in c)}" contype="0" conaffinity="0"/>'
        )
    return "\n".join(out)


def race(names, onnxs, finish: float, seconds: float, colors_live: bool = True, *,
         film=(H, W), wide_size=None, wide_cam=None, tiles: bool = True,
         label_px: int | None = None, look: str | None = None):  # fmt: skip
    """The rollout filmed: a wide shot (following the pack, or `wide_cam`) and, with `tiles`,
    a follow-cam tile per racer. With a `look` the racers are filmed with their detail parts
    and materials and the wide shot marks the leader (leader_marker) instead of painting it.
    Returns (wide frames, tiles or None, tracks, orders)."""
    tile, wide_default, text = layout(*film)
    wide_size = wide_size or wide_default
    label_px = text if label_px is None else label_px or None
    n = len(names)
    state = {"leader": 0, "finish": {}, "x": None}
    accent_geoms: dict[int, list[int]] = {}

    def before(m, d, drivers):
        if not accent_geoms:
            for g in range(m.ngeom):
                nm = m.geom(g).name
                if nm.startswith("r") and nm.endswith("_accent"):
                    accent_geoms.setdefault(int(nm[1 : nm.index("_")]), []).append(g)
        prog = [dr.progress(d) for dr in drivers]
        for k, p in enumerate(prog):
            if p >= finish and k not in state["finish"]:
                state["finish"][k] = d.time
        done = sorted(state["finish"], key=state["finish"].get)
        rest = sorted((k for k in range(n) if k not in state["finish"]), key=lambda k: -prog[k])
        state["order"] = done + rest
        state["leader"] = state["order"][0]
        if colors_live and look is None:
            for k, gs in accent_geoms.items():
                c = theme.ACCENT if k == state["leader"] else theme.FG
                for g in gs:
                    m.geom_rgba[g] = theme.rgba01(c)

    def wide(d, drivers):
        # the pack's middle, held between the start and the finish line; racers run at the camera
        prog = sorted(dr.progress(d) for dr in drivers)
        x = min(max(prog[len(prog) // 2], 0.0), finish)
        state["x"] = x if state["x"] is None else 0.95 * state["x"] + 0.05 * x
        return render.free_camera((state["x"], 0.0, 0.3), 5.4, 196.0, -19.0)

    tile_cams = [films.follow_cam(nm, k) for k, nm in enumerate(names)]
    # simulate renders every camera at one size, so the wide shot and the tiles are two
    # passes over the same (deterministic) CPU rollout
    orders = []

    def record(d, i):
        orders.append((list(state["order"]), dict(state["finish"])))

    wide_frames, tracks = films.simulate(names, onnxs, seconds, size=wide_size,
                                         cams=[wide_cam or wide],
                                         colors=theme.FG, floor_extra=lines_xml(finish, n),
                                         before_frame=before, on_frame=record,
                                         label_px=label_px, look=look,
                                         overlay=leader_marker(state, text)
                                         if look is not None else None)  # fmt: skip
    if not tiles:
        return wide_frames[0], None, tracks, orders
    state.update(x=None, finish={})
    # metre labels live on the wide shot; in a small tile they pile up
    tile_frames, _ = films.simulate(names, onnxs, seconds, size=tile, cams=tile_cams,
                              colors=theme.FG, floor_extra=lines_xml(finish, n),
                              before_frame=before, labels=False, look=look)  # fmt: skip
    return wide_frames[0], tile_frames, tracks, orders


def racer_top(m, d, k: int) -> np.ndarray:
    """(x, y, z): racer k's centre of mass over the floor, at the height of its highest point
    (each geom's bounding box in the world)."""
    gs = [g for g in range(m.ngeom) if m.geom(g).name.startswith(f"r{k}_")]
    tops = []
    for g in gs:
        R = d.geom_xmat[g].reshape(3, 3)
        c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
        tops.append(d.geom_xpos[g, 2] + R[2] @ c + np.abs(R[2]) @ h)
    com = d.subtree_com[m.body(f"r{k}_base").id]
    return np.array([com[0], com[1], max(tops)])


def leader_marker(state: dict, px: int):
    """An overlay for films.simulate: a small ACCENT wedge pointing down at the leader (a 2D
    mark on the frame, nothing in the model), `px` wide, its tip just above the racer."""

    def draw(f, cam, m, d, drivers):
        k = state.get("leader", 0)
        p = films.project(cam, m.vis.global_.fovy, f.shape[:2],
                          [racer_top(m, d, k) + (0, 0, 0.12)])[0]  # fmt: skip
        if p is None:
            return f
        x, y = p
        img = Image.fromarray(f)
        w = max(8, px)
        ImageDraw.Draw(img).polygon([(x - w / 2, y - w * 0.8), (x + w / 2, y - w * 0.8), (x, y)],
                                    fill=theme.rgb(theme.ACCENT))  # fmt: skip
        return np.asarray(img)

    return draw


def compose_film(names, wide, tiles, tracks, orders, finish: float, film=(H, W),
                 free: bool = False):  # fmt: skip
    """The film's frames. `free` drops each wide and tile frame from its list once used, so a
    1080p film never holds the raw passes and the composed frames at once."""
    tile, _, text = layout(*film)
    w = film[1]
    titles = [objects.RACERS[nm][0].title for nm in names]
    out = []
    for i, f in enumerate(wide):
        order, fin = orders[i]
        t = tracks[0].t[i]
        f = compose.label(f, "DESK DERBY", "tl", caps=True, color=theme.FG, size=text)
        f = compose.label(f, f"t {t:5.1f} s", "tr", mono=True, color=theme.FG, size=text)
        f = compose.label(f, f"finish {finish:.1f} m", "bl", caps=True, color=theme.MUTED,
                          size=text)  # fmt: skip
        cells = []
        for k in range(len(names)):
            c = tiles[k][i]
            if k in fin:
                place = sorted(fin, key=fin.get).index(k)
                txt = f"{ORD[place]}  {fin[k]:.1f} s"
            else:
                txt = f"{tracks[k].dist[i]:+.2f} m"
            c = compose.label(c, txt, "bl", mono=True, size=text,
                              color=theme.ACCENT if k == order[0] else theme.FG)  # fmt: skip
            cells.append([c])
        row = compose.grid(cells, cols=len(names), labels=titles, highlight=order[0],
                           label_size=text)[0]  # fmt: skip
        row = compose.letterbox(row, (tile[0], w))
        frame = np.vstack([f, compose.solid((1, w), theme.LINE), row])
        out.append(frame)
        if free:
            wide[i] = None
            for k in range(len(names)):
                tiles[k][i] = None
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--finish", type=float, required=True)
    p.add_argument("--seconds", type=float, default=40.0)
    p.add_argument("--kind", default="full")
    p.add_argument("--onnx", nargs="*", help="override: one ONNX per racer in ORDER")
    p.add_argument("--out", default="review_clips/4-race/race.mp4")
    p.add_argument("--look", choices=world.LOOKS, help="film the racers with detail parts and "
                   "materials (default: the original flat look)")  # fmt: skip
    a = p.parse_args()
    names = list(objects.ORDER)
    onnxs = (
        [HERE / o for o in a.onnx]
        if a.onnx
        else [race_onnx(nm) if a.kind == "full" else best_onnx(nm, a.kind) for nm in names]
    )
    wide, tiles, tracks, orders = race(names, onnxs, a.finish, a.seconds, look=a.look)
    film = compose_film(names, wide, tiles, tracks, orders, a.finish, free=True)
    del wide, tiles
    out = HERE / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    video.write_mp4(out, iter(film), fps=films.FPS, crf=23)  # streamed: no 1080p stack
    order, fin = orders[-1]
    result = {
        "finish_m": a.finish, "seconds": a.seconds,
        "checkpoints": {nm: str(o.relative_to(HERE)) for nm, o in zip(names, onnxs, strict=True)},
        "places": [{"racer": names[k], "time_s": fin.get(k),
                    "dist_end_m": tracks[k].dist[-1]} for k in order],
    }  # fmt: skip
    rp = DATA / "race" / (Path(a.out).stem + ".json")
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(result, indent=1) + "\n")
    for k, r in enumerate(result["places"]):
        t = f"{r['time_s']:.2f} s" if r["time_s"] is not None else "DNF"
        print(f"{k + 1}. {r['racer']:15s} {t:>8s}  ({r['dist_end_m']:+.2f} m)")
    print(out)


if __name__ == "__main__":
    main()
