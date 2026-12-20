"""Is there one stance for hard shoves and soft ground? Holds the leveller's stance still at several
heights and widths, with no feedback at all, and counts who survives on the pick worlds.

    uv run --no-sync python -m experiments.review.stances

Writes results/stances.json. ``clearance_mm``: the lowest part that is not a wheel, standing on
firm flat ground.
"""

import json
import multiprocessing as mp

import mujoco

from ..bench import score, world
from ..control.leveller import Leveller
from ..core.paths import RESULTS

HEIGHTS, WIDTHS, WORLDS = (0.079, 0.085, 0.092, 0.100), (0.026, 0.040, 0.055), 40
TUNED = json.loads((RESULTS / "leveller.json").read_text())["numbers"]


def stance(height: float, width: float) -> Leveller:
    return Leveller({**TUNED, "height": height, "width": width}, feedback=False)


def clearance(pose) -> float:
    a = score.arena(False)
    a.become(world.World())
    a.stand(pose)
    for _ in range(1000):
        mujoco.mj_step(a.model, a.data)
    m, d, low = a.model, a.data, 1.0
    for g in range(m.ngeom):
        k = m.geom_dataid[g]
        if k < 0 or not m.geom_contype[g] or g in a.wheels:
            continue
        v = m.mesh_vert[m.mesh_vertadr[k] : m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        low = min(low, (v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2].min())
    return round(1000 * float(low), 1)


def survived(job) -> bool:
    height, width, cell, n = job
    w = world.draw("shove", cell, n, "pick") if cell != "soft" else (
        world.changed("soft ground", n, "pick"))  # fmt: skip
    return score.arena(w.on_board).run(stance(height, width), w).survived


def main() -> None:
    rows = []
    cells = {"1.3 N·s": 3, "1.6 N·s": 4, "1.9 N·s": 5, "soft ground": "soft"}
    with mp.get_context("spawn").Pool(score.WORKERS) as pool:
        for width in WIDTHS:
            for height in HEIGHTS:
                jobs = [(height, width, c, n) for c in cells.values() for n in range(WORLDS)]
                ok = pool.map(survived, jobs, chunksize=8)
                rows.append({
                    "height": height, "width": width,
                    "clearance_mm": clearance(stance(height, width).pose),
                    **{k: sum(ok[i * WORLDS : (i + 1) * WORLDS]) for i, k in enumerate(cells)},
                })  # fmt: skip
                print(rows[-1], flush=True)
    text = ",\n".join("  " + json.dumps(r, ensure_ascii=False) for r in rows)
    (RESULTS / "stances.json").write_text(f'{{"worlds": {WORLDS}, "stances": [\n{text}\n]}}\n')


if __name__ == "__main__":
    main()
