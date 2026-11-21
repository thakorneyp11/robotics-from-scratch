"""The two-platform gap tile: geometry matches gap_geometry.py, width monotone in difficulty."""

import ast
from pathlib import Path

import mujoco
import numpy as np
import pytest
from mjlab.terrains.terrain_generator import TerrainGenerator, TerrainGeneratorCfg
from rfs_duck_tasks.tasks import gap_terrain as gt

GEOMETRY_FILE = Path(__file__).resolve().parents[2] / "gap_geometry.py"


def build(difficulty, **kw):
    spec = mujoco.MjSpec()
    spec.worldbody.add_body(name="terrain")
    cfg = gt.TwoPlatformGapTerrainCfg(**kw)
    out = cfg.function(difficulty, spec, np.random.default_rng(0))
    return out, spec.compile()


def boxes(model):
    """[(x0, x1, z_top, z_bottom, y_half)] of every terrain geom, sorted by z_top then x0."""
    out = []
    for g in range(model.ngeom):
        assert model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
        (cx, _cy, cz), (hx, hy, hz) = model.geom_pos[g], model.geom_size[g]
        out.append((cx - hx, cx + hx, cz + hz, cz - hz, hy))
    return sorted(out, key=lambda b: (-round(b[2], 6), b[0]))


def test_geometry_file_is_stdlib_only():
    tree = ast.parse(GEOMETRY_FILE.read_text())
    mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)
            for a in n.names}  # fmt: skip
    mods |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert mods <= {"__future__"}, mods


def test_constants_agree_with_geometry_file():
    g = gt.geometry
    assert Path(g.__file__).resolve() == GEOMETRY_FILE
    assert (gt.GAP_DEPTH, gt.W_MIN, gt.W_MAX) == (0.30, 0.0, g.W_MAX)
    assert gt.PLATFORM_LEN == g.PLATFORM_LEN and gt.PLATFORM_WIDTH == g.PLATFORM_WIDTH
    assert gt.EDGE_X == g.EDGE_X and gt.D_RANGE == g.D_RANGE
    assert gt.TILE_SIZE == (2 * g.PLATFORM_LEN + g.W_MAX, g.PLATFORM_WIDTH)
    lo, hi = g.D_RANGE
    assert 0.0 < lo < hi < g.PLATFORM_LEN - g.EDGE_X


@pytest.mark.parametrize("difficulty", [0.0, 0.37, 1.0])
def test_geometry_matches_the_constants(difficulty):
    out, model = build(difficulty)
    w = gt.gap_width(difficulty)
    origin = out.origin
    (takeoff, landing), floor = boxes(model)[:2], boxes(model)[2]
    # tops: platforms at the origin height (world z = 0), pit floor GAP_DEPTH below
    assert origin[2] == 0.0
    assert takeoff[2] == pytest.approx(0.0) and landing[2] == pytest.approx(0.0)
    assert floor[2] == pytest.approx(-gt.GAP_DEPTH)
    # platforms are solid down to the pit floor
    assert takeoff[3] == pytest.approx(-gt.GAP_DEPTH) and landing[3] == pytest.approx(-gt.GAP_DEPTH)
    # x relative to the env origin
    rel = lambda b: (b[0] - origin[0], b[1] - origin[0])  # noqa: E731
    assert rel(takeoff) == pytest.approx((gt.EDGE_X - gt.PLATFORM_LEN, gt.EDGE_X))
    assert rel(landing) == pytest.approx((gt.EDGE_X + w, gt.EDGE_X + gt.PLATFORM_LEN + gt.W_MAX))
    assert landing[1] - landing[0] >= gt.PLATFORM_LEN - 1e-9
    assert (floor[0], floor[1]) == pytest.approx((0.0, gt.TILE_SIZE[0]))
    for b in (takeoff, landing, floor):
        assert 2 * b[4] == pytest.approx(gt.PLATFORM_WIDTH)
    # the far edge goes out through the flat patch
    (far,) = out.flat_patches[gt.FAR_EDGE_PATCH]
    assert far[0] - origin[0] == pytest.approx(gt.EDGE_X + w)
    assert far[0] == pytest.approx(landing[0])


def test_width_is_monotone_in_difficulty():
    cfg = gt.TwoPlatformGapTerrainCfg()
    ds = np.linspace(0.0, 1.0, 21)
    ws = [cfg.width(d) for d in ds]
    assert ws[0] == gt.W_MIN and ws[-1] == pytest.approx(gt.W_MAX)
    assert all(b > a for a, b in zip(ws, ws[1:], strict=False))
    measured = []
    for d in ds[::5]:
        out, model = build(d)
        measured.append(boxes(model)[1][0] - out.origin[0] - gt.EDGE_X)
    assert all(b > a for a, b in zip(measured, measured[1:], strict=False))


def test_fixed_widths_snap_rows():
    widths = (0.0, 0.05, 0.12, 0.3)
    gen = TerrainGenerator(TerrainGeneratorCfg(
        size=gt.TILE_SIZE, curriculum=True, num_rows=len(widths), num_cols=1, seed=3,
        sub_terrains={"gap": gt.TwoPlatformGapTerrainCfg(fixed_widths=widths)}))  # fmt: skip
    spec = mujoco.MjSpec()
    gen.compile(spec)
    far = gen.flat_patches[gt.FAR_EDGE_PATCH][:, 0, 0, 0]
    near = gen.terrain_origins[:, 0, 0] + gt.EDGE_X
    assert far - near == pytest.approx(np.array(widths))
