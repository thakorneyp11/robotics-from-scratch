"""The leap tile (03 part 2), as an mjlab SubTerrainCfg: run-up, gap, landing, pit.

Constants live in projects/03-duck-sprint-jump/experiments/leap/leap_geometry.py (stdlib only,
shared with the CPU chain); this module loads that file by path. Tile-local layout (x along
the leap):

    run-up box    [0, EDGE_X]                    top z = 0, GAP_DEPTH thick
    gap           (EDGE_X, EDGE_X + w)
    landing box   [EDGE_X + w, TILE_SIZE[0]]     top z = 0 (fills the rest of the tile)
    pit floor     the whole tile, top z = -GAP_DEPTH

The env origin sits on the run-up, ORIGIN_BACK behind the take-off edge. Tiles abut along x
(mjlab's curriculum rows), so overrunning a landing box leads onto the next tile's run-up. The
far edge goes out through a flat patch (FAR_EDGE_PATCH), because mjlab draws a tile's
difficulty uniformly inside its curriculum row: the level alone does not give the width.
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
from mjlab.terrains.terrain_generator import (
    FlatPatchSamplingCfg,
    SubTerrainCfg,
    TerrainGeometry,
    TerrainOutput,
)

_GEOMETRY_FILE = Path(__file__).resolve().parents[2] / "experiments/leap/leap_geometry.py"
FAR_EDGE_PATCH = "leap_far_edge"


def _load_geometry():
    name = "leap_geometry"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _GEOMETRY_FILE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


geometry = _load_geometry()
TILE_SIZE = geometry.TILE_SIZE
RUNUP_COLOR = (0.55, 0.55, 0.55, 1.0)
LANDING_COLOR = (0.45, 0.55, 0.75, 1.0)
PIT_COLOR = (0.25, 0.25, 0.28, 1.0)
FLOOR_THICKNESS = 0.05


def _far_edge_patch() -> dict[str, FlatPatchSamplingCfg]:
    return {FAR_EDGE_PATCH: FlatPatchSamplingCfg(num_patches=1, patch_radius=0.01)}


@dataclass(kw_only=True)
class RunupGapTerrainCfg(SubTerrainCfg):
    """Run-up box, a gap of width W_MIN + difficulty (W_MAX - W_MIN), landing box, pit floor."""

    size: tuple[float, float] = TILE_SIZE
    w_min: float = geometry.W_MIN
    w_max: float = geometry.W_MAX
    fixed_widths: tuple[float, ...] | None = None
    """Eval: snap difficulty d to fixed_widths[floor(d * len)] (one row per width)."""
    flat_patch_sampling: dict[str, FlatPatchSamplingCfg] | None = field(
        default_factory=_far_edge_patch
    )

    def width(self, difficulty: float) -> float:
        d = float(np.clip(difficulty, 0.0, 1.0))
        if self.fixed_widths:
            k = min(int(d * len(self.fixed_widths)), len(self.fixed_widths) - 1)
            return float(self.fixed_widths[k])
        return self.w_min + d * (self.w_max - self.w_min)

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng) -> TerrainOutput:
        sx, sy = self.size
        w = self.width(difficulty)
        edge = geometry.EDGE_X
        assert 0.0 <= w and edge + w < sx - 0.1, (w, self.size)
        body = spec.body("terrain")
        far = edge + w
        y_mid, h = sy / 2.0, geometry.GAP_DEPTH

        def box(x0, x1, z_top, thick):
            return body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=((x1 - x0) / 2.0, sy / 2.0, thick / 2.0),
                pos=((x0 + x1) / 2.0, y_mid, z_top - thick / 2.0),
            )

        runup = box(0.0, edge, 0.0, h)
        landing = box(far, sx, 0.0, h)
        floor = box(0.0, sx, -h, FLOOR_THICKNESS)
        origin = np.array([edge - geometry.ORIGIN_BACK, y_mid, 0.0])
        return TerrainOutput(
            origin=origin,
            geometries=[
                TerrainGeometry(geom=runup, color=RUNUP_COLOR),
                TerrainGeometry(geom=landing, color=LANDING_COLOR),
                TerrainGeometry(geom=floor, color=PIT_COLOR),
            ],
            flat_patches={FAR_EDGE_PATCH: np.array([[far, y_mid, 0.0]])},
        )
