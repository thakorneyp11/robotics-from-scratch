"""Two-platform gap tile for the gap jump (phase 2c), as an mjlab SubTerrainCfg.

The geometry constants live in `projects/02-duck-jump/gap_geometry.py` (stdlib only, so CPU
perception code can import them without mjlab); this module loads that file by path and
re-exports its names. Layout (x along the jump, relative to the tile's env origin, which sits
on the take-off platform's top surface at world z = 0):

    take-off box  [EDGE_X - PLATFORM_LEN, EDGE_X], top z = 0, GAP_DEPTH thick
    gap           (EDGE_X, EDGE_X + w)
    landing box   [EDGE_X + w, EDGE_X + PLATFORM_LEN + W_MAX] (fills the tile), top z = 0
    pit floor     the whole tile, top z = -GAP_DEPTH

No box's size depends on w being > 0, so w = W_MIN = 0 (a seam) compiles. Each tile's far edge
goes out through the generator's flat-patch bookkeeping (patch FAR_EDGE_PATCH, one point at
(x_far, y_mid, 0)), because mjlab draws the difficulty uniformly inside a curriculum row: the
width is not a function of the level. `fixed_widths` (eval) snaps a row to an exact width.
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

_GEOMETRY_FILE = Path(__file__).resolve().parents[2] / "gap_geometry.py"


def _load_geometry():
    name = "gap_geometry"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _GEOMETRY_FILE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


geometry = _load_geometry()
GAP_DEPTH = geometry.GAP_DEPTH
W_MIN, W_MAX = geometry.W_MIN, geometry.W_MAX
PLATFORM_LEN, PLATFORM_WIDTH = geometry.PLATFORM_LEN, geometry.PLATFORM_WIDTH
EDGE_X, D_RANGE, TILE_SIZE = geometry.EDGE_X, geometry.D_RANGE, geometry.TILE_SIZE
TOE_X, HEEL_X = geometry.TOE_X, geometry.HEEL_X
FAR_EDGE_PATCH = geometry.FAR_EDGE_PATCH
gap_width = geometry.gap_width

FLOOR_THICKNESS = 0.05
TAKEOFF_COLOR = (0.55, 0.55, 0.55, 1.0)
LANDING_COLOR = (0.45, 0.55, 0.75, 1.0)
PIT_COLOR = (0.25, 0.25, 0.28, 1.0)


def _far_edge_patch() -> dict[str, FlatPatchSamplingCfg]:
    return {FAR_EDGE_PATCH: FlatPatchSamplingCfg(num_patches=1, patch_radius=0.01)}


@dataclass(kw_only=True)
class TwoPlatformGapTerrainCfg(SubTerrainCfg):
    """Take-off platform, a gap of width W_MIN + difficulty (W_MAX - W_MIN), landing platform
    at the same height, pit floor GAP_DEPTH below. `size` must be TILE_SIZE (the generator
    overwrites it with its own; TerrainGeneratorCfg.size = TILE_SIZE)."""

    size: tuple[float, float] = TILE_SIZE
    w_min: float = W_MIN
    w_max: float = W_MAX
    fixed_widths: tuple[float, ...] | None = None
    """Eval: snap difficulty d to fixed_widths[floor(d * len)]. With curriculum=True and
    num_rows = len(fixed_widths), row r gets exactly fixed_widths[r]."""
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
        assert 0.0 <= w <= sx - 2 * PLATFORM_LEN + 1e-9, (w, self.size)
        body = spec.body("terrain")
        edge = PLATFORM_LEN  # take-off edge, tile-local x
        far = edge + w
        y_mid, h = sy / 2.0, GAP_DEPTH

        def box(x0, x1, z_top, thick):
            return body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=((x1 - x0) / 2.0, sy / 2.0, thick / 2.0),
                pos=((x0 + x1) / 2.0, y_mid, z_top - thick / 2.0),
            )

        takeoff = box(0.0, edge, 0.0, h)
        landing = box(far, sx, 0.0, h)
        floor = box(0.0, sx, -h, FLOOR_THICKNESS)
        origin = np.array([edge - EDGE_X, y_mid, 0.0])
        return TerrainOutput(
            origin=origin,
            geometries=[
                TerrainGeometry(geom=takeoff, color=TAKEOFF_COLOR),
                TerrainGeometry(geom=landing, color=LANDING_COLOR),
                TerrainGeometry(geom=floor, color=PIT_COLOR),
            ],
            flat_patches={FAR_EDGE_PATCH: np.array([[far, y_mid, 0.0]])},
        )
