"""The gap scene for 01's CPU Microduck sim: two platforms and a pit, from gap_geometry.py.

`build(width, d)` returns a `GapScene` whose `model` goes straight into
`ducks.microduck.MicroduckSim(cfg, model=scene.model)`. Nothing in 01 is edited: the model is
01's own `scene_spec("groundcontact")` (scene.xml: the groundcontact robot, no backlash, as
mode "reference" loads it; `backlash=True` takes scene_backlash.xml, the +/-1 deg hinges the
gap task trains with, for Config(backlash=True)) plus two box geoms, then 01's `bam_convert`
and compile, exactly the steps `ducks.microduck.load_model` takes.

Geometry (world frame, metres; the duck stands at the origin facing +x, as MicroduckSim's init
places it):

    take-off box   x in [edge_x - takeoff_len, edge_x]     top z = 0
    pit            x in (edge_x, edge_x + width)          floor z = -GAP_DEPTH
    landing box    x in [edge_x + width, + PLATFORM_LEN]  top z = 0
    both boxes y in +/- PLATFORM_WIDTH / 2, GAP_DEPTH tall

The vendor's `floor` plane is kept (MicroduckSim looks it up by name) and lowered to
z = -GAP_DEPTH, so it is the pit floor and the ground around the tile. `sim.feet_contacts()`
therefore reports only pit-floor contacts; `platform_contacts()` here covers the boxes.

`d` is gap_geometry's: the distance from the front of the feet (the toe, the most forward
vertex of the two sole meshes) to the take-off edge. `edge_x = toe_x(home pose) + d`, so a
fresh MicroduckSim starts at exactly that distance. `true_d(scene, data)` is the one function
that measures it at any later time (the trial and the tests use it).

For an approach walk the take-off box is longer than gap_geometry's PLATFORM_LEN: pass
`takeoff_len` (default: long enough to hold the duck plus 0.25 m behind its base).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import common  # noqa: F401  (headless GL setup; import before mujoco)
from common import scene as kit_scene
from common import theme

import mujoco
import numpy as np
from ducks import microduck as md
from gap_geometry import GAP_DEPTH, PLATFORM_LEN, PLATFORM_WIDTH

TAKEOFF_GEOM, LANDING_GEOM = "gap_takeoff", "gap_landing"
WORLD_GROUP = 0  # the scene geoms' group; the robot's geoms are in groups 2 and 3
BACK_MARGIN = 0.25  # take-off box length behind the base, by default (m)


@dataclass
class GapScene:
    width: float
    d: float  # spawn toe-to-edge distance (m)
    edge_x: float  # world x of the take-off edge
    far_x: float  # world x of the landing platform's near edge
    takeoff_len: float
    model: mujoco.MjModel
    takeoff_geom: int
    landing_geom: int
    floor_geom: int
    sole_verts: list[np.ndarray]  # per foot geom (left, right): sole vertices, geom frame
    foot_geoms: list[int]


# --- the feet ----------------------------------------------------------------------------------
def sole_vertices(model: mujoco.MjModel, data: mujoco.MjData, foot_geoms) -> list[np.ndarray]:
    """Each foot collision mesh's convex-hull vertices within 3 mm of its lowest point, in the
    geom frame (ceiling.make_bench's sole model): the points that touch a flat floor."""
    out = []
    for g in foot_geoms:
        mid = model.geom_dataid[g]
        a, n = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
        v = model.mesh_vert[a : a + n].astype(float)
        ga = model.mesh_graphadr[mid]
        if ga >= 0:  # the hull MuJoCo collides with
            nv = model.mesh_graph[ga]
            v = v[model.mesh_graph[ga + 2 + nv : ga + 2 + 2 * nv]]
        zw = data.geom_xmat[g].reshape(3, 3)[2] @ v.T
        out.append(v[zw <= zw.min() + 0.003].copy())
    return out


def sole_world(data: mujoco.MjData, foot_geoms, sole_verts) -> list[np.ndarray]:
    """The sole vertices in the world frame, per foot."""
    return [data.geom_xpos[g] + v @ data.geom_xmat[g].reshape(3, 3).T
            for g, v in zip(foot_geoms, sole_verts, strict=True)]  # fmt: skip


def toe_x_of(data: mujoco.MjData, foot_geoms, sole_verts) -> float:
    """World x of the front of the feet: the most forward sole vertex of either foot."""
    return float(max(p[:, 0].max() for p in sole_world(data, foot_geoms, sole_verts)))


@functools.lru_cache(maxsize=1)
def _home_toe() -> tuple[float, tuple[np.ndarray, ...]]:
    """Toe x and sole vertices with the duck as MicroduckSim's init places it: base at
    (0, 0, TRUNK_Z0), identity orientation, HOME joints. Robot kinematics only (no BAM)."""
    model = md.load_model(bam=False)
    data = mujoco.MjData(model)
    fj = model.joint("trunk_base_freejoint")
    q = data.qpos
    q[fj.qposadr[0] : fj.qposadr[0] + 7] = 0, 0, md.TRUNK_Z0, 1, 0, 0, 0
    trnid = model.actuator_trnid[:, 0]
    for i, j in enumerate(trnid):
        q[model.jnt_qposadr[j]] = md.HOME[i]
    mujoco.mj_kinematics(model, data)
    feet = [model.geom(n).id for n in md.FOOT_GEOMS]
    verts = sole_vertices(model, data, feet)
    return toe_x_of(data, feet, verts), tuple(verts)


def true_d(scene: GapScene, data: mujoco.MjData) -> float:
    """Ground truth: take-off edge x minus the toe's world x (m). Negative = toes past it."""
    return scene.edge_x - toe_x_of(data, scene.foot_geoms, scene.sole_verts)


# --- the scene ---------------------------------------------------------------------------------
def gap_spec(
    width: float,
    edge_x: float,
    takeoff_len: float,
    themed: bool = False,
    backlash: bool = False,
    *,
    landing_len: float = PLATFORM_LEN,
    platform_width: float = PLATFORM_WIDTH,
):
    """01's groundcontact scene spec with the floor lowered into a pit and the two boxes.
    `landing_len` and `platform_width` default to gap_geometry's (03's bigger leap tile sets
    both)."""
    spec = md.scene_spec("groundcontact", backlash=backlash)
    if themed:
        md._theme(spec)  # 01's colour-only edits (floor, sky, light)
    floor = next(g for g in spec.worldbody.geoms if g.name == "floor")
    floor.pos = [0.0, 0.0, -GAP_DEPTH]
    hz = GAP_DEPTH / 2
    hy = platform_width / 2
    rgba = theme.rgba01(theme.MUTED) if themed else [0.55, 0.55, 0.6, 1.0]
    for name, x0, length in (
        (TAKEOFF_GEOM, edge_x - takeoff_len, takeoff_len),
        (LANDING_GEOM, edge_x + width, landing_len),
    ):
        spec.worldbody.add_geom(
            name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=[length / 2, hy, hz],
            pos=[x0 + length / 2, 0.0, -hz], rgba=rgba, group=WORLD_GROUP,
        )  # fmt: skip
    return spec


def build(
    width: float,
    d: float,
    *,
    takeoff_len: float | None = None,
    themed: bool = False,
    vin: float = 7.4,
    backlash: bool = False,
    landing_len: float = PLATFORM_LEN,
    platform_width: float = PLATFORM_WIDTH,
) -> GapScene:
    """The gap scene with the duck's toe `d` behind the take-off edge (BAM, 5 ms steps)."""
    toe0, verts = _home_toe()
    edge_x = toe0 + float(d)
    if takeoff_len is None:
        takeoff_len = max(PLATFORM_LEN, edge_x + BACK_MARGIN)
    spec = gap_spec(
        float(width), edge_x, float(takeoff_len), themed=themed, backlash=backlash,
        landing_len=float(landing_len), platform_width=float(platform_width),
    )  # fmt: skip
    md.bam_convert(spec, vin)
    model = spec.compile()
    model.opt.timestep = md.SIM_DT
    if themed:
        kit_scene.apply_to_model(model)
    return GapScene(
        width=float(width), d=float(d), edge_x=edge_x, far_x=edge_x + float(width),
        takeoff_len=float(takeoff_len), model=model,
        takeoff_geom=model.geom(TAKEOFF_GEOM).id, landing_geom=model.geom(LANDING_GEOM).id,
        floor_geom=model.geom("floor").id, sole_verts=list(verts),
        foot_geoms=[model.geom(n).id for n in md.FOOT_GEOMS],
    )  # fmt: skip


def platform_contacts(scene: GapScene, data: mujoco.MjData) -> dict[str, int]:
    """Robot geoms touching each scene geom this step: {"takeoff", "landing", "pit"}."""
    out = {"takeoff": 0, "landing": 0, "pit": 0}
    which = {scene.takeoff_geom: "takeoff", scene.landing_geom: "landing",
             scene.floor_geom: "pit"}  # fmt: skip
    for i in range(data.ncon):
        g1, g2 = data.contact[i].geom1, data.contact[i].geom2
        for a, b in ((g1, g2), (g2, g1)):
            if a in which and b not in which:
                out[which[a]] += 1
    return out


def make_sim(scene: GapScene, cfg: md.Config | None = None) -> md.MicroduckSim:
    """MicroduckSim on the gap scene (Config.scene must stay "default")."""
    cfg = cfg or md.Config()
    if cfg.scene != "default" or cfg.get("collisions") != "groundcontact":
        raise ValueError("the gap scene is built on the groundcontact robot")
    has_bl = any(scene.model.joint(j).name.endswith("_backlash") for j in range(scene.model.njnt))
    if bool(cfg.get("backlash")) != has_bl:
        raise ValueError(f"Config backlash={cfg.get('backlash')} but the scene has {has_bl}")
    return md.MicroduckSim(cfg, model=scene.model)
