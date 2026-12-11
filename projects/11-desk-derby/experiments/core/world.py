"""CPU MuJoCo worlds built from the racers' MJCF (assets/mjcf/): one racer for drop tests and
films, or five in lanes for the race. Needs the workspace venv (common for the theme).

Lanes: racer k sits at y = lane_y(k), facing +x. Lane filtering gives racer k contype 2^(k+1)
and conaffinity 1 | 2^(k+1): it touches the floor (contype 1) and itself, never another racer.
"""

from __future__ import annotations

import json

import common  # noqa: F401  (headless GL; import before mujoco)
from common import scene, theme

import mujoco
import numpy as np

from . import objects
from .paths import MJCF

LANE_W = 1.6  # m between lane centres (the chair is 0.7 m across, the cabinet 0.47 m)
# The series floor (BG with FLOOR_LINE hairlines) hides motion on a dark sky: here the floor is
# a lifted LINE grey with MUTED grid lines, and every metre along the track gets an FG line across
# the lanes (films label them), lane edges an FG line along x.
FLOOR_FILL, FLOOR_GRID, MARK = theme.LINE, theme.MUTED, theme.FG
MARK_TO = 12  # metre lines from 1 to MARK_TO m
LOOK_MARK = theme.MUTED  # metre, lane and finish lines in a film with a look (brighter lights)


# Looks (films only; world.build(..., look=None) keeps the flat original for evals and tests):
#   "detail"    the detail parts (objects.DETAILS), key/fill/rim lights, a little specular on
#               metal, every material a theme grey so the parts read apart
#   "material"  the same in theme.OBJECT_MATERIALS (cardboard, aluminium, steel...): the
#               palette's one exception, for the objects only
GREYS = {
    "cardboard": theme.MUTED, "cardboard_edge": theme.DIM,
    "tape": theme.mix(theme.MUTED, theme.FG, 0.4), "paper": theme.FG,
    "aluminium": theme.mix(theme.FG, theme.MUTED, 0.45), "aluminium_dark": theme.DIM,
    "screen": theme.BG, "plastic": theme.mix(theme.DIM, theme.LINE, 0.3),
    "fabric": theme.mix(theme.MUTED, theme.DIM, 0.6), "chrome": theme.FG, "steel": theme.MUTED,
    "steel_dark": theme.DIM, "red": theme.mix(theme.MUTED, theme.FG, 0.25),
}  # fmt: skip
# (specular, shininess): metal and glass shine a little, cardboard and fabric not at all
SHINE = {"chrome": (0.8, 0.85), "aluminium": (0.5, 0.6), "aluminium_dark": (0.35, 0.5),
         "steel": (0.4, 0.5), "steel_dark": (0.3, 0.4), "screen": (0.6, 0.9), "red": (0.3, 0.5),
         "plastic": (0.25, 0.4), "tape": (0.35, 0.6)}  # fmt: skip
MATTE = (0.03, 0.1)
# (name, direction, diffuse, specular, casts the shadow): key from above the camera's left,
# fill from the other side, rim from behind the racers (the wide shot looks back down the lanes)
# Only the key has a specular part: a rim light from behind the racers would glare off the floor
# straight into the wide shot.
KEY_FILL_RIM = (("key", (-0.5, 0.55, -0.9), 0.75, 0.3, True),
                ("fill", (-0.5, -0.9, -0.55), 0.3, 0.0, False),
                ("rim", (0.9, 0.25, -0.45), 0.5, 0.0, False))  # fmt: skip
HEADLIGHT = (0.18, 0.2)  # ambient, diffuse
LIGHT_DIST = 12.0  # m from the lights' aim point (aim_lights) back along their direction
CONE = 2.0  # each spot's cone reaches CONE x the aim radius ...
EDGE = 0.015  # ... where its falloff (cos^exponent) is down to EDGE: no visible cone edge
LOOKS = ("detail", "material")


def look_colour(look: str, material: str) -> str:
    return (GREYS if look == "detail" else theme.OBJECT_MATERIALS)[material]


def _add_details(child: mujoco.MjSpec, name: str) -> None:
    """The racer's visual-only parts: no contact, no mass (contype, conaffinity, mass 0)."""
    for body, part, typ, size, where, _ in objects.DETAILS[name]:
        g = child.body(body).add_geom(name=part, contype=0, conaffinity=0, mass=0.0)
        if typ == "capsule":
            g.type, g.size, g.fromto = mujoco.mjtGeom.mjGEOM_CAPSULE, [size[0], 0, 0], list(where)
        else:
            g.type, g.size, g.pos = mujoco.mjtGeom.mjGEOM_BOX, list(size), list(where)


def _light_looks(world: mujoco.MjSpec, look: str) -> None:
    """Key (the only shadow), fill and rim: spot lights that aim_lights points at what each
    camera looks at, so the pool of light (and the shadow map) follows the action and fades
    before the horizon; a dim headlight; one material per object material."""
    spot = mujoco.mjtLightType.mjLIGHT_SPOT
    for name, d, diffuse, spec, shadow in KEY_FILL_RIM:
        world.worldbody.add_light(name=name, type=spot, dir=list(d), exponent=6.0,
                                  pos=(-LIGHT_DIST * np.array(d) / np.linalg.norm(d)).tolist(),
                                  cutoff=45.0,
                                  diffuse=[diffuse] * 3, specular=[spec] * 3,
                                  castshadow=shadow)  # fmt: skip
    world.visual.headlight.ambient = [HEADLIGHT[0]] * 3
    world.visual.headlight.diffuse = [HEADLIGHT[1]] * 3
    world.visual.headlight.specular = [0.0] * 3
    world.visual.quality.offsamples = 16
    # the floor and the course lines stay matte (MuJoCo's default specular is 0.5)
    for m in world.materials:
        if m.name == "floor":
            m.specular, m.shininess = 0.05, 0.1
    world.add_material(name="matte_line", specular=0.0, shininess=0.0, reflectance=0.0)
    for g in world.geoms:
        if g.name.startswith(("mark_", "edge_", "start_line", "finish_line")):
            g.material = "matte_line"
        # under the film lights an FG line would burn white: metre, lane and finish lines in MUTED
        if g.name.startswith(("mark_", "edge_", "finish_line")):
            g.rgba = list(theme.rgba01(LOOK_MARK))
    for mat in GREYS:
        spec, shin = SHINE.get(mat, MATTE)
        world.add_material(name=f"obj_{mat}", rgba=list(theme.rgba01(look_colour(look, mat))),
                           specular=spec, shininess=shin, reflectance=0.0)  # fmt: skip


def aim_lights(model: mujoco.MjModel, data: mujoco.MjData, lookat, radius: float) -> None:
    """Aim the look's spot lights at what a camera looks at, lighting about `radius` m each way
    and fading smoothly to nothing at the cone's edge (CONE, EDGE): the light and its shadow
    map follow the camera (one map over the whole 12 m course is too coarse for a 4 mm drawer
    label, and an evenly lit floor ends in a hard horizon). Render-only fields (light_pos,
    light_cutoff, light_exponent, data.light_xpos); the next mj_step rewrites light_xpos from
    light_pos the same way."""
    for i in range(model.nlight):
        model.light_pos[i] = np.asarray(lookat, float) - LIGHT_DIST * model.light_dir[i]
        data.light_xpos[i] = model.light_pos[i]
        cut = np.arctan(CONE * radius / LIGHT_DIST)
        model.light_cutoff[i] = np.degrees(cut)
        model.light_exponent[i] = np.log(EDGE) / np.log(np.cos(cut))


def visible_floor(spec: mujoco.MjSpec) -> None:
    def rgb(c):
        return list(theme.rgba01(c)[:3])

    for t in spec.textures:
        if t.name == "grid":
            t.rgb1, t.rgb2, t.markrgb = rgb(FLOOR_FILL), rgb(FLOOR_FILL), rgb(FLOOR_GRID)
            t.width = t.height = 96  # a 1-texel edge is then ~1/48 of a cell: lines survive mipmaps


def lane_edges(n: int) -> list[float]:
    return [(k - n / 2) * LANE_W for k in range(n + 1)]


def markers_xml(n: int) -> str:
    """Metre lines across the lanes and lane-edge lines along them, flat on the floor and
    without contact."""
    rgba = " ".join(f"{v:.4f}" for v in theme.rgba01(MARK))
    half = n * LANE_W / 2
    g = f'type="box" contype="0" conaffinity="0" rgba="{rgba}"'
    out = [f'<geom name="mark_{m}m" pos="{m} 0 0.0004" size="0.006 {half} 0.0003" {g}/>'
           for m in range(1, MARK_TO + 1)]  # fmt: skip
    mid = (MARK_TO - 1) / 2
    out += [f'<geom name="edge_{i}" pos="{mid} {y} 0.0004" size="{mid + 1} 0.004 0.0003" {g}/>'
            for i, y in enumerate(lane_edges(n))]  # fmt: skip
    return "\n".join(out)


def meta(name: str) -> dict:
    return json.loads((MJCF / f"{name}.json").read_text())


def racer_spec(name: str) -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MJCF / f"{name}.xml"))


def lane_y(k: int, n: int) -> float:
    return (k - (n - 1) / 2) * LANE_W


def build(names, *, lanes: bool = True, yaws=None, positions=None,
          floor_extra: str = "", markers: bool = True,
          look: str | None = None) -> mujoco.MjModel:  # fmt: skip
    """A themed world with each racer attached under a frame at its spawn pose. Prefix
    `r{k}_` per racer. `positions[k]` = (x, y) overrides the lane layout. `look` (LOOKS) adds
    the visual-only detail parts and the film lighting; paint(..., look=) colours them."""
    n = len(names)
    marks = markers_xml(n if lanes else 1) if markers else ""
    world = mujoco.MjSpec.from_string(scene.themed(marks + floor_extra, model_name="desk_derby",
                                                   light=look is None))  # fmt: skip
    visible_floor(world)
    if look is not None:
        _light_looks(world, look)
    world.option.timestep = 0.002
    world.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    world.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    for k, name in enumerate(names):
        m = meta(name)
        x, y = positions[k] if positions is not None else (0.0, lane_y(k, n) if lanes else 0.0)
        euler = np.array(m["spawn_euler"], dtype=float)
        if yaws is not None:
            euler[2] += yaws[k]
        frame = world.worldbody.add_frame(pos=[x, y, m["spawn_z"] + 0.002],
                                          euler=np.deg2rad(euler).tolist())  # fmt: skip
        child = racer_spec(name)
        if look is not None:
            _add_details(child, name)
        if n > 1:
            for g in child.geoms:
                if g.contype or g.conaffinity:
                    g.contype, g.conaffinity = 1 << (k + 1), 1 | (1 << (k + 1))
        frame.attach_body(child.body("base"), f"r{k}_", "")
    model = world.compile()
    return model


def paint(model: mujoco.MjModel, colors: dict[int, str] | str = theme.ACCENT, *,
          look: str | None = None, names=None) -> None:  # fmt: skip
    """Every racer geom grey-blue by role: `*_accent` geoms in the racer's colour, the rest in
    MUTED. `colors` maps racer index -> theme colour (or one colour for all). With a `look`
    (a model built with it), each geom instead gets its object material (objects.MATERIALS,
    objects.DETAILS) and `colors` is unused: `names` are the racers in build order."""
    if look is not None:
        for k, name in enumerate(names):
            mats = dict(objects.MATERIALS[name])
            mats.update({p[1]: p[5] for p in objects.DETAILS[name]})
            for part, mat in mats.items():
                g = model.geom(f"r{k}_{part}").id
                model.geom_matid[g] = model.material(f"obj_{mat}").id
                model.geom_rgba[g] = theme.rgba01(look_colour(look, mat))
        return
    for g in range(model.ngeom):
        name = model.geom(g).name
        if not name.startswith("r") or "_" not in name:
            continue
        k = int(name[1 : name.index("_")])
        c = colors if isinstance(colors, str) else colors.get(k, theme.FG)
        model.geom_rgba[g] = theme.rgba01(c if name.endswith("_accent") else theme.MUTED)
        model.geom_matid[g] = -1


def reset(model: mujoco.MjModel, data: mujoco.MjData, names) -> None:
    """Rest pose: each racer's joints at their spawn values, actuators targeting them."""
    mujoco.mj_resetData(model, data)
    for k, name in enumerate(names):
        for j in meta(name)["joints"]:
            jid = model.joint(f"r{k}_{j['name']}").id
            data.qpos[model.jnt_qposadr[jid]] = j["rest"]
            a = model.actuator(f"r{k}_{j['name']}").id
            data.ctrl[a] = j["rest"] if j["control"] == "position" else 0.0
    mujoco.mj_forward(model, data)


def root_ids(model: mujoco.MjModel, n: int) -> list[int]:
    return [model.body(f"r{k}_base").id for k in range(n)]


def up(data: mujoco.MjData, body: int) -> float:
    """Body z axis . world z (1 upright, -1 upside down)."""
    return float(data.xmat[body][8])
