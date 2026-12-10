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

from .paths import MJCF

LANE_W = 1.6  # m between lane centres (the chair is 0.7 m across, the cabinet 0.47 m)


def meta(name: str) -> dict:
    return json.loads((MJCF / f"{name}.json").read_text())


def racer_spec(name: str) -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MJCF / f"{name}.xml"))


def lane_y(k: int, n: int) -> float:
    return (k - (n - 1) / 2) * LANE_W


def build(names, *, lanes: bool = True, yaws=None, positions=None,
          floor_extra: str = "") -> mujoco.MjModel:  # fmt: skip
    """A themed world with each racer attached under a frame at its spawn pose. Prefix
    `r{k}_` per racer. `positions[k]` = (x, y) overrides the lane layout."""
    world = mujoco.MjSpec.from_string(scene.themed(floor_extra, model_name="desk_derby"))
    world.option.timestep = 0.002
    world.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    world.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    n = len(names)
    for k, name in enumerate(names):
        m = meta(name)
        x, y = positions[k] if positions is not None else (0.0, lane_y(k, n) if lanes else 0.0)
        euler = np.array(m["spawn_euler"], dtype=float)
        if yaws is not None:
            euler[2] += yaws[k]
        frame = world.worldbody.add_frame(pos=[x, y, m["spawn_z"] + 0.002],
                                          euler=np.deg2rad(euler).tolist())  # fmt: skip
        child = racer_spec(name)
        if n > 1:
            for g in child.geoms:
                if g.contype or g.conaffinity:
                    g.contype, g.conaffinity = 1 << (k + 1), 1 | (1 << (k + 1))
        frame.attach_body(child.body("base"), f"r{k}_", "")
    model = world.compile()
    return model


def paint(model: mujoco.MjModel, colors: dict[int, str] | str = theme.ACCENT) -> None:
    """Every racer geom grey-blue by role: `*_accent` geoms in the racer's colour, the rest in
    MUTED. `colors` maps racer index -> theme colour (or one colour for all)."""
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
