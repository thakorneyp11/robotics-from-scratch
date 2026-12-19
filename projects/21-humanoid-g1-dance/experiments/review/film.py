"""Recorded runs and how they are drawn: the kit's robot and floor tiles in the repo's scene."""

import xml.etree.ElementTree as ET
from pathlib import Path

import common  # noqa: F401  (headless GL; import before mujoco)
from common import render, scene

import mujoco
import numpy as np

from ..core.paths import DATA

RUNS = DATA / "runs"
KIT_FPS = 40


def build_model(asset: Path, kit_scene: mujoco.MjModel) -> mujoco.MjModel:
    """The kit's robot (assets/unitree, BSD-3) on the repo's floor, with the floor tiles of the
    world the run happened in."""
    robot, stage = ET.parse(asset).getroot(), ET.fromstring(scene.themed(""))
    folder = asset.parent / robot.find("compiler").get("meshdir", "meshes")
    stage.insert(0, ET.Element("compiler", {"angle": "radian"}))
    for mesh in robot.findall("asset/mesh"):
        mesh.set("file", str((folder / mesh.get("file")).resolve()))
        stage.find("asset").append(mesh)
    world = stage.find("worldbody")
    for i in range(kit_scene.ngeom):
        if kit_scene.geom(i).name.startswith("patch_"):
            at, size = kit_scene.geom_pos[i], kit_scene.geom_size[i]
            world.append(
                ET.Element(
                    "geom",
                    type="box",
                    material="panel",
                    pos=" ".join(map(str, at)),
                    size=" ".join(map(str, size)),
                )
            )
    for body in robot.findall("worldbody/body"):
        world.append(body)
    model = mujoco.MjModel.from_xml_string(ET.tostring(stage, encoding="unicode"))
    scene.apply_to_model(model)
    return model


def draw(model, states: np.ndarray, size: tuple[int, int], camera, fps: int, slow: float = 1.0):
    """Frames of a recorded run. States are 40 a second; the pose between two is blended."""
    data = mujoco.MjData(model)
    moments = np.arange(0, len(states) - 1, KIT_FPS / fps / slow)
    frames = []
    with render.Renderer(model, size=size, camera=camera) as view:
        for t in moments:
            a, part = states[int(t)], t - int(t)
            step = np.zeros(model.nv)
            mujoco.mj_differentiatePos(
                model, step, 1.0, a[: model.nq], states[int(t) + 1][: model.nq]
            )
            data.qpos[:] = a[: model.nq]
            mujoco.mj_integratePos(model, data.qpos, step, part)
            mujoco.mj_forward(model, data)
            frames.append(view.render(data))
    return moments, frames
