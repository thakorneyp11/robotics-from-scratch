"""Recorded runs and how they are drawn: the kit's robot and floor tiles in the repo's scene."""

import xml.etree.ElementTree as ET
from pathlib import Path

import common  # noqa: F401  (headless GL; import before mujoco)
from common import render, scene, theme

import mujoco
import numpy as np

from ..core.paths import DATA

RUNS = DATA / "runs"
KIT_FPS = 40


def build_model(asset: Path, tiles: np.ndarray, grip: float = 0.9) -> mujoco.MjModel:
    """The kit's robot (assets/unitree, BSD-3) on the repo's floor, with the raised floor tiles of
    the world the run happened in ([n, 6]: centre, half size). The less grip, the shinier."""
    robot, stage = ET.parse(asset).getroot(), ET.fromstring(scene.themed(""))
    folder = asset.parent / robot.find("compiler").get("meshdir", "meshes")
    stage.insert(0, ET.Element("compiler", {"angle": "radian"}))
    for mesh in robot.findall("asset/mesh"):
        mesh.set("file", str((folder / mesh.get("file")).resolve()))
        stage.find("asset").append(mesh)
    world = stage.find("worldbody")
    stone = " ".join(f"{v:.4f}" for v in theme.rgba01(theme.DIM))
    for tile in tiles:
        at, half = (" ".join(map(str, v)) for v in (tile[:3], tile[3:]))
        world.append(ET.Element("geom", type="box", rgba=stone, pos=at, size=half))
    for body in robot.findall("worldbody/body"):
        world.append(body)
    model = mujoco.MjModel.from_xml_string(ET.tostring(stage, encoding="unicode"))
    scene.apply_to_model(model)
    model.mat_reflectance[model.material("floor").id] += 0.9 * (0.9 - grip)
    return model


def light_from(model: mujoco.MjModel, camera: mujoco.MjvCamera) -> None:
    """Move the key light to the camera's front left, so robots facing different ways look alike."""
    angle = np.radians(camera.azimuth + 140)
    out = np.array([np.cos(angle), np.sin(angle), 0])
    light = model.light("key").id
    model.light_pos[light] = [*camera.lookat[:2], 3.5] + 2.1 * out
    model.light_dir[light] = (-0.57 * out - [0, 0, 1]) / np.hypot(0.57, 1)


def draw(
    model, states: np.ndarray, size: tuple[int, int], camera, fps: int, marks=None, follow=False
):
    """Frames of a recorded run. States are 40 a second; the pose between two is blended.
    `marks(scene, data, tick)` may add shapes to each frame; `follow` pans with the robot."""
    light_from(model, camera)
    data = mujoco.MjData(model)
    moments = np.arange(0, len(states) - 1, KIT_FPS / fps)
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
            if follow:
                camera.lookat[:2] = data.qpos[:2]
            view.update(data)
            if marks:
                marks(view.scene, data, t)
            frames.append(view.render())
    return moments, frames
