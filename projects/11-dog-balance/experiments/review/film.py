"""Attempts on film: one world, one controller, replayed from the poses the test recorded.

The physics never runs here. ``shoot`` runs the attempt in the test's own arena, then draws the
recorded poses in a themed copy of the same scene.
"""

import common  # noqa: F401  (before mujoco)
from common import compose, render, scene, theme

import mujoco
import numpy as np

from ..bench.arena import FLOOR_BELOW, SHOVE_S, Arena
from ..bench.score import contestant
from ..bench.world import SECONDS, World
from ..core import plant

FPS = 30
ARROW_S = 0.45  # s an arrow stays up, so a 0.1 s shove can be seen


def stage(on_board: bool, half: float = plant.BOARD_HALF) -> mujoco.MjModel:
    """The arena in the house colours, with the same joints in the same order."""
    world = mujoco.MjSpec.from_string(scene.themed("", model_name="dog_balance"))
    if on_board:
        world.geom("floor").pos = [0, 0, -FLOOR_BELOW]
        board = plant.board_spec(half)
        board.option.timestep = world.option.timestep
        board.geom("board").rgba = theme.rgba01(theme.mix(theme.PANEL, theme.MUTED, 0.35))
        frame = world.worldbody.add_frame(pos=[0, 0, -plant.BOARD_PIVOT])
        world.attach(board, frame=frame, prefix="board/")
    dog = plant.dog_spec()
    dog.option.timestep = world.option.timestep
    metal = theme.OBJECT_MATERIALS
    for geom in dog.geoms:
        arm = "arm" in geom.name or "hand" in geom.name
        shade = "plastic" if "wheel" in geom.name else "steel" if arm else "aluminium"
        geom.rgba = theme.rgba01(metal[shade])
    world.attach(dog, frame=world.worldbody.add_frame(), prefix="dog/")
    model = world.compile()
    scene.apply_to_model(model)
    return model


def camera(on_board: bool, distance: float | None = None) -> mujoco.MjvCamera:
    if on_board:
        return render.free_camera((0, 0, 0.02), distance or 1.05, 125, -17)
    return render.free_camera((0, 0, 0.08), distance or 1.0, 125, -17)


def arrow(r: render.Renderer, tip: np.ndarray, push: np.ndarray) -> None:
    """A shove, drawn as an arrow ending at the body."""
    s = r.scene
    size = float(np.linalg.norm(push))
    way = np.array([*push, 0.0]) / size
    tail = tip - way * (0.06 + 0.10 * size)
    geom = s.geoms[s.ngeom]
    rgba = np.array(theme.rgba01(theme.ACCENT), np.float32)
    mujoco.mjv_initGeom(
        geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9), rgba
    )
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, 0.012, tail, tip)
    s.ngeom += 1


def shoot(name: str, world: World, size, *, view=None, title: str | None = None,
          fps: int = FPS, after: float = 1.5) -> list[np.ndarray]:  # fmt: skip
    """``name``: a contestant of the scoreboard. After a fall it plays on for ``after`` seconds,
    or until the next shove, and then holds the last frame, so clips of one world stay in step."""
    run = Arena(world.on_board).run(contestant(name), world, record=1 / fps, after=after)
    stop = min([at for at, *_ in world.shoves if not run.survived and at > run.seconds],
               default=np.inf)  # fmt: skip
    model = stage(world.on_board)
    data = mujoco.MjData(model)
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 0
    base = model.body("dog/base").id
    total = round(SECONDS * fps)
    frames = []
    with render.Renderer(model, size, view or camera(world.on_board), opt) as r:
        for t, qpos, _ in run.poses:
            if t >= stop:
                break
            data.qpos[:] = qpos
            mujoco.mj_forward(model, data)
            r.update(data)
            for at, jx, jy, z in world.shoves:
                if at <= t < at + ARROW_S:
                    fade = 1.0 if t < at + SHOVE_S else 0.6
                    tip = data.xpos[base] + [0, 0, 0.03 + z]
                    arrow(r, tip - 0.05 * np.array([jx, jy, 0]) / np.hypot(jx, jy),
                          fade * np.array([jx, jy]))  # fmt: skip
            f = r.render()
            if title:
                f = compose.label(f, title, "tl", caps=True)
            lean = np.degrees(np.arccos(np.clip(data.xmat[base][8], -1, 1)))
            over = not run.survived and t >= run.seconds
            text = run.why if over else f"body {lean:4.1f}°"
            if world.on_board and not over:
                board = np.degrees(np.arccos(np.prod(np.cos(qpos[:2]))))
                text = f"board {board:4.1f}°  {text}"
            frames.append(compose.label(f, text, "bl", mono=True,
                                        color=theme.BAD if over else theme.MUTED))  # fmt: skip
    return (frames + [frames[-1]] * total)[:total]
