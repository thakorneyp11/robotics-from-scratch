"""MuJoCo -> RGB frames.

    from common import render
    with render.Renderer(model, render.SQUARE, camera=render.free_camera(...)) as r:
        frame = r.render(data)

or, for the common "simulate N seconds and film it" case:

    frames = render.rollout(model, data, seconds=5, fps=30, control=my_ctrl)
"""

from collections.abc import Callable, Sequence

import mujoco
import numpy as np

# (height, width)
SQUARE = (1080, 1080)  # X / social feed
WIDE = (720, 1280)  # long cut, 16:9
PREVIEW = (360, 360)  # fast iteration / tests

Camera = int | str | mujoco.MjvCamera | None


def free_camera(
    lookat: Sequence[float] = (0, 0, 0.3),
    distance: float = 2.0,
    azimuth: float = 135.0,
    elevation: float = -20.0,
) -> mujoco.MjvCamera:
    """A free orbit camera looking at ``lookat``."""
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    return cam


def tracking_camera(
    model: mujoco.MjModel,
    body: str | int,
    distance: float = 2.0,
    azimuth: float = 135.0,
    elevation: float = -20.0,
) -> mujoco.MjvCamera:
    """A camera that follows ``body`` (name or id) at a fixed offset."""
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = body if isinstance(body, int) else model.body(body).id
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    return cam


def frame_skip(model: mujoco.MjModel, fps: float) -> int:
    """Physics steps per video frame so the video plays at real time."""
    return max(1, round(1.0 / (fps * model.opt.timestep)))


class Renderer:
    """Thin wrapper over ``mujoco.Renderer`` with a size check and a default camera."""

    def __init__(
        self,
        model: mujoco.MjModel,
        size: tuple[int, int] = SQUARE,
        camera: Camera = None,
        scene_option: mujoco.MjvOption | None = None,
    ):
        h, w = size
        offw, offh = model.vis.global_.offwidth, model.vis.global_.offheight
        if w > offw or h > offh:
            raise ValueError(
                f"Render size {w}x{h} exceeds the model's offscreen buffer {offw}x{offh}. "
                'Add <visual><global offwidth="1920" offheight="1920"/></visual> to the MJCF, '
                "build it with common.scene.themed(...), or call "
                "common.scene.apply_to_model(model) before creating the Renderer."
            )
        self.model = model
        self.size = size
        self.camera = camera
        self.scene_option = scene_option
        self._r = mujoco.Renderer(model, h, w)

    @property
    def scene(self) -> mujoco.MjvScene:
        """The underlying MjvScene, e.g. to append custom geoms (markers, traces)."""
        return self._r.scene

    def update(self, data: mujoco.MjData, camera: Camera = None) -> None:
        cam = camera if camera is not None else self.camera
        kwargs = {"scene_option": self.scene_option} if self.scene_option is not None else {}
        if cam is None:
            self._r.update_scene(data, **kwargs)
        else:
            self._r.update_scene(data, camera=cam, **kwargs)

    def render(self, data: mujoco.MjData | None = None, camera: Camera = None) -> np.ndarray:
        """RGB uint8 frame (h, w, 3). Pass ``data`` to update the scene first.

        ``data`` must already have its kinematics computed (``mj_forward`` or
        ``mj_step``); a fresh MjData renders with every geom at the origin.
        """
        if data is not None:
            self.update(data, camera)
        return self._r.render().copy()

    def close(self) -> None:
        self._r.close()

    def __enter__(self) -> "Renderer":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def rollout(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    seconds: float,
    fps: int = 30,
    size: tuple[int, int] = SQUARE,
    camera: Camera = None,
    control: Callable[[mujoco.MjModel, mujoco.MjData], None] | None = None,
    on_frame: Callable[[mujoco.MjData, int], None] | None = None,
    scene_option: mujoco.MjvOption | None = None,
    speed: float = 1.0,
) -> list[np.ndarray]:
    """Simulate ``seconds`` of physics and return frames for playback at ``fps``.

    ``control(model, data)`` runs before every physics step (write ``data.ctrl``,
    ``qpos``...). ``on_frame(data, i)`` runs after every rendered frame, which is the
    place to log metrics that line up with the frames (for chart strips).

    ``speed`` < 1 gives true slow motion: frames are rendered more densely in sim
    time (0.25 = 4x slower, ``seconds / speed`` of video). Prefer this over
    ``video.slowmo``, which can only blend frames that were already rendered.
    """
    skip = frame_skip(model, fps / speed)
    n_frames = round(seconds * fps / speed)
    frames = []
    with Renderer(model, size, camera, scene_option) as r:
        mujoco.mj_forward(model, data)
        for i in range(n_frames):
            frames.append(r.render(data))
            if on_frame is not None:
                on_frame(data, i)
            for _ in range(skip):
                if control is not None:
                    control(model, data)
                mujoco.mj_step(model, data)
    return frames
