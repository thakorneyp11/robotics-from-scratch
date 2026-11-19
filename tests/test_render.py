from common import render, scene

import mujoco
import numpy as np
import pytest


def test_render_themed_scene(ball_model):
    data = mujoco.MjData(ball_model)
    mujoco.mj_forward(ball_model, data)
    cam = render.free_camera(lookat=(0, 0, 0.3), distance=1.5)
    with render.Renderer(ball_model, render.PREVIEW, camera=cam) as r:
        f = r.render(data)
    assert f.shape == (*render.PREVIEW, 3) and f.dtype == np.uint8
    assert f.std() > 10  # not a blank frame


def test_oversized_render_raises_clear_error():
    m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><geom size='.1'/></worldbody></mujoco>")
    with pytest.raises(ValueError, match="offscreen buffer"):
        render.Renderer(m, render.SQUARE)


def test_apply_to_model_enlarges_offscreen():
    m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><geom size='.1'/></worldbody></mujoco>")
    scene.apply_to_model(m)
    with render.Renderer(m, render.SQUARE):
        pass


def test_frame_skip(ball_model):
    assert render.frame_skip(ball_model, 30) == round(1 / (30 * ball_model.opt.timestep))


def test_rollout_frames_callback_and_speed(ball_model):
    data = mujoco.MjData(ball_model)
    seen = []
    frames = render.rollout(
        ball_model, data, seconds=0.5, fps=10, size=(64, 64),
        on_frame=lambda d, i: seen.append((i, d.time)),
    )  # fmt: skip
    assert len(frames) == 5 and len(seen) == 5
    assert seen[-1][1] == pytest.approx(0.4, abs=1e-6)

    data = mujoco.MjData(ball_model)
    slow = render.rollout(ball_model, data, seconds=0.5, fps=10, size=(64, 64), speed=0.5)
    assert len(slow) == 10
    assert data.time == pytest.approx(0.5, abs=1e-6)
