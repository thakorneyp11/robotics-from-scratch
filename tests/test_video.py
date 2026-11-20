from common import video

import numpy as np
import pytest

from conftest import clip, ramp


def test_mp4_roundtrip(tmp_path):
    frames = [np.full((64, 96, 3), i * 8, np.uint8) for i in range(30)]
    p = video.write_mp4(tmp_path / "a.mp4", frames, fps=30)
    back = video.read_video(p)
    assert back.shape == (30, 64, 96, 3)


def test_mp4_pads_odd_dimensions(tmp_path):
    p = video.write_mp4(tmp_path / "odd.mp4", clip(5, 63, 95), fps=30)
    assert video.read_video(p).shape[1:3] == (64, 96)


def test_gif_written(tmp_path):
    frames = [np.full((120, 160, 3), (i * 20) % 255, np.uint8) for i in range(12)]
    p = video.write_gif(tmp_path / "a.gif", frames, fps=30, gif_fps=15, width=80)
    data = p.read_bytes()
    assert data[:6] in (b"GIF89a", b"GIF87a")
    assert len(data) > 0


def test_streamed_mp4_and_gif_match_lists(tmp_path):
    """A generator streams to the encoder and gives the same frames as a list."""
    frames = [np.full((63, 95, 3), i * 8, np.uint8) for i in range(30)]
    a = video.read_video(video.write_mp4(tmp_path / "a.mp4", frames, fps=30))
    b = video.read_video(video.write_mp4(tmp_path / "b.mp4", (f for f in frames), fps=30))
    assert b.shape == (30, 64, 96, 3)
    assert np.array_equal(a, b)
    g1 = video.write_gif(tmp_path / "a.gif", frames, fps=30, gif_fps=15, width=80)
    g2 = video.write_gif(tmp_path / "b.gif", iter(frames), fps=30, gif_fps=15, width=80)
    assert g1.read_bytes() == g2.read_bytes()


def test_as_array_rejects_bad_shape():
    with pytest.raises(ValueError):
        video.as_array(np.zeros((4, 8, 8), np.uint8))


def test_slowmo_length_and_blend():
    out = video.slowmo(ramp(11), 2.0)
    assert len(out) == 22
    assert out[0][0, 0, 0] == 0 and out[-1][0, 0, 0] == 10
    values = [int(f[0, 0, 0]) for f in out]
    assert values == sorted(values)  # monotone: in-betweens are blends, not jumps


def test_slowmo_no_interpolation_repeats_frames():
    src = ramp(5)
    out = video.slowmo(src, 3.0, interpolate=False)
    assert len(out) == 15
    assert {int(f[0, 0, 0]) for f in out} == set(range(5))


def test_loop_crossfade_is_seamless():
    src = ramp(40)
    n = 8
    out = video.loop_crossfade(src, n)
    assert len(out) == 40 - n
    # The loop seam (last -> first) is one ordinary source-frame step: arr[n-1] -> arr[n].
    first, last = int(out[0][0, 0, 0]), int(out[-1][0, 0, 0])
    assert first == n
    assert last == n - 1


def test_loop_crossfade_validates_length():
    with pytest.raises(ValueError):
        video.loop_crossfade(ramp(10), 6)


def test_hold_concat_fade():
    held = video.hold(np.zeros((4, 4, 3), np.uint8), seconds=0.5, fps=30)
    assert len(held) == 15
    assert len(video.concat(held, ramp(5, 4, 4))) == 20
    faded = video.fade(clip(10, 4, 4, 255), n_in=3, n_out=3)
    assert faded[0][0, 0, 0] < faded[5][0, 0, 0] == 255
    assert faded[-1][0, 0, 0] < 255
