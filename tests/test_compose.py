from common import compose, theme

import numpy as np
import pytest

from conftest import clip


def test_side_by_side_pads_length_and_height():
    a = clip(10, 100, 80)
    b = clip(6, 60, 50)
    out = compose.side_by_side([a, b], labels=["a", "b"], gap=4)
    assert len(out) == 10
    assert out[0].shape == (100, 80 * 2 + 4, 3)
    # the gap between tiles is a LINE hairline (design guideline: separation is a hairline)
    assert tuple(out[0][50, 81]) == theme.rgb(theme.LINE)


def test_grid_shape():
    clips = [clip(5, 40, 60) for _ in range(5)]
    out = compose.grid(clips, cols=3, gap=2)
    assert out[0].shape == (2 * 40 + 2, 3 * 60 + 2 * 2, 3)


def test_grid_label_count_mismatch():
    with pytest.raises(ValueError):
        compose.grid([clip(2, 10, 10)], cols=1, labels=["a", "b"])


def test_label_draws_and_keeps_shape():
    f = clip(1, 120, 200, value=14)[0]
    out = compose.label(f, "E = 0.42", pos="br", mono=True)
    assert out.shape == f.shape
    assert not np.array_equal(out, f)
    assert np.array_equal(out[:20, :20], f[:20, :20])  # far corner untouched


def test_label_clip_callable_text():
    frames = compose.label_clip(clip(3, 80, 120, 0), lambda i: f"frame {i}")
    assert len(frames) == 3
    assert not np.array_equal(frames[0], frames[2])


def test_chart_strip_size_and_count():
    frames = clip(4, 90, 160)
    t = np.linspace(0, 1, 4)

    def draw(ax, i):
        ax.plot(t[: i + 1], t[: i + 1])
        ax.set_xlim(0, 1)

    out = compose.chart_strip(frames, draw, height=50)
    assert len(out) == 4
    assert out[0].shape == (140, 160, 3)


def test_letterbox_and_overlay():
    f = clip(1, 20, 30, 255)[0]
    boxed = compose.letterbox(f, (40, 50))
    assert boxed.shape == (40, 50, 3)
    assert tuple(boxed[0, 0]) == theme.rgb(theme.BG)
    with pytest.raises(ValueError):
        compose.letterbox(f, (10, 10))
    inset = compose.overlay(boxed, np.zeros((5, 5, 3), np.uint8), pos="tl", margin=0)
    assert inset[0, 0].sum() == 0
