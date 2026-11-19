from common import cards, theme

import numpy as np


def test_title_card_length_size_and_fade():
    frames = cards.title_card("7", "wok-toss", "How much rice comes back?", size=(270, 270),
                              seconds=1.0, fps=30)  # fmt: skip
    assert len(frames) == 30
    assert frames[0].shape == (270, 270, 3)
    # first frame is mid-fade, last is the full card
    assert frames[0].astype(int).sum() < frames[-1].astype(int).sum()


def test_end_card_has_accent_tag():
    frames = cards.end_card(3, size=(360, 640), seconds=0.5, fps=30)
    assert len(frames) == 15
    last = frames[-1].reshape(-1, 3)
    accent = np.array(theme.rgb(theme.ACCENT))
    assert (np.abs(last.astype(int) - accent).sum(axis=1) < 30).any()


def test_series_tag_format():
    assert cards.series_tag("2") == "#RoboticsFromScratch 02"
    assert cards.series_tag(17) == "#RoboticsFromScratch 17"
