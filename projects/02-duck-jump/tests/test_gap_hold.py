"""The gap success hold shared by mdp_gap (GPU) and gap_trial / replay (CPU)."""

from gap_geometry import hold_steps


def test_contact_flicker_neither_counts_nor_resets():
    on = [True] * 6
    grounded = [True, True, False, True, False, True]
    assert hold_steps(on, grounded) == 4


def test_leaving_the_standing_pose_resets():
    on = [True, True, False, True, True, True]
    grounded = [True] * 6
    assert hold_steps(on, grounded) == 3


def test_airborne_on_the_far_side_counts_nothing():
    assert hold_steps([True] * 5, [False] * 5) == 0
