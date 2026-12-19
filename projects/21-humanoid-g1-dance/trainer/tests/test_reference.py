import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from g1dance import kit
from g1dance.reference import build_motion, foot_points_in_base


@pytest.fixture(scope="module")
def motion():
    return build_motion()


def _matrix(quat):
    return Rotation.from_quat(quat[..., [1, 2, 3, 0]]).as_matrix()


def test_matches_organizer_pose_starts(motion):
    for pose in kit.reference()["pose_starts"]:
        ours, theirs = motion.qpos[pose["tick"]], np.asarray(pose["qpos"])
        assert abs(ours[2] - theirs[2]) < 0.01
        assert abs(np.dot(ours[3:7], theirs[3:7])) > 0.9998
        np.testing.assert_allclose(ours[7:], theirs[7:], atol=1e-9)


def test_up_vector_is_preserved(motion):
    np.testing.assert_allclose(_matrix(motion.qpos[:, 3:7])[:, :, 2], motion.base_up, atol=2e-3)


def test_planted_feet_touch_the_floor(motion):
    feet = np.einsum(
        "nij,nfpj->nfpi", _matrix(motion.qpos[:, 3:7]), foot_points_in_base(motion.qpos[:, 7:])
    )
    height = (feet + motion.qpos[:, None, None, :3])[..., 2].min(axis=2)
    assert np.abs(height[motion.stance] - 0.005).max() < 0.05
    assert np.abs(height[motion.stance] - 0.005).mean() < 0.012


@pytest.mark.skipif(
    kit.round_id() != "R2", reason="Temple's heading comes straight from the kit's data"
)
def test_temple_heading_matches_the_kit_and_the_planted_sole_is_flat_and_still(motion):
    rotation = Rotation.from_quat(motion.qpos[:, [4, 5, 6, 3]])
    heading = lambda m: np.degrees(np.arctan2(m[..., 1, 0], m[..., 0, 0]))
    for pose in kit.reference()["pose_starts"]:
        theirs = _matrix(np.asarray(pose["qpos"])[3:7])
        assert (
            abs(heading(motion_matrix := rotation[pose["tick"]].as_matrix()) - heading(theirs))
            < 0.5
        ), motion_matrix
    feet = (
        np.einsum("nij,nfpj->nfpi", rotation.as_matrix(), foot_points_in_base(motion.qpos[:, 7:]))
        + motion.qpos[:, None, None, :3]
    )
    for foot, first, last in ((0, 150, 430), (1, 480, 1200)):
        points = feet[first : last + 1, foot]
        assert np.ptp(points[..., 2], axis=1).max() < 0.003  # flat
        along = points[:, np.argmax(points[0, :, 0])] - points[:, np.argmin(points[0, :, 0])]
        turn = np.degrees(np.unwrap(np.arctan2(along[:, 1], along[:, 0])))
        assert (
            np.ptp(turn) < 3
            and np.linalg.norm(points.mean(1)[:, :2] - points.mean((0, 1))[:2], axis=1).max() < 0.03
        )  # it neither pivots nor slides
    body = np.unwrap(np.radians(heading(rotation.as_matrix())))
    assert np.degrees(np.abs(np.diff(body))).max() < 1
