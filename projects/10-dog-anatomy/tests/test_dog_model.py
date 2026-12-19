"""The robot's definition against Luwu's model files, and those files against their source."""

import hashlib

import common  # noqa: F401  (before mujoco)

import mujoco
import numpy as np
import pytest
from rfs10.anatomy import kinematics
from rfs10.core import dog
from rfs10.link import client
from rfs10.rollover.clearance import Clearance, edges_cross_triangles


@pytest.fixture(scope="module")
def model():
    return dog.load(floor=False)


def test_the_committed_model_files_are_unchanged():
    folder = dog.MODEL.parent
    listed = {}
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        want, name = line.split()
        listed[name] = want
    there = {
        p.relative_to(folder).as_posix()
        for part in ("xmls", "meshes", "config")
        for p in (folder / part).rglob("*")
        if p.is_file()
    }
    assert there == set(listed)
    for name, want in listed.items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == want, name


@pytest.mark.parametrize("lidar", ["", "_with_lidar"])
def test_every_model_file_loads(lidar):
    mjcf = mujoco.MjModel.from_xml_path(str(dog.MODEL / f"mini2sw{lidar}.xml"))
    scene = mujoco.MjModel.from_xml_path(str(dog.MODEL / f"scene_mini2sw{lidar}.xml"))
    urdf = mujoco.MjModel.from_xml_path(str(dog.MODEL / f"mini2sw{lidar}.urdf"))
    assert mjcf.nu == scene.nu == 19 and scene.ngeom == mjcf.ngeom + 1
    joints = set(dog.POSITION_JOINTS + dog.WHEEL_JOINTS)
    assert joints <= {urdf.joint(i).name for i in range(urdf.njnt)}


def test_joint_table_is_the_models_actuator_order(model):
    names = [model.actuator(i).name for i in range(model.nu)]
    assert tuple(names) == dog.POSITION_JOINTS + dog.WHEEL_JOINTS
    assert {s.id for s in dog.SERVOS} == set(dog.FEEDBACK_IDS)


def test_client_limits_are_the_models_rounded_inwards(model):
    for s in dog.SERVOS[:-1]:
        part = s.joint.split("_")[1]
        lo, hi = client.SIM_LIMITS.get(s.joint) or client.SIM_LIMITS[part]
        real = dog.limits_deg(model, s.joint)
        assert real[0] <= lo <= real[0] + 0.2 and real[1] - 0.2 <= hi <= real[1]


def test_lowering_the_torque_lowers_both_limits():
    m = dog.load(torque=0.2)
    a, j = m.actuator("fl_hip_joint").id, m.joint("fl_hip_joint").id
    assert m.actuator_forcerange[a].tolist() == [-0.2, 0.2]
    assert m.jnt_actfrcrange[j].tolist() == [-0.2, 0.2]
    assert m.actuator("fl_wheel_joint").forcerange[1] == pytest.approx(0.105)  # wheels untouched


def test_firmware_angles_put_the_simulated_feet_and_gripper_where_it_aimed(model):
    data = mujoco.MjData(model)
    lower = kinematics.lower_leg_in_model(model, data)
    for leg in dog.LEGS:
        right = abs(kinematics.leg_errors(model, data, leg, lower, n=40)[:, [0, 2]]).max()
        assert right < 4.0  # mm, fore-aft and height
        for k in range(3):  # and each flipped sign must be caught
            signs = [-1 if i == k else 1 for i in range(3)]
            wrong = kinematics.leg_errors(model, data, leg, lower, signs, n=40)
            assert np.median(np.linalg.norm(wrong - [0, 7.9, 0], axis=1)) > 12.0
    assert abs(kinematics.arm_errors(model, data, n=40)).max() < 4.0


def test_crossing_test_on_shapes_with_a_known_answer():
    tri = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], float)
    p = np.array([[0.2, 0.2, -1], [0.9, 0.9, -1], [0.2, 0.2, 0.5]], float)
    q = np.array([[0.2, 0.2, 1], [0.9, 0.9, 1], [0.2, 0.2, 1.5]], float)
    assert edges_cross_triangles(p[:1], q[:1], tri)
    assert not edges_cross_triangles(p[1:], q[1:], tri)  # beside it; and stopping short of it


def test_fast_crossing_test_agrees_with_the_plain_one(model):
    data = mujoco.MjData(model)
    fast, slow = Clearance(model), Clearance(model, slow=True)
    dog.set_pose(model, data, dog.STAND)
    assert fast.crossings(data) == []  # the robot's own standing pose is clean
    rng, seen = np.random.default_rng(5), 0
    for _ in range(6):
        pose = {j: rng.uniform(*model.joint(j).range) for j in dog.POSITION_JOINTS}
        dog.set_pose(model, data, pose)
        assert fast.crossings(data) == slow.crossings(data)
        seen += len(fast.crossings(data))
    assert seen > 0


def test_the_models_imu_is_mounted_back_to_front(model):
    """Its x and y axes point the other way from the body's: a policy that mixes this gyro with
    body-frame gravity gets two signs wrong."""
    data = mujoco.MjData(model)
    dog.set_pose(model, data, dog.STAND)
    turn = data.body("base").xmat.reshape(3, 3).T @ data.site("imu").xmat.reshape(3, 3)
    assert np.allclose(turn, np.diag([-1, -1, 1]), atol=1e-6)
