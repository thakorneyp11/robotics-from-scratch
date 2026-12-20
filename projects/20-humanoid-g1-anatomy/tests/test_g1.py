"""The joint map against the files it was copied from, and the sums the strength test rests on."""

import ast
import json
import re
import xml.etree.ElementTree as ET

import common  # noqa: F401  (before mujoco)

import mujoco
import numpy as np
import pytest
from rfs20.core import g1, use, vendor
from rfs20.core.paths import RESULTS, VENDOR
from rfs20.review import charts
from rfs20.strength import factory, measure, still

needs = {
    name: pytest.mark.skipif(not vendor.present(name), reason=f"{name} isn't fetched")
    for name in vendor.SOURCES
}


@pytest.fixture(scope="module")
def robot():
    if not vendor.present("mujoco_menagerie"):
        pytest.skip("mujoco_menagerie isn't fetched")
    model = g1.load()
    return model, mujoco.MjData(model)


def test_the_map_is_complete():
    assert [j.index for j in g1.JOINTS] == list(range(29))
    assert len(g1.INDEX) == 29 and len(g1.PARTS) == 16
    assert set(g1.NOT_ON_23) < set(g1.INDEX) and len(g1.NOT_ON_23) == 6


@needs["mujoco_menagerie"]
def test_order_and_limits_match_menagerie():
    root = ET.parse(g1.MJCF).getroot()
    motors = root.findall("actuator/position")
    assert [m.get("joint") for m in motors] == [j.mjcf for j in g1.JOINTS]
    assert [float(m.get("forcerange").split()[1]) for m in motors] == list(g1.LIMIT)


@needs["unitree_ros"]
def test_limits_match_unitrees_urdf():
    file = VENDOR / "unitree_ros/robots/g1_description/g1_29dof_rev_1_0.urdf"
    robot = ET.parse(file).getroot()
    for j in g1.JOINTS:
        limit = robot.find(f"joint[@name='{j.mjcf}']/limit")
        assert float(limit.get("effort")) == j.urdf_limit, j.name
        assert float(limit.get("velocity")) == j.urdf_speed, j.name


@needs["unitree_sdk2"]
def test_numbers_match_the_sdk():
    code = (VENDOR / "unitree_sdk2/example/g1/high_level/g1_arm7_sdk_dds_example.cpp").read_text()
    names = re.findall(r"\bk(Left|Right|Waist)(\w+),", code.split("kNotUsedJoint")[0])
    ours = [j.name.replace("_", "").replace("anklepitch", "ankle") for j in g1.JOINTS]
    assert [(a + b).lower() for a, b in names] == ours


@needs["unitree_rl_lab"]
def test_motor_curves_and_gains_match_unitrees():
    base = VENDOR / "unitree_rl_lab/source/unitree_rl_lab/unitree_rl_lab/assets/robots"
    tree = ast.parse((base / "unitree_actuators.py").read_text())
    read = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            read[node.name.rsplit("Cfg_", 1)[-1]] = {
                a.targets[0].id: a.value.value for a in node.body
                if isinstance(a, ast.Assign) and isinstance(a.value, ast.Constant)
            }  # fmt: skip
    names = {"7520-14.3": "N7520_14p3", "7520-22.5": "N7520_22p5",
             "5020-16": "N5020_16", "4010-25": "W4010_25"}  # fmt: skip
    for ours, theirs in names.items():
        m, t = g1.MOTORS[ours], read[theirs]
        assert (m.full_speed, m.no_load_speed, m.push, m.brake, m.armature, m.stiction, m.drag) == (
            t["X1"], t["X2"], t["Y1"], t["Y2"], t["armature"], t["Fs"], t["Fd"])  # fmt: skip

    policy = factory.Policy("velocity/v0")
    assert policy.config["stiffness"] == list(g1.KP)
    assert policy.config["damping"] == list(g1.KD)
    home = np.empty(29)
    home[policy.order] = policy.home
    assert np.allclose(home, g1.angles(g1.STAND))


def test_a_motor_fades_with_speed_and_brakes_harder():
    m = g1.MOTORS["7520-22.5"]
    assert m.available(1, 0) == m.brake  # standing still counts as the stronger, braking side
    assert m.available(1, 5) == m.push and m.available(-1, 5) == m.brake
    assert m.available(1, m.no_load_speed) == 0
    middle = (m.full_speed + m.no_load_speed) / 2
    assert m.available(1, middle) == pytest.approx(m.push / 2)


def test_two_motors_share_an_ankle():
    pitch, roll = g1.PAIRS[0]
    torque, speed = np.zeros(29), np.zeros(29)
    torque[pitch] = 2 * 31.9  # both motors flat out, standing still
    assert g1.motor_share(torque, speed)[[pitch, roll]] == pytest.approx([1, 1])
    torque[roll] = 10  # one motor now has to give 5 more
    assert g1.motor_share(torque, speed)[pitch] == pytest.approx(1 + 5 / 31.9)
    torque[:] = np.nan  # a joint the robot doesn't have stays unknown, never zero
    assert np.isnan(g1.motor_share(torque, speed)).all()


def test_holding_a_pose_balances_the_weight(robot):
    model, data = robot
    qpos = still.squat(model, data, 1.0)
    torque = still.needed(model, data, qpos)
    left, right = torque[:6], torque[6:12]
    assert np.allclose(left * [1, -1, -1, 1, 1, -1], right, atol=0.2)  # same on both sides
    # the shin's own weight aside, the knee holds half the robot at the thigh's horizontal reach
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    knee, middle = data.body("left_knee_link").xpos, still.sole(model, data, "left")
    by_hand = g1.weight(model) / 2 * (middle[0] - knee[0])
    assert torque[g1.INDEX["left_knee"]] == pytest.approx(by_hand, rel=0.2)


def test_toes_cost_the_weight_times_the_lever(robot):
    model, data = robot
    torque = still.needed(model, data, still.one_leg(model, data, toes=True), ("left",))
    lever = (
        data.geom_xpos[g1.feet(model)["left"], 0].max() - data.body("left_ankle_pitch_link").xpos[0]
    )
    assert torque[g1.INDEX["left_ankle_pitch"]] == pytest.approx(g1.weight(model) * lever, rel=0.05)


def test_sole_is_as_long_as_the_body_table_says(robot):
    model, data = robot
    g1.place(model, data, np.zeros(29))
    x = data.geom_xpos[g1.feet(model)["left"], 0]
    body = json.loads((RESULTS / "body.json").read_text())
    assert np.ptp(x) == pytest.approx(body["metres"]["sole_length"])
    assert sum(body["kg"].values()) == pytest.approx(model.body_mass.sum(), abs=0.02)


@pytest.fixture(scope="module")
def strength():
    return json.loads((RESULTS / "strength.json").read_text())


def first(p99: dict[str, float]) -> str:
    """The busiest kind of joint; an ankle's two motors count for both of its joints."""
    return use.busiest(p99, 1)[0].removesuffix("_pitch").removesuffix("_roll")


def test_ankle_is_first_on_the_29_joint_robot(strength):
    """The README's headline, for all three sets of limits."""
    moving = {k: r for k, r in strength.items() if "seconds" in r}
    assert len(moving) == 13 and not any(r["fell"] for r in moving.values())
    for name, row in moving.items():
        for limits in use.SETS:
            p99 = row["on_rev_1_0"][limits] if "on_rev_1_0" in row else row[limits]["p99"]
            assert first(p99) == "ankle", (name, limits)


def test_on_its_own_robot_the_dance_leans_on_the_hip_roll(strength):
    """The first G1's hip roll is weaker: by the motors' curves it leads in 5 of our 9 runs."""
    ours = [r for r in strength.values() if "on_rev_1_0" in r]
    assert [first(r["motor"]["p99"]) for r in ours].count("hip") == 5 and len(ours) == 9
    assert all(first(r["urdf"]["p99"]) == "ankle" for r in ours)
    assert all(use.busiest(r["motor"]["p99"], 1)[0] in ("hip_roll", "ankle_pitch", "ankle_roll")
               for r in ours)  # fmt: skip


@needs["unitree_ros"]
def test_the_first_g1_has_a_weaker_hip_roll():
    file = VENDOR / "unitree_ros/robots/g1_description/g1_23dof.urdf"
    robot = ET.parse(file).getroot()
    for j in g1.FIRST_G1:
        if j.name in g1.NOT_ON_23:
            continue
        limit = robot.find(f"joint[@name='{j.mjcf}']/limit")
        assert float(limit.get("effort")) == j.urdf_limit, j.name


def test_how_weak_a_joint_can_get():
    """The README's table: the weakest level at which all ten tries still finish."""
    weak = json.loads((RESULTS / "weaken.json").read_text())
    lowest = {m: charts.weakest(rows, weak["levels"], weak["tries"])
              for m, rows in weak["finished"].items()}  # fmt: skip
    parts = ("every joint", "ankle_pitch", "hip_pitch", "knee", "waist_pitch")
    assert {m: [r[p] for p in parts] for m, r in lowest.items()} == {
        "Walk 0.5 m/s": [0.3, 0.3, 0.2, 0.2, 0.1],
        "Walk 1 m/s": [0.3, 0.1, 0.2, 0.2, 0.1],
        "Dance 102": [0.5, 0.5, 0.3, 0.3, 0.3],
        "Gangnam Style": [0.6, 0.5, 0.4, 0.3, 0.2],
    }


@needs["mujoco_menagerie"]
@needs["unitree_rl_lab"]
def test_it_still_walks_on_very_weak_ankles():
    """Finishing the walk must mean walking, not standing still."""
    weak = np.array([j.limit * (0.1 if j.part == "ankle_pitch" else 1) for j in g1.JOINTS])
    walked = []
    for limit in (g1.LIMIT, weak):
        run = factory.run(*measure.controller("Walk 1 m/s"), seed=0, limit=limit)
        assert not run["fell"]
        walked.append(np.linalg.norm(run["states"][-1][:2] - run["states"][0][:2]))
    assert 0.9 < walked[1] / walked[0] < 1
