"""The joined file: who is in charge, on toy policies that always answer with one number."""

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

HERE = Path(__file__).resolve().parents[1]
TICKS = 40


@pytest.fixture(scope="module")
def graph():
    """experiments/join/graph.py alone: every project has a folder called experiments."""
    spec = importlib.util.spec_from_file_location(
        "rfs21_graph", HERE / "experiments" / "join" / "graph.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["rfs21_graph"] = module
    spec.loader.exec_module(module)
    return module


def toy(path: Path, value: float) -> Path:
    """A policy that answers `value` on every motor."""
    weights = numpy_helper.from_array(np.zeros((80, 23), np.float32), "w")
    bias = numpy_helper.from_array(np.full((1, 23), value, np.float32), "b")
    nodes = [
        helper.make_node("MatMul", ["obs", "w"], ["x"]),
        helper.make_node("Add", ["x", "b"], ["actions"]),
    ]
    tensor = helper.make_tensor_value_info
    made = helper.make_graph(
        nodes,
        "toy",
        [tensor("obs", TensorProto.FLOAT, [1, 80])],
        [tensor("actions", TensorProto.FLOAT, [1, 23])],
        [weights, bias],
    )
    onnx.save(
        helper.make_model(made, opset_imports=[helper.make_opsetid("", 18)], ir_version=10), path
    )
    return path


def ask(path: Path, tick: int, slot0: float = 0.0) -> float:
    obs = np.zeros((1, 80), np.float32)
    angle = 2 * math.pi * tick / TICKS
    obs[0, 0], obs[0, 9], obs[0, 10] = slot0, math.sin(angle), math.cos(angle)
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return float(session.run(None, {"obs": obs})[0][0, 0])


def window(a: int, b: int) -> np.ndarray:
    return ((np.arange(TICKS) >= a) & (np.arange(TICKS) < b)).astype(float)


def test_schedule_picks_the_part_and_the_base_fills_the_rest(graph, tmp_path):
    one, two, base = (toy(tmp_path / f"{v}.onnx", v) for v in (1, 2, 3))
    out = tmp_path / "joined.onnx"
    graph.join([graph.Part(one, window(5, 15)), graph.Part(two, window(15, 25))], base, out)
    got = [ask(out, t) for t in (0, 5, 14, 15, 24, 25, 39)]
    np.testing.assert_allclose(got, [3, 1, 1, 2, 2, 3, 3], atol=1e-4)


def test_near_test_hands_over_to_the_base_when_the_robot_strays(graph, tmp_path):
    part, base, out = toy(tmp_path / "p.onnx", 1), toy(tmp_path / "b.onnx", 3), tmp_path / "j.onnx"
    near = graph.Near(np.array([0]), np.zeros((TICKS, 1)), np.ones((1, 1, 1)), np.full(TICKS, 2.0))
    graph.join([graph.Part(part, np.ones(TICKS), [near])], base, out)
    assert ask(out, 7, slot0=0.5) == pytest.approx(1, abs=1e-4)
    assert ask(out, 7, slot0=2.0) == pytest.approx(2, abs=1e-3)  # at the limit: half and half
    assert ask(out, 7, slot0=3.0) == pytest.approx(3, abs=1e-4)


def test_segmented_spread_gives_the_same_answer_as_a_single_one(graph, tmp_path):
    part, base = toy(tmp_path / "p.onnx", 1), toy(tmp_path / "b.onnx", 3)
    mean, limit = np.full((TICKS, 1), 0.2), np.full(TICKS, 1.5)
    whole = graph.Near(np.array([0]), mean, np.ones((1, 1, 1)), limit)
    parted = graph.Near(
        np.array([0]), mean, np.ones((2, 1, 1)), limit, (np.arange(TICKS) >= 20).astype(int)
    )
    for name, near in (("whole", whole), ("parted", parted)):
        graph.join([graph.Part(part, np.ones(TICKS), [near])], base, tmp_path / f"{name}.onnx")
    for tick in (3, 30):
        for x in (0.0, 1.7, 4.0):
            a, b = (ask(tmp_path / f"{n}.onnx", tick, x) for n in ("whole", "parted"))
            assert a == pytest.approx(b, abs=1e-4)


def test_either_needs_one_test_and_of_rest_takes_only_what_is_left(graph, tmp_path):
    one, two, base = (toy(tmp_path / f"{v}.onnx", v) for v in (1, 2, 3))
    yes = graph.Linear(np.array([0]), np.zeros((TICKS, 1)), np.full(TICKS, -100.0))
    no = graph.Linear(np.array([0]), np.zeros((TICKS, 1)), np.full(TICKS, 100.0))
    out = tmp_path / "j.onnx"
    graph.join([graph.Part(one, np.ones(TICKS), [yes, no], either=True)], base, out)
    assert ask(out, 4) == pytest.approx(1, abs=1e-4)
    graph.join([graph.Part(one, np.ones(TICKS), [yes, no])], base, out)
    assert ask(out, 4) == pytest.approx(3, abs=1e-4)
    half = graph.Part(one, np.full(TICKS, 0.5))
    graph.join([half, graph.Part(two, np.ones(TICKS), of_rest=True)], base, out)
    assert ask(out, 4) == pytest.approx(1.5, abs=1e-4)
