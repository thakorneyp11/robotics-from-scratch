"""Join several exported policies into one ONNX file that picks who is in charge, tick by tick.

The entry rules allowed one stateless network per routine: 80 inputs, 23 outputs, a short operator
list, at most 256 nodes. So the choice is made inside the graph, from the observation alone:

- a schedule says which ticks a part may lead (the dance clock is one of the 80 inputs);
- a `Near` test lets it lead only while the robot is close to the states it was trained to handle;
- a `Linear` test says which history a state belongs to when distance can't tell.

Every test fades between 0 and 1, so control is blended over, not switched. What no part claims
goes to the base policy.
"""

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

OBS, ACTIONS = 80, 23
CLOCK = 9  # observation slots 9 and 10: sine and cosine of the dance clock
STEEP = 4.0  # how fast a Near test closes once the limit is passed


@dataclass
class Near:
    """1 within about `limit` of `mean`, 0 well past it: a whitened distance over slots `ix`."""

    ix: np.ndarray  # [d] observation slots
    mean: np.ndarray  # [ticks, d]
    spread: np.ndarray  # [segments, d, d] whitening matrices
    limit: np.ndarray  # [ticks]
    segment: np.ndarray | None = None  # [ticks] row of `spread`; -1: none (distance 0)


@dataclass
class Linear:
    """1 where weights . obs - bias is above +5, 0 below -5."""

    ix: np.ndarray  # [d]
    weights: np.ndarray  # [ticks, d]
    bias: np.ndarray  # [ticks]


@dataclass
class Part:
    path: Path
    schedule: np.ndarray  # [ticks] the most it may lead at each tick, 0 to 1
    tests: list = field(default_factory=list)
    either: bool = False  # lead if any test passes, instead of only if all do
    of_rest: bool = False  # take its share out of what the parts before it left


class _Graph:
    def __init__(self):
        self.nodes, self.init = [], []

    def const(self, value, dtype=np.float32) -> str:
        name = f"g_c{len(self.init)}"
        self.init.append(numpy_helper.from_array(np.asarray(value, dtype), name))
        return name

    def op(self, kind: str, *inputs: str, out: str | None = None) -> str:
        out = out or f"g_t{len(self.nodes)}"
        self.nodes.append(helper.make_node(kind, list(inputs), [out]))
        return out

    def column(self, i: int, of: str = "obs") -> str:
        ends = [self.const([k], np.int64) for k in (i, i + 1, 1)]
        return self.op("Slice", of, *ends)

    def unit_clip(self, x: str) -> str:
        return self.op("Clip", x, self.const(0.0), self.const(1.0))

    def policy(self, path: Path, tag: str) -> str:
        """Copy a policy's graph in, every name prefixed; returns its output."""
        graph = onnx.load(path).graph

        def name(x: str) -> str:
            return x if x in ("obs", "") else f"{tag}_{x}"

        for node in graph.node:
            copy = onnx.NodeProto()
            copy.CopyFrom(node)
            copy.name = ""
            copy.input[:] = map(name, node.input)
            copy.output[:] = map(name, node.output)
            self.nodes.append(copy)
        for tensor in graph.initializer:
            copy = onnx.TensorProto()
            copy.CopyFrom(tensor)
            copy.name = name(tensor.name)
            self.init.append(copy)
        return f"{tag}_actions"

    def clock(self, ticks: int) -> str:
        """[1, ticks]: 1 at the current tick, 0 elsewhere, from the clock's sine and cosine."""
        angle = 2 * math.pi * np.arange(ticks) / ticks
        sin, cos = self.const(np.sin(angle)[None]), self.const(np.cos(angle)[None])
        s, c = self.column(CLOCK), self.column(CLOCK + 1)
        cross = self.op("Sub", self.op("MatMul", s, cos), self.op("MatMul", c, sin))
        step = self.const(math.sin(2 * math.pi / ticks))
        off = self.op("Div", self.op("Abs", cross), step)
        dot = self.op("Add", self.op("MatMul", s, sin), self.op("MatMul", c, cos))
        behind = self.op("Mul", self.op("Relu", self.op("Neg", dot)), self.const(10.0))
        return self.op("Relu", self.op("Sub", self.op("Sub", self.const(1.0), off), behind))

    def near(self, test: Near, clock: str) -> str:
        d, ticks = len(test.ix), len(test.mean)
        if test.segment is None:  # one spread: whiten the constants, not the live values
            white = np.zeros((OBS, d), np.float32)
            white[test.ix] = test.spread[0]
            now = self.op("MatMul", "obs", self.const(white))
            away = self.op(
                "Sub", now, self.op("MatMul", clock, self.const(test.mean @ test.spread[0]))
            )
        else:
            pick = np.zeros((OBS, d), np.float32)
            pick[test.ix, np.arange(d)] = 1
            which = np.zeros((ticks, len(test.spread)), np.float32)
            used = np.flatnonzero(test.segment >= 0)
            which[used, test.segment[used]] = 1
            now = self.op("MatMul", "obs", self.const(pick))
            raw = self.op("Sub", now, self.op("MatMul", clock, self.const(test.mean)))
            row = self.op("MatMul", clock, self.const(which))
            flat = self.op("MatMul", row, self.const(test.spread.reshape(len(test.spread), -1)))
            away = self.op("MatMul", raw, self.op("Reshape", flat, self.const([d, d], np.int64)))
        square = self.op("MatMul", self.op("Mul", away, away), self.const(np.full((d, 1), 1 / d)))
        slope = self.op("MatMul", clock, self.const((STEEP / test.limit**2)[:, None]))
        return self.unit_clip(
            self.op("Sub", self.const(STEEP + 0.5), self.op("Mul", square, slope))
        )

    def linear(self, test: Linear, clock: str) -> str:
        weights = np.zeros((len(test.bias), OBS), np.float32)
        weights[:, test.ix] = test.weights
        live = self.op("Mul", "obs", self.op("MatMul", clock, self.const(weights)))
        total = self.op("MatMul", live, self.const(np.ones((OBS, 1))))
        score = self.op("Sub", total, self.op("MatMul", clock, self.const(test.bias[:, None])))
        tenth = self.op("Mul", score, self.const(0.1))
        return self.unit_clip(self.op("Add", tenth, self.const(0.5)))


def join(parts: list[Part], base: Path, out: Path) -> int:
    """Write the joined policy; returns its node count. `base` leads whenever no part does."""
    g = _Graph()
    actions = [g.policy(p.path, f"p{i}") for i, p in enumerate(parts)]
    fallback = g.policy(base, "base")
    clock = g.clock(len(parts[0].schedule))
    schedules = g.op("MatMul", clock, g.const(np.stack([p.schedule for p in parts], 1)))
    rest, total = g.const([[1.0]]), None
    for i, part in enumerate(parts):
        share, passed = g.column(i, schedules), None
        for test in part.tests:
            one = (g.near if isinstance(test, Near) else g.linear)(test, clock)
            passed = one if passed is None else g.op("Max" if part.either else "Min", passed, one)
        if passed is not None:
            share = g.op("Mul", share, passed)
        if part.of_rest:
            share = g.op("Mul", rest, share)
        rest = g.op("Sub", rest, share)
        led = g.op("Mul", actions[i], share)
        total = led if total is None else g.op("Add", total, led)
    total = g.op("Add", total, g.op("Mul", fallback, rest))
    g.op("Clip", total, g.const(-20.0), g.const(20.0), out="actions")
    tensor = helper.make_tensor_value_info
    graph = helper.make_graph(
        g.nodes,
        "joined_policy",
        [tensor("obs", TensorProto.FLOAT, [1, OBS])],
        [tensor("actions", TensorProto.FLOAT, [1, ACTIONS])],
        g.init,
    )
    onnx.save(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10), out
    )
    return len(g.nodes)
