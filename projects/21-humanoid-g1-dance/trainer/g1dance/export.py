"""Write a self-contained ONNX that satisfies the kit contract, then have the kit validate it."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

from . import kit
from .policy import Actor


def export_onnx(actor: Actor, path: Path) -> None:
    """Graph is built by hand so only operators on the evaluator's allowlist can appear."""
    actor = actor.cpu()
    nodes, constants, count = [], [], [0]

    def const(value, dtype=np.float32) -> str:
        name = f"c{len(constants)}"
        array = value.detach().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
        constants.append(numpy_helper.from_array(np.ascontiguousarray(array.astype(dtype)), name))
        return name

    def op(kind: str, *inputs: str, out: str | None = None, **attrs) -> str:
        count[0] += 1
        name = out or f"t{count[0]}"
        nodes.append(helper.make_node(kind, list(inputs), [name], **attrs))
        return name

    def columns(x: str, a: int, b: int) -> str:
        return op("Slice", x, const([a], np.int64), const([b], np.int64), const([1], np.int64))

    s, c = columns("obs", 9, 10), columns("obs", 10, 11)
    sin, cos = const(actor.sin), const(actor.cos)
    offset = op(
        "Div", op("Abs", op("Sub", op("MatMul", s, cos), op("MatMul", c, sin))), const(actor.width)
    )
    facing = op("Add", op("MatMul", s, sin), op("MatMul", c, cos))
    behind = op("Mul", op("Relu", op("Neg", facing)), const(10.0))
    weight = op("Relu", op("Sub", op("Sub", const(1.0), offset), behind))
    row = op("MatMul", weight, const(actor.table))
    norm = op("Div", op("Sub", "obs", const(actor.norm.mean)), const(actor.norm.var.sqrt() + 0.01))
    x = op(
        "Concat",
        op("Clip", norm, const(-8.0), const(8.0)),
        row if actor.features == actor.table.shape[1] else columns(row, 0, actor.features),
        axis=1,
    )
    for layer in actor.net:
        is_linear = isinstance(layer, torch.nn.Linear)
        x = (
            op("Gemm", x, const(layer.weight), const(layer.bias), transB=1)
            if is_linear
            else op("Elu", x, alpha=1.0)
        )
    raw = op("Add", x, op("Div", columns(row, 0, 23), const(actor.scale)))
    if actor.features < actor.table.shape[1]:
        raw = op(
            "Add",
            raw,
            op("Div", columns(row, actor.features, actor.table.shape[1]), const(actor.scale)),
        )
    op("Clip", raw, const(-20.0), const(20.0), out="actions")

    info = helper.make_tensor_value_info
    graph = helper.make_graph(
        nodes,
        "g1_dance",
        [info("obs", TensorProto.FLOAT, [1, 80])],
        [info("actions", TensorProto.FLOAT, [1, 23])],
        constants,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, path)
    kit.runner().preflight(path, kit.interface())
