"""Project 21's two dances, run again in their own evaluator, keeping the torque at every step.

They dance on the 23-joint G1, with the evaluator's own gains and 400 Hz physics. Both the
evaluator and the policy files are missing from the repo (21's README, "What is not here"), so
this part runs only where they are. Its sums are in results/strength.json; nothing per moment is
kept, because that would be the organizers' dance again.
"""

import importlib.util
import sys
from contextlib import contextmanager

import common  # noqa: F401  (before mujoco)

import mujoco
import numpy as np

from ..core import g1
from ..core.paths import HERE

HOME = HERE.parent / "21-humanoid-g1-dance"
FINAL = {"Street": "street-04-r1000", "Temple": "pair7"}
KITS = {"Street": "kit-R1", "Temple": "kit-R2"}


def here(dance: str) -> bool:
    return (HOME / "vendor" / KITS[dance] / "runner.py").is_file() and (
        HOME / "data/policies" / f"{FINAL[dance]}.onnx"
    ).is_file()


def _project21():
    """21's experiments/ under its own name, since ours is called experiments too."""
    if "dance21" not in sys.modules:
        folder = HOME / "experiments"
        spec = importlib.util.spec_from_file_location(
            "dance21", folder / "__init__.py", submodule_search_locations=[str(folder)]
        )
        sys.modules["dance21"] = module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return {n: importlib.import_module(f"dance21.core.{n}") for n in ("paths", "policies", "runs")}


@contextmanager
def _log_torque(asked: list, given: list, speed: list):
    plain = mujoco.mj_step

    def mj_step(model, data, *args):
        dofs = model.jnt_dofadr[model.actuator_trnid[:, 0]]
        asked.append(data.ctrl.copy())
        speed.append(data.qvel[dofs].copy())
        plain(model, data, *args)
        given.append(data.qfrc_actuator[dofs].copy())

    mujoco.mj_step = mj_step
    try:
        yield
    finally:
        mujoco.mj_step = plain


def runs(dance: str):
    """(setting, run) from a standing start, in each of the evaluator's practice settings. One
    dance per process: 21 keeps its evaluator in memory."""
    project = _project21()
    project["paths"].use_kit(dance.lower())
    path = project["policies"].path_of(FINAL[dance])
    for scenario in project["runs"].scenarios():
        logs = [], [], []
        with _log_torque(*logs):
            result = project["runs"].rollout(path, scenario)
        asked, given, speed = (_to_29(np.array(x)) for x in logs)
        yield (
            scenario["label"],
            {"torque": asked, "given": given, "speed": speed, "dt": 1 / 400,
             "fell": result["fell"], "seconds": len(asked) / 400},
        )  # fmt: skip


def _to_29(values: np.ndarray) -> np.ndarray:
    """23 columns into the 29-joint order; joints that robot doesn't have are NaN."""
    out = np.full((len(values), 29), np.nan)
    out[:, [j.index for j in g1.JOINTS if j.name not in g1.NOT_ON_23]] = values
    return out
