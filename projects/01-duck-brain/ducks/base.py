"""The `Duck` interface: what the scripts need to know about one robot.

Layout, one folder per duck, named by its `--duck` value:

  data/<name>/    parquet files, training checkpoints (gitignored)
  media/<name>/   that duck's renders (gif/png committed, mp4 ignored)

Stdlib only, so it also imports in the vendor venvs (train_progress.py, vendor_walk.py).
"""

import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parent.parent


def data_dir(name: str) -> Path:
    """data/<name>/ (not created: scripts mkdir it when they write)."""
    return PROJECT / "data" / name


def media_dir(name: str) -> Path:
    """media/<name>/, created if missing."""
    d = PROJECT / "media" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


@dataclass(frozen=True)
class Stage:
    """One row of the stack map: a stage in sim and on the robot, with file:line refs."""

    name: str
    sim: str
    sim_ref: str
    real: str
    real_ref: str
    differs: bool


@dataclass(frozen=True)
class StackMap:
    """Everything stack_map.py draws that is specific to one duck."""

    subtitle: str
    sim_head: str
    real_head: str
    stages: tuple[Stage, ...]
    pins: str  # footer: the pinned sources the refs point into


@dataclass(frozen=True)
class Duck:
    """One robot, as the scripts see it. The callables come from its adapter module."""

    name: str  # registry key = --duck value = data/ and media/ subfolder
    title: str
    joints: tuple[str, ...]  # actuator order = action order
    obs_slices: tuple[tuple[str, int], ...]  # policy input layout, in order
    control_hz: float
    sim_dt: float
    action_scale: float  # target = home + action_scale * action
    sensors: tuple[str, ...]  # what feeds the observation
    actuator: str
    policies: dict[str, Path]  # published policy files; "walk" is the one the scripts drive
    home_pose: Callable[[], Any]  # () -> (n_joints,) actuator targets at action 0
    fetch: Callable[..., None]  # clone/download the pinned vendor sources
    load_model: Callable[..., Any]  # (themed: bool = False) -> mujoco.MjModel
    make_sim: Callable[..., Any]  # (cfg: Config | None = None, model=None) -> sim
    config: type  # the adapter's Config dataclass
    stack_map: StackMap | None = None
    # pinned sources: repo name -> (url, commit SHA); the canonical table is fetch_vendor.py
    pins: dict[str, tuple[str, str]] = field(default_factory=dict)
    # script stem -> phase of the plan that implements it for this duck; absent = works
    todo: dict[str, int] = field(default_factory=dict)
    to_frame: Callable[..., Any] | None = None  # (records) -> DataFrame, one row per step
    stages: tuple[str, ...] = ()  # the per-step timing columns us_<stage>

    @property
    def obs_dim(self) -> int:
        return sum(n for _, n in self.obs_slices)

    @property
    def command_dim(self) -> int:
        """Width of the command block; the twist (vx, vy, wz) is its first three slots."""
        return dict(self.obs_slices)["command"]

    @property
    def policy(self) -> Path:
        return self.policies["walk"]

    @property
    def data_dir(self) -> Path:
        return data_dir(self.name)

    @property
    def media_dir(self) -> Path:
        return media_dir(self.name)

    def require(self, script: str) -> None:
        """Exit with a clear message if `script` isn't implemented for this duck yet."""
        script = Path(script).stem
        if script in self.todo:
            sys.exit(
                f"{script}.py --duck {self.name}: not implemented yet for {self.title} "
                f"(phase {self.todo[script]})"
            )
