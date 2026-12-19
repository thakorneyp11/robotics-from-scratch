"""Training models built from the evaluator's own scene(), plus foot sensors and in-model PD."""

from __future__ import annotations

import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from . import kit
from .reference import FOOT_BODIES

FLAT = 2e-4  # Patches stay in every model so all worlds share one layout. 0.2 mm is flat in effect.


@dataclass(frozen=True)
class DomainRanges:
    """Difficulty is drawn first and moves all six settings together: 0 is Baseline, 1 is Practice B.

    Drawing each setting on its own almost never made a world as hard as Practice B on every axis at once
    (0.8% of worlds on the four physical axes). Practice A sits near 0.55 on this line.
    """

    hard_fraction: float = 0.65
    hard: tuple[float, float] = (0.80, 1.40)
    easy: tuple[float, float] = (0.0, 0.80)
    jitter: float = 0.18  # each setting also moves on its own, in units of difficulty
    flat_fraction: float = 0.10
    clip_top: float = 0.0  # > 0: each setting may reach its value at this difficulty (AXES limits widened); 0 is off


# value at difficulty 0, change per unit of difficulty, lowest and highest value allowed
AXES = {
    "friction": (0.90, -0.25, 0.50, 1.00),
    "gain": (1.00, -0.13, 0.80, 1.04),
    "mass": (1.00, 0.08, 0.97, 1.13),
    "roughness": (0.0, 0.016, 0.0, 0.023),
    "noise_rad": (0.0, 0.018, 0.0, 0.026),
    "push": (0.0, 0.22, 0.0, 0.34),
}


# --ladder-fraction: one number moves every setting together, 0 Baseline, 1 Hard, 2 Severe, 3 Extreme, straight lines between.
# Friction, push, delay and gyro bias are the organizers' slides; gain, mass, noise_rad and roughness at Hard and Severe are
# our assumption (1/3 and 2/3 of the way from Practice B to Extreme).
LADDER = {
    "friction": (0.90, 0.45, 0.31, 0.19),
    "gain": (1.0, 0.83, 0.79, 0.75),
    "mass": (1.0, 1.10667, 1.13333, 1.16),
    "roughness": (0.0, 0.02067, 0.02533, 0.03),
    "noise_rad": (0.0, 0.02367, 0.02933, 0.035),
    "push": (0.0, 0.26, 0.34, 0.44),
    "gyro_bias": (0.0, 0.015, 0.03, 0.06),
    "sensor_lag": (0.0, 0.0, 1.0, 2.0),
}


def ladder_scenario(level: float, terrain_seed: int) -> dict:
    """The settings at this level. sensor_lag is the mean delay in ticks: an episode draws the whole tick below or above it."""
    return {
        **{k: float(np.interp(level, range(4), v)) for k, v in LADDER.items()},
        "level": level,
        "terrain_seed": terrain_seed,
    }


def build_ladder(
    count: int, seed: int, light: bool = False, band: tuple[float, float] = (0.0, 3.0)
) -> tuple[list[mujoco.MjModel], list[dict]]:
    """`count` worlds at levels spread evenly over the band, easiest first, each with its own floor."""
    rng = np.random.default_rng([seed, 3301])
    scenarios = [
        ladder_scenario(
            band[0] + (band[1] - band[0]) * (i + 0.5) / count, int(rng.integers(1 << 30))
        )
        for i in range(count)
    ]
    pool = []
    for scenario in scenarios:
        model = build_model(scenario)
        pool.append(
            SimpleNamespace(**{k: getattr(model, k).copy() for k in FIELDS}) if light else model
        )
    return pool, scenarios


@lru_cache(maxsize=1)
def _sensor_asset() -> Path:
    """Copy of the robot XML with sensors added and collision-free visual meshes dropped."""
    source = kit.asset()
    root = ET.parse(source).getroot()
    root.find("compiler").set("meshdir", str(source.parent / "meshes"))
    for body in root.iter("body"):
        for geom in [g for g in body.findall("geom") if g.get("contype") == "0"]:
            body.remove(geom)
    sensors = root.find("sensor")
    for side, name in zip("LR", FOOT_BODIES):
        body = next(b for b in root.iter("body") if b.get("name") == name)
        for i, geom in enumerate([g for g in body.findall("geom") if g.get("size") == "0.005"]):
            site = f"foot_{side}{i}"
            ET.SubElement(body, "site", name=site, type="sphere", size="0.012", pos=geom.get("pos"))
            ET.SubElement(sensors, "touch", name=f"touch_{side}{i}", site=site)
            ET.SubElement(
                sensors, "framelinvel", name=f"vel_{side}{i}", objtype="site", objname=site
            )
    for side in "LR":  # appended after the others: sole-point positions for the foot-lift reward
        for i in range(4):
            ET.SubElement(
                sensors,
                "framepos",
                name=f"pos_{side}{i}",
                objtype="site",
                objname=f"foot_{side}{i}",
            )
    ET.SubElement(
        sensors, "subtreecom", name="com", body="pelvis"
    )  # the whole robot's centre of mass, for --balance-bonus
    path = Path(tempfile.mkdtemp(prefix="g1dance-")) / "g1_train.xml"
    ET.ElementTree(root).write(path)
    return path


def build_model(scenario: dict) -> mujoco.MjModel:
    """Evaluator scene with its scenario applied and kp*(target-q)-kd*dq moved into the actuators."""
    runner, contract = kit.runner(), kit.interface()
    model = runner.scene(
        _sensor_asset(), {**scenario, "roughness": max(scenario["roughness"], FLAT)}
    )
    if scenario["mass"] != 1.0:
        model.body_mass[1:] *= scenario["mass"]
        model.body_inertia[1:] *= scenario["mass"]
        mujoco.mj_setConst(model, mujoco.MjData(model))
    kp = np.asarray(contract["kp"]) * scenario["gain"]
    kd = np.asarray(contract["kd"]) * scenario["gain"]
    model.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_AFFINE
    model.actuator_gainprm[:, 0] = kp
    model.actuator_biasprm[:, 1] = -kp
    model.actuator_biasprm[:, 2] = -kd
    return model


def limits(name: str, ranges: DomainRanges) -> tuple[float, float]:
    """AXES limits, widened on the hard side to the value at difficulty ranges.clip_top when that is set."""
    base, slope, low, high = AXES[name]
    if ranges.clip_top <= 0:
        return low, high
    far = base + slope * ranges.clip_top
    return (min(low, far), high) if slope < 0 else (low, max(high, far))


def sample_scenario(rng: np.random.Generator, ranges: DomainRanges) -> dict:
    level = rng.uniform(*(ranges.hard if rng.random() < ranges.hard_fraction else ranges.easy))
    scenario = {
        name: float(
            np.clip(base + slope * (level + rng.normal(0, ranges.jitter)), *limits(name, ranges))
        )
        for name, (base, slope, low, high) in AXES.items()
    }
    if rng.random() < ranges.flat_fraction:
        scenario["roughness"] = 0.0
    return {**scenario, "terrain_seed": int(rng.integers(1 << 30))}


# Every model field that differs between worlds.
FIELDS = (
    "body_mass",
    "body_inertia",
    "body_subtreemass",
    "body_invweight0",
    "dof_invweight0",
    "geom_size",
    "geom_pos",
    "geom_friction",
    "geom_rbound",
    "actuator_gainprm",
    "actuator_biasprm",
)


def build_pool(
    count: int, seed: int, ranges: DomainRanges = DomainRanges(), light: bool = False
) -> tuple[list[mujoco.MjModel], list[dict]]:
    """`light` keeps only FIELDS after the first model. A full model holds about 25 MB of meshes, so a pool of
    1,024 would need more memory than the VM has."""
    rng = np.random.default_rng(seed)
    scenarios = [sample_scenario(rng, ranges) for _ in range(count)]
    pool = [build_model(scenarios[0])]
    for scenario in scenarios[1:]:
        model = build_model(scenario)
        pool.append(
            SimpleNamespace(**{k: getattr(model, k).copy() for k in FIELDS}) if light else model
        )
    return pool, scenarios


def sensor_index(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    """Sensor addresses: touch [2,4] and contact-point velocity [2,4,3]."""
    touch = np.array([[model.sensor(f"touch_{s}{i}").adr[0] for i in range(4)] for s in "LR"])
    vel = np.array([[model.sensor(f"vel_{s}{i}").adr[0] for i in range(4)] for s in "LR"])
    return touch, vel[..., None] + np.arange(3)


def sole_index(model: mujoco.MjModel) -> np.ndarray:
    """Sensor addresses of the sole-point positions [2,4,3] (sphere centres; the spheres' radius is 0.005)."""
    return np.array([[model.sensor(f"pos_{s}{i}").adr[0] for i in range(4)] for s in "LR"])[
        ..., None
    ] + np.arange(3)


def sole_heights(qpos: np.ndarray) -> np.ndarray:
    """[ticks, 2]: lowest left and right sole-sphere bottom above z = 0 for each pose in qpos, by kinematics."""
    model = mujoco.MjModel.from_xml_path(str(_sensor_asset()))
    data = mujoco.MjData(model)
    adr = sole_index(model)
    out = np.zeros((len(qpos), 2))
    for t, q in enumerate(qpos):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_sensorPos(model, data)
        out[t] = data.sensordata[adr][..., 2].min(-1) - 0.005
    return out


def sole_points(qpos: np.ndarray) -> np.ndarray:
    """[ticks, 2, 4, 3]: the left and right sole-point positions (world frame) for each pose in qpos, by kinematics."""
    model = mujoco.MjModel.from_xml_path(str(_sensor_asset()))
    data = mujoco.MjData(model)
    adr = sole_index(model)
    out = np.zeros((len(qpos), 2, 4, 3))
    for t, q in enumerate(qpos):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_sensorPos(model, data)
        out[t] = data.sensordata[adr]
    return out


def com_index(model: mujoco.MjModel) -> np.ndarray:
    """Sensor addresses of the robot's centre of mass [3]."""
    return model.sensor("com").adr[0] + np.arange(3)


def sole_forward(model: mujoco.MjModel) -> np.ndarray:
    """[4]: weights on a foot's four sole points whose weighted sum points along the foot (toe minus heel)."""
    x = np.array([model.site(f"foot_L{i}").pos[0] for i in range(4)])
    return (x - x.mean()) / np.square(x - x.mean()).sum()


def support_offset(com, sole, forward):
    """[..., 2 feet, 2]: the centre of mass from each foot's sole centre, m, horizontal, (forward, left) in that foot's
    own heading, so turning or moving the whole robot changes nothing. Torch tensors: com [..., 3], sole [..., 2, 4, 3]."""
    f = (sole * forward[:, None]).sum(-2)[..., :2]
    f = f / f.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    v = com[..., None, :2] - sole.mean(-2)[..., :2]
    return torch.stack(
        [
            v[..., 0] * f[..., 0] + v[..., 1] * f[..., 1],
            v[..., 1] * f[..., 0] - v[..., 0] * f[..., 1],
        ],
        -1,
    )


def guide_support(qpos: np.ndarray) -> np.ndarray:
    """[ticks, 2, 2]: support_offset of each pose in qpos, by kinematics."""
    model = mujoco.MjModel.from_xml_path(str(_sensor_asset()))
    data = mujoco.MjData(model)
    com, sole = np.zeros((len(qpos), 3)), np.zeros((len(qpos), 2, 4, 3))
    for t, q in enumerate(qpos):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_sensorPos(model, data)
        com[t], sole[t] = data.sensordata[com_index(model)], data.sensordata[sole_index(model)]
    return support_offset(
        torch.as_tensor(com), torch.as_tensor(sole), torch.as_tensor(sole_forward(model))
    ).numpy()


def feet_place(quat, sole):
    """[..., 2]: the right sole's centre from the left one's, m, horizontal, (forward, left) in the pelvis's heading. Torch
    tensors: quat [..., 4] wxyz, sole [..., 2, 4, 3]."""
    w, x, y, z = quat.unbind(-1)
    c, s = 1 - 2 * (y * y + z * z), 2 * (w * z + x * y)
    n = (c * c + s * s).sqrt().clamp(min=1e-6)
    c, s = c / n, s / n
    v = sole[..., 1, :, :2].mean(-2) - sole[..., 0, :, :2].mean(-2)
    return torch.stack([v[..., 0] * c + v[..., 1] * s, v[..., 1] * c - v[..., 0] * s], -1)


def feet_gap(qpos: np.ndarray) -> np.ndarray:
    """[ticks]: left-minus-right sideways gap (m) of the sole centres in the pelvis frame, from the joint angles only
    (root at the origin, upright)."""
    q = np.array(qpos, dtype=np.float64)
    q[:, :3], q[:, 3:7] = 0.0, [1.0, 0.0, 0.0, 0.0]
    centre = sole_points(q).mean(2)
    return centre[:, 0, 1] - centre[:, 1, 1]
