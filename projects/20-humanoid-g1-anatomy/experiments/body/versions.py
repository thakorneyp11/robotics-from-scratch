"""The G1's weight, part by part, and the published versions side by side. Writes results/body.json.

    uv run --no-sync python -m experiments.body.versions

Reads Unitree's own description files (vendor/unitree_ros) and changes nothing in them.
"""

import json
import xml.etree.ElementTree as ET

import common  # noqa: F401  (before mujoco)

import mujoco
import numpy as np

from ..core import g1, vendor
from ..core.paths import RESULTS, VENDOR

FOLDER = VENDOR / "unitree_ros/robots/g1_description"
# file: the robot's machine type ("mode_machine" in its README), and what it is
VERSIONS = {
    "g1_23dof": (1, "23 joints, first version (retired; the one project 21 dances with)"),
    "g1_23dof_rev_1_0": (4, "23 joints, rev 1.0"),
    "g1_29dof_rev_1_0": (5, "29 joints, rev 1.0 (the one used here)"),
    "g1_23dof_mode_10": (10, "23 joints, newer"),
    "g1_29dof_mode_11": (11, "29 joints, newer hips"),
    "g1_29dof_mode_13": (13, "29 joints, newer wrists"),
    "g1_29dof_mode_15": (15, "29 joints, newer hips and wrists"),
    "g1_29dof_mode_18": (18, "29 joints, 2026"),
    "g1_pl": (23, "G1+, 31 joints: a neck too"),
}
REGIONS = {
    "pelvis": ("pelvis",),
    "legs": ("hip", "knee", "ankle"),
    "torso and head": ("waist", "torso"),
    "arms": ("shoulder", "elbow", "wrist"),
}
SENSORS = ("imu_in_pelvis", "imu_in_torso", "d435", "mid360")


def read(name: str) -> dict:
    """Weight, joint count and each kind of joint's torque and speed limit in one URDF."""
    robot = ET.parse(FOLDER / f"{name}.urdf").getroot()
    moving = [j for j in robot.findall("joint") if j.get("type") == "revolute"]
    limits = {}
    for joint in moving:
        part = joint.get("name").removesuffix("_joint")
        part = part.removeprefix("left_").removeprefix("right_")
        pair = [float(joint.find("limit").get(k)) for k in ("effort", "velocity")]
        assert limits.setdefault(part, pair) == pair, f"{name}: left and right {part} differ"
    mode, what = VERSIONS[name]
    return {
        "machine_type": mode,
        "what": what,
        "kg": round(sum(float(m.get("value")) for m in robot.iter("mass")), 2),
        "joints": len(moving),
        "torque": {k: v[0] for k, v in limits.items()},
        "speed": {k: v[1] for k, v in limits.items()},
    }


def weights() -> dict[str, float]:
    """kg by region, in the model used here."""
    model = g1.load()
    out = dict.fromkeys(REGIONS, 0.0)
    for b in range(1, model.nbody):
        name = model.body(b).name
        region = next(r for r, words in REGIONS.items() if any(w in name for w in words))
        out[region] += float(model.body_mass[b])
    return {k: round(v, 2) for k, v in out.items()}


def size() -> dict[str, float]:
    """Metres, standing straight with every joint at zero, from the drawn surfaces."""
    model = g1.load()
    data = mujoco.MjData(model)
    g1.place(model, data, np.zeros(29))
    top = 0.0
    for g in range(model.ngeom):
        if model.geom_group[g] != 2:
            continue
        mesh = model.geom_dataid[g]
        first, n = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        points = model.mesh_vert[first : first + n] @ data.geom_xmat[g].reshape(3, 3).T
        top = max(top, float((points + data.geom_xpos[g])[:, 2].max()))

    def gap(a, b):
        return float(np.linalg.norm(data.body(a).xpos - data.body(b).xpos))

    return {
        "height": round(top, 3),
        "hip_to_knee": round(gap("left_hip_pitch_link", "left_knee_link"), 3),
        "knee_to_ankle": round(gap("left_knee_link", "left_ankle_pitch_link"), 3),
        "sole_length": 0.17,  # between the contact points; tests check it
        "centre_of_mass": round(float(data.subtree_com[0][2]), 3),
    }


def sensors() -> dict[str, dict]:
    """Where each sensor's frame is bolted on (metres, in its part's frame)."""
    robot = ET.parse(FOLDER / "g1_29dof_rev_1_0.urdf").getroot()
    out = {}
    for name in SENSORS:
        joint = robot.find(f"joint[@name='{name}_joint']")
        out[name] = {
            "on": joint.find("parent").get("link"),
            "at": [round(float(v), 4) for v in joint.find("origin").get("xyz").split()],
        }
    return out


def main() -> None:
    vendor.fetch("mujoco_menagerie", "unitree_ros")
    result = {
        "kg": weights(),
        "metres": size(),
        "sensors": sensors(),
        "versions": {name: read(name) for name in VERSIONS},
    }
    (RESULTS / "body.json").write_text(json.dumps(result, indent=1) + "\n")
    print(result["kg"], result["metres"], *result["sensors"].items(), sep="\n")
    for name, v in result["versions"].items():
        t = v["torque"]
        print(f"{name:20s} type {v['machine_type']:2d} {v['kg']:5.2f} kg {v['joints']} joints ",
              " ".join(f"{p}:{t.get(p, 0):g}" for p in
                       ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "waist_roll",
                        "shoulder_pitch", "elbow", "wrist_pitch")))  # fmt: skip


if __name__ == "__main__":
    main()
