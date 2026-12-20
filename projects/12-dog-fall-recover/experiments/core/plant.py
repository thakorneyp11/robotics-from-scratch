"""11's simulated dog, made solid: its legs, arm and trunk can no longer pass through each other.

In the maker's model nothing on the dog touches anything else on the dog, which is harmless while it
stands and wrong while it folds up on the floor. Here the parts that can meet push each other
away. Each part's convex hull stands in for its surface. That is nearly exact for legs, wheels, arm
and gripper, and wrong for the trunk, whose hull fills the hollows the legs move in, so boxes
measured on its mesh stand in for that one. ``tests/test_plant.py`` holds these shapes to 10's
test on the real surfaces.
"""

import mujoco
from rfs11.core import plant

PARTS = ("hip", "thigh", "calf", "wheel")
ARM = ("arm_thigh", "arm_calf", "hand_left", "hand_right")
# boxes in the trunk's frame (its nose points to -x there): centre, half sizes, m
TRUNK = {
    "trunk_front": ((-0.072, 0.0, -0.0155), (0.011, 0.028, 0.0285)),
    "trunk_rear": ((0.045, 0.0, -0.019), (0.106, 0.026, 0.018)),
    "trunk_sides": ((0.045, 0.0, -0.019), (0.106, 0.032, 0.018)),  # its full width, for the calves
}
GAP = 0.001  # m at which two parts start to push each other away


def meeting_pairs() -> list[tuple[str, str]]:
    """Every two parts the joint ranges let meet."""
    out = []
    for side in "lr":
        front, rear = f"f{side}", f"b{side}"
        out += [(f"{front}_{a}", f"{rear}_{b}") for a in PARTS for b in PARTS]
    for end in "fb":
        left, right = f"{end}l", f"{end}r"
        out += [(f"{left}_{a}", f"{right}_{b}") for a in PARTS[1:] for b in PARTS[1:]]
    for leg in ("fl", "fr", "br", "bl"):
        out.append((f"{leg}_hip", f"{leg}_wheel"))
        out += [(f"{leg}_{p}", a) for p in PARTS for a in ARM]
        out += [(f"{leg}_calf", box) for box in ("trunk_front", "trunk_sides")]
    out += [("fl_thigh", "trunk_front"), ("fr_thigh", "trunk_front")]
    out += [(a, box) for a in ARM[1:] for box in ("trunk_front", "trunk_rear")]
    return out + [("arm_base", "hand_left"), ("arm_base", "hand_right")]


def dog_spec() -> mujoco.MjSpec:
    spec = plant.dog_spec()
    trunk = spec.body("base_model")
    for name, (pos, size) in TRUNK.items():
        trunk.add_geom(
            name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size,
            contype=0, conaffinity=0, density=0, group=4,
        )  # fmt: skip
    name = lambda part: part if part in TRUNK else f"{part}_collision"  # noqa: E731
    for a, b in meeting_pairs():
        spec.add_pair(
            geomname1=name(a), geomname2=name(b), condim=1, margin=GAP, gap=0.0,
            solref=[0.01, 1.0], solimp=[0.9, 0.95, 0.001, 0.5, 2.0],
        )  # fmt: skip
    return spec
