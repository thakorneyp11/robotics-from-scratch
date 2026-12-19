"""The five racers as MJCF, written from one place: `python -m experiments.core.objects` writes
assets/mjcf/<name>.xml (physics + actuators) and assets/mjcf/<name>.json (what the task and the
CPU replay need: actuated joints, how each is commanded, the spawn pose). The GPU task package
(rfs_office_tasks) and the CPU replay both read those two files, so they share one model.

Fair play (the owner's spec): primitives only (boxes, capsules, spheres); one freejoint root
named `base` with no motor on it; motors only on parts the real object has. Every mass, size,
torque and force below is a MODEL INPUT (chosen, not measured); the README lists them as such.

Frame of every object: +x is the lane direction at yaw 0, +z up. Geoms are grey here; renders
recolour them from common.theme by geom name (`*_accent` gets the object's colour).

Stdlib only: the GPU venv imports nothing from the workspace.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field

from .paths import MJCF

GREY = "0.6 0.6 0.6 1"  # placeholder; renders repaint every geom from common.theme
DEG = math.pi / 180
# joint ranges in radians, as written into the MJCF (compiler angle="radian")
R135, R180, R260 = f"{135 * DEG:.6f}", f"{180 * DEG:.6f}", f"{260 * DEG:.6f}"
RBK = f"{-5 * DEG:.6f} {25 * DEG:.6f}"  # chair back: -5 (forward) to 25 deg (recline)
_PLACEHOLDERS = {"{R135}": R135, "{R180}": R180, "{R260}": R260, "{RBK}": RBK}


@dataclass
class Joint:
    name: str
    control: str  # "position" (target in range) or "velocity" (target speed)
    lo: float  # rad or m; for velocity control: -max speed
    hi: float
    effort: float  # N m or N, the actuator's force range (+/-)
    rest: float = 0.0  # spawn position


@dataclass
class Racer:
    name: str
    title: str
    joints: list[Joint]
    spawn_z: float  # root height at spawn, m
    spawn_euler: tuple[float, float, float] = (0.0, 0.0, 0.0)  # deg, xyz
    inputs: dict = field(default_factory=dict)  # human-readable model inputs (README)
    nconmax: int = 32


def _mujoco(name: str, body: str, actuators: str, extra: str = "") -> str:
    for k, v in _PLACEHOLDERS.items():
        body, actuators = body.replace(k, v), actuators.replace(k, v)
    return f"""<mujoco model="{name}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic"/>
  <default>
    <geom rgba="{GREY}" condim="3" priority="1"/>
    <joint armature="0.0005" damping="0.01"/>
  </default>
  <worldbody>
{body}
  </worldbody>
  <actuator>
{actuators}
  </actuator>
{extra}
</mujoco>
"""


# --- laptop ------------------------------------------------------------------------------------
# The spec's laptop: 1.4 kg, 0.31 x 0.22 x 0.016 m closed, lid hinge 0-135 deg, +/-3 N m.
# Hinge along the 0.31 m width (y), at the back edge (x = -0.11); the lid opens upward.
LAPTOP = Racer(
    name="laptop",
    title="Laptop",
    joints=[Joint("lid", "position", 0.0, 135 * DEG, 3.0, rest=0.0)],
    spawn_z=0.0,
    inputs={
        "mass": "1.4 kg (base 1.0, lid 0.4)",
        "size": "0.31 x 0.22 x 0.016 m closed",
        "motor": "lid hinge 0-135 deg, +/-3 N m",
    },  # fmt: skip
)
LAPTOP_XML = _mujoco(
    "laptop",
    """    <body name="base" pos="0 0 0">
      <freejoint name="root"/>
      <geom name="base_body" type="box" size="0.11 0.155 0.005" pos="0 0 0.005" mass="1.0"
            friction="0.6 0.005 0.0001"/>
      <body name="lid" pos="-0.11 0 0.010">
        <joint name="lid" type="hinge" axis="0 -1 0" range="0 {R135}"/>
        <geom name="lid_accent" type="box" size="0.11 0.155 0.003" pos="0.11 0 0.003" mass="0.4"
              friction="0.3 0.005 0.0001"/>
      </body>
    </body>""",
    '    <position name="lid" joint="lid" kp="10" kv="0.5" ctrlrange="0 {R135}" '
    'forcerange="-3 3"/>',
)

# --- stapler -----------------------------------------------------------------------------------
# A desktop stapler: 0.35 kg, 0.17 x 0.04 x 0.06 m. Top arm hinge at the back, opens 0-180 deg
# (real staplers open flat for tacking), +/-0.7 N m (about the laptop's 2 N m per kg).
STAPLER = Racer(
    name="stapler",
    title="Stapler",
    joints=[Joint("arm", "position", 0.0, 180 * DEG, 0.7, rest=0.0)],
    spawn_z=0.0,
    inputs={
        "mass": "0.35 kg (base 0.15, arm 0.2)",
        "size": "0.17 x 0.04 x 0.06 m",
        "motor": "top arm hinge 0-180 deg, +/-0.7 N m",
    },  # fmt: skip
)
STAPLER_XML = _mujoco(
    "stapler",
    """    <body name="base" pos="0 0 0">
      <freejoint name="root"/>
      <geom name="base_body" type="box" size="0.085 0.02 0.006" pos="0 0 0.006" mass="0.12"
            friction="0.5 0.005 0.0001"/>
      <geom name="base_post" type="box" size="0.012 0.016 0.014" pos="-0.073 0 0.026" mass="0.03"/>
      <body name="arm" pos="-0.08 0 0.04">
        <joint name="arm" type="hinge" axis="0 -1 0" range="0 {R180}"/>
        <geom name="arm_accent" type="box" size="0.082 0.018 0.01" pos="0.082 0 0.0" mass="0.2"
              friction="0.4 0.005 0.0001"/>
      </body>
    </body>""",
    '    <position name="arm" joint="arm" kp="3" kv="0.15" ctrlrange="0 {R180}" '
    'forcerange="-0.7 0.7"/>',
)

# --- filing cabinet ----------------------------------------------------------------------------
# An empty steel 3-drawer cabinet: 0.47 W x 0.62 D x 1.0 H m, 30.5 kg (shell 20, drawers 3.5
# each). Drawers slide out of the front (+x) up to 0.45 m. DRAWER_N: the drawer motor force,
# a model input. It was +/-60 N for the pilot and the first full run (race_filing_cabinet_*_s42),
# which never learned to move on the CPU replay; the owner chose +/-150 N for the retrain.
DRAWER_N = 150.0
_DRAWER_Z = (0.17, 0.5, 0.83)
CABINET = Racer(
    name="filing_cabinet",
    title="Filing cabinet",
    joints=[Joint(f"drawer{i}", "position", 0.0, 0.45, DRAWER_N, rest=0.0) for i in range(3)],
    spawn_z=0.0,
    inputs={"mass": "30.5 kg (shell 20, three drawers 3.5 each)",
            "size": "0.47 x 0.62 x 1.0 m",
            "motor": f"3 drawer slides 0-0.45 m, +/-{DRAWER_N:.0f} N each (was +/-60 N)"},
    nconmax=48,
)  # fmt: skip
_drawers = "\n".join(
    f"""      <body name="drawer{i}" pos="0 0 {z}">
        <joint name="drawer{i}" type="slide" axis="1 0 0" range="0 0.45"/>
        <geom name="drawer{i}_box" type="box" size="0.28 0.21 0.13" pos="0 0 0" mass="3.0"/>
        <geom name="drawer{i}_accent" type="box" size="0.012 0.225 0.145" pos="0.322 0 0"
              mass="0.5"/>
      </body>"""
    for i, z in enumerate(_DRAWER_Z)
)
CABINET_XML = _mujoco(
    "filing_cabinet",
    f"""    <body name="base" pos="0 0 0">
      <freejoint name="root"/>
      <geom name="shell" type="box" size="0.31 0.235 0.5" pos="0 0 0.5" mass="20"
            friction="0.5 0.005 0.0001"/>
{_drawers}
    </body>""",
    "\n".join(
        f'    <position name="drawer{i}" joint="drawer{i}" kp="600" kv="60" ctrlrange="0 0.45" '
        f'forcerange="-{DRAWER_N:.0f} {DRAWER_N:.0f}"/>'
        for i in range(3)
    ),
)

# --- office chair ------------------------------------------------------------------------------
# The spec's MJX-friendly chair: 12.25 kg, 5-star base 0.7 m across, seat 0.5 m high. Seat spin
# (unlimited, velocity-commanded, +/-4 N m) and back tilt (-5 to 25 deg, +/-40 N m); the gas
# lift is locked (no joint). Five passive casters: swivel (z) + roll; sphere wheels r 0.025
# with <exclude> wheel-vs-base (the spec found the wheels jammed against the spokes without it).
_R_SPOKE, _N_CASTER = 0.33, 5
CHAIR = Racer(
    name="office_chair",
    title="Office chair",
    joints=[
        Joint("seat_spin", "velocity", -8.0, 8.0, 4.0, rest=0.0),
        Joint("back_tilt", "position", -5 * DEG, 25 * DEG, 40.0, rest=0.0),
    ],
    spawn_z=0.0,
    inputs={"mass": "12.25 kg (base 5, casters 0.15 each, seat 4, back 2.5)",
            "size": "5-star base 0.7 m across, seat 0.5 m high",
            "motor": "seat spin (unlimited) +/-4 N m, back tilt -5 to 25 deg +/-40 N m; "
                     "gas lift locked; casters passive"},
    nconmax=48,
)  # fmt: skip


def _caster(k: int) -> str:
    a = 360.0 * k / _N_CASTER
    x, y = _R_SPOKE * math.cos(a * DEG), _R_SPOKE * math.sin(a * DEG)
    return f"""      <geom name="spoke{k}" type="capsule" fromto="0 0 0.09 {x:.4f} {y:.4f} 0.075"
            size="0.018" mass="0.6"/>
      <body name="fork{k}" pos="{x:.4f} {y:.4f} 0.06">
        <joint name="swivel{k}" type="hinge" axis="0 0 1" damping="0.002"/>
        <geom name="fork{k}" type="capsule" fromto="0 0 0.012 -0.025 0 -0.01" size="0.008"
              mass="0.05" contype="0" conaffinity="0"/>
        <body name="wheel{k}" pos="-0.025 0 -0.035">
          <joint name="roll{k}" type="hinge" axis="0 1 0" damping="0.001"/>
          <geom name="wheel{k}" type="sphere" size="0.025" mass="0.1" friction="0.8 0.005 0.0001"/>
        </body>
      </body>"""


CHAIR_XML = _mujoco(
    "office_chair",
    f"""    <body name="base" pos="0 0 0">
      <freejoint name="root"/>
      <geom name="hub" type="box" size="0.05 0.05 0.03" pos="0 0 0.09" mass="1.0"/>
      <geom name="column" type="capsule" fromto="0 0 0.12 0 0 0.42" size="0.025" mass="1.0"/>
{chr(10).join(_caster(k) for k in range(_N_CASTER))}
      <body name="seat" pos="0 0 0.45">
        <joint name="seat_spin" type="hinge" axis="0 0 1" damping="0.05"/>
        <geom name="seat_accent" type="box" size="0.24 0.24 0.04" pos="0 0 0.04" mass="4.0"/>
        <body name="back" pos="-0.22 0 0.08">
          <joint name="back_tilt" type="hinge" axis="0 -1 0" range="{RBK}"/>
          <geom name="back_post" type="box" size="0.015 0.04 0.08" pos="-0.02 0 0.06" mass="0.5"/>
          <geom name="back_accent" type="box" size="0.03 0.22 0.2" pos="-0.03 0 0.32" mass="2.0"/>
        </body>
      </body>
    </body>""",
    "\n".join([
        '    <velocity name="seat_spin" joint="seat_spin" kv="2" ctrlrange="-8 8" '
        'forcerange="-4 4"/>',
        '    <position name="back_tilt" joint="back_tilt" kp="200" kv="13" ctrlrange="{RBK}" '
        'forcerange="-40 40"/>',
    ]),
    "  <contact>\n"
    + "\n".join(f'    <exclude body1="base" body2="wheel{k}"/>' for k in range(_N_CASTER))
    + "\n  </contact>",
)  # fmt: skip

# --- cardboard box -----------------------------------------------------------------------------
# A shipping box: 0.40 L x 0.30 W x 0.30 H m, 0.61 kg (body 0.45, flaps 0.04 each). Four top
# flaps (depth 0.15 m = W/2) hinged on the top edges, open outward 0-260 deg from closed
# (90 = standing up, 180 = flat outward, 260 = folded down the outside), +/-0.3 N m each
# (about 2 N m per kg). Spawns open-side up with the flaps standing (90 deg).
_L, _W, _H, _T, _FD = 0.20, 0.15, 0.30, 0.004, 0.15  # half L, half W, height, wall, flap depth
BOX = Racer(
    name="cardboard_box",
    title="Cardboard box",
    joints=[
        Joint(f"flap_{s}", "position", 0.0, 260 * DEG, 0.3, rest=90 * DEG)
        for s in ("front", "back", "left", "right")
    ],  # fmt: skip
    spawn_z=0.0,
    inputs={
        "mass": "0.61 kg (body 0.45, four flaps 0.04 each)",
        "size": "0.40 x 0.30 x 0.30 m",
        "motor": "4 flap hinges 0-260 deg from closed, +/-0.3 N m each",
    },  # fmt: skip
    nconmax=48,
)


def _flap(side: str, hinge_pos: str, axis: str, geom_pos: str, size: str) -> str:
    return f"""      <body name="flap_{side}" pos="{hinge_pos}">
        <joint name="flap_{side}" type="hinge" axis="{axis}" range="0 {R260}"/>
        <geom name="flap_{side}_accent" type="box" size="{size}" pos="{geom_pos}" mass="0.04"
              friction="0.5 0.005 0.0001"/>
      </body>"""


# closed = flat over the opening; each hinge axis is chosen so +angle swings the flap up and out
_FLAPS = "\n".join([
    _flap("front", f"{_L} 0 {_H}", "0 1 0", f"{-_FD / 2} 0 {_T / 2}", f"{_FD / 2} {_W} {_T / 2}"),
    _flap("back", f"{-_L} 0 {_H}", "0 -1 0", f"{_FD / 2} 0 {_T / 2}", f"{_FD / 2} {_W} {_T / 2}"),
    _flap("left", f"0 {_W} {_H}", "-1 0 0", f"0 {-_FD / 2} {_T / 2}", f"{_L} {_FD / 2} {_T / 2}"),
    _flap("right", f"0 {-_W} {_H}", "1 0 0", f"0 {_FD / 2} {_T / 2}", f"{_L} {_FD / 2} {_T / 2}"),
])  # fmt: skip
_walls = f"""      <geom name="bottom" type="box" size="{_L} {_W} {_T}" pos="0 0 {_T}" mass="0.13"
            friction="0.5 0.005 0.0001"/>
      <geom name="wall_front" type="box" size="{_T} {_W} {_H / 2}" pos="{_L - _T} 0 {_H / 2}"
            mass="0.08"/>
      <geom name="wall_back" type="box" size="{_T} {_W} {_H / 2}" pos="{-_L + _T} 0 {_H / 2}"
            mass="0.08"/>
      <geom name="wall_left" type="box" size="{_L} {_T} {_H / 2}" pos="0 {_W - _T} {_H / 2}"
            mass="0.08"/>
      <geom name="wall_right" type="box" size="{_L} {_T} {_H / 2}" pos="0 {-_W + _T} {_H / 2}"
            mass="0.08"/>"""
_flap_pairs = [("front", "left"), ("front", "right"), ("back", "left"), ("back", "right"),
               ("front", "back"), ("left", "right")]  # fmt: skip
BOX_XML = _mujoco(
    "cardboard_box",
    f"""    <body name="base" pos="0 0 0">
      <freejoint name="root"/>
{_walls}
{_FLAPS}
    </body>""",
    "\n".join(
        f'    <position name="flap_{s}" joint="flap_{s}" kp="1.5" kv="0.02" ctrlrange="0 {R260}" '
        f'forcerange="-0.3 0.3"/>'
        for s in ("front", "back", "left", "right")
    ),
    "  <contact>\n"
    + "\n".join(f'    <exclude body1="flap_{a}" body2="flap_{b}"/>' for a, b in _flap_pairs)
    + "\n  </contact>",
)

# --- looks (films only) --------------------------------------------------------------------------
# What each part is made of, and the detail parts a film adds on top of the physics: a keyboard,
# a gas lift, drawer handles. Never written into assets/mjcf/ (the GPU task and the CPU eval
# read those); world.build(..., look=...) adds the parts to the bodies named here with no
# contact and no mass, so a film's physics is the race's physics (tests/test_looks.py).
# A part is (body, name, type, size, pos, material) with pos in the body's frame, or for a
# capsule (body, name, "capsule", radius, fromto, material). Materials map to colours in
# world.LOOKS (theme greys, or theme.OBJECT_MATERIALS).
MATERIALS = {
    "laptop": {"base_body": "aluminium", "lid_accent": "aluminium"},
    "stapler": {"base_body": "plastic", "base_post": "plastic", "arm_accent": "red"},
    "filing_cabinet": {"shell": "steel", **{f"drawer{i}_box": "steel_dark" for i in range(3)},
                       **{f"drawer{i}_accent": "steel" for i in range(3)}},
    "office_chair": {"hub": "plastic", "column": "chrome",
                     **{f"spoke{k}": "plastic" for k in range(_N_CASTER)},
                     **{f"fork{k}": "chrome" for k in range(_N_CASTER)},
                     **{f"wheel{k}": "plastic" for k in range(_N_CASTER)},
                     "seat_accent": "plastic", "back_post": "plastic", "back_accent": "plastic"},
    "cardboard_box": {g: "cardboard" for g in ("bottom", "wall_front", "wall_back", "wall_left",
                                               "wall_right", "flap_front_accent",
                                               "flap_back_accent", "flap_left_accent",
                                               "flap_right_accent")},
}  # fmt: skip


def _box(body, name, size, pos, mat):
    return (body, name, "box", size, pos, mat)


def _cap(body, name, r, fromto, mat):
    return (body, name, "capsule", (r,), fromto, mat)


# laptop: keyboard well with five key rows, trackpad, hinge barrel; screen and bezel inside the
# lid (its -z face, which faces up once the lid opens), a mark on the lid's back
_LAPTOP_PARTS = [
    _box("base", "deck", (0.05, 0.135, 0.0003), (-0.048, 0, 0.0101), "aluminium_dark"),
    *[_box("base", f"keys{i}", (0.0065, 0.128, 0.0004), (-0.086 + 0.019 * i, 0, 0.0104), "plastic")
      for i in range(5)],
    _box("base", "trackpad", (0.03, 0.05, 0.0003), (0.058, 0, 0.0101), "aluminium_dark"),
    _cap("base", "hinge", 0.0045, (-0.106, -0.13, 0.0095, -0.106, 0.13, 0.0095), "aluminium_dark"),
    _box("lid", "bezel", (0.105, 0.15, 0.0003), (0.11, 0, -0.0003), "plastic"),
    _box("lid", "screen", (0.088, 0.135, 0.0003), (0.118, 0, -0.0006), "screen"),
    _box("lid", "mark", (0.018, 0.018, 0.0003), (0.11, 0, 0.0062), "chrome"),
]  # fmt: skip
# stapler: chrome strip along the top of the arm, nose cap, hinge pin, anvil plate, rubber foot
_STAPLER_PARTS = [
    _box("arm", "strip", (0.064, 0.0085, 0.0008), (0.09, 0, 0.0104), "chrome"),
    _box("arm", "nose", (0.007, 0.0188, 0.0105), (0.158, 0, 0), "plastic"),
    _cap("arm", "pin", 0.0055, (0, -0.0185, 0, 0, 0.0185, 0), "chrome"),
    _box("base", "anvil", (0.014, 0.0095, 0.0006), (0.068, 0, 0.0122), "chrome"),
    _box("base", "foot", (0.086, 0.0205, 0.0015), (0, 0, 0.0015), "screen"),
]  # fmt: skip
# filing cabinet: per drawer a bar handle on two posts and a label holder with its card; a
# plinth under the bottom drawer and a top plate
_CABINET_PARTS = [
    _box("base", "plinth", (0.004, 0.225, 0.012), (0.312, 0, 0.013), "steel_dark"),
    _box("base", "top", (0.312, 0.237, 0.004), (0, 0, 1.0035), "steel_dark"),
]
for _i in range(3):
    _CABINET_PARTS += [
        _cap(f"drawer{_i}", f"handle{_i}", 0.008, (0.352, -0.075, 0.075, 0.352, 0.075, 0.075),
             "chrome"),
        _box(f"drawer{_i}", f"post{_i}a", (0.009, 0.006, 0.006), (0.341, -0.068, 0.075), "chrome"),
        _box(f"drawer{_i}", f"post{_i}b", (0.009, 0.006, 0.006), (0.341, 0.068, 0.075), "chrome"),
        _box(f"drawer{_i}", f"holder{_i}", (0.0012, 0.055, 0.026), (0.3346, 0, 0.0), "chrome"),
        _box(f"drawer{_i}", f"label{_i}", (0.0014, 0.047, 0.019), (0.3348, 0, 0.0), "paper"),
    ]  # fmt: skip
# office chair: fabric cushions on the seat and the back, a mechanism plate, two armrests, a
# plastic shroud over the gas lift, a cap on the hub
_CHAIR_PARTS = [
    _box("seat", "cushion", (0.232, 0.232, 0.02), (0, 0, 0.066), "fabric"),
    _box("seat", "mech", (0.085, 0.09, 0.016), (0, 0, -0.008), "plastic"),
    _box("back", "pad", (0.008, 0.205, 0.185), (0.004, 0, 0.32), "fabric"),
    _cap("base", "shroud", 0.031, (0, 0, 0.13, 0, 0, 0.27), "plastic"),
    _box("base", "cap", (0.062, 0.062, 0.012), (0, 0, 0.115), "plastic"),
]
for _s, _y in (("l", 0.215), ("r", -0.215)):
    _CHAIR_PARTS += [
        _box("seat", f"arm_post_{_s}", (0.014, 0.012, 0.078), (-0.01, _y, 0.158), "plastic"),
        _box("seat", f"arm_pad_{_s}", (0.11, 0.026, 0.012), (0.01, _y, 0.248), "plastic"),
    ]  # fmt: skip
# cardboard box: darker folded edges up the corners, a strip of tape down the front and back
# walls from the open top, a shipping label on one side
_BOX_PARTS = [
    *[_cap("base", f"edge{i}", 0.0035, (sx * _L, sy * _W, 0.004, sx * _L, sy * _W, _H),
           "cardboard_edge") for i, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)])],
    _box("base", "tape_front", (0.0006, 0.03, 0.06), (_L + 0.0006, 0, _H - 0.06), "tape"),
    _box("base", "tape_back", (0.0006, 0.03, 0.06), (-_L - 0.0006, 0, _H - 0.06), "tape"),
    # the inside a shade darker, so the open top reads as open under even light
    _box("base", "in_bottom", (_L - 2 * _T, _W - 2 * _T, 0.0004), (0, 0, 2 * _T + 0.0004),
         "cardboard_edge"),
    *[_box("base", f"in_{side}", (0.0004, _W - 2 * _T, _H / 2 - _T),
           (sx * (_L - 2 * _T - 0.0004), 0, _H / 2 + _T), "cardboard_edge")
      for side, sx in (("front", 1), ("back", -1))],
    *[_box("base", f"in_{side}", (_L - 2 * _T, 0.0004, _H / 2 - _T),
           (0, sy * (_W - 2 * _T - 0.0004), _H / 2 + _T), "cardboard_edge")
      for side, sy in (("left", 1), ("right", -1))],
    # each flap's inner face (its -z side: up and inward once the flap stands open)
    _box("flap_front", "in_flap_front", (_FD / 2, _W, 0.0004), (-_FD / 2, 0, -0.0004),
         "cardboard_edge"),
    _box("flap_back", "in_flap_back", (_FD / 2, _W, 0.0004), (_FD / 2, 0, -0.0004),
         "cardboard_edge"),
    _box("flap_left", "in_flap_left", (_L, _FD / 2, 0.0004), (0, -_FD / 2, -0.0004),
         "cardboard_edge"),
    _box("flap_right", "in_flap_right", (_L, _FD / 2, 0.0004), (0, _FD / 2, -0.0004),
         "cardboard_edge"),
    _box("base", "label", (0.055, 0.0006, 0.04), (0.06, -_W - 0.0006, 0.16), "paper"),
    _box("base", "label_bar", (0.04, 0.0008, 0.004), (0.06, -_W - 0.0008, 0.175), "screen"),
]  # fmt: skip
DETAILS = {"laptop": _LAPTOP_PARTS, "stapler": _STAPLER_PARTS, "filing_cabinet": _CABINET_PARTS,
           "office_chair": _CHAIR_PARTS, "cardboard_box": _BOX_PARTS}  # fmt: skip

RACERS = {r.name: (r, x) for r, x in [(LAPTOP, LAPTOP_XML), (CHAIR, CHAIR_XML),
                                      (STAPLER, STAPLER_XML), (CABINET, CABINET_XML),
                                      (BOX, BOX_XML)]}  # fmt: skip
ORDER = ("laptop", "office_chair", "stapler", "filing_cabinet", "cardboard_box")


def meta(r: Racer) -> dict:
    return asdict(r)


def write(out=MJCF) -> list:
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in ORDER:
        r, xml = RACERS[name]
        (out / f"{name}.xml").write_text(xml)
        (out / f"{name}.json").write_text(json.dumps(meta(r), indent=1) + "\n")
        paths += [out / f"{name}.xml", out / f"{name}.json"]
    return paths


if __name__ == "__main__":
    for p in write():
        print(p)
