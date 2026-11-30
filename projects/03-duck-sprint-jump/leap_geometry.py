"""Leap geometry and outcome tests (03 part 2): plain constants, stdlib only.

One source of truth for the run-up + gap + landing tile, shared by the GPU task
(`rfs_sprint_tasks/tasks/leap_terrain.py` loads this file by path) and the CPU chain
(`chain.py`, on 02's `gap_scene` with the sizes below).

Frame: x along the leap, z = 0 on the platform tops. The take-off edge is x_near, the landing
platform's near edge x_far = x_near + w.

    run-up platform   [x_near - RUNUP_LEN, x_near]                    top z = 0
    gap (width w)     (x_near, x_far)                pit floor z = -GAP_DEPTH
    landing platform  [x_far, x_far + LANDING_LEN]  (GPU: fills the tile)  top z = 0
    every part PLATFORM_WIDTH wide (y)

Distances: the LIVE distance d = x_near - (trunk root x), metres, positive before the edge; it
is what the leap policy reads (actor obs 51 = head_command[0], critic obs 66) and what the
planner's run-up R and the switch distance D_SWITCH are measured in.

Outcomes (any pose):
  crossed  at the end of the trial the whole-robot COM is >= CROSS_MARGIN past x_far and the
           trunk is not in the pit (trunk z >= -PIT_MARGIN)
  at rest  crossed, and the whole-robot COM speed has stayed below REST_SPEED for REST_S
"""

from __future__ import annotations

GAP_DEPTH = 0.30  # pit depth below the platform tops (m), as 02
RUNUP_LEN = 1.6  # run-up platform length (m): 0.8 m to 90 % of top speed + the walk-back room
LANDING_LEN = 1.5  # landing platform length (m) on the CPU; the GPU tile's fills the rest
PLATFORM_WIDTH = 1.2  # every part, y (m): the sprint drifts 0.12-0.46 m in 5 s

W_MIN, W_MAX = 0.05, 0.50  # gap width range (m)
TILE_SIZE = (RUNUP_LEN + W_MAX + LANDING_LEN, PLATFORM_WIDTH)  # GPU tile (x, y)
EDGE_X = RUNUP_LEN  # the take-off edge, tile-local x (the tile starts with the run-up)
ORIGIN_BACK = 0.5  # env origin this far behind the edge (default spawns stand on the run-up)

D_SWITCH = 0.4  # sprint -> leap hand-off at live distance <= this (m)
D0_RANGE = (0.25, 0.6)  # GPU: a bank state is placed this far before the edge (m)
DIST_CLIP = (-0.5, 1.0)  # the observed live distance is clipped to this (m)
R_MAX = 1.4  # longest run-up the planner may choose (m)
R_GRID = (0.3, 0.6, 0.9, 1.2, 1.4)  # feasibility table run-ups (m)
W_GRID = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)  # table / eval widths (m)

CROSS_MARGIN = 0.05
REACH_Z = 0.05  # GPU reward v2: reach counts while the whole-robot COM is this high (m)
PIT_MARGIN = 0.03
REST_SPEED = 0.2  # m/s
REST_S = 0.5

# GPU reward v3 (the real jump): geometric touch test on the robot's collision hulls
TOUCH_TOL = 0.005  # a hull point within this of a platform top (or below it) touches (m)
EDGE_SLACK = 0.001  # ... and a face / top-corner touch reaches only this far out over the gap
FACE_DEPTH = 0.005  # a face touch needs the point this far below the platform-top plane (m)
TAKEOFF_WINDOW = (-0.35, 0.08)  # take-off counts with the COM this far from x_near (m)
VZ_CAP = 1.5  # take-off vertical COM speed paid up to this (m/s)

# GPU reward v3 + imitation prior (jump_imitate): the reference (imit_reference.py, the scripted
# standing head-throw jump) takes t_takeoff (0.465 s at 1.75 A, 0.410 s at 1.0 A) from its
# start to take-off. Its phase clock starts the first step the live distance d satisfies
#     d <= IMIT_D_OFFSET + clip(root vx, 0, IMIT_V_CAP) * t_takeoff
# i.e. when a duck holding its speed would reach take-off with the root IMIT_D_OFFSET before
# the edge. IMIT_D_OFFSET: standing with the toe at the edge the root is 3.2 cm behind it (the
# HOME toe, imit_reference toe0) and the program then moves the root 4.1 cm forward by take-off
# (1.75 A; 4.9 cm at 1.0 A), so at v = 0 the clock starts where the CPU program stood and the
# take-off lands ~1 cm past the edge, as on the CPU. IMIT_V_CAP keeps the start inside the CPU
# chain's hand-off distance D_SWITCH (0.03 + 0.8 x 0.465 = 0.40 m): a faster duck starts at
# 0.40 m and must slow down (or compress the program) to take off before the edge.
IMIT_D_OFFSET = 0.03
IMIT_V_CAP = 0.8  # m/s

CMD_TERM = "head_command"
CMD_SLOT = 51  # actor obs index of the live distance (head_command[0], mirror-invariant)
CMD_INDEX = 3  # its index in the 13-value command vector (twist 0-2, head 3-6, body 7-12)


def clip_distance(d: float) -> float:
    lo, hi = DIST_CLIP
    return min(max(float(d), lo), hi)


def gap_width(difficulty: float) -> float:
    """Gap width (m) for a curriculum difficulty in [0, 1], clipped."""
    d = min(max(float(difficulty), 0.0), 1.0)
    return W_MIN + d * (W_MAX - W_MIN)


def crossed(com_x: float, x_far: float, trunk_z: float) -> bool:
    return com_x >= x_far + CROSS_MARGIN and trunk_z >= -PIT_MARGIN


def rest_steps(dt: float) -> int:
    return int(round(REST_S / dt))
