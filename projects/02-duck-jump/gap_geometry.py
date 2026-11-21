"""Gap-jump terrain geometry (phase 2c): plain constants, stdlib only.

One source of truth for the two-platform gap tile, shared by
``rfs_duck_tasks/tasks/gap_terrain.py`` (the mjlab SubTerrainCfg; a test checks
that the two agree) and by CPU-side code (perception, eval) that must not import
mjlab.

Frame: x and z are relative to the env origin of the tile, which sits on the TOP
surface of the take-off platform (z = 0 there, and z = 0 in the world: the platform
tops are the world's ground level). The duck jumps along +x; y is centred on the tile.

    take-off platform   x in [EDGE_X - PLATFORM_LEN, EDGE_X],          top z = 0
    gap (width w)       x in (EDGE_X, EDGE_X + w),   pit floor z = -GAP_DEPTH
    landing platform    x in [EDGE_X + w, EDGE_X + PLATFORM_LEN + W_MAX], top z = 0

The landing platform fills the rest of the tile, so it is PLATFORM_LEN long at W_MAX
and PLATFORM_LEN + (W_MAX - w) long otherwise; tiles abut along x (mjlab lays the
curriculum rows out along x), so the landing platform runs on into the next tile's
take-off platform. The pit floor spans the whole tile.

Gap width w = W_MIN + difficulty * (W_MAX - W_MIN), difficulty in [0, 1]. mjlab draws a
tile's difficulty uniformly inside its row, so a tile's width is NOT a function of its
level: the env reads the far edge of its own tile from the terrain's flat patch
FAR_EDGE_PATCH.

Policy command (constant over an episode, v0 = the true gap): the actor's head_command
term (actor obs slots 51..54, critic obs slots 66..69) carries [w, d, 0, 0] * CMD_SCALE.
Slots 51 and 52 (neck_pitch, head_pitch) are sagittal, so the bilateral mirror leaves them
unchanged; their warm-start normaliser std is about 0.54, so metres need no rescaling.
"""

from __future__ import annotations

# Pit depth below the platform tops (m). A miss visibly falls in.
GAP_DEPTH = 0.30

# Gap width range (m). W_MIN = 0 is a flat floor with a seam. W_MAX = 0.30 sits
# above anything measured so far: the step-0 open-loop best horizontal distance
# is 12.5 cm at 1.0 A and 17.2 cm at 1.75 A (ceiling.py), so some widths should
# stay infeasible and refusals have something to learn from.
W_MIN = 0.0
W_MAX = 0.30

# Length of each platform along x, and width of the tile along y (m).
PLATFORM_LEN = 0.50
PLATFORM_WIDTH = 0.60

# x of the take-off edge relative to the env origin (m). The origin is the
# nominal stance point, a little behind the edge.
EDGE_X = 0.10

# Spawn distance from the front of the feet (toe) to the take-off edge (m). v1 used
# (0.02, 0.10): success needs the foot site 1 cm past the far edge, i.e. d + w + 4.4 cm of
# travel, so even w ~ 0 asked for 6-14 cm (the 1.0 A open-loop long jump is 12.5 cm) and
# after 300 iterations successes stayed ~1 %, the curriculum stuck at level 0. The planner
# stops within ~6 mm of its target (gap_trial), so the take-off can start close to the edge.
D_RANGE = (0.005, 0.04)

# Tile size (x, y): take-off + widest gap + landing (m).
TILE_SIZE = (2 * PLATFORM_LEN + W_MAX, PLATFORM_WIDTH)

# Feet of the groundcontact + backlash Microduck at HOME, x relative to the trunk root
# (measured: foot collision mesh vertices after mj_forward, both feet): toe +0.034, heel
# -0.020. The spawn puts the trunk root at EDGE_X - d - TOE_X.
TOE_X = 0.034
HEEL_X = 0.020

# Success, shared by the GPU task (mdp_gap.py) and the CPU checks (gap_trial.py, replay.py):
# both feet past the far edge, standing (tilt < 30 deg, trunk above SUCCESS_MIN_TRUNK_Z), for
# HOLD_S of GROUNDED steps (a foot touching) in an unbroken run of standing-on-the-far-side
# steps. A step without foot contact neither counts nor breaks the run (contact flicker).
SUCCESS_MIN_TRUNK_Z = 0.08  # standing trunk is ~0.115; below 0.08 is a crouch / sprawl
HOLD_S = 0.5


def hold_steps(on, grounded) -> int:
    """Longest success hold, in grounded steps: `on` (standing past the edge) and `grounded`
    are per-step bools. The counter adds `grounded` while `on` and resets when not `on`."""
    best = cur = 0
    for o, g in zip(on, grounded, strict=True):
        cur = cur + int(bool(g)) if o else 0
        best = max(best, cur)
    return best


# Name of the terrain flat patch holding each tile's far edge (x_far, y_mid, 0).
FAR_EDGE_PATCH = "gap_far_edge"

# Command encoding (see the module docstring).
CMD_TERM = "head_command"
CMD_WIDTH_SLOT = 51  # actor obs index of w
CMD_DIST_SLOT = 52  # actor obs index of d
CMD_SCALE = 1.0


def gap_width(difficulty: float) -> float:
    """Gap width (m) for a difficulty in [0, 1], clipped."""
    d = min(max(float(difficulty), 0.0), 1.0)
    return W_MIN + d * (W_MAX - W_MIN)


def far_edge_x(width: float) -> float:
    """x of the landing platform's near edge relative to the env origin (m)."""
    return EDGE_X + float(width)
