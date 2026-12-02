"""Leap MDP terms (03 part 2): bank reset, live distance, rewards, terminations, curriculum.

Per-env state env._leap (lazily created), advanced once per control step by `_update`
(step-guarded on common_step_counter, as 02's gap state), whichever term reads it first:

    x_near, x_far, w  the take-off edge, the landing platform's near edge, the gap width (world)
    best    the record of whole-robot COM progress past the take-off edge,
            clamp(com_x - x_near, 0, w + CROSS_MARGIN): nothing before the edge (stopping short
            pays 0), nothing beyond 5 cm past the far edge (running on after landing pays 0)
    gain    this step's rise of best
    rest    control steps in an unbroken run of "crossed" (COM >= CROSS_MARGIN past x_far, trunk
            not in the pit) with trunk speed below REST_SPEED
    landed  latched once rest reaches REST_S: crossed and at rest ("stays on the platform")
    crossed this step's crossed test (the curriculum reads it at the episode's end)
    bank_idx  the bank state each env started from (the hand-off term restores its last action)

Reward v3 (the real jump: "reward v3" section below) keeps its own keys in the same dict,
advanced by `_update_jump` (its own step guard); the v2 terms never read or advance them.

The bank (record_bank.py) holds sprint states from a standing start, in the frame of the
sprint's own spawn heading: root (progress, lateral, z), the root quaternion with the spawn yaw
taken out, world linear velocity rotated by -spawn yaw, body angular velocity and all joint
qpos / qvel as recorded, plus the last action. The reset event puts the root at live distance
d0 ~ U(d0_range) before the edge, on the tile's centre line +/- y_noise (the recorded lateral
drift is dropped), heading as recorded (the sprint's yaw drift) + noise.

Sign convention (microduck_rl AGENTS.md): costs >= 0 with a negative weight, rewards >= 0 with a
positive weight.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from rfs_duck_tasks.tasks.mdp import _com_z, _trunk_z

from rfs_sprint_tasks.tasks.leap_terrain import FAR_EDGE_PATCH, geometry

_ROBOT = SceneEntityCfg("robot")
X_SCALE = 0.05  # one progress unit per 5 cm (02's gap_progress scale)


# --- state -----------------------------------------------------------------------------------
def leap_state(env) -> dict:
    if not hasattr(env, "_leap"):
        n, dev = env.num_envs, env.device
        z = torch.zeros(n, device=dev)
        f = torch.zeros(n, dtype=torch.bool, device=dev)
        terrain = getattr(env.scene, "terrain", None)
        levels = getattr(terrain, "terrain_levels", None)
        env._leap = {
            "x_near": z.clone(), "x_far": z.clone(), "w": z.clone(), "d0": z.clone(),
            "best": z.clone(), "gain": z.clone(),
            "rest": torch.zeros(n, dtype=torch.long, device=dev),
            "landed": f.clone(), "landed_paid": f.clone(), "crossed": f.clone(),
            "crossed_ever": f.clone(),
            "explore": f.clone(),
            "bank_idx": torch.zeros(n, dtype=torch.long, device=dev),
            "level": levels.clone() if levels is not None
            else torch.zeros(n, dtype=torch.long, device=dev),
            "last_step": -1,
        }  # fmt: skip
        env._leap.update(_jump_keys(n, dev))
        env._leap.update(_imit_keys(n, dev))
    return env._leap


# reward v3 state (the real jump, `_update_jump`); v2 never reads or advances these
_JUMP_FLOAT = ("prev_com_z", "jbest", "jgain", "to_new", "to_pending", "to_retract", "vz_kept",
               "sp_to", "sp_new", "sp_pending", "sp_retract", "sp_kept", "sp_total")  # fmt: skip
_JUMP_NAN = ("vz_to", "takeoff_x")
_JUMP_BOOL = ("touching", "airborne", "prev_touch", "flight_valid", "jumped", "clear_new",
              "jlanded_paid", "land")  # fmt: skip
_JUMP_LONG = ("kind", "first_touch_kind", "n_takeoff", "n_valid", "air_steps", "prev_kind", "code",
              "far_code")  # fmt: skip


def _jump_keys(n: int, dev) -> dict:
    out = {k: torch.zeros(n, device=dev) for k in _JUMP_FLOAT}
    out.update({k: torch.full((n,), math.nan, device=dev) for k in _JUMP_NAN})
    out.update({k: torch.zeros(n, dtype=torch.bool, device=dev) for k in _JUMP_BOOL})
    out.update({k: torch.zeros(n, dtype=torch.long, device=dev) for k in _JUMP_LONG})
    out["fresh"] = torch.ones(n, dtype=torch.bool, device=dev)
    out["jlast_step"] = -1
    return out


def _reset_jump_keys(s: dict, ids: torch.Tensor) -> None:
    for k in _JUMP_FLOAT:
        s[k][ids] = 0.0
    for k in _JUMP_NAN:
        s[k][ids] = math.nan
    for k in _JUMP_BOOL:
        s[k][ids] = False
    for k in _JUMP_LONG:
        s[k][ids] = 0
    s["fresh"][ids] = True


def _com_x(asset) -> torch.Tensor:
    return torch.nan_to_num(asset.data.data.subtree_com[:, asset.indexing.root_body_id, 0])


def live_distance(env, asset) -> torch.Tensor:
    """x_near - trunk root x (m): positive before the edge."""
    s = leap_state(env)
    return s["x_near"] - torch.nan_to_num(asset.data.root_link_pos_w[:, 0], nan=0.0)


def _update(env, asset) -> dict:
    s = leap_state(env)
    step = int(env.common_step_counter)
    if step == s["last_step"]:
        return s
    s["last_step"] = step
    com_x = _com_x(asset)
    p = torch.minimum(com_x - s["x_near"], s["w"] + geometry.CROSS_MARGIN).clamp(min=0.0)
    # v2: reach counts only while the whole-robot COM is still REACH_Z above the platform tops,
    # so a longer / higher flight pays more even on a miss (v1, pilot: rise 0 cm in 20/20 CPU
    # trials; a miss netted -5 however far it got, so nothing paid for lift)
    high = _com_z(env, asset) >= geometry.REACH_Z
    p = torch.where(high, p, s["best"])
    s["gain"] = (p - s["best"]).clamp(min=0.0)
    s["best"] = torch.maximum(s["best"], p)
    crossed = (com_x >= s["x_far"] + geometry.CROSS_MARGIN) & (
        _trunk_z(env, asset) >= -geometry.PIT_MARGIN
    )
    speed = torch.nan_to_num(asset.data.root_link_lin_vel_w.norm(dim=-1), nan=1e3)
    calm = crossed & (speed < geometry.REST_SPEED)
    s["rest"] = torch.where(calm, s["rest"] + 1, torch.zeros_like(s["rest"]))
    s["landed"] = s["landed"] | (s["rest"] >= geometry.rest_steps(env.step_dt))
    s["crossed"] = crossed
    # latched: crossed once, even if the duck then runs on into the next tile's gap (at 1.75 A
    # a 4 s episode covers more than the 3.4 m to it); the curriculum and the eval read this
    s["crossed_ever"] = s["crossed_ever"] | crossed
    return s


# --- observation -----------------------------------------------------------------------------
def leap_command(env, zero: bool = False, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(N, 4) in the head_command slots: [live distance clipped to DIST_CLIP, 0, 0, 0]. Slot 0
    of the term is actor obs 51 (neck_pitch: mirror-invariant), critic obs 66. `zero` (eval):
    all zero, what the sprint was trained with (the iteration-0 baseline)."""
    out = torch.zeros(env.num_envs, 4, device=env.device)
    if not zero:
        lo, hi = geometry.DIST_CLIP
        out[:, 0] = live_distance(env, env.scene[asset_cfg.name]).clamp(lo, hi)
    return out


# --- rewards ---------------------------------------------------------------------------------
def leap_progress(env, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Rises of the progress record past the take-off edge: one unit per X_SCALE metres."""
    s = _update(env, env.scene[asset_cfg.name])
    return s["gain"] / (env.step_dt * X_SCALE)


def leap_landed(env, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """One unit, once, when the duck has crossed and stayed at rest for REST_S (any pose)."""
    s = _update(env, env.scene[asset_cfg.name])
    new = s["landed"] & ~s["landed_paid"]
    s["landed_paid"] = s["landed_paid"] | s["landed"]
    return new.float() / env.step_dt


def leap_clawback(
    env, progress_weight: float, landed_weight: float, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
    """Cost (weight -1), in reward units: on the step an episode terminates (pit, NaN; not the
    timeout), the landing bonus if it was paid (landed, then slid into the pit). v2 keeps the
    reach: a miss nets reach - 5, still below a cross (a miss reaches at most what a cross
    does, and loses the fall penalty). `progress_weight` is kept for the cfg's signature."""
    s = _update(env, env.scene[asset_cfg.name])
    term = env.termination_manager.terminated.float()
    units = landed_weight * s["landed_paid"].float()
    return units * term / env.step_dt


# --- reward v3: the real jump ----------------------------------------------------------------
# The owner's jump (chain.jump_quality on the CPU): the COM rising at take-off, every robot part
# off the ground, the first touch after the flight on the far platform's top (any part), then
# staying there. v2's leap_progress paid a dive (COM falling at take-off, no flight) as well as a
# jump; v3 pays the flight only.
#
# The rewards' touch test is MuJoCo's own contacts (`jump_contact`, below). The hull geometry
# here is a cross-check helper (`jump_contact_geometry`: tests, evals).
#
# Geometric touch test, on the robot's collision hulls (the geoms that collide with the terrain:
# 10 meshes on the any-pose robot). Each hull is reduced on the host to its support points in
# HULL_DIRS directions (the vertices extreme along some direction: the lowest point of a hull
# in any orientation is one of them to within ~1 mm, test_leap_jump.py), transformed to world
# with geom_xpos / geom_xmat each step, and tested against the tile's surfaces (env frame:
# x relative to x_near, z relative to the env origin; tops at z = 0):
#
#   run-up top   x <= x_near + SLACK, z <= TOL          (SLACK = EDGE_SLACK, 1 mm)
#   far top      x >= x_far - SLACK,  z <= TOL          (not a face touch, below)
#   face         z < -TOL and x from SLACK out over the gap to TOL inside the box at x_near or
#                at x_far (a point slightly inside the box: penetration): against a vertical face
#   pit          x inside the gap and z < -GAP_DEPTH + TOL: on the pit floor
#
# The gap-side band is 1 mm, not TOL: at 5 mm a toe hanging over a corner, touching nothing,
# read as a face touch in 8 of 64 first touches at 20 cm where MuJoCo's own contacts said top.
#
# Only real touches count (the owner's definition, chain.jump_quality's MuJoCo contacts): a part
# over the gap in the air, at any height above the pit floor and away from the faces, touches
# nothing (a foot swinging below the platform plane mid-gap is still a flight). An env touches if
# any point does; its kind is face/pit if any point is on a face or the pit floor (a failure
# whatever else touches), else far top if any point is on the far top, else run-up top (among
# touches at the plane the far top beats the run-up: a landing that straddles a 5 cm gap made it).
HULL_DIRS = 512  # 3518 support points of 22687 hull vertices; lowest point within 0.66 mm
KIND_NONE, KIND_RUNUP, KIND_FAR, KIND_PIT = 0, 1, 2, 3
KIND_NAMES = ("none", "run-up top", "far top", "face/pit")


def _sphere_dirs(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = math.pi * (1 + 5**0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1)


def hull_vertices(m, g: int) -> np.ndarray:
    """A geom's collision points in its own frame (chain.hull_points): a mesh's convex-hull
    vertices, a primitive's bounding-box corners."""
    if m.geom_type[g] == 7:  # mjGEOM_MESH
        mid = m.geom_dataid[g]
        a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        v = m.mesh_vert[a : a + n].astype(float)
        ga = m.mesh_graphadr[mid]
        if ga >= 0:
            nv = m.mesh_graph[ga]
            v = v[m.mesh_graph[ga + 2 + nv : ga + 2 + 2 * nv]]
        return v
    c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
    s = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    return c + s * h


def support_points(v: np.ndarray, n_dirs: int = HULL_DIRS) -> np.ndarray:
    """The vertices of v extreme along n_dirs directions (unique, in vertex order)."""
    idx = np.unique(np.argmax(v @ _sphere_dirs(n_dirs).T, axis=0))
    return v[idx]


def terrain_geoms(m, robot_geoms) -> list[int]:
    """Robot geoms that can collide with any non-robot geom (contype / conaffinity)."""
    mine = set(int(g) for g in robot_geoms)
    other = [g for g in range(m.ngeom) if g not in mine]
    ct_o = np.bitwise_or.reduce(m.geom_contype[other]) if other else 0
    ca_o = np.bitwise_or.reduce(m.geom_conaffinity[other]) if other else 0
    return [g for g in sorted(mine)
            if (m.geom_contype[g] & ca_o) or (m.geom_conaffinity[g] & ct_o)]  # fmt: skip


def robot_hull(env, asset) -> dict:
    """Cached on env: gids (G,) and pts, one (K_g, 3) tensor of support points per geom in its
    own frame. Built once from the host model (mesh data are not randomised)."""
    hull = getattr(env, "_leap_hull", None)
    if hull is not None:
        return hull
    m = env.sim.mj_model
    gids = terrain_geoms(m, asset.indexing.geom_ids.tolist())
    dev = env.device
    env._leap_hull = {
        "gids": torch.as_tensor(gids, dtype=torch.long, device=dev),
        "pts": [torch.as_tensor(support_points(hull_vertices(m, g)), dtype=torch.float32,
                                device=dev) for g in gids],
    }  # fmt: skip
    return env._leap_hull


def _geom_xz(env, h: dict, i: int) -> tuple[torch.Tensor, torch.Tensor]:
    """World x and z of geom i's hull points, (N, K_g) each (world = R p + pos)."""
    g = int(h["gids"][i])
    pos = env.sim.data.geom_xpos[:, g]  # (N, 3)
    rot = env.sim.data.geom_xmat[:, g]  # (N, 3, 3)
    pts = h["pts"][i]
    x = pos[:, 0:1] + rot[:, 0, :] @ pts.T
    z = pos[:, 2:3] + rot[:, 2, :] @ pts.T
    return torch.nan_to_num(x, nan=1e3), torch.nan_to_num(z, nan=1e3)


def hull_xz(env, asset) -> tuple[torch.Tensor, torch.Tensor]:
    """World x and z of every hull point, (N, P) each (tests, evals)."""
    h = robot_hull(env, asset)
    xz = [_geom_xz(env, h, i) for i in range(len(h["pts"]))]
    return torch.cat([a for a, _ in xz], 1), torch.cat([b for _, b in xz], 1)


def jump_contact_geometry(env, asset=None) -> tuple[torch.Tensor, torch.Tensor]:
    """The hull-geometry touch test: (touching (N,) bool, kind (N,) long: KIND_*) of the current
    sim state. A cross-check helper only (tests, evals): the rewards use `jump_contact`, MuJoCo's
    own contacts. One geom at a time, so the temporaries stay (N, K_g)."""
    asset = env.scene[_ROBOT.name] if asset is None else asset
    s = leap_state(env)
    h = robot_hull(env, asset)
    tol, slack = geometry.TOUCH_TOL, geometry.EDGE_SLACK
    floor = -geometry.GAP_DEPTH + tol
    x_near, w = s["x_near"][:, None], s["w"][:, None]
    oz = env.scene.env_origins[:, 2:3]
    face_any = torch.zeros_like(s["touching"])
    far_any, near_any = face_any.clone(), face_any.clone()
    for i in range(len(h["pts"])):
        x, z = _geom_xz(env, h, i)
        xr, z = x - x_near, z - oz
        near, far = xr <= slack, xr >= w - slack
        plat = near | far
        at_face = ((xr >= -tol) & (xr <= slack)) | ((xr - w >= -slack) & (xr - w <= tol))
        face = ((z < -geometry.FACE_DEPTH) & at_face) | (~plat & (z < floor))
        top = plat & (z <= tol) & ~face
        face_any |= face.any(1)
        far_any |= (top & far).any(1)
        near_any |= (top & near).any(1)
    kind = torch.full_like(s["kind"], KIND_NONE)
    kind = torch.where(near_any, KIND_RUNUP, kind)
    kind = torch.where(far_any, KIND_FAR, kind)
    kind = torch.where(face_any, KIND_PIT, kind)
    return kind > KIND_NONE, kind


# --- the touch test the rewards use: MuJoCo's own robot-terrain contacts ---------------------
# Classified exactly like chain.probe_sample (the CPU chain, the owner's definition), per env per
# step, from env.sim.wp_data.contact (geom, worldid, pos; nacon): a contact between a terrain geom
# and any other geom (the robot is the only other body that reaches the terrain). Which surface:
# from the contact position, not the geom id (a tile's three boxes are not told apart in the
# compiled model; the position is unambiguous): env frame, x relative to x_near, z to the
# platform tops at the env origin's z.
#   pit floor      z < -GAP_DEPTH + PIT_Z_TOL
#   run-up / far   the box the point is nearer: x - x_near <= w / 2 is the run-up, else the far box
#   top / face     z >= -TOP_TOL (chain.TOP_TOL, 3 mm) is the top, below it the face
# kind (the state machine's): face/pit if any contact is on a face (either) or the pit floor, else
# far top if any is on the far top, else run-up top; `code` keeps the detail (CODE_*), and
# `far_code` the first-far-side-touch kind as chain.jump_quality reads it (pit > far face > far
# top).
TOP_TOL = 0.003
PIT_Z_TOL = 0.01
CODE_NONE, CODE_RUNUP_TOP, CODE_RUNUP_FACE, CODE_FAR_TOP, CODE_FAR_FACE, CODE_PIT = range(6)
CODE_NAMES = ("none", "run-up top", "run-up face", "far top", "far face", "pit")


def _terrain_mask(env) -> torch.Tensor:
    mask = getattr(env, "_leap_terrain", None)
    if mask is None:
        import mujoco

        m = env.sim.mj_model
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(b)) or ""
                 for b in m.geom_bodyid]  # fmt: skip
        mask = torch.as_tensor([b == "terrain" for b in names], device=env.device)
        env._leap_terrain = mask
    return mask


def _contacts(env) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(worldid (C,), geom (C, 2), pos (C, 3)) of the current contacts. A test seam: an env with
    `_leap_contacts` (a callable) supplies its own."""
    fake = getattr(env, "_leap_contacts", None)
    if fake is not None:
        return fake()
    import warp as wp

    d = env.sim.wp_data
    n = int(d.nacon.numpy()[0])
    return (wp.to_torch(d.contact.worldid)[:n].long(), wp.to_torch(d.contact.geom)[:n].long(),
            wp.to_torch(d.contact.pos)[:n])  # fmt: skip


def contact_flags(env) -> torch.Tensor:
    """(N, 6) bool: which CODE_* surfaces the robot touches now (column 0 unused)."""
    s = leap_state(env)
    world, geom, pos = _contacts(env)
    flags = torch.zeros(env.num_envs, len(CODE_NAMES), dtype=torch.bool, device=env.device)
    if len(world) == 0:
        return flags
    t = _terrain_mask(env)[geom]
    on = t.any(1) & ~t.all(1)
    world, pos = world[on], pos[on]
    xr = pos[:, 0] - s["x_near"][world]
    z = pos[:, 2] - env.scene.env_origins[world, 2]
    near = xr <= s["w"][world] / 2
    top = z >= -TOP_TOL
    code = torch.where(near, torch.where(top, CODE_RUNUP_TOP, CODE_RUNUP_FACE),
                       torch.where(top, CODE_FAR_TOP, CODE_FAR_FACE))  # fmt: skip
    code = torch.where(z < -geometry.GAP_DEPTH + PIT_Z_TOL, CODE_PIT, code)
    flags[world, code] = True
    return flags


def jump_contact(env, asset=None) -> tuple[torch.Tensor, torch.Tensor]:
    """(touching (N,) bool, kind (N,) long: KIND_*) from MuJoCo's contacts (the rewards' test);
    no step guard. Also leaves this step's `code` and `far_code` in leap_state."""
    s = leap_state(env)
    f = contact_flags(env)
    face = f[:, CODE_RUNUP_FACE] | f[:, CODE_FAR_FACE] | f[:, CODE_PIT]
    kind = torch.full_like(s["kind"], KIND_NONE)
    kind = torch.where(f[:, CODE_RUNUP_TOP], KIND_RUNUP, kind)
    kind = torch.where(f[:, CODE_FAR_TOP], KIND_FAR, kind)
    kind = torch.where(face, KIND_PIT, kind)
    code = torch.zeros_like(kind)
    for c in (CODE_RUNUP_TOP, CODE_FAR_TOP, CODE_RUNUP_FACE, CODE_FAR_FACE, CODE_PIT):
        code = torch.where(f[:, c], c, code)
    far = torch.zeros_like(kind)
    for c in (CODE_FAR_TOP, CODE_FAR_FACE, CODE_PIT):
        far = torch.where(f[:, c], c, far)
    s["code"], s["far_code"] = code, far
    return kind > KIND_NONE, kind


def _update_jump(env, asset) -> dict:
    """Advance the v3 state once per control step (step-guarded, like `_update`, which it runs
    first: v3 reads its crossed / landed). Keys (per env, cleared at reset):

        touching, airborne, kind   this step's touch test (KIND_*)
        flight_valid  airborne since a VALID take-off: touching at t-1, airborne at t, the COM
                      within TAKEOFF_WINDOW of x_near, COM vz > 0 (backward difference of the
                      whole-robot COM z over the control step); cleared at the next touch
        vz_to, takeoff_x  the last take-off's vz and COM x - x_near (NaN before one)
        first_touch_kind  the kind of the first touch after the last valid flight (land: this
                   step is such a first touch)
        jumped     latched: a valid flight whose first touch was the far top
        jbest, jgain  the flight record of COM x past the edge (accrues only in a valid flight)
        to_new     take-off units paid this step; to_pending: paid for the current flight;
                   to_retract: paid back this step (the flight came down on the run-up: a hop)
        vz_kept    the record of clip(vz_to) over this episode's flights that did not come
                   back down on the run-up (a new take-off pays only its rise over it)
        n_takeoff, n_valid, air_steps  episode counters (logging, smoke checks)
        fresh      set at reset: the first update only seeds prev_touch / prev_com_z (a bank
                   state may be mid-stride and airborne; the previous values are the old
                   episode's)
        sp_*       the take-off-spot score (jump_spot), kept exactly like the vz pay: sp_to
                   the last take-off's spot_score, sp_new / sp_pending / sp_retract / sp_kept
                   as to_new / to_pending / to_retract / vz_kept, sp_total the episode's spot
                   pay not yet retracted (clawed back on a termination). Only jump_spot and
                   jump_clawback(spot_weight > 0) read them
    """
    s = _update(env, asset)
    step = int(env.common_step_counter)
    if step == s["jlast_step"]:
        return s
    s["jlast_step"] = step
    touch, kind = jump_contact(env, asset)
    com_x = _com_x(asset)
    com_z = _com_z(env, asset)
    ok = ~s["fresh"]
    vz = torch.where(ok, (com_z - s["prev_com_z"]) / env.step_dt, torch.zeros_like(com_z))
    rel = com_x - s["x_near"]
    lo, hi = geometry.TAKEOFF_WINDOW

    # the first touch after a valid flight
    was_flying = s["flight_valid"].clone()
    land = ok & ~s["prev_touch"] & touch & s["flight_valid"]
    s["land"] = land
    s["first_touch_kind"] = torch.where(land, kind, s["first_touch_kind"])
    s["clear_new"] = land & (kind == KIND_FAR) & ~s["jumped"]
    s["jumped"] = s["jumped"] | s["clear_new"]
    hop = land & (kind == KIND_RUNUP)
    s["to_retract"] = torch.where(hop, s["to_pending"], torch.zeros_like(s["to_pending"]))
    kept = land & ~hop
    vz_clip = torch.nan_to_num(s["vz_to"], nan=0.0).clamp(0.0, geometry.VZ_CAP)
    s["vz_kept"] = torch.where(kept, torch.maximum(s["vz_kept"], vz_clip), s["vz_kept"])
    s["to_pending"] = torch.where(land, torch.zeros_like(s["to_pending"]), s["to_pending"])
    s["sp_retract"] = torch.where(hop, s["sp_pending"], torch.zeros_like(s["sp_pending"]))
    s["sp_total"] = s["sp_total"] - s["sp_retract"]
    s["sp_kept"] = torch.where(kept, torch.maximum(s["sp_kept"], s["sp_to"]), s["sp_kept"])
    s["sp_pending"] = torch.where(land, torch.zeros_like(s["sp_pending"]), s["sp_pending"])
    s["flight_valid"] = s["flight_valid"] & ~touch

    # take-off
    takeoff = ok & s["prev_touch"] & ~touch & (rel >= lo) & (rel <= hi)
    valid = takeoff & (vz > 0) & (s["prev_kind"] == KIND_RUNUP)  # off the top, not a face
    s["vz_to"] = torch.where(takeoff, vz, s["vz_to"])
    s["takeoff_x"] = torch.where(takeoff, rel, s["takeoff_x"])
    s["flight_valid"] = torch.where(takeoff, valid, s["flight_valid"])
    pay = valid & ~s["jumped"]
    units = (vz.clamp(0.0, geometry.VZ_CAP) - s["vz_kept"]).clamp(min=0.0)
    s["to_new"] = torch.where(pay, units, torch.zeros_like(units))
    s["to_pending"] = torch.where(pay, units, s["to_pending"])
    spot = spot_score(rel)
    s["sp_to"] = torch.where(valid, spot, s["sp_to"])
    sp_units = (spot - s["sp_kept"]).clamp(min=0.0)
    s["sp_new"] = torch.where(pay, sp_units, torch.zeros_like(sp_units))
    s["sp_pending"] = torch.where(pay, sp_units, s["sp_pending"])
    s["sp_total"] = s["sp_total"] + s["sp_new"]

    # the flight record: v2's progress record, accruing only in a valid flight (from its
    # take-off step up to and including the step of its first touch)
    flying = was_flying | valid
    p = torch.minimum(rel, s["w"] + geometry.CROSS_MARGIN).clamp(min=0.0)
    gain = (p - s["jbest"]).clamp(min=0.0)
    s["jgain"] = torch.where(flying, gain, torch.zeros_like(gain))
    s["jbest"] = torch.where(flying, torch.maximum(s["jbest"], p), s["jbest"])

    s["n_takeoff"] += takeoff.long()
    s["n_valid"] += valid.long()
    s["air_steps"] += (ok & ~touch).long()
    s["touching"], s["airborne"], s["kind"] = touch, ~touch, kind
    s["prev_touch"], s["prev_com_z"] = touch.clone(), com_z.clone()
    s["prev_kind"] = kind.clone()
    s["fresh"] = torch.zeros_like(s["fresh"])
    return s


# --- the take-off spot (E1, 2026-11-30) -------------------------------------------------------
# CPU research (leap_research.py, 70 trained-leap trials at 25 cm): upward take-offs with the
# COM 2-5 cm past the edge (the last foot on the lip) stayed on the far platform 7/7, those
# before 1 cm 2/40; most take-offs come one stride early. Ballistic: 1 cm later = +0.8 cm of COM
# height at the far edge of a 25 cm gap.
SPOT_X = 0.035  # m, COM x past the take-off edge at take-off: the score's peak
SPOT_SIGMA = 0.015  # m: exp(-((x - SPOT_X) / SPOT_SIGMA)^2) = 0.018 at 0.5 cm and at 6.5 cm


def spot_score(rel: torch.Tensor) -> torch.Tensor:
    """exp(-((rel - SPOT_X) / SPOT_SIGMA)^2): 1 at 3.5 cm past the edge, ~0 below 0.5 cm and
    above 6.5 cm."""
    return torch.exp(-(((rel - SPOT_X) / SPOT_SIGMA) ** 2))


def jump_spot(env, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """On a valid take-off (the same take-offs jump_takeoff pays, once per flight, none after
    the episode has jumped): the rise of spot_score(COM x - x_near) over the episode's kept
    record. Weight W_SPOT (leap_env_cfg: 5 units = W_CLEAR / 2 for a perfect spot). Like the vz
    pay, a hop's spot pay is retracted when it comes back down on the run-up, and a later flight
    pays only its rise over the kept record; unlike the vz pay, the episode's spot pay is also
    clawed back on a termination (pit fall), so it shapes WHERE a jump that does not end in the
    pit takes off and never pays for a dive in (jump_clawback, spot_weight)."""
    s = _update_jump(env, env.scene[asset_cfg.name])
    return s["sp_new"] / env.step_dt


def jump_takeoff(env, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """On a valid take-off (once per flight, none after the episode has jumped): the rise of
    clip(vz, 0, VZ_CAP) (m/s) over the episode's kept record. Weight W_VZ (units per m/s).

    Numbers (leap_env_cfg): W_CLEAR = 10 units (two pit falls), W_VZ = 5 units per m/s, so a
    0.5 m/s take-off pays 2.5 = W_CLEAR / 4 and the cap 1.5 m/s pays 7.5. A rising take-off that
    then falls into the pit nets W_VZ vz + flight - 5: at 0.5 m/s and half a 25 cm gap about
    +0.5, so a real attempt is never worse than a dive (-5) and roughly breaks even with stopping
    (0), while a clean jump pays ~38 more. A flight that comes back down on the run-up (a hop)
    has its pay retracted by jump_clawback, and the record keeps a later flight from re-earning
    the same vz, so hopping in place near the edge nets ~0."""
    s = _update_jump(env, env.scene[asset_cfg.name])
    return s["to_new"] / env.step_dt


def jump_flight(env, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Rises of the flight record of COM x past the take-off edge, capped CROSS_MARGIN past the
    far edge (leap_progress's pay), accruing only while airborne since a valid take-off: a dive
    or a walk across earns nothing. One unit per X_SCALE metres."""
    s = _update_jump(env, env.scene[asset_cfg.name])
    return s["jgain"] / (env.step_dt * X_SCALE)


def jump_clear(env, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """One unit, once per episode, at the first touch after a valid flight if it is the far
    platform's top (any part): the jump cleared the gap."""
    s = _update_jump(env, env.scene[asset_cfg.name])
    return s["clear_new"].float() / env.step_dt


def jump_landed(env, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """leap_landed (crossed and at rest for REST_S, once), but only after a jump."""
    s = _update_jump(env, env.scene[asset_cfg.name])
    new = s["landed"] & s["jumped"] & ~s["jlanded_paid"]
    s["jlanded_paid"] = s["jlanded_paid"] | new
    return new.float() / env.step_dt


def jump_clawback(
    env,
    vz_weight: float,
    clear_weight: float,
    landed_weight: float,
    spot_weight: float = 0.0,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Cost (weight -1), in reward units: a hop's take-off pay, on the step it comes back down
    on the run-up; and on the step an episode terminates (pit, NaN; not the timeout) the clear
    and landing bonuses if paid (jumped, then fell back into the gap). The take-off and flight
    pay stay on a pit fall (v2 kept the reach: the gradient toward an attempt). Must come after
    jump_landed in the reward cfg (it reads jlanded_paid of the same step). spot_weight > 0
    (the LeapSpot task, jump_spot): also a hop's spot pay, and on a termination the episode's
    unretracted spot pay (sp_total); 0 (default) leaves the v3 tasks' cost unchanged."""
    s = _update_jump(env, env.scene[asset_cfg.name])
    term = env.termination_manager.terminated.float()
    bonus = clear_weight * s["jumped"].float() + landed_weight * s["jlanded_paid"].float()
    cost = vz_weight * s["to_retract"] + bonus * term
    if spot_weight:
        cost = cost + spot_weight * (s["sp_retract"] + s["sp_total"] * term)
    return cost / env.step_dt


# --- reward v3 + the imitation prior: the scripted head-throw jump ---------------------------
# Three 300-iteration pilots of v3 learned no lift (the warm-started policy kept a low running
# take-off), while an open-loop CPU program (jump_ceiling.py stand, objective distance_feet)
# clears 22.5 cm at 1.75 A from standing: crouch, throw neck and head, push with the feet.
# jump_imitate pays for joint angles near that program's, on a per-env phase clock that starts
# once per episode near the edge (leap_geometry: IMIT_D_OFFSET, IMIT_V_CAP), and is faded out by
# the imit_fade curriculum so the jump terms decide in the end.
#
# The reference is the program's SIMULATED joint positions (imit_reference.py q_actual), not its
# servo targets: the targets are steps the servos lag by 0.6-0.9 rad on hip / knee / ankle /
# neck (mean |actual - target|), so the CPU program's own joints score 0.105 against its targets
# at SIGMA 0.5 and a target reference would be out of reach.
IMIT_JOINTS = ("left_hip_pitch", "left_knee", "left_ankle", "right_hip_pitch", "right_knee",
               "right_ankle", "neck_pitch", "head_pitch")  # fmt: skip
REF_KEY = "q_actual"


def _imit_keys(n: int, dev) -> dict:
    return {
        "iphase": torch.full((n,), -1, dtype=torch.long, device=dev),  # -1: not started
        "imit": torch.zeros(n, device=dev),  # this step's tracking score (0 outside the window)
        "isum": torch.zeros(n, device=dev),  # episode sums of the score and of in-window steps
        "icount": torch.zeros(n, dtype=torch.long, device=dev),
        "ilast_step": -1,
    }


def _reset_imit_keys(s: dict, ids: torch.Tensor) -> None:
    s["iphase"][ids] = -1
    s["imit"][ids] = 0.0
    s["isum"][ids] = 0.0
    s["icount"][ids] = 0


def load_reference(path: str, key: str = REF_KEY, joints=IMIT_JOINTS) -> dict:
    """A reference npz (imit_reference.py) as {q (K, J) float32 in `joints` order, t_takeoff,
    names}: columns picked BY NAME from the file's own joint-name list."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"imitation reference {p}: run imit_reference.py (CPU) first")
    z = np.load(p)
    names = [str(n) for n in z["names"]]
    missing = [j for j in joints if j not in names]
    if missing:
        raise KeyError(f"{p}: joints {missing} not in {names}")
    cols = [names.index(j) for j in joints]
    return {"q": np.asarray(z[key], np.float32)[:, cols], "t_takeoff": float(z["t_takeoff"]),
            "names": names}  # fmt: skip


def imit_reference(env, asset, path: str) -> dict:
    """load_reference on the env's device, cached, with `ids`: the robot's joint index of each
    IMIT_JOINTS entry (by name: the GPU model interleaves passive backlash joints)."""
    ref = getattr(env, "_leap_ref", None)
    if ref is not None and ref["path"] == path:
        return ref
    r = load_reference(path)
    names = list(asset.joint_names)
    ids = [names.index(j) for j in IMIT_JOINTS]
    env._leap_ref = {"path": path, "q": torch.as_tensor(r["q"], device=env.device),
                     "t_takeoff": r["t_takeoff"],
                     "ids": torch.as_tensor(ids, dtype=torch.long, device=env.device)}  # fmt: skip
    return env._leap_ref


def imit_start_distance(vx: torch.Tensor, t_takeoff: float) -> torch.Tensor:
    """The live distance at which the phase clock starts, for root speed vx (m/s)."""
    v = torch.nan_to_num(vx, nan=0.0).clamp(0.0, geometry.IMIT_V_CAP)
    return geometry.IMIT_D_OFFSET + v * t_takeoff


def _update_imit(env, asset, ref_path: str, sigma: float) -> dict:
    """Advance the phase clock once per control step (own step guard) and score this step:
    exp(-sum_j (q_j - q_ref_j(phase))^2 / sigma^2) over IMIT_JOINTS while 0 <= phase < K."""
    s = leap_state(env)
    step = int(env.common_step_counter)
    if step == s["ilast_step"]:
        return s
    s["ilast_step"] = step
    ref = imit_reference(env, asset, ref_path)
    k = ref["q"].shape[0]
    started = s["iphase"] >= 0
    d = live_distance(env, asset)
    start = ~started & (d <= imit_start_distance(asset.data.root_link_lin_vel_w[:, 0],
                                                 ref["t_takeoff"]))  # fmt: skip
    s["iphase"] = torch.where(started, s["iphase"] + 1, torch.where(start, 0, s["iphase"]))
    ph = s["iphase"]
    window = (ph >= 0) & (ph < k)
    q = asset.data.joint_pos[:, ref["ids"]]
    err = ((q - ref["q"][ph.clamp(0, k - 1)]) ** 2).sum(-1)
    score = torch.nan_to_num(torch.exp(-err / sigma**2), nan=0.0) * window.float()
    s["imit"] = score
    s["isum"] += score
    s["icount"] += window.long()
    return s


def jump_imitate(env, ref_path: str, sigma: float, asset_cfg: SceneEntityCfg = _ROBOT):
    """The imitation prior: this step's tracking score in [0, 1] (0 before the phase clock
    starts and after the reference ends). Weight W_IMIT, faded by imit_fade."""
    return _update_imit(env, env.scene[asset_cfg.name], ref_path, sigma)["imit"]


def imit_fade(
    env,
    env_ids: torch.Tensor,
    weight: float,
    fade_steps: tuple[int, int],
    reward_name: str = "jump_imitate",
) -> dict[str, torch.Tensor]:
    """Curriculum: jump_imitate's weight, `weight` up to env step fade_steps[0], then linearly
    to 0 at fade_steps[1] (mjlab's reward_curriculum is a step function). Also logs, over the
    episodes finishing now, the share whose phase clock started and their mean in-window
    score. At weight 0 the reward manager skips the term: nothing else reads its state."""
    cfg = env.reward_manager.get_term_cfg(reward_name)
    a, b = fade_steps
    scale = min(max((b - int(env.common_step_counter)) / max(b - a, 1), 0.0), 1.0)
    cfg.weight = float(weight) * scale
    s = leap_state(env)
    ids = env_ids.to(env.device, dtype=torch.long)
    ran = env.episode_length_buf[ids] > 0
    n = s["icount"][ids]
    got = ran & (n > 0)
    mean = (s["isum"][ids] / n.clamp(min=1))[got]
    return {
        "weight": torch.tensor(cfg.weight),
        "started": (((s["iphase"][ids] >= 0) & ran).sum() / max(int(ran.sum()), 1)).float(),
        "score": mean.mean() if len(mean) else torch.tensor(0.0, device=env.device),
    }


# --- terminations ----------------------------------------------------------------------------
def fell_in_pit(env, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    return _trunk_z(env, env.scene[asset_cfg.name]) < -geometry.PIT_MARGIN


# --- the bank --------------------------------------------------------------------------------
def load_bank(env, path: str) -> dict:
    cache = getattr(env, "_leap_bank", None)
    if cache is not None and cache["path"] == path:
        return cache
    b = torch.load(path, map_location=env.device, weights_only=False)
    bank = {k: (v.to(env.device) if torch.is_tensor(v) else v) for k, v in b.items()}
    bank["path"] = path
    env._leap_bank = bank
    return bank


def bank_indices(bank: dict, n: int, t_range, device) -> torch.Tensor:
    t = bank["t"]
    ok = torch.ones_like(t, dtype=torch.bool)
    if t_range is not None:
        ok = (t >= t_range[0]) & (t <= t_range[1])
    pool = ok.nonzero().flatten()
    return pool[torch.randint(len(pool), (n,), device=device)]


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=-1)  # fmt: skip


def yaw_quat(yaw: torch.Tensor) -> torch.Tensor:
    z = torch.zeros_like(yaw)
    return torch.stack([torch.cos(yaw / 2), z, z, torch.sin(yaw / 2)], dim=-1)


def reset_leap_state(
    env,
    env_ids: torch.Tensor | None,
    bank_path: str,
    d0_range: tuple[float, float] = geometry.D0_RANGE,
    t_range: tuple[float, float] | None = None,
    yaw_noise: float = math.radians(5.0),
    y_noise: float = 0.10,
    asset_cfg: SceneEntityCfg = _ROBOT,
):
    """Put each env in a bank sprint state, its root d0 before the take-off edge; read the tile's
    edges; clear the episode's leap state. Must run last among the reset events."""
    if env_ids is None or len(env_ids) == 0:
        return
    ids = env_ids.to(env.device, dtype=torch.long)
    n, dev = len(ids), env.device
    s = leap_state(env)
    bank = load_bank(env, bank_path)
    qpos, qvel = env.sim.data.qpos, env.sim.data.qvel
    if bank["qpos"].shape[1] != qpos.shape[1] or bank["qvel"].shape[1] != qvel.shape[1]:
        raise ValueError(f"bank {bank_path}: nq/nv {tuple(bank['qpos'].shape)} vs the env's")

    def u(lo, hi):
        return torch.rand(n, device=dev) * (hi - lo) + lo

    terrain = env.scene.terrain
    origins = env.scene.env_origins[ids]
    rows, cols = terrain.terrain_levels[ids], terrain.terrain_types[ids]
    x_near = origins[:, 0] + geometry.ORIGIN_BACK
    x_far = terrain.flat_patches[FAR_EDGE_PATCH][rows, cols, 0, 0]
    d0 = u(*d0_range)
    k = bank_indices(bank, n, t_range, dev)
    q = bank["qpos"][k].clone()
    v = bank["qvel"][k].clone()
    dyaw = u(-yaw_noise, yaw_noise)
    q[:, 0] = x_near - d0
    # the bank's lateral drift is NOT kept: late sprint states drift up to ~0.5 m, which would
    # start them off a 1.2 m tile's side (the hand-off check: 40/256 fell, bank |lateral| median
    # 0.53 m vs 0.16 m for the rest); the chain's walk-back ends ~0.13 m off the line
    q[:, 1] = origins[:, 1] + u(-y_noise, y_noise)
    q[:, 2] = origins[:, 2] + q[:, 2]
    q[:, 3:7] = _quat_mul(yaw_quat(dyaw), q[:, 3:7])
    c, sn = torch.cos(dyaw), torch.sin(dyaw)
    vx, vy = v[:, 0].clone(), v[:, 1].clone()
    v[:, 0], v[:, 1] = c * vx - sn * vy, sn * vx + c * vy
    qpos[ids] = q
    qvel[ids] = v

    s["x_near"][ids] = x_near
    s["x_far"][ids] = x_far
    s["w"][ids] = x_far - x_near
    s["d0"][ids] = d0
    s["bank_idx"][ids] = k
    for key in ("best", "gain"):
        s[key][ids] = 0.0
    s["rest"][ids] = 0
    for key in ("landed", "landed_paid", "crossed", "crossed_ever"):
        s[key][ids] = False
    _reset_jump_keys(s, ids)
    _reset_imit_keys(s, ids)


def _rows(x, ids):
    return x[ids] if torch.is_tensor(x) and x.ndim > 0 and x.shape[0] > int(ids.max()) else x


def prefill_delay(am, ids: torch.Tensor, action: torch.Tensor) -> None:
    """Write the last action's joint position targets into the action terms and into every
    delayed actuator's history, as if they had been applied for the whole buffer: mjlab clears
    the delay buffer on reset and backfills it with the FIRST new target, so without this the
    servos see zero command delay for the first physics steps after a hand-off. The hand-off
    check without it: 19/256 top-speed sprint states (upright, 1.0 A) tipped past 60 deg within
    0.5 s, though the same states never fell in the recording."""
    col = 0
    for term in am._terms.values():
        dim = term.action_dim
        a = action[:, col : col + dim]
        col += dim
        proc = a * _rows(term._scale, ids) + _rows(term._offset, ids)
        if getattr(term.cfg, "clip", None) is not None:
            clip = _rows(term._clip, ids)
            proc = torch.clamp(proc, min=clip[..., 0], max=clip[..., 1])
        term._raw_actions[ids] = a
        term._processed_actions[ids] = proc
        robot = term._entity
        bias = robot.data.encoder_bias[ids][:, term._target_ids]
        tid = torch.as_tensor(term._target_ids, device=ids.device)
        robot.data.joint_pos_target[ids[:, None], tid[None, :]] = proc - bias
        for act in getattr(robot, "_custom_actuators", ()):
            db = getattr(act, "_delay_buffer", None)
            cb = getattr(db, "_buffer", None)
            if cb is None or cb._buffer is None:
                continue  # before the first physics step: nothing to fill yet
            cb._buffer[:, ids] = robot.data.joint_pos_target[ids][:, act.target_ids]
            cb._num_pushes[ids] = cb._max_len


class LeapHandoffCommand(CommandTerm):
    """No command of its own (a (N, 1) zero): its reset restores the bank state's last action
    into the action manager, which mjlab zeroes AFTER the reset events (reset order: events,
    observation manager, action manager, ..., command manager), so the first observation's
    last-action slots and the first step's action-rate term see the hand-off as it happens in
    the CPU chain (the sprint's last action)."""

    cfg: LeapHandoffCommandCfg

    def __init__(self, cfg: LeapHandoffCommandCfg, env):
        super().__init__(cfg, env)
        self._zero = torch.zeros(self.num_envs, 1, device=self.device)

    @property
    def command(self):
        return self._zero

    def reset(self, env_ids):
        extras = super().reset(env_ids)
        bank = getattr(self._env, "_leap_bank", None)
        if bank is not None and env_ids is not None and len(env_ids) > 0:
            ids = env_ids.to(self.device, dtype=torch.long)
            a = bank["action"][leap_state(self._env)["bank_idx"][ids]]
            am = self._env.action_manager
            am._action[ids] = a
            am._prev_action[ids] = a
            am._prev_prev_action[ids] = a
            prefill_delay(am, ids, a)
        return extras

    def _update_metrics(self) -> None:
        pass

    def _resample_command(self, env_ids) -> None:
        pass

    def _update_command(self) -> None:
        pass


@dataclass(kw_only=True)
class LeapHandoffCommandCfg(CommandTermCfg):
    def build(self, env) -> LeapHandoffCommand:
        return LeapHandoffCommand(self, env)


# --- curriculum ------------------------------------------------------------------------------
def leap_levels(env, env_ids: torch.Tensor, explore_prob: float = 0.2) -> dict[str, torch.Tensor]:
    """02's gap_levels on the leap: up one level when the finished episode crossed the gap
    (latched: a duck that crossed and later fell into the next tile's gap still crossed this
    one), down one on a termination without a crossing; an explore_prob share of the resets goes
    to a harder tile and moves no level. Runs first in _reset_idx: it reads the finished
    episode."""
    s = leap_state(env)
    return _levels(env, env_ids, explore_prob, s["crossed_ever"])


def leap_jump_levels(
    env, env_ids: torch.Tensor, explore_prob: float = 0.2
) -> dict[str, torch.Tensor]:
    """Reward v3's curriculum: leap_levels, but up only when the finished episode JUMPED (a
    valid flight whose first touch was the far top) and crossed; down on a termination without
    that. Also logs, over the episodes finishing now, the share with a take-off in the window,
    with a valid (rising) one, and that jumped."""
    s = leap_state(env)
    ids = env_ids.to(env.device, dtype=torch.long)
    ran = env.episode_length_buf[ids] > 0
    k = max(int(ran.sum()), 1)
    rates = {
        "takeoff": ((s["n_takeoff"][ids] > 0) & ran).sum() / k,
        "valid_takeoff": ((s["n_valid"][ids] > 0) & ran).sum() / k,
        "jumped": (s["jumped"][ids] & ran).sum() / k,
    }
    out = _levels(env, env_ids, explore_prob, s["crossed_ever"] & s["jumped"])
    out.update({k_: v.float() for k_, v in rates.items()})
    return out


def _levels(env, env_ids, explore_prob, success) -> dict[str, torch.Tensor]:
    terrain = env.scene.terrain
    s = leap_state(env)
    ids = env_ids.to(env.device, dtype=torch.long)
    ran = env.episode_length_buf[ids] > 0
    counts = ran & ~s["explore"][ids]
    fell = env.termination_manager.terminated[ids]
    up = success[ids] & counts
    down = fell & ~success[ids] & counts
    terrain.terrain_levels[ids] = s["level"][ids]
    terrain.update_env_origins(ids, up, down)
    s["level"][ids] = terrain.terrain_levels[ids]
    top = int(terrain.max_terrain_level)
    lvl = s["level"][ids]
    explore = (torch.rand(len(ids), device=env.device) < explore_prob) & (lvl < top - 1) & ran
    if explore.any():
        lo = (lvl + 1).float()
        harder = (lo + torch.rand(len(ids), device=env.device) * (top - lo)).long()
        harder = harder.clamp(max=top - 1)
        sel = ids[explore]
        terrain.terrain_levels[sel] = harder[explore]
        terrain.env_origins[sel] = terrain.terrain_origins[
            terrain.terrain_levels[sel], terrain.terrain_types[sel]
        ]
    s["explore"][ids] = explore
    levels = s["level"].float()
    return {"mean": levels.mean(), "max": levels.max()}
