"""MDP terms for the gap jump (phase 2c): state, rewards, terminations, reset, curriculum.

Per-env gap state lives on the env (`env._gap`, a dict of tensors), created lazily (the
observation manager may read the command before the first reset) and advanced once per control
step by `_update` (step-guarded on `common_step_counter`, as mdp.py's jump state is), whichever
term reads it first.

    x_near   world x of the take-off edge = env origin x + EDGE_X
    x_far    world x of the landing platform's near edge, read from the tile's flat patch
             FAR_EDGE_PATCH (mjlab draws a tile's width inside its row; the level alone does
             not give it); w = x_far - x_near
    d        spawn distance toe -> take-off edge, constant over the episode; nominal (HOME pose,
             zero yaw): the joint-offset reset moves the real toe by a few mm
    phi      held progress (the shaping potential, m): clamp(com_x - x_near, 0, w + PAST) while
             the duck STANDS (tilt < 30 deg and trunk above SUCCESS_MIN_TRUNK_Z), after ARM_STEPS;
             0 otherwise. Zero behind the take-off edge: walking up to the edge and stopping pays
             nothing. From `close_s` before the timeout it can only fall (no late progress).
             gap_progress pays its rises, gap_clawback charges its falls on the same step, so the
             episode keeps exactly the final phi: "cross, then crouch / sprawl / rock" keeps
             nothing. (v1/v2 kept a max-so-far frontier: a policy that crossed level-0 gaps and
             then knelt at trunk z ~0.07 kept the full progress at every timeout, and never
             stood up for the success test; see data/training/jump_gap_1a0_abandoned_drange_v2.)
    hold     grounded steps (at least one foot touching the terrain) in an unbroken run of steps
             with both foot sites at least FOOT_ON beyond x_far, tilt < 30 deg and trunk above
             SUCCESS_MIN_TRUNK_Z; a step that breaks those resets it, a step with no foot contact
             only does not count. (v1/v2 reset the hold whenever either foot lost contact: the
             exploration noise's foot flicker broke almost every hold: the JumpHigh warm start,
             actions sampled, level 0, first episode: 0/64 successes, 7/64 with this hold)
    success  latched once hold reaches hold_s (0.5 s); its bonus is paid once
    clawback the falls of phi, every step; and on a termination (fall into the pit, fall on a
             platform, NaN; not the timeout) everything still held AND the success bonus, so "jump,
             then fall" nets exactly the fall penalty
    level    the curriculum's own level per env; an `explore` episode is put on a harder tile
             than its level and moves no level (falls on infeasible tiles must not drag the
             curriculum down, nor lucky ones push it up)

Sign convention (microduck_rl AGENTS.md): cost functions return >= 0 and get a NEGATIVE weight;
`*_penalty` functions return <= 0 and get a POSITIVE weight; rewards return >= 0, weight > 0.
"""

from __future__ import annotations

import math

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

from rfs_duck_tasks.tasks.gap_terrain import (
    D_RANGE,
    EDGE_X,
    FAR_EDGE_PATCH,
    TOE_X,
    geometry,
)
from rfs_duck_tasks.tasks.mdp import (
    FEET_SENSOR,
    _cos_tilt,
    _feet_contact,
    _trunk_z,
)

_ROBOT = SceneEntityCfg("robot")
FOOT_SITES = ("left_foot", "right_foot")

ARM_STEPS = 5  # 0.1 s after reset before phi moves (as mdp.ARM_STEPS)
UPRIGHT_COS = math.cos(math.radians(30.0))
CLOSE_S = 1.0  # phi stops rising this long before the timeout: landing is confirmable in time
HOLD_S = 0.5  # success: both feet on the landing platform, upright, this long
PROGRESS_PAST = 0.10  # phi cap: COM this far beyond the far edge (m)
FOOT_ON = 0.01  # a foot site must be this far beyond the far edge (m); heel is 0.020 behind it
SUCCESS_MIN_TRUNK_Z = 0.08  # standing trunk is ~0.115; below 0.08 is a crouch / sprawl (also
# the "standing" floor for phi)
PIT_MARGIN = 0.03  # pit termination: trunk this far below the platform tops (m)


def _com_x(asset) -> torch.Tensor:
    com = asset.data.data.subtree_com[:, asset.indexing.root_body_id, 0]
    return torch.nan_to_num(com, nan=0.0)


def gap_state(env) -> dict:
    if not hasattr(env, "_gap"):
        n, dev = env.num_envs, env.device
        zeros = torch.zeros(n, device=dev)
        false = torch.zeros(n, dtype=torch.bool, device=dev)
        terrain = getattr(env.scene, "terrain", None)
        levels = getattr(terrain, "terrain_levels", None)
        env._gap = {
            "x_near": zeros.clone(),
            "x_far": zeros.clone(),
            "w": zeros.clone(),
            "d": zeros.clone(),
            "phi": zeros.clone(),
            "gain": zeros.clone(),
            "loss": zeros.clone(),
            "hold": torch.zeros(n, dtype=torch.long, device=dev),
            "success": false.clone(),
            "success_paid": false.clone(),
            "explore": false.clone(),
            "level": (
                levels.clone()
                if levels is not None
                else torch.zeros(n, dtype=torch.long, device=dev)
            ),
            "close_s": CLOSE_S,
            "hold_s": HOLD_S,
            "feet_ids": None,
            "last_step": -1,
        }
    return env._gap


def _feet_x(env, asset, s) -> torch.Tensor:
    if s["feet_ids"] is None:
        s["feet_ids"] = asset.find_sites(FOOT_SITES)[0]
    return torch.nan_to_num(asset.data.site_pos_w[:, s["feet_ids"], 0], nan=-1e3)


def _update(env, asset) -> dict:
    s = gap_state(env)
    step = int(env.common_step_counter)
    if step == s["last_step"]:
        return s
    s["last_step"] = step
    upright = _cos_tilt(asset) > UPRIGHT_COS
    standing = upright & (_trunk_z(env, asset) > SUCCESS_MIN_TRUNK_Z)

    p = (torch.minimum(_com_x(asset), s["x_far"] + PROGRESS_PAST) - s["x_near"]).clamp(min=0.0)
    p = torch.where(standing & (env.episode_length_buf >= ARM_STEPS), p, torch.zeros_like(p))
    close_steps = int(round(s["close_s"] / env.step_dt))
    late = env.episode_length_buf > env.max_episode_length - close_steps
    phi = torch.where(late, torch.minimum(p, s["phi"]), p)
    s["gain"] = (phi - s["phi"]).clamp(min=0.0)
    s["loss"] = (s["phi"] - phi).clamp(min=0.0)
    s["phi"] = phi

    on = (_feet_x(env, asset, s) > (s["x_far"] + FOOT_ON).unsqueeze(-1)).all(dim=-1) & standing
    grounded = _feet_contact(env).any(dim=-1).long()
    s["hold"] = torch.where(on, s["hold"] + grounded, torch.zeros_like(s["hold"]))
    s["success"] = s["success"] | (s["hold"] >= int(round(s["hold_s"] / env.step_dt)))
    return s


# --- observation -----------------------------------------------------------------------------
def gap_command(env, scale: float = geometry.CMD_SCALE) -> torch.Tensor:
    """(N, 4) constant command in the head_command slots: [w, d, 0, 0] * scale. Slots 0 and 1
    of the term are actor obs 51 (neck_pitch) and 52 (head_pitch): mirror-invariant."""
    s = gap_state(env)
    out = torch.zeros(env.num_envs, 4, device=env.device)
    out[:, 0] = s["w"] * scale
    out[:, 1] = s["d"] * scale
    return out


# --- rewards (>= 0, positive weight) ---------------------------------------------------------
def gap_progress(
    env, x_scale: float = 0.05, close_s: float = CLOSE_S, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
    """Rises of the held progress phi (forward COM past the take-off edge while standing): one
    weight unit per `x_scale` metres, capped at the far edge + PROGRESS_PAST. Its falls are
    charged by gap_clawback on the same step, so rocking or crouching pays nothing net."""
    s = gap_state(env)
    s["close_s"] = close_s
    s = _update(env, env.scene[asset_cfg.name])
    return s["gain"] / (env.step_dt * x_scale)  # mjlab multiplies by step_dt


def gap_success(env, hold_s: float = HOLD_S, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """One weight unit, once per episode, once the duck has stood on the landing platform (both
    foot sites FOOT_ON past its edge, upright, trunk up, a foot on the ground) for `hold_s`."""
    s = gap_state(env)
    s["hold_s"] = hold_s
    s = _update(env, env.scene[asset_cfg.name])
    new = s["success"] & ~s["success_paid"]
    s["success_paid"] = s["success_paid"] | s["success"]
    return new.float() / env.step_dt


def gap_alive(env, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """1 per step while upright (tilt < 30 deg) and not terminating."""
    asset = env.scene[asset_cfg.name]
    up = _cos_tilt(asset) > UPRIGHT_COS
    return (up & ~env.termination_manager.terminated).float()


def gap_clawback(
    env,
    progress_weight: float,
    success_weight: float,
    x_scale: float = 0.05,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Cost (>= 0, weight -1), in reward units (the weights must equal theirs): every fall of the
    held progress phi on the step it happens (crouch, tilt, step back), and on the step an episode
    terminates (not the timeout) all progress still held plus the success bonus, so the episode
    keeps progress only while standing and nothing after a fall. Declare it AFTER gap_progress
    and gap_success: it reads what they paid this step."""
    s = _update(env, env.scene[asset_cfg.name])
    term = env.termination_manager.terminated.float()
    progress = s["loss"] + s["phi"] * term
    units = progress_weight * progress / x_scale + success_weight * s["success_paid"].float() * term
    return units / env.step_dt


# --- terminations ----------------------------------------------------------------------------
def fell_in_pit(env, margin: float = PIT_MARGIN, asset_cfg: SceneEntityCfg = _ROBOT):
    """Trunk more than `margin` below the platform tops: it is in the pit (or off the tile)."""
    return _trunk_z(env, env.scene[asset_cfg.name]) < -margin


def trunk_too_low_on_platform(
    env, minimum_height: float, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
    """mjlab's root_height_below_minimum, except over the gap, where a falling trunk must reach
    the pit termination instead (so a miss is recorded as a pit fall, and is seen falling in)."""
    asset = env.scene[asset_cfg.name]
    s = gap_state(env)
    x = torch.nan_to_num(asset.data.root_link_pos_w[:, 0], nan=0.0)
    over_gap = (x > s["x_near"]) & (x < s["x_far"])
    return (_trunk_z(env, asset) < minimum_height) & ~over_gap


# --- reset event -----------------------------------------------------------------------------
def reset_gap_state(
    env,
    env_ids: torch.Tensor | None,
    d_range: tuple[float, float] = D_RANGE,
    d_grid: tuple[float, ...] | None = None,
    yaw_max: float = math.radians(5.0),
    y_noise: float = 0.02,
    tilt_max: float = math.radians(2.0),
    standing_z_range: tuple[float, float] = (0.115, 0.125),
    asset_cfg: SceneEntityCfg = _ROBOT,
):
    """Standing spawn facing +x (yaw within +/-yaw_max), toe `d` behind the take-off edge,
    d ~ U(d_range) (or d_grid[env_id % len], eval), zero velocity; reads the tile's far edge
    (the curriculum may just have moved the env) and clears the episode's gap state.

    Must run after reset_base / reset_robot_joints (dict insertion order)."""
    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device, dtype=torch.long)
    n, dev = len(env_ids), env.device
    s = gap_state(env)

    def u(lo, hi):
        return torch.rand(n, device=dev) * (hi - lo) + lo

    terrain = env.scene.terrain
    origins = env.scene.env_origins[env_ids]
    rows, cols = terrain.terrain_levels[env_ids], terrain.terrain_types[env_ids]
    x_near = origins[:, 0] + EDGE_X
    x_far = terrain.flat_patches[FAR_EDGE_PATCH][rows, cols, 0, 0]
    if d_grid:
        grid = torch.tensor(d_grid, device=dev, dtype=torch.float)
        d = grid[env_ids % len(d_grid)]
    else:
        d = u(*d_range)

    yaw, pitch, roll = u(-yaw_max, yaw_max), u(-tilt_max, tilt_max), u(-tilt_max, tilt_max)
    cy, sy = torch.cos(yaw / 2), torch.sin(yaw / 2)
    cp, sp = torch.cos(pitch / 2), torch.sin(pitch / 2)
    cr, sr = torch.cos(roll / 2), torch.sin(roll / 2)
    quat = torch.stack(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dim=1,
    )
    qpos, qvel = env.sim.data.qpos, env.sim.data.qvel
    qpos[env_ids, 0] = x_near - d - TOE_X
    qpos[env_ids, 1] = origins[:, 1] + u(-y_noise, y_noise)
    qpos[env_ids, 2] = origins[:, 2] + u(*standing_z_range)
    qpos[env_ids, 3:7] = quat
    qvel[env_ids, :6] = 0.0

    s["x_near"][env_ids] = x_near
    s["x_far"][env_ids] = x_far
    s["w"][env_ids] = x_far - x_near
    s["d"][env_ids] = d
    s["phi"][env_ids] = 0.0
    s["gain"][env_ids] = 0.0
    s["loss"][env_ids] = 0.0
    s["hold"][env_ids] = 0
    s["success"][env_ids] = False
    s["success_paid"][env_ids] = False


# --- curriculum ------------------------------------------------------------------------------
def gap_levels(env, env_ids: torch.Tensor, explore_prob: float = 0.2) -> dict[str, torch.Tensor]:
    """Terrain levels: up one on a success, down one on a fall (termination), kept on a refusal
    or a timeout without success. mjlab's update_env_origins sends an env that graduates past
    the top row to a random row. Then an `explore_prob` share of the resetting envs is put on a
    random tile ABOVE its level (widths the policy has not mastered, so refusals stay trained);
    those episodes move no level. Runs first in _reset_idx (before the reset events), so it
    reads the finished episode's outcome; the initial reset (episode length 0) moves nobody."""
    terrain = env.scene.terrain
    s = gap_state(env)
    ids = env_ids.to(env.device, dtype=torch.long)
    ran = env.episode_length_buf[ids] > 0
    counts = ran & ~s["explore"][ids]
    success = s["success"][ids]
    fell = env.termination_manager.terminated[ids]
    move_up = success & counts
    move_down = fell & ~success & counts
    terrain.terrain_levels[ids] = s["level"][ids]
    terrain.update_env_origins(ids, move_up, move_down)
    s["level"][ids] = terrain.terrain_levels[ids]

    top = int(terrain.max_terrain_level)
    lvl = s["level"][ids]
    explore = (torch.rand(len(ids), device=env.device) < explore_prob) & (lvl < top - 1) & ran
    if explore.any():
        lo = (lvl + 1).float()
        harder = lo + torch.rand(len(ids), device=env.device) * (top - lo)
        harder = harder.long().clamp(max=top - 1)
        sel = ids[explore]
        terrain.terrain_levels[sel] = harder[explore]
        terrain.env_origins[sel] = terrain.terrain_origins[
            terrain.terrain_levels[sel], terrain.terrain_types[sel]
        ]
    s["explore"][ids] = explore
    levels = s["level"].float()
    return {"mean": levels.mean(), "max": levels.max()}


__all__ = [
    "FEET_SENSOR",
    "gap_alive",
    "gap_clawback",
    "gap_command",
    "gap_levels",
    "gap_progress",
    "gap_state",
    "gap_success",
    "fell_in_pit",
    "reset_gap_state",
    "trunk_too_low_on_platform",
]
