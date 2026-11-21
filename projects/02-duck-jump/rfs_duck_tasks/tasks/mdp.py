"""MDP terms for the jump tasks (rewards, reset, state), in microduck_rl's conventions.

Per-env jump state lives on the env (`env._jump`, a dict of tensors) and is advanced once per
control step by `_update` (step-guarded on `common_step_counter`, as Roulade's accumulator is),
whichever reward term reads it first.

    h        whole-robot COM height above the env origin (v2; v1 used the trunk root link,
             which a pitched-up dive with legs thrust down raises without raising the COM)
    z0       frontier start = COM height at step ARM_STEPS (latched once per episode), so
             spawn height and the settling drop never pay
    zmax_air max COM height while the WHOLE robot is off the ground (>= 2 steps), tilt < 30 deg
             and the frontier is open (it closes `close_s` before the timeout, so every paid
             jump has time to land before the episode ends)
    zmax_gnd max COM height with or without flight, capped at z0 + ground_cap: leg extension
             pays a bounded amount, so the first hop has a gradient to climb
    apex     latch: set on the first step of a flight on which v_z < 0; apex_step is then the
             episode step, apex_h = zmax_air - z0
    clawback on a termination (fall), `jump_clawback` charges back every height unit paid in
             the episode: v1 learned to jump and dive (COM +4.3 cm, 0/64 survived) because a
             fall cost 2 units and the dive's height paid 14
    mid-air spawns (landing practice) pay no height at all; their landing gate is at full scale

Sign convention (microduck_rl AGENTS.md): cost functions return >= 0 and get a NEGATIVE weight;
`*_penalty` functions return <= 0 and get a POSITIVE weight; rewards return >= 0, weight > 0.
"""

from __future__ import annotations

import math

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

_ROBOT = SceneEntityCfg("robot")
GRAVITY = 9.81

# sensor names: load-bearing, the env cfg declares sensors with exactly these names
ROBOT_GROUND_SENSOR = "robot_ground_contact"  # trunk_base subtree vs terrain, `found`
FEET_SENSOR = "feet_ground_contact"  # left, right foot geom vs terrain, `found` + `force`

ARM_STEPS = 5  # 0.1 s after reset before any frontier moves (standing spawns drop <= 1 cm)
MIN_FLIGHT_STEPS = 2  # consecutive fully airborne steps that make a flight
UPRIGHT_COS = math.cos(math.radians(30.0))  # frontier only counts while tilt < 30 deg
CLOSE_S = 1.0  # frontier closes this long before the timeout


def _any_contact(env, name: str) -> torch.Tensor:
    found = env.scene.sensors[name].data.found
    return (found.reshape(found.shape[0], -1) > 0).any(dim=-1)


def _feet_contact(env) -> torch.Tensor:
    """(N, 2) bool, left and right foot touching the terrain."""
    found = env.scene.sensors[FEET_SENSOR].data.found
    return found.reshape(found.shape[0], 2, -1).gt(0).any(dim=-1)


def _trunk_z(env, asset) -> torch.Tensor:
    z = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return torch.nan_to_num(z, nan=0.0)


def _com_z(env, asset) -> torch.Tensor:
    com = asset.data.data.subtree_com[:, asset.indexing.root_body_id, 2]
    return torch.nan_to_num(com - env.scene.env_origins[:, 2], nan=0.0)


def _cos_tilt(asset) -> torch.Tensor:
    return torch.nan_to_num(-asset.data.projected_gravity_b[:, 2], nan=-1.0)


def jump_state(env) -> dict:
    if not hasattr(env, "_jump"):
        n, dev = env.num_envs, env.device
        zeros = torch.zeros(n, device=dev)
        env._jump = {
            "z0": zeros.clone(),
            "zmax_air": zeros.clone(),
            "paid_air": zeros.clone(),
            "zmax_gnd": zeros.clone(),
            "paid_gnd": zeros.clone(),
            "apex_h": zeros.clone(),
            "air_steps": torch.zeros(n, dtype=torch.long, device=dev),
            "apex": torch.zeros(n, dtype=torch.bool, device=dev),
            "mid": torch.zeros(n, dtype=torch.bool, device=dev),
            "apex_step": torch.zeros(n, dtype=torch.long, device=dev),
            "ground_cap": 0.02,
            "close_s": CLOSE_S,
            "last_step": -1,
        }
    return env._jump


def _update(env, asset) -> dict:
    s = jump_state(env)
    step = int(env.common_step_counter)
    if step == s["last_step"]:
        return s
    s["last_step"] = step
    z = _com_z(env, asset)
    airborne = ~_any_contact(env, ROBOT_GROUND_SENSOR)
    latch = (env.episode_length_buf == ARM_STEPS) & ~s["mid"]
    for key in ("z0", "zmax_air", "paid_air", "zmax_gnd", "paid_gnd"):
        s[key] = torch.where(latch, z, s[key])
    close_steps = int(round(s["close_s"] / env.step_dt))
    open_ = env.episode_length_buf <= env.max_episode_length - close_steps
    armed = (env.episode_length_buf >= ARM_STEPS) & ~s["mid"] & open_
    upright = _cos_tilt(asset) > UPRIGHT_COS
    s["air_steps"] = torch.where(airborne, s["air_steps"] + 1, torch.zeros_like(s["air_steps"]))
    flying = airborne & (s["air_steps"] >= MIN_FLIGHT_STEPS)

    count_air = flying & armed & upright
    s["zmax_air"] = torch.where(count_air, torch.maximum(s["zmax_air"], z), s["zmax_air"])
    z_gnd = torch.minimum(z, s["z0"] + s["ground_cap"])
    count_gnd = armed & upright
    s["zmax_gnd"] = torch.where(count_gnd, torch.maximum(s["zmax_gnd"], z_gnd), s["zmax_gnd"])

    vz = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 2], nan=0.0)
    gate_ok = (env.episode_length_buf >= ARM_STEPS) | s["mid"]
    new_apex = flying & gate_ok & ~s["apex"] & (vz < 0.0)
    s["apex"] = s["apex"] | new_apex
    s["apex_step"] = torch.where(new_apex, env.episode_length_buf, s["apex_step"])
    h = torch.where(s["mid"], torch.ones_like(z), (s["zmax_air"] - s["z0"]).clamp(min=0.0))
    s["apex_h"] = torch.where(new_apex, h, s["apex_h"])
    return s


def _pay_frontier(
    env, s: dict, zmax_key: str, paid_key: str, height_scale: float, cap: float | None = None
):
    zmax = s[zmax_key] if cap is None else torch.minimum(s[zmax_key], s["z0"] + cap)
    delta = (zmax - s[paid_key]).clamp(min=0.0)
    s[paid_key] = torch.maximum(s[paid_key], zmax)
    # mjlab multiplies every reward by step_dt: dividing here makes the episode sum
    # weight * (height gained / height_scale), independent of dt
    return delta / (env.step_dt * height_scale)


# --- rewards (>= 0, positive weight) -------------------------------------------------------
def jump_height_air(
    env,
    height_scale: float = 0.05,
    close_s: float = CLOSE_S,
    cap: float | None = None,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Pay increments of the in-flight COM-height frontier: one weight unit per
    `height_scale` metres of apex above z0. Max-so-far, so hovering, re-hopping to the same
    height or bouncing pays nothing; only a new record does. With `cap`, height above
    z0 + cap pays nothing (the paid frontier, and so jump_clawback, stops there; the apex
    latch still sees the true height)."""
    s = jump_state(env)
    s["close_s"] = close_s
    s = _update(env, env.scene[asset_cfg.name])
    return _pay_frontier(env, s, "zmax_air", "paid_air", height_scale, cap)


def jump_height_ground(
    env,
    height_scale: float = 0.05,
    ground_cap: float = 0.02,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Bootstrap: increments of the trunk-height frontier with or without flight, capped at
    `ground_cap` above z0 (bounded: at most weight * ground_cap / height_scale per episode)."""
    s = _update(env, env.scene[asset_cfg.name])
    s["ground_cap"] = ground_cap
    return _pay_frontier(env, s, "zmax_gnd", "paid_gnd", height_scale)


def jump_clawback(
    env,
    air_weight: float,
    ground_weight: float,
    height_scale: float = 0.05,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Cost (>= 0, weight -1): on the step an episode terminates (fall, too low, NaN; not the
    timeout), the height reward paid so far in it, in reward units (air_weight and
    ground_weight must equal the two frontier terms' weights). Declare it AFTER them: it reads
    what they paid this step. A jump that ends in a fall therefore nets exactly the fall
    penalty, whatever its height."""
    s = _update(env, env.scene[asset_cfg.name])
    units = (
        air_weight * (s["paid_air"] - s["z0"]).clamp(min=0.0)
        + ground_weight * (s["paid_gnd"] - s["z0"]).clamp(min=0.0)
    ) / height_scale
    return units / env.step_dt * env.termination_manager.terminated.float()


def _landing_gate(env, s: dict, window_s: float, full_height: float) -> torch.Tensor:
    """After the apex, for `window_s`, while at least one foot touches the ground; scaled by
    the apex height so the smallest possible hop does not buy the whole annuity."""
    since = (env.episode_length_buf - s["apex_step"]).float() * env.step_dt
    open_ = s["apex"] & (since <= window_s) & _feet_contact(env).any(dim=-1)
    scale = (s["apex_h"] / full_height).clamp(0.0, 1.0)
    return open_.float() * scale


def jump_landing(
    env,
    target_height: float,
    height_std: float = 0.02,
    upright_std: float = 0.3,
    vel_std: float = 0.3,
    window_s: float = 1.0,
    full_height: float = 0.02,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Stick the landing: exp(-(dz/height_std)^2) * exp(-(tilt/upright_std)^2) *
    exp(-(|v|/vel_std)^2) * both-feet fraction, inside the landing gate. Fixed window from the
    apex: arriving sooner does not buy more of it (no jackpot)."""
    asset = env.scene[asset_cfg.name]
    s = _update(env, asset)
    gate = _landing_gate(env, s, window_s, full_height)
    dz = _trunk_z(env, asset) - target_height
    tilt = torch.acos(_cos_tilt(asset).clamp(-1.0, 1.0))
    v = torch.nan_to_num(asset.data.root_link_lin_vel_w, nan=0.0).norm(dim=-1)
    feet = _feet_contact(env).float().mean(dim=-1)
    value = (
        torch.exp(-((dz / height_std) ** 2))
        * torch.exp(-((tilt / upright_std) ** 2))
        * torch.exp(-((v / vel_std) ** 2))
        * feet
    )
    return gate * value


def jump_upright_after_apex(
    env, window_s: float = 1.0, full_height: float = 0.02, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
    """Linear upright bootstrap inside the landing gate: clamp(cos tilt, 0, 1). Gradient far
    from the goal, where the product in jump_landing is ~0."""
    asset = env.scene[asset_cfg.name]
    s = _update(env, asset)
    return _landing_gate(env, s, window_s, full_height) * _cos_tilt(asset).clamp(0.0, 1.0)


# --- penalties (<= 0, POSITIVE weight) -----------------------------------------------------
def landing_vertical_accel_penalty(
    env, window_s: float = 1.0, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
    """-|a_z| of the trunk, only after the apex, while a foot touches the ground, inside the
    landing window. Ungated |a_z| would tax the take-off push and charge 9.81 on every step of
    free fall, i.e. it would tax the jump itself."""
    asset = env.scene[asset_cfg.name]
    s = _update(env, asset)
    vz = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 2], nan=0.0)
    prev = s.get("prev_vz")
    if prev is None or prev.shape != vz.shape:
        prev = vz.clone()
    a_z = (vz - prev) / env.step_dt
    s["prev_vz"] = vz.clone()
    since = (env.episode_length_buf - s["apex_step"]).float() * env.step_dt
    gate = s["apex"] & (since <= window_s) & _feet_contact(env).any(dim=-1)
    gate = gate & (env.episode_length_buf > 1)  # no cross-episode transient
    return -(a_z.abs() * gate.float())


# --- reset event ---------------------------------------------------------------------------
def reset_jump_state(
    env,
    env_ids: torch.Tensor | None,
    stand_z: float,
    asset_cfg: SceneEntityCfg = _ROBOT,
    standing_z_range: tuple[float, float] = (0.115, 0.125),
    tilt_max: float = math.radians(3.0),
    midair_prob: float = 0.0,
    midair_dz_range: tuple[float, float] = (0.0, 0.04),
    midair_vz_range: tuple[float, float] = (-0.6, 0.4),
):
    """Standing spawn near HOME (joints left by reset_robot_joints): random yaw, small tilt,
    trunk z in `standing_z_range`, zero velocity. A `midair_prob` slice instead starts in
    flight (reverse curriculum for the landing): trunk z = stand_z + U(midair_dz_range),
    v_z = U(midair_vz_range); its frontier starts at its ballistic apex, so a spawn's height and
    momentum never pay, only what the policy adds.

    Must run after reset_base / reset_robot_joints (dict insertion order)."""
    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device, dtype=torch.long)
    n = len(env_ids)
    dev = env.device
    s = jump_state(env)

    def u(lo, hi):
        return torch.rand(n, device=dev) * (hi - lo) + lo

    mid = torch.rand(n, device=dev) < midair_prob
    z = torch.where(mid, stand_z + u(*midair_dz_range), u(*standing_z_range))
    vz = torch.where(mid, u(*midair_vz_range), torch.zeros(n, device=dev))

    yaw, pitch, roll = u(-math.pi, math.pi), u(-tilt_max, tilt_max), u(-tilt_max, tilt_max)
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
    qpos[env_ids, 2] = z + env.scene.env_origins[env_ids, 2]
    qpos[env_ids, 3:7] = quat
    qvel[env_ids, :6] = 0.0
    qvel[env_ids, 2] = vz

    # placeholders: a standing spawn's frontier starts when _update latches the COM height at
    # step ARM_STEPS; a mid-air spawn's frontier never moves (it pays no height)
    start = z + vz.clamp(min=0.0) ** 2 / (2 * GRAVITY)
    s["z0"][env_ids] = start
    s["zmax_air"][env_ids] = start
    s["paid_air"][env_ids] = start
    s["zmax_gnd"][env_ids] = start
    s["paid_gnd"][env_ids] = start
    s["apex_h"][env_ids] = 0.0
    s["apex"][env_ids] = False
    s["mid"][env_ids] = mid
    s["apex_step"][env_ids] = 0
    s["air_steps"][env_ids] = torch.where(mid, MIN_FLIGHT_STEPS, 0)
    if "prev_vz" in s:
        s["prev_vz"][env_ids] = vz
