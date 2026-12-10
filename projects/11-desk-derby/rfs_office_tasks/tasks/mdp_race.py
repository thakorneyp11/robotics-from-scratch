"""Race MDP terms: pay new forward ground along the lane, nothing else (any pose).

The lane is world +x through the env's spawn point (env origin; spawns have no xy jitter, only
yaw). Progress p = root x - origin x, where the root is the racer's `base` body frame origin
(the bottom centre of its footprint): opening a lid or pulling a drawer out moves no root, so
it pays nothing. Only the record pays (`record_gain`): rocking back and forth, or sliding back
and returning, earns nothing.

State per env (env._race, lazily created): best (N,) the record of p, m; gain (N,) this step's
rise of the record (>= 0); last_step.

Observation layout (`racer_obs`, mirrored by experiments/race/policy.py for the CPU replay):
  [0:3]   projected gravity, body frame
  [3:6]   root linear velocity, body frame, m/s
  [6:9]   root angular velocity, body frame, rad/s
  [9:12]  lane direction (world +x) in the body frame
  [12]    lateral offset from the lane centre line, m
  then per joint, position joints first (metadata order), then velocity joints:
    position joint: (q - mid) / half_range, 0.1 * qd
    velocity joint: sin q, cos q, 0.1 * qd
  then the policy's previous raw action (n_act)
"""

from __future__ import annotations

import torch
from mjlab.managers import SceneEntityCfg

_ROBOT = SceneEntityCfg("robot")
VEL_SCALE = 0.1


def record_gain(best: torch.Tensor, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(gain, new best): the rise of the progress record, >= 0. NaN progress pays nothing."""
    p = torch.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)
    gain = (p - best).clamp(min=0.0)
    return gain, torch.maximum(best, p)


def lane_dir_body(quat_wxyz: torch.Tensor) -> torch.Tensor:
    """World +x expressed in the body frame: R^T e_x = the first row of R (N, 3)."""
    w, x, y, z = quat_wxyz.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1)


def race_state(env) -> dict:
    if not hasattr(env, "_race"):
        n, dev = env.num_envs, env.device
        env._race = {"best": torch.zeros(n, device=dev), "gain": torch.zeros(n, device=dev),
                     "last_step": -1}  # fmt: skip
    return env._race


def progress(env, asset) -> torch.Tensor:
    return asset.data.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0]


def lateral(env, asset) -> torch.Tensor:
    return asset.data.root_link_pos_w[:, 1] - env.scene.env_origins[:, 1]


def _update(env, asset) -> dict:
    s = race_state(env)
    step = int(env.common_step_counter)
    if step != s["last_step"]:
        s["last_step"] = step
        s["gain"], s["best"] = record_gain(s["best"], progress(env, asset))
    return s


# --- events ----------------------------------------------------------------------------------
def reset_race_state(env, env_ids: torch.Tensor | None, asset_cfg: SceneEntityCfg = _ROBOT):
    """The record starts again at 0 (the spawn is at the env origin)."""
    if env_ids is None or len(env_ids) == 0:
        return
    s = race_state(env)
    ids = env_ids.to(env.device, dtype=torch.long)
    s["best"][ids] = 0.0
    s["gain"][ids] = 0.0


# --- observations ----------------------------------------------------------------------------
def racer_obs(env, pos_joints: tuple[str, ...], mids: tuple[float, ...],
              halves: tuple[float, ...], vel_joints: tuple[str, ...],
              asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:  # fmt: skip
    asset = env.scene[asset_cfg.name]
    d = asset.data
    parts = [d.projected_gravity_b, d.root_link_lin_vel_b, d.root_link_ang_vel_b,
             lane_dir_body(d.root_link_quat_w), lateral(env, asset).unsqueeze(-1)]  # fmt: skip
    if pos_joints:
        ids, _ = asset.find_joints(pos_joints, preserve_order=True)
        q, qd = d.joint_pos[:, ids], d.joint_vel[:, ids]
        mid = torch.tensor(mids, device=env.device)
        half = torch.tensor(halves, device=env.device)
        parts += [(q - mid) / half, VEL_SCALE * qd]
    if vel_joints:
        ids, _ = asset.find_joints(vel_joints, preserve_order=True)
        q, qd = d.joint_pos[:, ids], d.joint_vel[:, ids]
        parts += [torch.sin(q), torch.cos(q), VEL_SCALE * qd]
    parts.append(env.action_manager.action)
    return torch.nan_to_num(torch.cat(parts, dim=-1), nan=0.0)


def race_progress_obs(env, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Critic only: the progress and its record (m)."""
    asset = env.scene[asset_cfg.name]
    return torch.stack([progress(env, asset), race_state(env)["best"]], -1)


# --- rewards ---------------------------------------------------------------------------------
def race_progress(env, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """The rise of the progress record this step, per second (>= 0, positive weight): mjlab
    multiplies by step_dt, so an episode pays weight x metres of new forward ground."""
    s = _update(env, env.scene[asset_cfg.name])
    return s["gain"] / env.step_dt


def lane_drift_l2(env, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Lateral offset from the lane centre line, squared (m^2; negative weight)."""
    return torch.nan_to_num(lateral(env, env.scene[asset_cfg.name]), nan=0.0) ** 2


def effort_l2(env, limits: tuple[float, ...], asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Mean squared actuator force as a fraction of its limit (negative weight): the same
    "energy" cost for a 0.3 N m flap and a 40 N m chair back."""
    f = env.scene[asset_cfg.name].data.actuator_force
    lim = torch.tensor(limits, device=env.device)
    return torch.nan_to_num((f / lim) ** 2, nan=0.0).mean(-1)
