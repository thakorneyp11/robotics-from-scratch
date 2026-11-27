"""Sprint MDP terms: pay new forward ground, nothing else (any pose).

State per env (env._sprint, lazily created):
  origin  (N, 2)  whole-robot COM xy at the episode's first step
  dir     (N, 2)  unit vector of the spawn heading (trunk forward axis, standing spawn)
  best    (N,)    the record of forward progress p = (COM_xy - origin) . dir, metres
  gain    (N,)    this step's rise of the record (>= 0)
  need    (N,)    bool: the reference is taken on the next update (set by the reset event)

Progress is measured on the WHOLE-robot COM (MuJoCo subtree_com of the root body), so neither a
stretch of the neck nor a lunge of one leg pays more than the body really moved, and only the
record pays: rocking back and forth, or curving away from the spawn heading, earns nothing.
"""

from __future__ import annotations

import torch
from mjlab.managers import SceneEntityCfg
from rfs_duck_tasks.tasks import mdp as jump_mdp

_ROBOT = SceneEntityCfg("robot")


def sprint_state(env) -> dict:
    if not hasattr(env, "_sprint"):
        n, dev = env.num_envs, env.device
        env._sprint = {
            "origin": torch.zeros(n, 2, device=dev),
            "dir": torch.tensor([1.0, 0.0], device=dev).repeat(n, 1),
            "best": torch.zeros(n, device=dev),
            "gain": torch.zeros(n, device=dev),
            "need": torch.ones(n, dtype=torch.bool, device=dev),
            "last_step": -1,
        }
    return env._sprint


def com_xy(asset) -> torch.Tensor:
    return asset.data.data.subtree_com[:, asset.indexing.root_body_id, :2]


def progress(env, asset) -> torch.Tensor:
    """Forward progress along the spawn heading, metres (N,)."""
    s = sprint_state(env)
    return ((com_xy(asset) - s["origin"]) * s["dir"]).sum(-1)


def _update(env, asset) -> dict:
    s = sprint_state(env)
    step = int(env.common_step_counter)
    if step == s["last_step"]:
        return s
    s["last_step"] = step
    need = s["need"]
    if need.any():
        h = asset.data.heading_w
        d = torch.stack([torch.cos(h), torch.sin(h)], dim=-1)
        s["origin"] = torch.where(need.unsqueeze(-1), com_xy(asset), s["origin"])
        s["dir"] = torch.where(need.unsqueeze(-1), d, s["dir"])
        s["best"] = torch.where(need, torch.zeros_like(s["best"]), s["best"])
        s["need"] = torch.zeros_like(need)
    p = torch.nan_to_num(progress(env, asset), nan=0.0)
    s["gain"] = (p - s["best"]).clamp(min=0.0)
    s["best"] = torch.maximum(s["best"], p)
    return s


# --- events ----------------------------------------------------------------------------------
def reset_sprint_state(
    env, env_ids: torch.Tensor | None, stand_z: float, asset_cfg: SceneEntityCfg = _ROBOT
):
    """02's standing spawn (random yaw, tilt < 3 deg, zero velocity, never mid-air), then the
    progress reference is re-taken on the episode's first update. Runs after reset_base /
    reset_robot_joints (dict insertion order)."""
    if env_ids is None or len(env_ids) == 0:
        return
    jump_mdp.reset_jump_state(env, env_ids, stand_z=stand_z, asset_cfg=asset_cfg, midair_prob=0.0)
    s = sprint_state(env)
    ids = env_ids.to(env.device, dtype=torch.long)
    s["need"][ids] = True
    s["best"][ids] = 0.0
    s["gain"][ids] = 0.0


# --- rewards ---------------------------------------------------------------------------------
def sprint_progress(env, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """The rise of the forward-progress record this step, per second (>= 0, positive weight):
    mjlab multiplies by step_dt, so an episode pays weight x metres of new forward ground."""
    s = _update(env, env.scene[asset_cfg.name])
    return s["gain"] / env.step_dt


def yaw_rate_l2(env, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """World-z angular velocity squared (negative weight): the one heading signal the actor can
    observe (its gyro), so it can learn to hold a straight line for the later leap."""
    w = env.scene[asset_cfg.name].data.root_link_ang_vel_w[:, 2]
    return torch.nan_to_num(w, nan=0.0) ** 2
