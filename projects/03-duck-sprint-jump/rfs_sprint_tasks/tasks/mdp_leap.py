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
    return env._leap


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
    terrain = env.scene.terrain
    s = leap_state(env)
    ids = env_ids.to(env.device, dtype=torch.long)
    ran = env.episode_length_buf[ids] > 0
    counts = ran & ~s["explore"][ids]
    fell = env.termination_manager.terminated[ids]
    up = s["crossed_ever"][ids] & counts
    down = fell & ~s["crossed_ever"][ids] & counts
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
