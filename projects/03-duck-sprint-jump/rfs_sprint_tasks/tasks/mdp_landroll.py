"""LandRoll MDP terms (Part 4 step 1b): the landing-bank spawn, the hand-off, the edge terms.

The roll itself is scored by Pollen's roulade terms, imported unchanged from microduck_rl's
mdp.py (landroll_env_cfg wires them). Their per-env state lives on the env object
(env._roulade_accum / _roulade_max / _roulade_paid / _roulade_head_latch, read by every
roulade term through mdp._update_roulade_accum); `reset_landroll_state` writes it for every
spawn kind.

Per-env state of this module, env._landroll (lazily created):
    x_far      the landing platform's near edge (world x) of the env's tile: the "far edge"
    bank_idx   the bank row the env spawned from, -1 for a Pollen spawn
    away_best  the record of clip(COM x - x_far, 0, AWAY_CAP) (the edge term's potential)
    away_paid  what the edge term paid this episode (clawed back on a pit fall)

The bank (landroll_bank.py, from the CPU chain's landings: landing_bank.py) holds, per state:
qpos / qvel in the mjlab robot's layout (identical joint order, the backlash hinges too) with
the root x past the far edge, y off the platform's centre line and z above its top; the last
and the previous action; the width of the gap it landed over; its offset from the first far
touch (control steps); com_x (whole-robot COM x past the far edge); and the CPU gate's own
accounting up to that state (landing_roll.score, axis "pollen": acc, acc_max, latch).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab_microduck.tasks import mdp as microduck_mdp

from rfs_sprint_tasks.tasks import mdp_leap
from rfs_sprint_tasks.tasks.leap_terrain import FAR_EDGE_PATCH, geometry

_ROBOT = SceneEntityCfg("robot")
AWAY_CAP = 0.10  # m: the edge term pays the COM's first 10 cm past the far edge, no more


def landroll_state(env) -> dict:
    if not hasattr(env, "_landroll"):
        n, dev = env.num_envs, env.device
        z = torch.zeros(n, device=dev)
        env._landroll = {
            "x_far": z.clone(), "away_best": z.clone(), "away_paid": z.clone(),
            "bank_idx": torch.full((n,), -1, dtype=torch.long, device=dev),
            "last_step": -1,
        }  # fmt: skip
    return env._landroll


def load_bank(env, path: str) -> dict:
    """The bank on the env's device, cached on the env; plus pools[(width index, offset)] =
    the row indices of that group."""
    cache = getattr(env, "_landroll_bank", None)
    if cache is not None and cache["path"] == path:
        return cache
    b = torch.load(path, map_location=env.device, weights_only=False)
    bank = {k: (v.to(env.device) if torch.is_tensor(v) else v) for k, v in b.items()}
    bank["path"] = path
    widths = torch.unique(bank["width"])
    bank["widths"] = widths
    wi = torch.argmin((bank["width"][:, None] - widths[None, :]).abs(), dim=1)
    offsets = sorted(int(o) for o in torch.unique(bank["offset"]))
    bank["offsets"] = offsets
    bank["pools"] = {(i, o): ((wi == i) & (bank["offset"] == o)).nonzero().flatten()
                     for i in range(len(widths)) for o in offsets}  # fmt: skip
    env._landroll_bank = bank
    return bank


def offset_probs(offsets: list[int], main: int, main_share: float) -> torch.Tensor:
    """main_share on the hand-off offset `main`, the rest spread evenly over the others."""
    p = torch.full((len(offsets),), (1.0 - main_share) / max(len(offsets) - 1, 1))
    if main in offsets:
        p[offsets.index(main)] = main_share
    else:
        p[:] = 1.0 / len(offsets)
    return p / p.sum()


def sample_bank(bank: dict, width: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
    """One bank row per env: the bank width nearest the env's gap, an offset drawn from probs,
    a uniform row of that (width, offset) group (falls back to any offset of the width)."""
    dev = width.device
    n = len(width)
    wi = torch.argmin((width[:, None] - bank["widths"][None, :]).abs(), dim=1)
    oi = torch.multinomial(probs.to(dev), n, replacement=True)
    out = torch.full((n,), -1, dtype=torch.long, device=dev)
    for i in range(len(bank["widths"])):
        for j, o in enumerate(bank["offsets"]):
            sel = ((wi == i) & (oi == j)).nonzero().flatten()
            if len(sel) == 0:
                continue
            pool = bank["pools"][(i, o)]
            if len(pool) == 0:
                pool = torch.cat([bank["pools"][(i, oo)] for oo in bank["offsets"]])
            out[sel] = pool[torch.randint(len(pool), (len(sel),), device=dev)]
    return out


def reset_landroll_state(
    env,
    env_ids: torch.Tensor | None,
    bank_path: str,
    bank_prob: float = 0.85,
    main_offset: int = 0,
    main_share: float = 0.5,
    yaw_noise: float = 0.01,
    x_noise: float = 0.001,
    y_noise: float = 0.02,
    y_clip: float = 0.40,
    pollen_x_range: tuple[float, float] = (0.35, 0.70),
    pollen_y_noise: float = 0.15,
    pollen: dict | None = None,
    asset_cfg: SceneEntityCfg = _ROBOT,
):
    """Spawn each env either from the landing bank (bank_prob) at the far edge of its own tile,
    or as one of Pollen's roulade spawns (reset_roulade_state with `pollen` as its params:
    standing or mid-roll) moved onto the landing platform, pollen_x_range past the far edge.

    Bank spawns: the row's state with x = x_far + its x past the edge (+/- x_noise), y = the
    tile's centre line + its y (+/- y_noise, clipped to +/- y_clip), z as recorded (the
    platform top is the env origin's z = 0), the heading turned by U(+/-yaw_noise) rad about
    the root (velocities with it), every joint as recorded (the noise is small: the median
    first contact is +1.2 mm past the edge, step 0, so a few mm moves a landing on or off the
    lip); the roulade accumulator, its frontier, the paid pointer and the head latch set to the
    CPU gate's own accounting at that state. Must run last among the reset events (after
    reset_base / reset_robot_joints). y_clip (0.40 m) shifts 615 of the bank's 7268 o = 0
    states inward (their |y| reaches 0.68 m; the tile is +/- 0.6 m)."""
    if env_ids is None or len(env_ids) == 0:
        return
    ids = env_ids.to(env.device, dtype=torch.long)
    n, dev = len(ids), env.device
    s = landroll_state(env)
    bank = load_bank(env, bank_path)
    qpos, qvel = env.sim.data.qpos, env.sim.data.qvel
    if bank["qpos"].shape[1] != qpos.shape[1] or bank["qvel"].shape[1] != qvel.shape[1]:
        raise ValueError(f"bank {bank_path}: nq/nv {tuple(bank['qpos'].shape)} vs the env's")

    def u(lo, hi, k=n):
        return torch.rand(k, device=dev) * (hi - lo) + lo

    terrain = env.scene.terrain
    origins = env.scene.env_origins[ids]
    rows, cols = terrain.terrain_levels[ids], terrain.terrain_types[ids]
    x_near = origins[:, 0] + geometry.ORIGIN_BACK
    x_far = terrain.flat_patches[FAR_EDGE_PATCH][rows, cols, 0, 0]
    s["x_far"][ids] = x_far
    is_bank = torch.rand(n, device=dev) < bank_prob

    # Pollen's spawns first (they write z, the quaternion, the root velocity and the joints),
    # then moved onto the landing platform
    pids = ids[~is_bank]
    if len(pids):
        microduck_mdp.reset_roulade_state(env, pids, **(pollen or {}))
        k = len(pids)
        qpos[pids, 0] = x_far[~is_bank] + u(*pollen_x_range, k=k)
        qpos[pids, 1] = origins[~is_bank, 1] + u(-pollen_y_noise, pollen_y_noise, k=k)
        s["bank_idx"][pids] = -1
        s["away_best"][pids] = AWAY_CAP  # already clear of the edge: the edge term pays nothing

    bids = ids[is_bank]
    if len(bids):
        probs = offset_probs(bank["offsets"], main_offset, main_share)
        k = sample_bank(bank, x_far[is_bank] - x_near[is_bank], probs)
        m = len(bids)
        q = bank["qpos"][k].clone()
        v = bank["qvel"][k].clone()
        dyaw = u(-yaw_noise, yaw_noise, k=m)
        q[:, 0] = x_far[is_bank] + q[:, 0] + u(-x_noise, x_noise, k=m)
        y = (q[:, 1] + u(-y_noise, y_noise, k=m)).clamp(-y_clip, y_clip)
        q[:, 1] = origins[is_bank, 1] + y
        q[:, 2] = origins[is_bank, 2] + q[:, 2]
        q[:, 3:7] = mdp_leap._quat_mul(mdp_leap.yaw_quat(dyaw), q[:, 3:7])
        c, sn = torch.cos(dyaw), torch.sin(dyaw)
        vx, vy = v[:, 0].clone(), v[:, 1].clone()
        v[:, 0], v[:, 1] = c * vx - sn * vy, sn * vx + c * vy  # (angular: body frame, unchanged)
        qpos[bids] = q
        qvel[bids] = v
        accum, max_accum, paid = microduck_mdp._roulade_state(env)
        accum[bids] = bank["acc"][k]
        max_accum[bids] = bank["acc_max"][k]
        paid[bids] = bank["acc_max"][k]
        env._roulade_head_latch[bids] = bank["latch"][k]
        s["bank_idx"][bids] = k
        s["away_best"][bids] = bank["com_x"][k].clamp(0.0, AWAY_CAP)
    s["away_paid"][ids] = 0.0


class LandRollHandoffCommand(CommandTerm):
    """No command of its own (a (N, 1) zero). Its reset restores a bank spawn's last action (and
    the one before it) into the action manager, which mjlab zeroes AFTER the reset events, and
    fills the actuator delay buffers with its targets (mdp_leap.prefill_delay): the roll policy's
    first observation and the servos see the hand-off as the CPU chain's post phase does (the
    leap's last action carried over). Pollen spawns keep mjlab's zero action."""

    cfg: LandRollHandoffCommandCfg

    def __init__(self, cfg: LandRollHandoffCommandCfg, env):
        super().__init__(cfg, env)
        self._zero = torch.zeros(self.num_envs, 1, device=self.device)

    @property
    def command(self):
        return self._zero

    def reset(self, env_ids):
        extras = super().reset(env_ids)
        bank = getattr(self._env, "_landroll_bank", None)
        if bank is None or env_ids is None or len(env_ids) == 0:
            return extras
        ids = env_ids.to(self.device, dtype=torch.long)
        k = landroll_state(self._env)["bank_idx"][ids]
        ids = ids[k >= 0]
        if len(ids) == 0:
            return extras
        k = k[k >= 0]
        a, ap = bank["last_action"][k], bank["prev_action"][k]
        am = self._env.action_manager
        am._action[ids] = a
        am._prev_action[ids] = ap
        am._prev_prev_action[ids] = ap
        mdp_leap.prefill_delay(am, ids, a)
        return extras

    def _update_metrics(self) -> None:
        pass

    def _resample_command(self, env_ids) -> None:
        pass

    def _update_command(self) -> None:
        pass


@dataclass(kw_only=True)
class LandRollHandoffCommandCfg(CommandTermCfg):
    def build(self, env) -> LandRollHandoffCommand:
        return LandRollHandoffCommand(self, env)


# --- observation (critic only) ---------------------------------------------------------------
def edge_obs(env, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(N, 4) in the critic's head_command slots: [COM x past the far edge (m), clipped to
    +/-0.5, 0, 0, 0]. Privileged (the actor's slots stay zero, as the roulade's): the value of a
    state on the lip depends on how far the pit is. Slot 0 is mirror-invariant (x)."""
    out = torch.zeros(env.num_envs, 4, device=env.device)
    asset = env.scene[asset_cfg.name]
    com_x = mdp_leap._com_x(asset)
    out[:, 0] = (com_x - landroll_state(env)["x_far"]).clamp(-0.5, 0.5)
    return out


def edge_time_obs(env, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Pilot 2 (outcome variant) critic head_command slots: edge_obs's slot 0, then [1] the share
    of the episode left (1 at the spawn, 0 at the time-out) and [2] 1.0 for a bank spawn, 0.0
    for a Pollen spawn. Privileged: the outcome term pays once, at the time-out, and only for
    bank spawns, so the value needs both to see it coming (the task is finite-horizon)."""
    out = edge_obs(env, asset_cfg)
    left = 1.0 - env.episode_length_buf.float() / float(env.max_episode_length)
    out[:, 1] = left.clamp(0.0, 1.0)
    out[:, 2] = (landroll_state(env)["bank_idx"] >= 0).float()
    return out


# --- rewards -----------------------------------------------------------------------------------
def _update_away(env, asset) -> dict:
    s = landroll_state(env)
    step = int(env.common_step_counter)
    if step == s["last_step"]:
        return s
    s["last_step"] = step
    p = (mdp_leap._com_x(asset) - s["x_far"]).clamp(0.0, AWAY_CAP)
    gain = (p - s["away_best"]).clamp(min=0.0)
    s["away_best"] = torch.maximum(s["away_best"], p)
    s["away_gain"] = gain
    s["away_paid"] = s["away_paid"] + gain / AWAY_CAP
    return s


def landroll_away(env, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Rises of the record of clip(COM x - x_far, 0, AWAY_CAP), one unit per AWAY_CAP: a capped
    potential (holding still or rocking pays 0; at most one unit an episode, from where the
    spawn already was). Clawed back by landroll_away_clawback on a pit fall."""
    s = _update_away(env, env.scene[asset_cfg.name])
    return s["away_gain"] / AWAY_CAP / env.step_dt


def landroll_away_clawback(env, weight: float, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Cost (weight -1), in reward units: on the step an episode terminates (pit, NaN; not the
    timeout) everything landroll_away paid this episode, x its weight. Must come after it."""
    s = _update_away(env, env.scene[asset_cfg.name])
    term = env.termination_manager.terminated.float()
    return weight * s["away_paid"] * term / env.step_dt


# --- step 1b-R: the crawl (LandRoll3) -----------------------------------------------------------
CRAWL_CAP = 0.40  # m: the feasibility search's recoveries crawled 0.4-0.6 m onto the platform


def _crawl_phi(env, asset, cap: float) -> torch.Tensor:
    """The potential, in units of 1: clip(COM x - x_far, 0, cap) / cap."""
    return (mdp_leap._com_x(asset) - landroll_state(env)["x_far"]).clamp(0.0, cap) / cap


def _update_crawl(env, asset, cap: float) -> dict:
    """Once per control step (step-guarded): crawl_gain = phi(now) - phi(previous step); on the
    first step of an episode (episode_length_buf <= 1: mjlab counts the step before the rewards)
    the previous potential is set to the current one and the gain is 0, for every spawn kind, so
    nothing is paid for where the spawn put the duck. crawl_paid = phi(now) - phi(first step), the
    episode's total so far."""
    s = landroll_state(env)
    step = int(env.common_step_counter)
    if s.get("crawl_step") == step:
        return s
    s["crawl_step"] = step
    phi = _crawl_phi(env, asset, cap)
    if "crawl_prev" not in s:
        s["crawl_prev"], s["crawl_first"] = phi.clone(), phi.clone()
    first = env.episode_length_buf <= 1
    s["crawl_prev"] = torch.where(first, phi, s["crawl_prev"])
    s["crawl_first"] = torch.where(first, phi, s["crawl_first"])
    s["crawl_gain"] = phi - s["crawl_prev"]
    s["crawl_prev"] = phi
    s["crawl_paid"] = phi - s["crawl_first"]
    return s


def landroll_crawl(env, cap: float = CRAWL_CAP, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Potential-based (gamma 1) crawl term: phi(s') - phi(s), phi = clip(COM x - x_far, 0, cap)
    / cap, so an episode pays phi(end) - phi(start) in units of the weight whatever the path
    (rocking back and forth nets 0; moving back toward the gap costs what moving away paid).
    Clawed back on a pit fall by landroll_crawl_clawback."""
    s = _update_crawl(env, env.scene[asset_cfg.name], cap)
    return s["crawl_gain"] / env.step_dt


def landroll_crawl_clawback(env, weight: float, cap: float = CRAWL_CAP,
                            asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:  # fmt: skip
    """Cost (weight -1), in reward units: on the step an episode terminates (pit, NaN; not the
    time-out) the episode's net crawl pay so far if positive (max(phi(now) - phi(first), 0)), x
    its weight: a crawl that ends in the pit nets nothing. Must come after landroll_crawl."""
    s = _update_crawl(env, env.scene[asset_cfg.name], cap)
    term = env.termination_manager.terminated.float()
    return weight * s["crawl_paid"].clamp(min=0.0) * term / env.step_dt


def landroll_crawl_stats(env, env_ids: torch.Tensor) -> dict[str, torch.Tensor]:
    """Logging (LandRoll3), over the bank episodes finishing now: the mean net crawl potential
    gained (phi(end) - phi(first step), units of 1 = CRAWL_CAP m; before any clawback), the share
    that ended >= half the cap past their first-step potential, and the same mean for those that
    timed out."""
    s = landroll_state(env)
    ids = env_ids.to(env.device, dtype=torch.long)
    ran = env.episode_length_buf[ids] > 0
    bank = (s["bank_idx"][ids] >= 0) & ran
    nb = max(int(bank.sum()), 1)
    z = torch.zeros(env.num_envs, device=env.device)
    paid = s.get("crawl_paid", z)[ids]
    tout = env.termination_manager.time_outs[ids] & bank
    return {
        "bank_crawl": (paid * bank).sum() / nb,
        "bank_crawl_half": ((paid >= 0.5) & bank).sum() / nb,
        "bank_crawl_timeout": (paid * tout).sum() / max(int(tout.sum()), 1),
    }


# --- pilot 2: the end-of-episode outcome (bank spawns) ----------------------------------------
OUTCOME_ROLL_DEG = 270.0  # landing_roll.ROLL_DEG
OUTCOME_TILT_DEG = 20.0  # landing_roll.UPRIGHT_TILT
OUTCOME_HOLD_S = 1.0  # landing_roll.UPRIGHT_HOLD_S
OUTCOME_PROBE_S = 3.0  # logged only: the chain's W (the swap to velstand)


def _update_accum(env, asset) -> None:  # (a seam: the fake-env tests replace it)
    microduck_mdp._update_roulade_accum(env, asset)


def _update_outcome(env, asset, z_min: float, tilt_max_deg: float, hold_s: float,
                    roll_deg: float) -> dict:  # fmt: skip
    """Once per control step (step-guarded): the roulade accumulator (Pollen's, the same one the
    roll terms and the gate's axis "pollen" read), then `up_steps`, the current run of control
    steps that are upright (tilt < tilt_max_deg, trunk root z above the platform top >= z_min)
    AFTER the frontier passed roll_deg (landing_roll.score orders the hold after the 270-deg
    index the same way), restarted on the first step of an episode; `ok` = frontier >= roll_deg
    AND the head latch AND that run >= hold_s; `ok_probe` = `ok` as it stood at OUTCOME_PROBE_S
    into the episode (logging)."""
    import math

    s = landroll_state(env)
    step = int(env.common_step_counter)
    if s.get("outcome_step") == step:
        return s
    s["outcome_step"] = step
    _update_accum(env, asset)
    n, dev = env.num_envs, env.device
    if "up_steps" not in s:
        s["up_steps"] = torch.zeros(n, dtype=torch.long, device=dev)
        s["ok_probe"] = torch.zeros(n, dtype=torch.bool, device=dev)
    first = env.episode_length_buf <= 1
    s["up_steps"] = torch.where(first, torch.zeros_like(s["up_steps"]), s["up_steps"])
    s["ok_probe"] = s["ok_probe"] & ~first
    _, mx, _ = microduck_mdp._roulade_state(env)
    rolled = mx >= math.radians(roll_deg)
    u_z = -asset.data.projected_gravity_b[:, 2]  # world z of the trunk's up axis
    z = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    up = rolled & (u_z > math.cos(math.radians(tilt_max_deg))) & (z >= z_min)
    s["up_steps"] = torch.where(up, s["up_steps"] + 1, torch.zeros_like(s["up_steps"]))
    s["ok"] = rolled & env._roulade_head_latch & (s["up_steps"] >= round(hold_s / env.step_dt))
    probe = env.episode_length_buf == round(OUTCOME_PROBE_S / env.step_dt)
    s["ok_probe"] = torch.where(probe, s["ok"], s["ok_probe"])
    return s


def landroll_outcome(env, win: float, lose: float, z_min: float,
                     tilt_max_deg: float = OUTCOME_TILT_DEG, hold_s: float = OUTCOME_HOLD_S,
                     roll_deg: float = OUTCOME_ROLL_DEG,
                     asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:  # fmt: skip
    """Pilot 2 (weight 1, reward units): on the time-out step of a BANK spawn, `win` if the roll
    is done (frontier >= roll_deg with the head latch) and the duck has stood upright for
    >= hold_s since (_update_outcome's `ok`), else `lose`. Nothing on any other step, for Pollen
    spawns, or when the same step also terminated (a pit fall pays FALL_W already). The reward
    manager computes after the termination manager, so the time-out is known on its own step."""
    s = _update_outcome(env, env.scene[asset_cfg.name], z_min, tilt_max_deg, hold_s, roll_deg)
    tm = env.termination_manager
    end = tm.time_outs & ~tm.terminated & (s["bank_idx"] >= 0)
    val = torch.where(s["ok"], torch.full_like(s["x_far"], win), torch.full_like(s["x_far"], lose))
    s["outcome_win"] = end & s["ok"]
    s["outcome_end"] = end
    return val * end.float() / env.step_dt


def landroll_outcome_stats(env, env_ids: torch.Tensor) -> dict[str, torch.Tensor]:
    """Logging (pilot 2), over the bank episodes finishing now: `bank_success` = the share the
    outcome term paid `win` on (the same boolean it paid on; a pit fall counts as no success),
    `bank_timeout` = the share that reached the time-out, `bank_ok3s` = the share whose `ok`
    held at OUTCOME_PROBE_S (the chain swaps to velstand there)."""
    s = landroll_state(env)
    ids = env_ids.to(env.device, dtype=torch.long)
    ran = env.episode_length_buf[ids] > 0
    bank = (s["bank_idx"][ids] >= 0) & ran
    nb = max(int(bank.sum()), 1)
    z = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    win, end = s.get("outcome_win", z)[ids], s.get("outcome_end", z)[ids]
    probe = s.get("ok_probe", z)[ids]
    return {
        "bank_success": (win & bank).sum() / nb,
        "bank_timeout": (end & bank).sum() / nb,
        "bank_ok3s": (probe & bank).sum() / nb,
    }


# --- curriculum (logging only) -----------------------------------------------------------------
def landroll_stats(env, env_ids: torch.Tensor) -> dict[str, torch.Tensor]:
    """Logging, over the episodes finishing now (episode_length > 0): the share of bank spawns,
    their pit falls, their roll frontier >= 270 deg, their head latch, and the same frontier
    share for Pollen spawns. Runs at reset, before the reset events (it reads the finished
    episode)."""
    import math

    s = landroll_state(env)
    ids = env_ids.to(env.device, dtype=torch.long)
    ran = env.episode_length_buf[ids] > 0
    bank = (s["bank_idx"][ids] >= 0) & ran
    pol = (s["bank_idx"][ids] < 0) & ran
    fell = env.termination_manager.terminated[ids]
    _, mx, _ = microduck_mdp._roulade_state(env)
    rolled = mx[ids] >= math.radians(270.0)
    latch = env._roulade_head_latch[ids]
    nb, npol = max(int(bank.sum()), 1), max(int(pol.sum()), 1)
    z = torch.tensor(0.0, device=env.device)
    return {
        "bank_share": bank.sum() / max(int(ran.sum()), 1) if ran.any() else z,
        "bank_pit": (fell & bank).sum() / nb,
        "bank_roll270": (rolled & bank).sum() / nb,
        "bank_latch": (latch & bank).sum() / nb,
        "bank_roll270_latch_nopit": (rolled & latch & ~fell & bank).sum() / nb,
        "pollen_roll270": (rolled & pol).sum() / npol,
        "pollen_pit": (fell & pol).sum() / npol,
    }
