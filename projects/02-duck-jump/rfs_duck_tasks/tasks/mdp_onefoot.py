"""MDP terms for the one-foot tasks (stage A: stand on one foot; stage B: jump, land on one foot).

Naming: the command names the SUPPORT foot, the one that stays on the ground. The other foot is
the LIFTED foot.

    command   `twist` = [0, c, 0], c = +1: stand on the LEFT foot, c = -1: on the RIGHT foot.
              The choice sits in the lin_vel_y slot (actor obs index 49) because microduck_rl's
              mirror (`symmetry.microduck_vel_symmetry`) negates lin_vel_y while it swaps the
              left and right legs: the mirror of "stand on the left foot, c = +1" is "stand on
              the right foot, c = -1", so the mirror loss stays valid (tests/test_onefoot_mdp.py).
    hold      upright (tilt < 30 deg), trunk z >= HOLD_MIN_Z, the support foot touches the
              terrain, the lifted foot does not, and the lifted foot's site is >= CLEAR_M above
              the support foot's site. Per-foot contact comes from two single-geom sensors (as
              BallKick's support-foot sensor), so left/right identity does not rest on slot order.
    wrong     the lifted foot touches and the support foot does not (standing on the wrong foot).
    gates     mode "stand" (stage A): from ARM_STEPS until `close_s` before the timeout, so a
              hold has to survive to the timeout to keep its pay.
              mode "land" (stage B): after the jump apex (mdp.py's latch) for `window_s`, scaled
              by min(1, apex height / full_height), so a tiny hop does not buy the landing pay.
    clawback  every positive task term here records what it paid (`paid[key]`, the unweighted
              episode sum); `onefoot_clawback` charges the weighted total back on a termination,
              so "do the trick, then fall" nets the fall penalty.

Sign convention (microduck_rl AGENTS.md): cost functions return >= 0 and get a NEGATIVE weight;
rewards return >= 0 and get a positive weight.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from rfs_duck_tasks.tasks import mdp as jump_mdp

_ROBOT = SceneEntityCfg("robot")

# names: load-bearing, the env cfg declares sensors and sites with exactly these names
LEFT_FOOT_SENSOR = "left_foot_ground_contact"
RIGHT_FOOT_SENSOR = "right_foot_ground_contact"
FOOT_SITES = ("left_foot", "right_foot")
COMMAND = "twist"
FOOT_SLOT = 1  # lin_vel_y of the twist command
FOOT_OBS_INDEX = 48 + FOOT_SLOT  # in the 61-D actor obs (symmetry.py's layout)
LEFT, RIGHT = 1.0, -1.0

CLEAR_M = 0.005  # lifted-foot site above the support-foot site
# trunk z: 0.117 at HOME, 0.095 at a 50 % Roulade tuck (kinematic, data/training/RUN.md)
HOLD_MIN_Z = 0.09


# --- command -------------------------------------------------------------------------------
class FootChoiceCommand(CommandTerm):
    """Constant twist [0, c, 0] per episode, c = +1 (stand on the left foot) or -1 (right).
    `cfg.foot` fixes c (eval / deployment); None draws it 50/50 at every resample."""

    cfg: FootChoiceCommandCfg

    def __init__(self, cfg: FootChoiceCommandCfg, env):
        super().__init__(cfg, env)
        self._command = torch.zeros(self.num_envs, 3, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self._command

    def _update_metrics(self) -> None:
        pass

    def _update_command(self) -> None:
        pass

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        if n == 0:
            return
        if self.cfg.foot is None:
            c = torch.where(torch.rand(n, device=self.device) < 0.5, LEFT, RIGHT)
        else:
            c = torch.full((n,), float(self.cfg.foot), device=self.device)
        self._command[env_ids] = 0.0
        self._command[env_ids, FOOT_SLOT] = c


@dataclass(kw_only=True)
class FootChoiceCommandCfg(CommandTermCfg):
    foot: float | None = None  # LEFT, RIGHT or None (random)

    def build(self, env) -> FootChoiceCommand:
        return FootChoiceCommand(self, env)


def support_is_left(env) -> torch.Tensor:
    """(N,) bool: True when the command says stand on the left foot."""
    return env.command_manager.get_command(COMMAND)[:, FOOT_SLOT] > 0.0


# --- state ---------------------------------------------------------------------------------
def onefoot_state(env) -> dict:
    if not hasattr(env, "_onefoot"):
        n, dev = env.num_envs, env.device
        env._onefoot = {
            "paid": {},  # key -> (N,) unweighted episode sum of that term (value x dt)
            "hold": torch.zeros(n, dtype=torch.bool, device=dev),
            "wrong": torch.zeros(n, dtype=torch.bool, device=dev),
            "support_contact": torch.zeros(n, dtype=torch.bool, device=dev),
            "upright": torch.zeros(n, dtype=torch.bool, device=dev),
            "hold_steps": torch.zeros(n, dtype=torch.long, device=dev),
            "touched": torch.zeros(n, dtype=torch.bool, device=dev),  # lifted foot, post apex
            "bonus_paid": torch.zeros(n, dtype=torch.bool, device=dev),
            "last_step": -1,
        }
    return env._onefoot


def _found(env, name: str) -> torch.Tensor:
    found = env.scene.sensors[name].data.found
    return (found.reshape(found.shape[0], -1) > 0).any(dim=-1)


def foot_site_ids(env, asset) -> list[int]:
    """[left, right] site ids, resolved by name once."""
    cache = env.__dict__.setdefault("_rfs_foot_site_ids", {})
    if id(asset) not in cache:
        cache[id(asset)] = [asset.find_sites(n)[0][0] for n in FOOT_SITES]
    return cache[id(asset)]


def _pick(left: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a where the support foot is the left one, else b."""
    return torch.where(left, a, b)


def _update(env, asset) -> dict:
    """Advance the one-foot state once per control step (step-guarded, as mdp._update)."""
    js = jump_mdp._update(env, asset)  # apex latch for stage B; harmless in stage A
    s = onefoot_state(env)
    step = int(env.common_step_counter)
    if step == s["last_step"]:
        return s
    s["last_step"] = step
    left = support_is_left(env)
    c_left, c_right = _found(env, LEFT_FOOT_SENSOR), _found(env, RIGHT_FOOT_SENSOR)
    sup_c, lift_c = _pick(left, c_left, c_right), _pick(left, c_right, c_left)
    ids = foot_site_ids(env, asset)
    z = torch.nan_to_num(asset.data.site_pos_w[:, ids, 2], nan=0.0)  # (N, 2) left, right
    clear = _pick(left, z[:, 1] - z[:, 0], z[:, 0] - z[:, 1])
    upright = jump_mdp._cos_tilt(asset) > jump_mdp.UPRIGHT_COS
    high = jump_mdp._trunk_z(env, asset) >= HOLD_MIN_Z
    s["support_contact"] = sup_c
    s["upright"] = upright
    s["hold"] = upright & high & sup_c & ~lift_c & (clear >= CLEAR_M)
    s["wrong"] = lift_c & ~sup_c
    s["hold_steps"] = torch.where(s["hold"], s["hold_steps"] + 1, torch.zeros_like(s["hold_steps"]))
    s["touched"] = s["touched"] | (js["apex"] & lift_c)
    return s


def _gate(env, mode: str, close_s: float, window_s: float, full_height: float) -> torch.Tensor:
    """(N,) float in [0, 1]: when task pay may flow (see the module docstring)."""
    t = env.episode_length_buf
    if mode == "stand":
        close_steps = int(round(close_s / env.step_dt))
        open_ = (t >= jump_mdp.ARM_STEPS) & (t <= env.max_episode_length - close_steps)
        return open_.float()
    if mode == "land":
        js = jump_mdp.jump_state(env)
        since = (t - js["apex_step"]).float() * env.step_dt
        open_ = js["apex"] & (since <= window_s)
        return open_.float() * (js["apex_h"] / full_height).clamp(0.0, 1.0)
    raise ValueError(f"mode must be 'stand' or 'land', not {mode!r}")


def _record(env, s: dict, key: str, value: torch.Tensor) -> torch.Tensor:
    paid = s["paid"].setdefault(key, torch.zeros_like(value))
    s["paid"][key] = paid + value * env.step_dt
    return value


# --- rewards (>= 0, positive weight) -------------------------------------------------------
def onefoot_hold(
    env,
    mode: str = "stand",
    close_s: float = 0.5,
    window_s: float = 2.0,
    full_height: float = 0.02,
    key: str = "onefoot_hold",
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """1 per step of hold (support foot only, lifted foot clear, upright, trunk high), inside
    the gate. Standing on both feet, on the wrong foot, or hopping pays nothing."""
    s = _update(env, env.scene[asset_cfg.name])
    value = s["hold"].float() * _gate(env, mode, close_s, window_s, full_height)
    return _record(env, s, key, value)


def com_over_support_foot(
    env,
    std: float = 0.02,
    mode: str = "stand",
    close_s: float = 0.5,
    window_s: float = 2.0,
    full_height: float = 0.02,
    key: str = "com_over_support",
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Shaping for the weight shift: exp(-d^2 / std^2), d = horizontal distance from the
    whole-robot COM (subtree_com of the root, as mdp._com_z) to the support foot's site, while
    upright with the support foot down, inside the gate. (microduck_rl's com_over_support_foot
    is gated on a kick phase and uses the root body's own COM, so it is not reused.)"""
    asset = env.scene[asset_cfg.name]
    s = _update(env, asset)
    left = support_is_left(env)
    ids = foot_site_ids(env, asset)
    feet_xy = asset.data.site_pos_w[:, ids, :2]  # (N, 2, 2)
    foot_xy = torch.where(left[:, None], feet_xy[:, 0], feet_xy[:, 1])
    com_xy = asset.data.data.subtree_com[:, asset.indexing.root_body_id, :2]
    d2 = torch.nan_to_num(((com_xy - foot_xy) ** 2).sum(dim=-1), nan=1e3)
    on = (s["upright"] & s["support_contact"]).float()
    value = torch.exp(-d2 / std**2) * on * _gate(env, mode, close_s, window_s, full_height)
    return _record(env, s, key, value)


def onefoot_landing_bonus(
    env,
    confirm_s: float = 1.0,
    window_s: float = 2.0,
    full_height: float = 0.02,
    key: str = "onefoot_landing_bonus",
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Stage B: paid ONCE per episode, on the step a confirmed one-foot landing is reached:
    after the apex, inside the landing window, `confirm_s` of consecutive hold, and the lifted
    foot has not touched the ground since the apex (a two-foot landing followed by a lift does
    not qualify). Episode sum = weight x min(1, apex / full_height)."""
    s = _update(env, env.scene[asset_cfg.name])
    confirm_steps = int(round(confirm_s / env.step_dt))
    gate = _gate(env, "land", 0.0, window_s, full_height)
    new = (gate > 0) & s["hold"] & (s["hold_steps"] >= confirm_steps) & ~s["touched"]
    new = new & ~s["bonus_paid"]
    s["bonus_paid"] = s["bonus_paid"] | new
    # mjlab multiplies by step_dt: dividing here pays exactly `gate` units on that step
    return _record(env, s, key, new.float() * gate / env.step_dt)


# --- costs (>= 0, NEGATIVE weight) ---------------------------------------------------------
def onefoot_wrong_foot(env, mode: str = "stand", asset_cfg: SceneEntityCfg = _ROBOT):
    """1 per step on the wrong foot alone; stage A from ARM_STEPS, stage B after the apex
    (a take-off in which one foot leaves first is not taxed)."""
    s = _update(env, env.scene[asset_cfg.name])
    if mode == "stand":
        on = env.episode_length_buf >= jump_mdp.ARM_STEPS
    elif mode == "land":
        on = jump_mdp.jump_state(env)["apex"]
    else:
        raise ValueError(f"mode must be 'stand' or 'land', not {mode!r}")
    return (s["wrong"] & on).float()


def onefoot_clawback(env, weights: dict[str, float]) -> torch.Tensor:
    """Cost (>= 0, weight -1): on the step an episode terminates (fall, too low, NaN; not the
    timeout), sum_k weights[k] * paid[k] in reward units. `weights` must equal the paying
    terms' weights; declare it AFTER them (it reads what they paid this step)."""
    s = onefoot_state(env)
    term = env.termination_manager.terminated.float()
    units = torch.zeros(env.num_envs, device=env.device)
    for key, w in weights.items():
        if key in s["paid"]:
            units = units + w * s["paid"][key]
    return units / env.step_dt * term


# --- reset event ---------------------------------------------------------------------------
def reset_onefoot_state(env, env_ids: torch.Tensor | None):
    """Zero the one-foot state of the reset envs. Runs after mdp.reset_jump_state."""
    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device, dtype=torch.long)
    s = onefoot_state(env)
    for v in s["paid"].values():
        v[env_ids] = 0.0
    for k in ("hold", "wrong", "support_contact", "upright", "touched", "bonus_paid"):
        s[k][env_ids] = False
    s["hold_steps"][env_ids] = 0
