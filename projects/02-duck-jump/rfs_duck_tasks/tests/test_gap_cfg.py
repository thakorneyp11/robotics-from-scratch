"""Cfg invariants of Rfs-JumpGap-Backlash-MicroDuck at both current limits (CPU, no env built)."""

import pytest
import torch
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg
from mjlab_microduck.robot import microduck_constants as mc
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.symmetry import microduck_vel_symmetry
from rfs_duck_tasks.robot import CurrentLimitedBacklashBamActuatorCfg
from rfs_duck_tasks.tasks import mdp_gap
from rfs_duck_tasks.tasks.gap_terrain import TILE_SIZE, TwoPlatformGapTerrainCfg, geometry
from rfs_duck_tasks.tasks.jump_gap_env_cfg import TASK_ID, TASK_ID_1A75, make_jump_gap_env_cfg
from rfs_duck_tasks.tasks.jump_high_env_cfg import ACTOR_ORDER, CRITIC_ORDER
from rfs_duck_tasks.tasks.jump_high_env_cfg import TASK_ID as JUMP_HIGH
from tensordict import TensorDict

AMPS = {TASK_ID: 1.0, TASK_ID_1A75: 1.75}

# every reward term and the sign its weight must have (AGENTS.md)
EXPECTED_SIGN = {
    "gap_progress": +1,
    "gap_success": +1,
    "gap_clawback": -1,  # cost: the progress + success pay of a fallen episode
    "gap_alive": +1,
    "trunk_head_impact": -1,
    "fall": -1,
    "action_rate_l2": -1,
    "dof_pos_limits": -1,
    "body_ang_vel": -1,
    "angular_momentum": -1,
    "self_collisions": -1,
    "joint_torque_rate_l2": 0,  # 0 until the curriculum turns it on (negative)
}
TASK_REWARDS = {"gap_progress", "gap_success", "gap_alive"}

CASES = [(t, p) for t in AMPS for p in (False, True)]


@pytest.fixture(params=CASES, ids=[f"{t}-{'play' if p else 'train'}" for t, p in CASES])
def cfg(request):
    task, play = request.param
    c = load_env_cfg(task, play=play)
    c._rfs_task, c._rfs_play = task, play
    return c


def test_registered():
    assert TASK_ID in list_tasks() and TASK_ID_1A75 in list_tasks()


def test_reward_signs(cfg):
    assert set(cfg.rewards) == set(EXPECTED_SIGN), set(cfg.rewards) ^ set(EXPECTED_SIGN)
    for name, sign in EXPECTED_SIGN.items():
        w = cfg.rewards[name].weight
        assert (w > 0) if sign > 0 else (w < 0) if sign < 0 else (w == 0), (name, w)
    for cur in cfg.curriculum.values():
        if cur.func is microduck_mdp.reward_weight:
            name = cur.params["reward_name"]
            for stage in cur.params["weight_stages"]:
                assert stage["weight"] * (EXPECTED_SIGN[name] or -1) >= 0, (name, stage)


def test_clawback_after_its_terms_with_matching_weights(cfg):
    names = list(cfg.rewards)
    assert names.index("gap_clawback") > max(names.index("gap_progress"),
                                             names.index("gap_success"))  # fmt: skip
    p = cfg.rewards["gap_clawback"].params
    assert p["progress_weight"] == cfg.rewards["gap_progress"].weight
    assert p["success_weight"] == cfg.rewards["gap_success"].weight
    assert p["x_scale"] == cfg.rewards["gap_progress"].params["x_scale"]
    # the success bonus dominates the fall penalty and the alive term over an episode
    fall_units = -cfg.rewards["fall"].weight * 0.02
    alive_units = cfg.rewards["gap_alive"].weight * cfg.episode_length_s
    assert cfg.rewards["gap_success"].weight > fall_units + alive_units


def test_frontier_closes_before_the_hold_can_no_longer_finish(cfg):
    close = cfg.rewards["gap_progress"].params["close_s"]
    hold = cfg.rewards["gap_success"].params["hold_s"]
    assert hold < close < cfg.episode_length_s


def test_obs_layout_and_command_slots(cfg):
    assert tuple(cfg.observations["actor"].terms) == ACTOR_ORDER
    assert tuple(cfg.observations["critic"].terms) == CRITIC_ORDER
    for group in ("actor", "critic"):
        term = cfg.observations[group].terms[geometry.CMD_TERM]
        assert term.func is mdp_gap.gap_command
        assert cfg.observations[group].terms["body_command"].func is (
            microduck_mdp.zero_command_padding
        )
    # twist stays ~0, as in JumpHigh
    tw = cfg.commands["twist"]
    r = tw.ranges
    assert max(map(abs, (*r.lin_vel_x, *r.lin_vel_y))) <= 0.01
    # no hidden walk-forward / heading envs overriding the narrow ranges
    assert tw.rel_forward_envs == 0.0 and tw.rel_heading_envs == 0.0
    assert getattr(tw, "rel_turn_in_place_envs", 0.0) == 0.0


def test_command_slots_are_mirror_invariant():
    actor = torch.randn(3, 61)
    actor[:, geometry.CMD_WIDTH_SLOT] = torch.tensor([0.0, 0.12, 0.3])
    actor[:, geometry.CMD_DIST_SLOT] = torch.tensor([0.02, 0.06, 0.1])
    obs = TensorDict({"actor": actor, "critic": torch.zeros(3, 76)}, batch_size=[3])
    aug, _ = microduck_vel_symmetry(None, obs, None)
    mirrored = aug["actor"][3:]
    for slot in (geometry.CMD_WIDTH_SLOT, geometry.CMD_DIST_SLOT):
        assert torch.equal(mirrored[:, slot], actor[:, slot]), slot
    # head_command is the term after base_ang_vel 3, gravity 3, 3 x 14 joints, twist 3
    assert geometry.CMD_WIDTH_SLOT == 3 + 3 + 3 * 14 + 3 and geometry.CMD_DIST_SLOT == 52


def test_terrain(cfg):
    t = cfg.scene.terrain
    gen = t.terrain_generator
    assert t.terrain_type == "generator" and gen.curriculum and gen.size == TILE_SIZE
    assert gen.num_rows >= 5
    # several identical columns, so a level holds several widths (curriculum mode: one column
    # per sub-terrain entry)
    subs = list(gen.sub_terrains.values())
    assert len(subs) == gen.num_cols >= 4
    for sub in subs:
        assert type(sub) is TwoPlatformGapTerrainCfg and sub.fixed_widths is None
        assert sub.w_min == subs[0].w_min and sub.w_max == subs[0].w_max
    assert t.max_init_terrain_level == (None if cfg._rfs_play else 0)
    assert ("gap_levels" in cfg.curriculum) == (not cfg._rfs_play)


def test_terminations(cfg):
    t = cfg.terminations
    assert {"time_out", "fell_over", "fell_in_pit", "trunk_low_on_platform", "nan_state"} <= set(t)
    assert "base_too_low" not in t and "out_of_terrain_bounds" not in t
    assert t["fell_in_pit"].params["margin"] > 0


def test_events(cfg):
    assert list(cfg.events)[-1] == "reset_gap"  # after reset_base / reset_robot_joints
    assert "reset_jump" not in cfg.events
    assert cfg.events["reset_gap"].params["d_range"] == geometry.D_RANGE
    assert "midair_spawn_mix" not in cfg.curriculum


def test_robot_is_backlash_at_its_current_limit(cfg):
    robot = cfg.scene.entities["robot"]
    assert robot.spec_fn is mc.get_backlash_spec
    (act,) = robot.articulation.actuators
    assert type(act) is CurrentLimitedBacklashBamActuatorCfg
    assert act.max_current == AMPS[cfg._rfs_task]


def test_eval_cfg_fixed_widths():
    widths = (0.0, 0.1, 0.2)
    c = make_jump_gap_env_cfg(play=True, fixed_widths=widths)
    gen = c.scene.terrain.terrain_generator
    assert gen.num_rows == len(widths)
    assert next(iter(gen.sub_terrains.values())).fixed_widths == widths
    assert "gap_levels" not in c.curriculum


def test_rl_cfg_matches_jump_high_network():
    rl, hi = load_rl_cfg(TASK_ID), load_rl_cfg(JUMP_HIGH)
    assert rl.experiment_name == "rfs_jump_gap"
    assert rl.actor.hidden_dims == hi.actor.hidden_dims and rl.critic.hidden_dims == (
        hi.critic.hidden_dims
    )
    assert rl.algorithm.symmetry_cfg is not None


@pytest.mark.parametrize("task", [TASK_ID, TASK_ID_1A75])
def test_v2_no_action_rate_ramp_and_low_entropy(task):
    # v2: under the policy's own exploration noise the ramped action_rate_l2 made ending the
    # episode cheaper than any uncertain attempt (diag_gap_rewards.py); keep it constant
    from rfs_duck_tasks.tasks import jump_gap_env_cfg as gap

    c = load_env_cfg(task)
    assert c.rewards["action_rate_l2"].weight == gap.ACTION_RATE_W
    stages = c.curriculum["action_rate_weight"].params["weight_stages"]
    assert {s["weight"] for s in stages} == {gap.ACTION_RATE_W}
    assert load_rl_cfg(task).algorithm.entropy_coef == gap.ENTROPY_COEF
    assert load_rl_cfg(JUMP_HIGH).algorithm.entropy_coef == 0.01  # JumpHigh unchanged
