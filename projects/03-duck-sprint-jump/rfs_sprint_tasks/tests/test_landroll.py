"""The LandRoll task (Part 4 step 1b): the spawn sampler picks the env's own width and the
hand-off offset at its share, the edge term pays at most one unit an episode and gives it back on
a pit fall, the cfg is the sprint stack + Pollen's roulade set at 03's stand height; the built env
spawns a bank state at its own tile's far edge with the CPU gate's accumulator and the leap's last
action, keeps the actor's command slots zero, its head sensor sees the head on the floor, and the
roulade's standing composite reads ~1 at HOME on this robot."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab_microduck.tasks import mdp as microduck_mdp
from rfs_sprint_tasks.tasks import landroll_env_cfg as R
from rfs_sprint_tasks.tasks import mdp_landroll as M

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
DT = 0.02
BANK = Path(R.bank_path("landing_e3"))


# --- the sampler -------------------------------------------------------------------------------
def test_offset_probs_put_the_share_on_the_hand_off():
    p = M.offset_probs(list(range(-5, 6)), 0, 0.5)
    assert float(p.sum()) == pytest.approx(1.0)
    assert float(p[5]) == pytest.approx(0.5)
    assert float(p[0]) == pytest.approx(0.05)
    q = M.offset_probs([-1, 1], 0, 0.5)  # the hand-off offset absent: uniform
    assert q.tolist() == pytest.approx([0.5, 0.5])


def _fake_bank():
    width = torch.tensor([0.225, 0.225, 0.25, 0.25, 0.275, 0.275])
    offset = torch.tensor([0, 1, 0, 1, 0, 1])
    bank = dict(width=width, offset=offset, widths=torch.unique(width), offsets=[0, 1])
    wi = torch.argmin((width[:, None] - bank["widths"][None, :]).abs(), dim=1)
    bank["pools"] = {(i, o): ((wi == i) & (offset == o)).nonzero().flatten()
                     for i in range(3) for o in (0, 1)}  # fmt: skip
    return bank


def test_sample_bank_matches_the_env_width_and_offset():
    bank = _fake_bank()
    width = torch.tensor([0.226, 0.249, 0.276] * 200)
    k = M.sample_bank(bank, width, torch.tensor([1.0, 0.0]))
    assert (bank["offset"][k] == 0).all()
    assert torch.allclose(bank["width"][k], torch.tensor([0.225, 0.25, 0.275] * 200))
    k = M.sample_bank(bank, width, torch.tensor([0.5, 0.5]))
    share = float((bank["offset"][k] == 0).float().mean())
    assert 0.4 < share < 0.6


# --- the edge term on a fake env ---------------------------------------------------------------
class _Scene(SimpleNamespace):
    def __getitem__(self, key):
        return self.entities[key]


def fake_env():
    com = torch.zeros(1, 2, 3)
    data = SimpleNamespace(data=SimpleNamespace(subtree_com=com))
    asset = SimpleNamespace(data=data, indexing=SimpleNamespace(root_body_id=1))
    term = SimpleNamespace(terminated=torch.zeros(1, dtype=torch.bool))
    env = SimpleNamespace(num_envs=1, device="cpu", common_step_counter=0, step_dt=DT,
                          scene=_Scene(entities={"robot": asset}),
                          termination_manager=term)  # fmt: skip
    M.landroll_state(env)["x_far"][:] = 1.0
    return env, com


def edge_episode(xs, start_best=0.0, terminate_last=False):
    env, com = fake_env()
    M.landroll_state(env)["away_best"][:] = start_best
    total = 0.0
    for i, x in enumerate(xs):
        env.common_step_counter += 1
        com[:, 1, 0] = 1.0 + x
        env.termination_manager.terminated[:] = terminate_last and i == len(xs) - 1
        r = R.W_AWAY * M.landroll_away(env) - M.landroll_away_clawback(env, R.W_AWAY)
        total += float(r[0]) * DT
    return total


def test_the_edge_term_pays_one_unit_per_cap_once():
    assert edge_episode([0.0, 0.05, 0.10, 0.20]) == pytest.approx(R.W_AWAY)
    assert edge_episode([0.0, 0.05, 0.0, 0.05, 0.0]) == pytest.approx(R.W_AWAY / 2)  # no farming
    assert edge_episode([-0.05, -0.02]) == pytest.approx(0.0)  # behind the edge: nothing
    assert edge_episode([0.05, 0.10], start_best=0.05) == pytest.approx(R.W_AWAY / 2)


def test_the_edge_term_is_given_back_on_a_pit_fall():
    assert edge_episode([0.0, 0.05, 0.08, -0.1], terminate_last=True) == pytest.approx(
        0.0, abs=1e-6
    )


# --- the cfg -------------------------------------------------------------------------------------
ROULADE = {"roulade_progress", "roulade_overspeed", "roulade_head_pivot",
           "roulade_landing_composite", "roulade_upright_after_roll",
           "roulade_height_after_roll", "roulade_landing_sharp", "roulade_stand_tax",
           "roulade_rise_velocity", "roulade_sagittal", "roulade_lateral_vel",
           "roulade_flatness", "arrival_damping", "gentle_landing"}  # fmt: skip


def test_the_cfg_is_the_roulade_set_at_our_stand_height():
    cfg = R.make_landroll_env_cfg()
    names = set(cfg.rewards)
    assert ROULADE <= names
    assert {"landroll_away", "landroll_away_clawback", "fall"} <= names
    assert not {"sprint_progress", "yaw_rate_l2"} & names
    for k, t in cfg.rewards.items():
        for p in ("target_height",):
            if p in t.params:
                assert t.params[p] == R.STAND_Z == 0.1157, k
    assert cfg.rewards["roulade_rise_velocity"].params["max_height"] == pytest.approx(0.1257)
    assert cfg.rewards["fall"].weight == R.FALL_W < 0
    assert cfg.rewards["roulade_progress"].weight == 8.0
    assert cfg.rewards["action_rate_l2"].weight == -0.4
    names = list(cfg.rewards)
    assert names.index("landroll_away") < names.index("landroll_away_clawback")
    assert "fell_in_pit" in cfg.terminations
    assert cfg.episode_length_s == 5.0
    sensors = {s.name: s for s in cfg.scene.sensors}
    assert sensors["head_ground_contact"].primary.pattern == "jaw_soft"
    assert "robot_ground_contact" in sensors
    assert list(cfg.events)[-1] == "reset_landroll"
    gen = cfg.scene.terrain.terrain_generator
    assert gen.num_rows == len(R.BANK_WIDTHS) and gen.num_cols == 1
    assert "landroll_stats" not in R.make_landroll_env_cfg(play=True).curriculum
    assert R.make_landroll_env_cfg(away=False).rewards.get("landroll_away") is None


def test_landroll_task_registered_with_the_warmup_runner():
    import rfs_sprint_tasks.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks, load_rl_cfg, load_runner_cls
    from rfs_sprint_tasks.tasks.warmup import CriticWarmupRunner

    assert R.TASK_LANDROLL_1A75 in list_tasks()
    rl = load_rl_cfg(R.TASK_LANDROLL_1A75)
    assert (rl.experiment_name, rl.save_interval) == ("rfs_landroll_1a75", 100)
    assert load_runner_cls(R.TASK_LANDROLL_1A75) is CriticWarmupRunner


# --- the built env -------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def env():
    if not BANK.exists():
        pytest.skip(f"no bank at {BANK} (landroll_bank.py build)")
    cfg = R.make_landroll_env_cfg(play=True, bank_prob=1.0, handoff_share=1.0)
    cfg.scene.num_envs = 8
    e = ManagerBasedRlEnv(cfg=cfg, device=DEVICE)
    yield e
    e.close()


def test_dims_and_zero_command_slots(env):
    obs, _ = env.reset()
    assert obs["actor"].shape == (8, 61)
    assert obs["critic"].shape == (8, 76)
    assert float(obs["actor"][:, 51:61].abs().max()) == 0.0
    assert float(obs["actor"][:, 48:51].abs().max()) <= 0.06


def test_reset_spawns_the_bank_state_at_its_own_far_edge(env):
    env.reset()
    s = M.landroll_state(env)
    bank = env._landroll_bank
    k = s["bank_idx"]
    assert (k >= 0).all() and (bank["offset"][k] == 0).all()
    q = env.sim.data.qpos
    x_rel = q[:, 0] - s["x_far"]
    assert torch.allclose(x_rel, bank["qpos"][k, 0], atol=0.002)
    assert torch.allclose(q[:, 7:], bank["qpos"][k, 7:], atol=1e-5)
    assert torch.allclose(q[:, 2] - env.scene.env_origins[:, 2], bank["qpos"][k, 2], atol=1e-5)
    acc, mx, paid = microduck_mdp._roulade_state(env)
    assert torch.allclose(acc, bank["acc"][k]) and torch.allclose(mx, bank["acc_max"][k])
    assert torch.allclose(paid, bank["acc_max"][k])
    am = env.action_manager
    assert torch.allclose(am.action, bank["last_action"][k])
    assert torch.allclose(am._prev_action, bank["prev_action"][k])
    w = s["x_far"] - (env.scene.env_origins[:, 0] + 0.5)
    assert torch.allclose(bank["width"][k], w, atol=0.003)
    critic = env.observation_manager.compute()["critic"]
    assert critic.shape[1] == 76


def test_head_sensor_sees_the_head_on_the_floor(env):
    env.reset()
    robot = env.scene["robot"]
    q = env.sim.data.qpos
    n = env.num_envs
    ids = torch.arange(n, device=env.device)
    x_far = M.landroll_state(env)["x_far"]
    q[:, 0] = x_far + 0.4
    q[:, 1] = env.scene.env_origins[:, 1]
    q[:, 3:7] = torch.tensor([0.0, 1.0, 0.0, 0.0], device=env.device)  # upside down (pi about x)
    q[:, 7:] = robot.data.default_joint_pos
    q[:, 2] = 0.30
    env.sim.data.qvel[ids] = 0.0
    zero = torch.zeros(n, env.action_manager.total_action_dim, device=env.device)
    seen = torch.zeros(n, dtype=torch.bool, device=env.device)
    for _ in range(40):
        env.step(zero)
        found = env.scene["head_ground_contact"].data.found
        seen |= (found > 0).reshape(n, -1).any(dim=1)
    assert bool(seen.any())


def test_standing_composite_is_about_one_at_home(env):
    env.reset()
    robot = env.scene["robot"]
    q = env.sim.data.qpos
    q[:, 0] = M.landroll_state(env)["x_far"] + 0.4
    q[:, 1] = env.scene.env_origins[:, 1]
    q[:, 2] = env.scene.env_origins[:, 2] + R.STAND_Z
    q[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device)
    q[:, 7:] = robot.data.default_joint_pos
    env.sim.forward()
    score = microduck_mdp.standing_composite_score(
        env, target_height=R.STAND_Z, height_std=0.04, upright_std=0.40, pose_std=0.40,
        joint_indices=R._LEG_JOINTS)  # fmt: skip
    assert float(score.min()) > 0.99
