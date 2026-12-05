"""The LandRoll task (Part 4 step 1b): the spawn sampler picks the env's own width and the
hand-off offset at its share, the edge term pays at most one unit an episode and gives it back on
a pit fall, the cfg is the sprint stack + Pollen's roulade set at 03's stand height; the built env
spawns a bank state at its own tile's far edge with the CPU gate's accumulator and the leap's last
action, keeps the actor's command slots zero, its head sensor sees the head on the floor, and the
roulade's standing composite reads ~1 at HOME on this robot."""

import math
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


# --- pilot 2: the end-of-episode outcome (Rfs-LandRoll2) ----------------------------------------
Z_MIN = R.UPRIGHT_Z_FRAC * R.STAND_Z
HOLD = round(M.OUTCOME_HOLD_S / DT)  # 50 control steps
KW = dict(win=R.OUTCOME_WIN, lose=R.OUTCOME_LOSE, z_min=Z_MIN)


def outcome_env(n=1, bank=True):
    data = SimpleNamespace(
        projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).repeat(n, 1),
        root_link_pos_w=torch.tensor([[0.0, 0.0, R.STAND_Z]]).repeat(n, 1),
    )
    term = SimpleNamespace(terminated=torch.zeros(n, dtype=torch.bool),
                           time_outs=torch.zeros(n, dtype=torch.bool))  # fmt: skip
    z = torch.zeros(n)
    env = SimpleNamespace(num_envs=n, device="cpu", common_step_counter=0, step_dt=DT,
                          episode_length_buf=torch.zeros(n, dtype=torch.long),
                          max_episode_length=250, termination_manager=term,
                          scene=_Scene(entities={"robot": SimpleNamespace(data=data)},
                                       env_origins=torch.zeros(n, 3)),
                          _roulade_accum=z.clone(), _roulade_paid=z.clone(),
                          _roulade_max=torch.full((n,), math.radians(300.0)),
                          _roulade_head_latch=torch.ones(n, dtype=torch.bool))  # fmt: skip
    M.landroll_state(env)["bank_idx"][:] = 0 if bank else -1
    return env, data


def _tick(env):
    env.common_step_counter += 1
    env.episode_length_buf += 1


def outcome_episode(
    monkeypatch,
    steps=60,
    up_from=0,
    tilt_deg=0.0,
    z=R.STAND_Z,
    latch=True,
    rolled_from=0,
    bank=True,
    pit_last=False,
):
    """One episode of `steps` control steps ending on a time-out: upright from step up_from on
    (tilt_deg, z), the frontier past 270 deg from rolled_from on -> reward units per step."""
    monkeypatch.setattr(M, "_update_accum", lambda env, asset: None)
    env, data = outcome_env(bank=bank)
    env._roulade_head_latch[:] = latch
    out = []
    for i in range(steps):
        _tick(env)
        last = i == steps - 1
        env.termination_manager.time_outs[:] = last
        env.termination_manager.terminated[:] = last and pit_last
        up = i >= up_from
        t = math.radians(tilt_deg if up else 60.0)
        data.projected_gravity_b[:] = torch.tensor([math.sin(t), 0.0, -math.cos(t)])
        data.root_link_pos_w[:, 2] = z if up else 0.05
        env._roulade_max[:] = math.radians(300.0 if i >= rolled_from else 100.0)
        out.append(float(M.landroll_outcome(env, **KW)[0]) * DT)
    return out


def test_outcome_pays_win_on_the_time_out_step_only(monkeypatch):
    r = outcome_episode(monkeypatch, steps=60, up_from=60 - HOLD)
    assert r[-1] == pytest.approx(R.OUTCOME_WIN)
    assert all(v == 0.0 for v in r[:-1])


def test_outcome_needs_the_full_hold(monkeypatch):
    r = outcome_episode(monkeypatch, steps=60, up_from=60 - HOLD + 1)
    assert r[-1] == pytest.approx(R.OUTCOME_LOSE)
    assert all(v == 0.0 for v in r[:-1])


def test_outcome_needs_the_latch_the_roll_and_the_stand(monkeypatch):
    lose = pytest.approx(R.OUTCOME_LOSE)
    assert outcome_episode(monkeypatch, latch=False)[-1] == lose
    assert outcome_episode(monkeypatch, rolled_from=10**6)[-1] == lose  # never past 270
    assert outcome_episode(monkeypatch, tilt_deg=25.0)[-1] == lose
    assert outcome_episode(monkeypatch, z=Z_MIN - 0.002)[-1] == lose
    win = outcome_episode(monkeypatch, tilt_deg=19.0, z=Z_MIN + 0.001)[-1]
    assert win == pytest.approx(R.OUTCOME_WIN)


def test_outcome_hold_counts_only_after_the_roll(monkeypatch):
    # upright the whole episode, past 270 deg only for the last HOLD - 1 / HOLD steps
    assert outcome_episode(monkeypatch, steps=80, rolled_from=80 - HOLD + 1)[-1] == (
        pytest.approx(R.OUTCOME_LOSE)
    )
    assert outcome_episode(monkeypatch, steps=80, rolled_from=80 - HOLD)[-1] == (
        pytest.approx(R.OUTCOME_WIN)
    )


def test_outcome_skips_pollen_spawns_and_pit_falls(monkeypatch):
    assert outcome_episode(monkeypatch, bank=False) == [0.0] * 60
    assert outcome_episode(monkeypatch, up_from=10**6, pit_last=True)[-1] == 0.0


def test_outcome_run_restarts_with_the_episode(monkeypatch):
    monkeypatch.setattr(M, "_update_accum", lambda env, asset: None)
    env, _ = outcome_env()
    for _ in range(HOLD + 5):  # a long upright run in the previous episode
        _tick(env)
        M.landroll_outcome(env, **KW)
    assert int(M.landroll_state(env)["up_steps"][0]) == HOLD + 5
    env.episode_length_buf[:] = 0  # the reset
    _tick(env)
    env.termination_manager.time_outs[:] = True  # an early time-out: the run is 1 step
    r = M.landroll_outcome(env, **KW)
    assert int(M.landroll_state(env)["up_steps"][0]) == 1
    assert float(r[0]) * DT == pytest.approx(R.OUTCOME_LOSE)


def test_outcome_is_step_guarded(monkeypatch):
    monkeypatch.setattr(M, "_update_accum", lambda env, asset: None)
    env, _ = outcome_env()
    _tick(env)
    M.landroll_outcome(env, **KW)
    M.landroll_outcome(env, **KW)  # same control step: no second count
    assert int(M.landroll_state(env)["up_steps"][0]) == 1


def test_outcome_stats_read_the_paid_boolean(monkeypatch):
    monkeypatch.setattr(M, "_update_accum", lambda env, asset: None)
    env, _ = outcome_env(n=4)
    M.landroll_state(env)["bank_idx"][:] = torch.tensor([0, 0, 0, -1])
    env.termination_manager.terminated[:] = torch.tensor([False, False, True, False])
    env.termination_manager.time_outs[:] = True
    for i in range(HOLD):
        _tick(env)
        if i == HOLD - 1:
            env._roulade_head_latch[1] = False  # env 1: no latch -> lose
        r = M.landroll_outcome(env, **KW)
    assert (r * DT).tolist() == pytest.approx([R.OUTCOME_WIN, R.OUTCOME_LOSE, 0.0, 0.0])
    st = M.landroll_outcome_stats(env, torch.arange(4))
    assert float(st["bank_success"]) == pytest.approx(1 / 3)
    assert float(st["bank_timeout"]) == pytest.approx(2 / 3)


def test_landroll2_cfg_is_landroll_plus_the_outcome():
    base, cfg = R.make_landroll_env_cfg(), R.make_landroll_env_cfg(outcome=True)
    assert set(cfg.rewards) - set(base.rewards) == {"landroll_outcome"}
    for k, t in base.rewards.items():
        assert (cfg.rewards[k].weight, cfg.rewards[k].params) == (t.weight, t.params), k
    t = cfg.rewards["landroll_outcome"]
    assert t.weight == 1.0 and t.params["win"] == 20.0
    assert t.params["lose"] == pytest.approx(R.FALL_W * DT)  # = a pit fall
    assert t.params["z_min"] == pytest.approx(0.1041, abs=5e-5)
    assert cfg.is_finite_horizon and not base.is_finite_horizon
    assert cfg.observations["critic"].terms["head_command"].func is M.edge_time_obs
    assert base.observations["critic"].terms["head_command"].func is M.edge_obs
    assert list(cfg.observations["actor"].terms) == list(base.observations["actor"].terms)
    assert "landroll_outcome_stats" in cfg.curriculum
    play = R.make_landroll_env_cfg(play=True, outcome=True)
    assert "landroll_outcome_stats" not in play.curriculum


def test_landroll2_task_registered():
    import rfs_sprint_tasks.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
    from rfs_sprint_tasks.tasks.warmup import CriticWarmupRunner

    assert R.TASK_LANDROLL2_1A75 in list_tasks()
    assert load_env_cfg(R.TASK_LANDROLL2_1A75).is_finite_horizon
    assert not load_env_cfg(R.TASK_LANDROLL_1A75).is_finite_horizon
    assert load_rl_cfg(R.TASK_LANDROLL2_1A75).experiment_name == "rfs_landroll2_1a75"
    assert load_runner_cls(R.TASK_LANDROLL2_1A75) is CriticWarmupRunner


def _amps(cfg) -> float:
    (act,) = cfg.scene.entities["robot"].articulation.actuators
    return float(act.max_current)


def test_landroll2_demo_task_is_landroll2_at_2a5_on_the_e4_bank():
    """Step 1b-D (DEMO ONLY, sim only): the LandRoll2 design unchanged, the servos at 2.5 A and
    the E4 bank; the 1.75 A tasks keep their current and their bank."""
    import rfs_sprint_tasks.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
    from rfs_sprint_tasks.tasks.leap_env_cfg import DEMO_CURRENT_A
    from rfs_sprint_tasks.tasks.warmup import CriticWarmupRunner

    t = R.TASK_LANDROLL2_2A5_DEMO
    assert "Demo" in t and R.LANDROLL2_DEMO_TASKS == {t: (DEMO_CURRENT_A, "landing_e4")}
    assert DEMO_CURRENT_A == 2.5
    assert t in list_tasks()
    demo, base = load_env_cfg(t), load_env_cfg(R.TASK_LANDROLL2_1A75)
    assert _amps(demo) == 2.5
    assert _amps(base) == _amps(load_env_cfg(R.TASK_LANDROLL_1A75)) == 1.75
    assert demo.events["reset_landroll"].params["bank_path"].endswith("landing_e4.pt")
    assert base.events["reset_landroll"].params["bank_path"].endswith("landing_e3.pt")
    assert demo.is_finite_horizon
    assert set(demo.rewards) == set(base.rewards)
    for k, b in base.rewards.items():
        assert (demo.rewards[k].weight, demo.rewards[k].params) == (b.weight, b.params), k
    assert demo.observations["critic"].terms["head_command"].func is M.edge_time_obs
    assert list(demo.observations["actor"].terms) == list(base.observations["actor"].terms)
    assert {k: v for k, v in demo.events["reset_landroll"].params.items() if k != "bank_path"} == {
        k: v for k, v in base.events["reset_landroll"].params.items() if k != "bank_path"
    }
    assert load_rl_cfg(t).experiment_name == "rfs_landroll2_2a5_demo"
    assert load_runner_cls(t) is CriticWarmupRunner


@pytest.fixture(scope="module")
def env2():
    if not BANK.exists():
        pytest.skip(f"no bank at {BANK} (landroll_bank.py build)")
    cfg = R.make_landroll_env_cfg(play=True, bank_prob=1.0, handoff_share=1.0, outcome=True)
    cfg.scene.num_envs = 8
    e = ManagerBasedRlEnv(cfg=cfg, device=DEVICE)
    yield e
    e.close()


def test_landroll2_built_env_pays_on_the_time_out_step_without_bootstrap(env2):
    from mjlab.rl import RslRlVecEnvWrapper

    w = RslRlVecEnvWrapper(env2)
    obs, _ = w.reset()
    crit = obs["critic"]
    assert crit.shape == (8, 76)
    # critic head_command slots 1 / 2 (critic 67 / 68): episode share left 1.0, bank flag 1.0
    assert torch.allclose(crit[:, 67:69], torch.ones(8, 2, device=env2.device))
    idx = env2.reward_manager.active_terms.index("landroll_outcome")
    env2.episode_length_buf[:] = env2.max_episode_length - 3
    zero = torch.zeros(8, env2.action_manager.total_action_dim, device=env2.device)
    paid = []
    for _ in range(3):
        _, _, dones, extras = w.step(zero)
        assert "time_outs" not in extras  # finite horizon: no gamma V bootstrap at the time-out
        paid.append(env2.reward_manager._step_reward[:, idx] * env2.step_dt)
    assert float(torch.stack(paid[:2]).abs().max()) == 0.0
    assert bool(dones.bool().all())
    fell = env2.termination_manager.terminated
    out = paid[-1][~fell]
    near = lambda v: (out - v).abs() < 1e-4  # noqa: E731
    assert bool((near(R.OUTCOME_LOSE) | near(R.OUTCOME_WIN)).all())
    assert float(paid[-1][fell].abs().sum()) == 0.0


# --- step 1b-D: the 2.5 A demo env on the E4 bank (DEMO ONLY, sim only) --------------------------
BANK_E4 = Path(R.bank_path("landing_e4"))


@pytest.fixture(scope="module")
def env_demo():
    if not BANK_E4.exists():
        pytest.skip(f"no bank at {BANK_E4} (landroll_bank.py build --demo-2a5)")
    cfg = R.make_landroll_env_cfg(play=True, max_current=2.5, bank="landing_e4", bank_prob=1.0,
                                  handoff_share=1.0, outcome=True)  # fmt: skip
    cfg.scene.num_envs = 8
    e = ManagerBasedRlEnv(cfg=cfg, device=DEVICE)
    yield e
    e.close()


def test_demo_env_spawns_the_e4_bank_at_2a5(env_demo):
    env_demo.reset()
    bank = env_demo._landroll_bank
    assert bank["meta"]["max_current"] == 2.5
    assert bank["meta"]["leap"].endswith("leapspot2_2a5_demo/iter_0700.onnx")
    s = M.landroll_state(env_demo)
    k = s["bank_idx"]
    assert (k >= 0).all() and (bank["offset"][k] == 0).all()
    q = env_demo.sim.data.qpos
    assert torch.allclose(q[:, 0] - s["x_far"], bank["qpos"][k, 0], atol=0.002)
    assert torch.allclose(q[:, 7:], bank["qpos"][k, 7:], atol=1e-5)
    assert torch.allclose(env_demo.action_manager.action, bank["last_action"][k])


# --- step 1b-R: LandRoll3 (the crawl, 6 s, 20 / 22.5 cm, the feet / leg-first bank) -------------
def crawl_env(n=1):
    env, com = fake_env()
    env.episode_length_buf = torch.zeros(n, dtype=torch.long)
    env.termination_manager.time_outs = torch.zeros(n, dtype=torch.bool)
    return env, com


def crawl_episode(xs, terminate_last=False, env=None):
    """One episode, COM x past the far edge = xs[i] on control step i + 1 -> reward units paid
    (crawl + clawback) per step."""
    env, com = env or crawl_env()
    env.episode_length_buf[:] = 0
    out = []
    for i, x in enumerate(xs):
        env.common_step_counter += 1
        env.episode_length_buf += 1
        com[:, 1, 0] = 1.0 + x
        env.termination_manager.terminated[:] = terminate_last and i == len(xs) - 1
        r = R.W_CRAWL * M.landroll_crawl(env) - M.landroll_crawl_clawback(env, R.W_CRAWL)
        out.append(float(r[0]) * DT)
    return out, env


def test_crawl_pays_the_potential_difference_from_the_first_step():
    cap = M.CRAWL_CAP
    r, _ = crawl_episode([0.0, 0.1, 0.2, 0.4, 0.6])
    assert r[0] == 0.0  # the first step only sets the potential
    assert sum(r) == pytest.approx(R.W_CRAWL)  # 0 -> the cap: W, nothing past it
    assert r[1] == pytest.approx(R.W_CRAWL * 0.1 / cap)
    r, _ = crawl_episode([0.2, 0.3])  # spawned 0.2 m in: paid only for the 0.1 it moved
    assert sum(r) == pytest.approx(R.W_CRAWL * 0.1 / cap)
    r, _ = crawl_episode([0.5, 0.45, 0.7])  # a Pollen-like spawn past the cap: nothing
    assert sum(r) == pytest.approx(0.0, abs=1e-6)


def test_crawl_cannot_be_farmed_by_rocking():
    r, _ = crawl_episode([0.0, 0.1, 0.0, 0.1, 0.0, 0.1, 0.0])
    assert sum(r) == pytest.approx(0.0, abs=1e-6)
    r, _ = crawl_episode([0.0, -0.05, -0.1])  # behind the edge: the potential stays 0
    assert sum(r) == pytest.approx(0.0, abs=1e-6)


def test_crawl_is_clawed_back_on_a_pit_fall_and_not_on_the_time_out():
    r, _ = crawl_episode([0.0, 0.1, 0.3, 0.35], terminate_last=True)
    assert sum(r) == pytest.approx(0.0, abs=1e-6)
    r, _ = crawl_episode([0.3, 0.2, 0.25], terminate_last=True)  # net backwards: kept negative
    assert sum(r) == pytest.approx(-R.W_CRAWL * 0.05 / M.CRAWL_CAP)
    env, _ = crawl_env()
    env.termination_manager.time_outs[:] = True
    r, _ = crawl_episode([0.0, 0.2], env=(env, env.scene["robot"].data.data.subtree_com))
    assert sum(r) == pytest.approx(R.W_CRAWL * 0.5)


def test_crawl_restarts_with_the_episode_and_is_step_guarded():
    r, env = crawl_episode([0.0, 0.3])
    r2, _ = crawl_episode([0.0, 0.1], env=(env, env.scene["robot"].data.data.subtree_com))
    assert r2[0] == 0.0  # the drop from 0.3 to 0.0 across the reset costs nothing
    assert sum(r2) == pytest.approx(R.W_CRAWL * 0.1 / M.CRAWL_CAP)
    v1 = float(M.landroll_crawl(env)[0])  # same control step: the same gain, no new update
    assert float(M.landroll_crawl(env)[0]) == v1


def test_crawl_stats_read_the_episode_net_potential():
    env, com = crawl_env(n=1)
    crawl_episode([0.0, 0.2], env=(env, com))
    M.landroll_state(env)["bank_idx"][:] = 0
    env.termination_manager.time_outs[:] = True
    st = M.landroll_crawl_stats(env, torch.arange(1))
    assert float(st["bank_crawl"]) == pytest.approx(0.5)
    assert float(st["bank_crawl_half"]) == 1.0
    assert float(st["bank_crawl_timeout"]) == pytest.approx(0.5)


def test_landroll3_cfg_is_landroll2_plus_the_crawl_6s_at_the_bank_widths():
    base = R.make_landroll_env_cfg(outcome=True)
    cfg = R.make_landroll3_env_cfg()
    assert set(cfg.rewards) - set(base.rewards) == {"landroll_crawl", "landroll_crawl_clawback"}
    for k, t in base.rewards.items():
        assert (cfg.rewards[k].weight, cfg.rewards[k].params) == (t.weight, t.params), k
    c, cb = cfg.rewards["landroll_crawl"], cfg.rewards["landroll_crawl_clawback"]
    assert c.weight == R.W_CRAWL == 4.0 and c.params["cap"] == M.CRAWL_CAP == 0.4
    assert cb.weight == -1.0 and cb.params["weight"] == R.W_CRAWL
    assert cfg.episode_length_s == 6.0 and base.episode_length_s == 5.0
    assert cfg.commands["twist"].resampling_time_range == (6.0, 12.0)
    assert cfg.is_finite_horizon
    assert cfg.observations["critic"].terms["head_command"].func is M.edge_time_obs
    assert list(cfg.observations["actor"].terms) == list(base.observations["actor"].terms)
    gen = cfg.scene.terrain.terrain_generator
    assert gen.sub_terrains["leap_0"].fixed_widths == R.LANDROLL3_WIDTHS == (0.20, 0.225)
    assert gen.num_rows == 2
    assert cfg.events["reset_landroll"].params["bank_path"].endswith("landing_e3r.pt")
    assert {"landroll_crawl_stats", "landroll_outcome_stats"} <= set(cfg.curriculum)
    assert "landroll_crawl_stats" not in R.make_landroll3_env_cfg(play=True).curriculum
    # the defaults of the shared builder are unchanged
    assert "landroll_crawl" not in base.rewards and "landroll_crawl_stats" not in base.curriculum


def test_landroll3_task_registered():
    import rfs_sprint_tasks.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
    from rfs_sprint_tasks.tasks.warmup import CriticWarmupRunner

    t = R.TASK_LANDROLL3_1A75
    assert t == "Rfs-LandRoll3-1A75-MicroDuck" and t in list_tasks()
    cfg = load_env_cfg(t)
    assert cfg.episode_length_s == 6.0 and "landroll_crawl" in cfg.rewards
    assert _amps(cfg) == 1.75
    assert load_rl_cfg(t).experiment_name == "rfs_landroll3_1a75"
    assert load_runner_cls(t) is CriticWarmupRunner


BANK_R = Path(R.bank_path("landing_e3r"))


@pytest.fixture(scope="module")
def env3():
    if not BANK_R.exists():
        pytest.skip(f"no bank at {BANK_R} (landroll_bank.py build --landroll-r)")
    cfg = R.make_landroll3_env_cfg(play=True, bank_prob=1.0, handoff_share=1.0)
    cfg.scene.num_envs = 8
    e = ManagerBasedRlEnv(cfg=cfg, device=DEVICE)
    yield e
    e.close()


def test_landroll3_env_spawns_feet_or_leg_first_states_at_their_own_width(env3):
    env3.reset()
    bank = env3._landroll_bank
    assert set(bank["meta"]["first_bodies"]) == {"ankle_left", "ankle_right", "leg", "foot"}
    assert sorted(round(float(w), 3) for w in bank["widths"]) == [0.2, 0.225]
    s = M.landroll_state(env3)
    k = s["bank_idx"]
    assert (k >= 0).all() and (bank["offset"][k] == 0).all()
    w = s["x_far"] - (env3.scene.env_origins[:, 0] + 0.5)
    assert torch.allclose(bank["width"][k], w, atol=0.003)
    assert {round(float(x), 3) for x in w} <= {0.2, 0.225}
    assert env3.max_episode_length == 300
    zero = torch.zeros(8, env3.action_manager.total_action_dim, device=env3.device)
    env3.step(zero)
    idx = env3.reward_manager.active_terms.index("landroll_crawl")
    assert float(env3.reward_manager._step_reward[:, idx].abs().max()) == 0.0  # first step
