"""Part 4 step 1a, land square (Rfs-LeapSquare-1A75-MicroDuck): the attitude measure is
landing_roll.touch_state's (td_yaw, td_roll_h) on random rotations; a square landing pays W_SQ once
at the clear, a twisted one (E3's median) ~0.08 of it, nothing without a clear; the lip pay is
the REARMOST far-top contact's x past the edge over 5 cm, saturating; both are clawed back on a pit
fall; the twist cost runs only in a valid flight; the task is E3's spot2 task plus these terms,
and every other task's config is unchanged.

Reuses test_leap_jump's fake env (one rigid box robot, MuJoCo-like contacts), with a root
quaternion and a body angular velocity added."""

import ast
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from rfs_sprint_tasks.tasks import leap_env_cfg as L
from rfs_sprint_tasks.tasks import mdp_leap as M
from test_leap_jump import (
    DT,
    FACE_X,
    HALF,
    JUMP,
    LAND_X,
    REST_STEPS,
    STAND_Z,
    W,
    arc,
    fake_env,
    run_up,
)

LANDING_ROLL = Path(__file__).resolve().parents[2] / "experiments/landing/landing_roll.py"


# --- the attitude measure is landing_roll's ------------------------------------------------------
def landing_roll_defs() -> dict:
    """landing_roll.py's `signed` and `touch_state`, compiled from its source (the module
    imports the CPU chain, which this venv does not have)."""
    tree = ast.parse(LANDING_ROLL.read_text())
    want = {"signed", "touch_state"}
    consts = {"SIM_DT", "DECIM", "SERIES_PRE_S", "SERIES_POST_S"}
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in want)
            or (isinstance(n, ast.Assign) and {getattr(t, "id", None) for t in n.targets} & consts)
            or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Tuple) and
                                                  {e.id for e in t.elts} & consts
                                                  for t in n.targets))]  # fmt: skip
    ns = {"np": np, "math": math}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(LANDING_ROLL), "exec"), ns)
    assert want | consts <= set(ns), set(ns)
    return ns


def test_heading_roll_is_landing_rolls_td_yaw_and_td_roll_h():
    import mujoco

    lr = landing_roll_defs()
    rng = np.random.default_rng(0)
    quats = rng.standard_normal((200, 4))
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    # plus the E3-like landing (yaw -69, leaning back and onto its left side) and identity
    quats[0] = [1.0, 0.0, 0.0, 0.0]
    yaw, roll = M.heading_roll(torch.as_tensor(quats, dtype=torch.float64))
    for i, q in enumerate(quats):
        R = np.empty(9)
        mujoco.mju_quat2Mat(R, q)
        a = dict(R=np.stack([np.eye(3), R.reshape(3, 3)]), w=np.zeros((2, 3)),
                 wb=np.zeros((2, 3)), com=np.zeros((2, 3)), sup=np.zeros(2, bool), fi=1,
                 i_to=None)  # fmt: skip
        td = lr["touch_state"](a, SimpleNamespace(far_x=0.0))
        assert math.degrees(float(yaw[i])) == pytest.approx(td["td_yaw"], abs=1e-6), i
        assert math.degrees(float(roll[i])) == pytest.approx(td["td_roll_h"], abs=1e-6), i


def quat_of(yaw_deg: float, roll_deg: float) -> torch.Tensor:
    """A wxyz quaternion with heading yaw_deg and own-frame roll roll_deg (rotate about the body
    x axis by roll, then about world z by yaw)."""
    y, r = math.radians(yaw_deg) / 2, math.radians(roll_deg) / 2
    qz = torch.tensor([math.cos(y), 0.0, 0.0, math.sin(y)])
    qx = torch.tensor([math.cos(r), math.sin(r), 0.0, 0.0])
    return M._quat_mul(qz[None], qx[None])


def test_quat_of_round_trips_through_heading_roll():
    for y, r in ((0, 0), (-69, -44), (20, 20), (170, -60)):
        yaw, roll = M.heading_roll(quat_of(y, r))
        assert math.degrees(float(yaw)) == pytest.approx(y, abs=1e-4)
        assert math.degrees(float(roll)) == pytest.approx(r, abs=1e-4)


def test_square_score_sigmas_and_e3s_median():
    sc = lambda y, r: float(M.square_score(torch.tensor(math.radians(y)),  # noqa: E731
                                           torch.tensor(math.radians(r))))  # fmt: skip
    assert sc(0, 0) == pytest.approx(1.0)
    assert sc(-69, -44) == pytest.approx(0.079, abs=1e-3)  # E3's median landing
    assert sc(20, 20) == pytest.approx(0.70, abs=5e-3)  # the full-run target
    assert sc(20, 20) > 8 * sc(-69, -44)
    assert sc(-69, 0) == pytest.approx(sc(69, 0)) and sc(0, -44) == pytest.approx(sc(0, 44))


# --- the terms on the fake env -----------------------------------------------------------------
def square_env():
    env, com, root, vel, gpos = fake_env()
    data = env.scene["robot"].data
    data.root_link_quat_w = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    data.root_link_ang_vel_b = torch.zeros(1, 3)
    return env, com, root, vel, gpos, data


def square_episode(steps, quat=None, ang_vel=(0.0, 0.0, 0.0), terminate_last=False):
    """As test_leap_jump.episode, the step-1a terms only (weights applied, reward units): the
    root quaternion `quat` (wxyz, default identity) and body angular velocity throughout."""
    env, com, root, vel, gpos, data = square_env()
    if quat is not None:
        data.root_link_quat_w = quat.reshape(1, 4).float()
    data.root_link_ang_vel_b = torch.tensor([ang_vel], dtype=torch.float32)
    sums = {"jump_square": 0.0, "jump_past_lip": 0.0, "jump_twist": 0.0, "clawback": 0.0}
    for i, (x, low, cz, v) in enumerate(steps):
        env.common_step_counter += 1
        gpos[:, 0, 0], gpos[:, 0, 2] = x, low
        com[:, 1, 0], com[:, 1, 2] = x, cz
        root[:, 0], root[:, 2] = x, cz
        vel[:, 0] = v
        env.termination_manager.terminated[:] = terminate_last and i == len(steps) - 1
        sums["jump_square"] += float(L.W_SQ * M.jump_square(env)) * DT
        sums["jump_past_lip"] += float(L.W_LIP * M.jump_past_lip(env)) * DT
        sums["jump_twist"] += float(L.W_TWIST * M.jump_twist(env)) * DT
        both = M.jump_clawback(env, L.W_VZ, L.W_CLEAR, L.LANDED_W, spot_weight=L.W_SPOT2,
                               square_weight=L.W_SQ, lip_weight=L.W_LIP)  # fmt: skip
        base = M.jump_clawback(env, L.W_VZ, L.W_CLEAR, L.LANDED_W, spot_weight=L.W_SPOT2)
        sums["clawback"] -= float(both - base) * DT
    return sums, M.leap_state(env)


LIP_X = LAND_X - HALF - W  # the fake robot's rear contact past the far edge at LAND_X (1 cm)


def test_a_square_landing_pays_w_sq_once_and_the_lip_its_share():
    sums, s = square_episode(JUMP + REST_STEPS)
    assert bool(s["jumped"])
    assert sums["jump_square"] == pytest.approx(L.W_SQ, rel=1e-5)
    assert LIP_X == pytest.approx(0.01)
    assert float(s["sq_lip_x"]) == pytest.approx(LIP_X, abs=1e-6)
    assert sums["jump_past_lip"] == pytest.approx(L.W_LIP * LIP_X / M.LIP_SAT, rel=1e-4)
    assert sums["clawback"] == 0.0  # no fall
    assert float(s["sq_yaw"]) == pytest.approx(0.0, abs=1e-6)


def test_a_twisted_landing_pays_its_score():
    sums, s = square_episode(JUMP + REST_STEPS, quat=quat_of(-69, -44))
    assert math.degrees(float(s["sq_yaw"])) == pytest.approx(-69, abs=1e-3)
    assert math.degrees(float(s["sq_roll"])) == pytest.approx(-44, abs=1e-3)
    want = L.W_SQ * float(M.square_score(s["sq_yaw"], s["sq_roll"]))
    assert sums["jump_square"] == pytest.approx(want, rel=1e-5)
    assert sums["jump_square"] < 0.1 * L.W_SQ


def test_the_lip_pay_saturates_at_5_cm_and_reads_the_rearmost_contact():
    far = W + HALF + 0.08  # rear 8 cm past the edge
    steps = run_up() + arc(-0.03, far, 0.09, 12) + [(far, 0.0, STAND_Z, 0.0)] * 5
    sums, s = square_episode(steps)
    assert bool(s["jumped"]) and float(s["sq_lip_x"]) == pytest.approx(0.08, abs=1e-6)
    assert sums["jump_past_lip"] == pytest.approx(L.W_LIP, rel=1e-5)
    # straddling the edge: the front on the far top, the rear over the gap -> rear far-top
    # contact at the edge itself (the box's middle points sit 0..HALF behind the front)
    straddle = W + 0.5 * HALF
    steps = run_up() + arc(-0.03, straddle, 0.07, 10) + [(straddle, 0.0, STAND_Z, 0.0)] * 3
    sums, s = square_episode(steps)
    assert bool(s["jumped"])
    assert float(s["sq_lip_x"]) == pytest.approx(0.5 * HALF, abs=1e-6)  # the box's middle row


def test_far_top_rear_x_ignores_the_run_up_and_faces():
    env, com, root, vel, gpos, data = square_env()
    gpos[:, 0, 0], gpos[:, 0, 2] = -0.2, 0.0  # on the run-up only
    assert math.isinf(float(M.far_top_rear_x(env)))
    gpos[:, 0, 0], gpos[:, 0, 2] = FACE_X, -0.02  # at the far face, below the top
    assert math.isinf(float(M.far_top_rear_x(env)))
    gpos[:, 0, 0], gpos[:, 0, 2] = W + 0.2, 0.0
    assert float(M.far_top_rear_x(env)) == pytest.approx(W + 0.2 - HALF)


def test_no_clear_no_square_pay():
    # test_leap_jump.dive(True): a dive across onto the far top (COM falling at take-off)
    steps = run_up() + [(-0.03, 0.01, STAND_Z - 0.02, 0.8)]
    steps += [(-0.03 + (LAND_X + 0.03) * k / 8, 0.01, STAND_Z - 0.02, 0.8) for k in range(1, 8)]
    steps += [(LAND_X, 0.0, STAND_Z, 0.8)] + REST_STEPS
    sums, s = square_episode(steps, ang_vel=(3.0, 0.0, 2.0))
    assert not bool(s["jumped"]) and int(s["n_valid"]) == 0
    assert sums["jump_square"] == sums["jump_past_lip"] == sums["jump_twist"] == 0.0


def test_square_and_lip_pay_are_clawed_back_on_a_pit_fall():
    steps = JUMP + REST_STEPS + [(W - 0.02, -0.10, -0.05, 0.8)]
    sums, s = square_episode(steps, terminate_last=True)
    assert bool(s["jumped"]) and sums["jump_square"] > 0 and sums["jump_past_lip"] > 0
    assert sums["clawback"] == pytest.approx(-(sums["jump_square"] + sums["jump_past_lip"]),
                                             rel=1e-5)  # fmt: skip


def test_the_twist_cost_runs_only_in_a_valid_flight():
    wx, wz = 3.0, -2.0
    sums, s = square_episode(JUMP + REST_STEPS, ang_vel=(wx, 0.5, wz))
    # JUMP's flight: arc() is 10 airborne steps from the take-off step, then the landing touch
    n_air = sum(1 for _x, low, _c, _v in arc(-0.03, LAND_X, 0.07, 10)[:-1] if low > 0.0)
    assert n_air == 10
    assert sums["jump_twist"] == pytest.approx(L.W_TWIST * (abs(wx) + abs(wz)) * n_air * DT,
                                               rel=1e-5)  # fmt: skip
    # the body pitch rate (y) is not charged: a forward roll is the point
    none, _ = square_episode(JUMP + REST_STEPS, ang_vel=(0.0, 5.0, 0.0))
    assert none["jump_twist"] == 0.0


def test_reset_clears_the_square_state():
    sums, s = square_episode(JUMP + REST_STEPS)
    assert float(s["sq_paid"]) > 0
    M._reset_square_keys(s, torch.tensor([0]))
    assert float(s["sq_paid"]) == 0.0 and math.isnan(float(s["sq_yaw"]))


def test_square_stats_logs_the_cleared_episodes():
    env, com, root, vel, gpos, data = square_env()
    s = M.leap_state(env)
    env.episode_length_buf = torch.tensor([10])
    out = M.square_stats(env, torch.tensor([0]))
    assert float(out["cleared"]) == 0.0 and math.isnan(float(out["yaw_deg"]))
    s["sq_yaw"][:] = math.radians(-30.0)
    s["sq_roll"][:] = math.radians(10.0)
    s["sq_lip_x"][:] = 0.02
    out = M.square_stats(env, torch.tensor([0]))
    assert float(out["cleared"]) == 1.0
    assert float(out["yaw_deg"]) == pytest.approx(30.0, abs=1e-4)
    assert float(out["roll_deg"]) == pytest.approx(10.0, abs=1e-4)
    assert float(out["lip_cm"]) == pytest.approx(2.0, abs=1e-4)


# --- the task ------------------------------------------------------------------------------------
def _square_cfg(**kw):
    return L.make_leap_env_cfg(max_current=L.BAM_DEFAULT_CURRENT_A, bank="any_1a75",
                               reward="spot", w_spot=L.W_SPOT2, width_range=L.SPOT2_WIDTHS,
                               square=True, **kw)  # fmt: skip


def test_square_task_is_spot2_plus_the_square_terms():
    sq = _square_cfg()
    s2 = L.make_leap_env_cfg(max_current=L.BAM_DEFAULT_CURRENT_A, bank="any_1a75",
                             reward="spot", w_spot=L.W_SPOT2,
                             width_range=L.SPOT2_WIDTHS)  # fmt: skip
    new = {"jump_square", "jump_past_lip", "jump_twist"}
    assert set(sq.rewards) == set(s2.rewards) | new
    names = list(sq.rewards)
    assert max(names.index(n) for n in new) < names.index("jump_clawback")
    assert sq.rewards["jump_square"].weight == L.W_SQ == L.W_CLEAR
    assert sq.rewards["jump_past_lip"].weight == L.W_LIP and L.W_TWIST < 0
    assert sq.rewards["jump_clawback"].params == {
        **s2.rewards["jump_clawback"].params,
        "square_weight": L.W_SQ,
        "lip_weight": L.W_LIP,
    }
    for k in set(s2.rewards):
        assert sq.rewards[k].weight == s2.rewards[k].weight, k
    assert set(sq.curriculum) == set(s2.curriculum) | {"square_stats"}
    assert "square_stats" not in _square_cfg(play=True).curriculum
    assert sq.events["reset_leap"].params == s2.events["reset_leap"].params
    for sub in sq.scene.terrain.terrain_generator.sub_terrains.values():
        assert (sub.w_min, sub.w_max) == L.SPOT2_WIDTHS
    with pytest.raises(ValueError):
        L.make_leap_env_cfg(bank="any_1a0", reward="jump", square=True)
    assert "jump_square" not in s2.rewards and "square_weight" not in (
        s2.rewards["jump_clawback"].params)  # fmt: skip


def test_square_task_registered_with_the_warmup_runner():
    import rfs_sprint_tasks.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
    from rfs_sprint_tasks.tasks.warmup import CriticWarmupRunner

    assert L.TASK_SQUARE_1A75 in list_tasks()
    assert L.SQUARE_TASKS == {L.TASK_SQUARE_1A75: (L.BAM_DEFAULT_CURRENT_A, "any_1a75")}
    rl = load_rl_cfg(L.TASK_SQUARE_1A75)
    assert (rl.experiment_name, rl.max_iterations, rl.save_interval) == (
        "rfs_leapsquare_1a75", 1500, 100)  # fmt: skip
    assert load_runner_cls(L.TASK_SQUARE_1A75) is CriticWarmupRunner
    cfg = load_env_cfg(L.TASK_SQUARE_1A75)
    assert cfg.rewards["jump_square"].weight == L.W_SQ
    assert "jump_square" not in load_env_cfg(L.TASK_SPOT2_1A75).rewards
