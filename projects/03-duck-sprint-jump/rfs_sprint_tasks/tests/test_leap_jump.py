"""Reward v3, the real jump: stopping at the edge earns 0, a dive (COM falling at take-off) earns
no flight pay, a jump whose first touch is the pit face earns less than one that lands on the
far top, landing on the top and resting earns the most, a 40 % attempt beats stopping, a hop back
onto the run-up nets 0; only real touches count (a part below the platform plane mid-gap is in
the air); the built env keeps the dims, swaps the leap terms for the jump terms and its touch
test sees standing, lifted, hanging mid-gap, at the far face and on the pit floor as run-up top,
airborne, airborne, face/pit, face/pit.

The rewards' touch test is MuJoCo's contacts; the fake env feeds it a contact at every point of
one rigid "robot" box (hull points from its lowest plane up, placed by a fake geom_xpos /
geom_xmat) that lies inside a terrain box, the COM set separately."""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from rfs_sprint_tasks.tasks import leap_env_cfg as L
from rfs_sprint_tasks.tasks import mdp_leap as M
from rfs_sprint_tasks.tasks.leap_terrain import geometry as G

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
DT = 0.02
W = 0.25  # x_near = 0, x_far = W
HALF = 0.06  # the fake robot's half length (x)
BOX = torch.tensor([[x, y, z] for x in (-HALF, 0.0, HALF) for y in (-0.03, 0.03)
                    for z in (0.0, 0.15)], dtype=torch.float32)  # fmt: skip
REST = int(round(G.REST_S / DT)) + 2


# --- the reward terms on a fake env ------------------------------------------------------------
class _Scene(SimpleNamespace):
    def __getitem__(self, key):
        return self.entities[key]


def fake_env():
    com = torch.zeros(1, 2, 3)
    root = torch.zeros(1, 3)
    vel = torch.zeros(1, 3)
    data = SimpleNamespace(data=SimpleNamespace(subtree_com=com), root_link_pos_w=root,
                           root_link_lin_vel_w=vel)  # fmt: skip
    asset = SimpleNamespace(data=data, indexing=SimpleNamespace(root_body_id=1))
    term = SimpleNamespace(terminated=torch.zeros(1, dtype=torch.bool))
    scene = _Scene(env_origins=torch.zeros(1, 3), entities={"robot": asset})
    gpos = torch.zeros(1, 1, 3)
    sim = SimpleNamespace(data=SimpleNamespace(geom_xpos=gpos, geom_xmat=torch.eye(3)[None, None]))
    env = SimpleNamespace(num_envs=1, device="cpu", common_step_counter=0, step_dt=DT,
                          scene=scene, termination_manager=term, sim=sim)  # fmt: skip
    env._leap_hull = {"gids": torch.tensor([0]), "pts": [BOX]}
    env._leap_terrain = torch.tensor([False, True])  # geom 0 the robot, geom 1 the terrain

    def contacts():  # MuJoCo-like: a contact at every box point inside a terrain box
        p = gpos[0, 0] + BOX
        x, z = p[:, 0], p[:, 2]
        inside = ((x <= 0.0) | (x >= W)) & (z <= 0.0) | (z <= -G.GAP_DEPTH)
        pos = p[inside]
        k = len(pos)
        return torch.zeros(k, dtype=torch.long), torch.tensor([[0, 1]] * k).view(k, 2), pos

    env._leap_contacts = contacts
    s = M.leap_state(env)
    s["x_near"][:] = 0.0
    s["x_far"][:] = W
    s["w"][:] = W
    return env, com, root, vel, gpos


TERMS = ("jump_takeoff", "jump_flight", "jump_clear", "jump_landed", "jump_clawback", "fall")


def episode(steps, terminate_last=False):
    """steps: (x, low_z, com_z, speed) per control step: the robot box centred at x with its
    lowest plane at low_z, the COM at (x, com_z). Returns (total, per-term sums, state), in
    reward units (weights applied, x dt as mjlab does)."""
    env, com, root, vel, gpos = fake_env()
    sums = dict.fromkeys(TERMS, 0.0)
    for i, (x, low, cz, v) in enumerate(steps):
        env.common_step_counter += 1
        gpos[:, 0, 0], gpos[:, 0, 2] = x, low
        com[:, 1, 0], com[:, 1, 2] = x, cz
        root[:, 0], root[:, 2] = x, cz
        vel[:, 0] = v
        env.termination_manager.terminated[:] = terminate_last and i == len(steps) - 1
        r = {
            "jump_takeoff": L.W_VZ * M.jump_takeoff(env),
            "jump_flight": L.PROGRESS_W * M.jump_flight(env),
            "jump_clear": L.W_CLEAR * M.jump_clear(env),
            "jump_landed": L.LANDED_W * M.jump_landed(env),
            "jump_clawback": -M.jump_clawback(env, L.W_VZ, L.W_CLEAR, L.LANDED_W),
            "fall": L.FALL_W * env.termination_manager.terminated.float(),
        }
        for k, val in r.items():
            sums[k] += float(val) * DT
    return sum(sums.values()), sums, M.leap_state(env)


STAND_Z = 0.08  # COM above the lowest plane


def run_up(x1=-0.07, n=20):
    return [(-0.40 + (x1 + 0.40) * k / (n - 1), 0.0, STAND_Z, 0.8) for k in range(n)]


def arc(x0, x1, z_top, n, land_z=0.0):
    """A flight: lowest plane 0.02 -> z_top -> back, then the landing step at land_z."""
    out = []
    for k in range(n):
        t = k / n
        low = 0.02 + 4 * (z_top - 0.02) * t * (1 - t)
        out.append((x0 + (x1 - x0) * t, low, low + STAND_Z, 0.8))
    out.append((x1, land_z, land_z + STAND_Z, 0.8))
    return out


LAND_X = W + HALF + 0.01  # the box fully on the far top, COM 7 cm past x_far
JUMP = run_up() + arc(-0.03, LAND_X, 0.07, 10)
REST_STEPS = [(LAND_X, 0.0, STAND_Z, 0.0)] * REST


def test_stopping_at_the_edge_earns_nothing():
    total, sums, s = episode(run_up() + [(-0.07, 0.0, STAND_Z, 0.0)] * 60)
    assert total == pytest.approx(0.0, abs=1e-5)  # float32 sums of W_VZ-scaled terms
    assert int(s["n_takeoff"]) == 0 and bool(s["touching"])


def test_a_valid_jump_lands_on_the_far_top_and_resting_pays_most():
    jump, js, s = episode(JUMP + [(LAND_X + 0.02 * k, 0.0, STAND_Z, 0.8) for k in range(REST)])
    assert int(s["n_valid"]) == 1 and bool(s["jumped"])
    assert int(s["first_touch_kind"]) == M.KIND_FAR
    assert float(s["vz_to"]) > 0
    assert js["jump_takeoff"] == pytest.approx(L.W_VZ * min(float(s["vz_to"]), G.VZ_CAP))
    assert js["jump_flight"] == pytest.approx((W + G.CROSS_MARGIN) / M.X_SCALE, rel=1e-4)
    assert js["jump_clear"] == pytest.approx(L.W_CLEAR)
    assert js["jump_landed"] == 0.0  # still moving
    rest, rs, _ = episode(JUMP + REST_STEPS)
    assert rs["jump_landed"] == pytest.approx(L.LANDED_W)
    assert rest == pytest.approx(jump + L.LANDED_W, rel=1e-4)


def dive(land_on_top: bool):
    """Feet lift as the body pitches forward: airborne in the take-off window with the COM
    FALLING (vz < 0), then over the gap; either on into the pit or across onto the far top."""
    steps = run_up() + [(-0.03, 0.01, STAND_Z - 0.02, 0.8)]  # COM down 2 cm in 0.02 s
    if land_on_top:
        steps += [(-0.03 + (LAND_X + 0.03) * k / 8, 0.01, STAND_Z - 0.02, 0.8) for k in range(1, 8)]
        steps += [(LAND_X, 0.0, STAND_Z, 0.8)] + REST_STEPS
        return episode(steps)
    steps += [(0.10, -0.02, 0.0, 0.8), (0.14, -0.10, -0.08, 0.8)]
    return episode(steps, terminate_last=True)


def test_a_dive_earns_no_flight_and_less_than_a_jump():
    jump, _, _ = episode(JUMP + REST_STEPS)
    for top in (False, True):
        total, sums, s = dive(top)
        assert int(s["n_takeoff"]) == 1 and int(s["n_valid"]) == 0, top
        assert float(s["vz_to"]) < 0
        assert sums["jump_flight"] == 0.0 and sums["jump_takeoff"] == 0.0
        assert not bool(s["jumped"])
        assert total < jump
    across, _, _ = dive(True)
    assert across == pytest.approx(0.0, abs=1e-6)  # v2 paid this progress + the landing


FACE_X = W - HALF + 0.003  # the box's front 3 mm into the far box: at the far face


def face_then_fall():
    """A valid take-off whose flight drops below the top plane and strikes the far face."""
    steps = run_up() + arc(-0.03, FACE_X, 0.04, 6, land_z=-0.02)
    steps += [(FACE_X - 0.01, -0.12, -0.04, 0.8)]
    return episode(steps, terminate_last=True)


def test_touch_kinds_at_the_gap():
    """Only real touches: below the plane mid-gap is in the air; at a face it is a face touch;
    on the pit floor it is the pit; on a top (also slightly pressed into it) it is that top."""
    mid = W / 2
    cases = {
        (mid, -0.02): M.KIND_NONE,  # a part dangling below the platform plane mid-gap
        (mid, -0.20): M.KIND_NONE,  # deep in the gap, above the pit floor
        (mid, -G.GAP_DEPTH - 0.002): M.KIND_PIT,  # on (2 mm into) the pit floor
        (W - HALF + 0.003, -0.02): M.KIND_PIT,  # front at the far face, below the plane
        (W - HALF - 0.003, -0.02): M.KIND_NONE,  # front 3 mm short of the far face
        (HALF - 0.003, -0.02): M.KIND_PIT,  # rear at the near face, below the plane
        (W - HALF + 0.003, 0.0): M.KIND_FAR,  # front on the far corner, at the plane
        (W + 0.2, -0.002): M.KIND_FAR,  # on the far top, pressed 2 mm in
        (-0.2, 0.0): M.KIND_RUNUP,
        (mid, 0.01): M.KIND_NONE,  # in the air over the gap
    }
    for (x, low), want in cases.items():
        env, com, root, vel, gpos = fake_env()
        gpos[:, 0, 0], gpos[:, 0, 2] = x, low
        touch, kind = M.jump_contact(env)
        assert int(kind) == want, (x, low, int(kind))
        assert bool(touch) == (want != M.KIND_NONE)


def test_a_foot_dangling_below_the_plane_mid_gap_is_still_a_flight():
    steps = run_up() + arc(-0.03, W / 2, 0.04, 5)[:-1]
    steps += [(W / 2 + 0.03, -0.02, 0.06, 0.8), (W / 2 + 0.05, -0.01, 0.07, 0.8)]
    steps += [(LAND_X, 0.0, STAND_Z, 0.8)] + REST_STEPS
    total, sums, s = episode(steps)
    assert bool(s["jumped"]) and int(s["first_touch_kind"]) == M.KIND_FAR
    assert sums["jump_clear"] == pytest.approx(L.W_CLEAR)


def test_a_jump_into_the_face_earns_less_than_one_onto_the_top():
    face, fs, s = face_then_fall()
    assert int(s["n_valid"]) == 1 and not bool(s["jumped"])
    assert fs["jump_clear"] == 0.0 and fs["jump_takeoff"] > 0  # the take-off pay stays
    assert fs["fall"] == pytest.approx(L.FALL_W * DT)
    top, _, _ = episode(JUMP)
    assert face < top
    rest, _, _ = episode(JUMP + REST_STEPS)
    stop, _, _ = episode(run_up() + [(-0.07, 0.0, STAND_Z, 0.0)] * 60)
    dive_pit, _, _ = dive(False)
    assert rest > top > face > dive_pit and rest > stop


def test_jumped_then_fell_back_loses_the_bonuses():
    steps = JUMP + REST_STEPS + [(W - 0.02, -0.10, -0.05, 0.8)]
    got, gs, _ = episode(steps, terminate_last=True)
    assert gs["jump_clawback"] == pytest.approx(-(L.W_CLEAR + L.LANDED_W))
    rest, _, _ = episode(JUMP + REST_STEPS)
    assert got < rest


def test_a_40_percent_attempt_beats_stopping_at_the_edge():
    stop, _, _ = episode(run_up() + [(-0.07, 0.0, STAND_Z, 0.0)] * 60)
    win, _, _ = episode(JUMP + REST_STEPS)
    lose, _, _ = face_then_fall()
    assert 0.4 * win + 0.6 * lose > stop


def test_hopping_on_the_run_up_nets_nothing():
    steps = run_up(-0.30)
    for x in (-0.30, -0.25, -0.20):  # three in-place-ish hops inside the take-off window
        steps += arc(x, x + 0.03, 0.05, 4)
    steps += [(-0.17, 0.0, STAND_Z, 0.0)] * 20
    total, sums, s = episode(steps)
    assert int(s["n_valid"]) == 3 and int(s["first_touch_kind"]) == M.KIND_RUNUP
    assert sums["jump_takeoff"] > 0
    assert sums["jump_clawback"] == pytest.approx(-sums["jump_takeoff"])
    assert total == pytest.approx(0.0, abs=1e-5)  # float32 sums of W_VZ-scaled terms


def test_fresh_episode_fires_no_take_off_from_the_old_state():
    env, com, root, vel, gpos = fake_env()
    gpos[:, 0, 2] = 0.05  # a bank state mid-stride: airborne at the first step
    com[:, 1, 2] = 0.05 + STAND_Z
    env.common_step_counter = 1
    M.jump_takeoff(env)
    s = M.leap_state(env)
    assert int(s["n_takeoff"]) == 0 and bool(s["airborne"]) and not bool(s["fresh"])


# --- the registry ------------------------------------------------------------------------------
def test_jump_tasks_registered():
    import rfs_sprint_tasks.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks, load_rl_cfg

    names = {L.TASK_JUMP: "rfs_leapjump_1a0", L.TASK_JUMP_1A75: "rfs_leapjump_1a75",
             L.TASK_SPOT_1A75: "rfs_leapspot_1a75"}  # fmt: skip
    for task, exp in names.items():
        assert task in list_tasks()
        rl = load_rl_cfg(task)
        assert (rl.experiment_name, rl.max_iterations, rl.save_interval) == (exp, 1500, 100)
    assert L.JUMP_TASKS[L.TASK_JUMP_1A75] == (L.BAM_DEFAULT_CURRENT_A, "any_1a75")
    assert L.JUMP_TASKS[L.TASK_JUMP] == (L.MAX_CURRENT_A, "any_1a0")


# --- E1: the take-off spot (Rfs-LeapSpot-1A75-MicroDuck) --------------------------------------
def spot_episode(steps, terminate_last=False):
    """As `episode`: the spot task's spot pay and the spot share of its clawback (weights
    applied, reward units)."""
    env, com, root, vel, gpos = fake_env()
    sums = {"jump_spot": 0.0, "spot_clawback": 0.0}
    for i, (x, low, cz, v) in enumerate(steps):
        env.common_step_counter += 1
        gpos[:, 0, 0], gpos[:, 0, 2] = x, low
        com[:, 1, 0], com[:, 1, 2] = x, cz
        root[:, 0], root[:, 2] = x, cz
        vel[:, 0] = v
        env.termination_manager.terminated[:] = terminate_last and i == len(steps) - 1
        sums["jump_spot"] += float(L.W_SPOT * M.jump_spot(env)) * DT
        both = M.jump_clawback(env, L.W_VZ, L.W_CLEAR, L.LANDED_W, spot_weight=L.W_SPOT)
        base = M.jump_clawback(env, L.W_VZ, L.W_CLEAR, L.LANDED_W)
        sums["spot_clawback"] -= float(both - base) * DT
    return sums, M.leap_state(env)


def spot_jump(x0):
    """A valid jump whose take-off (the first airborne step) has the COM x0 past the edge."""
    return run_up(x1=x0 - 0.04) + arc(x0, LAND_X, 0.07, 10)


def test_spot_score_peaks_at_3_5_cm_and_vanishes_off_the_lip():
    s = M.spot_score(torch.tensor([0.035, 0.005, 0.065, 0.0, -0.1, 0.2]))
    assert float(s[0]) == pytest.approx(1.0)
    assert all(float(v) < 0.02 for v in s[1:])


def test_spot_pays_its_score_once_per_flight_and_peaks_on_the_lip():
    pays = {}
    for x0 in (0.0, 0.02, 0.035, 0.05):
        sums, s = spot_episode(spot_jump(x0) + REST_STEPS)
        assert int(s["n_valid"]) == 1 and bool(s["jumped"]), x0
        assert float(s["takeoff_x"]) == pytest.approx(x0, abs=1e-6)
        want = L.W_SPOT * float(M.spot_score(torch.tensor(x0)))
        assert sums["jump_spot"] == pytest.approx(want, rel=1e-4, abs=1e-6), x0
        assert sums["spot_clawback"] == pytest.approx(0.0, abs=1e-6)  # kept: no fall, no hop
        pays[x0] = sums["jump_spot"]
    assert pays[0.035] == pytest.approx(L.W_SPOT, rel=1e-4)
    assert L.W_SPOT == L.W_CLEAR / 2
    assert pays[0.035] > pays[0.02] > pays[0.0] and pays[0.035] > pays[0.05]
    assert pays[0.0] < 0.02 * L.W_SPOT


def test_spot_pay_is_clawed_back_on_a_pit_fall():
    steps = run_up(x1=-0.005) + arc(0.035, FACE_X, 0.04, 6, land_z=-0.02)
    steps += [(FACE_X - 0.01, -0.12, -0.04, 0.8)]
    sums, s = spot_episode(steps, terminate_last=True)
    assert int(s["n_valid"]) == 1 and not bool(s["jumped"])
    assert sums["jump_spot"] == pytest.approx(L.W_SPOT, rel=1e-3)
    assert sums["spot_clawback"] == pytest.approx(-sums["jump_spot"], rel=1e-5)


def test_spot_hops_on_the_lip_net_nothing():
    steps = run_up(x1=-0.01)
    for x in (0.0, 0.02):  # hops that come back down on the run-up top (box over x <= 0)
        steps += arc(x, x + 0.01, 0.03, 4)
    sums, s = spot_episode(steps + [(0.03, 0.0, STAND_Z, 0.0)] * 5)
    assert int(s["n_valid"]) == 2 and int(s["first_touch_kind"]) == M.KIND_RUNUP
    assert sums["jump_spot"] > 0
    assert sums["spot_clawback"] == pytest.approx(-sums["jump_spot"], rel=1e-5)


def test_spot_task_cfg_and_the_v3_tasks_unchanged():
    spot = L.make_leap_env_cfg(max_current=L.BAM_DEFAULT_CURRENT_A, bank="any_1a75",
                               reward="spot")  # fmt: skip
    jump = L.make_leap_env_cfg(max_current=L.BAM_DEFAULT_CURRENT_A, bank="any_1a75",
                               reward="jump")  # fmt: skip
    assert spot.rewards["jump_spot"].weight == L.W_SPOT
    assert spot.rewards["jump_clawback"].params["spot_weight"] == L.W_SPOT
    assert spot.rewards["jump_takeoff"].weight == L.W_VZ == 20.0
    assert "jump_imitate" not in spot.rewards and "imit_fade" not in spot.curriculum
    assert "t_range" not in spot.events["reset_leap"].params  # the whole bank: top speed
    assert "leap_levels" in spot.curriculum
    assert set(spot.rewards) == (set(jump.rewards) - {"jump_imitate"}) | {"jump_spot"}
    assert "jump_spot" not in jump.rewards
    assert jump.rewards["jump_clawback"].params == {
        "vz_weight": L.W_VZ, "clear_weight": L.W_CLEAR, "landed_weight": L.LANDED_W}  # fmt: skip
    assert L.SPOT_TASKS[L.TASK_SPOT_1A75] == (L.BAM_DEFAULT_CURRENT_A, "any_1a75")


# --- E3: leapspot v2 (Rfs-LeapSpot2-1A75-MicroDuck) -------------------------------------------
def _spot2_cfg(**kw):
    return L.make_leap_env_cfg(max_current=L.BAM_DEFAULT_CURRENT_A, bank="any_1a75",
                               reward="spot", w_spot=L.W_SPOT2, width_range=L.SPOT2_WIDTHS,
                               **kw)  # fmt: skip


def test_spot2_widths_span_20_to_30_cm_with_25_the_centre():
    gen = _spot2_cfg().scene.terrain.terrain_generator
    assert gen.num_rows == L.NUM_LEVELS and gen.curriculum
    for sub in gen.sub_terrains.values():
        assert (sub.w_min, sub.w_max) == L.SPOT2_WIDTHS == (0.20, 0.30)
        assert sub.width(0.0) == pytest.approx(0.20) and sub.width(1.0) == pytest.approx(0.30)
        assert sub.width(0.5) == pytest.approx(0.25)
        # one row per cm: row k spans [20 + k, 21 + k) cm
        rows = [sub.width(k / L.NUM_LEVELS) for k in range(L.NUM_LEVELS)]
        assert rows == pytest.approx([0.20 + 0.01 * k for k in range(L.NUM_LEVELS)])
    # eval (fixed widths) still wins over the training range
    ev = _spot2_cfg(fixed_widths=(0.25, 0.40), play=True).scene.terrain.terrain_generator
    assert [s.width(0.75) for s in ev.sub_terrains.values()] == [0.40]


def test_spot2_weight_is_the_clear_bonus_and_other_tasks_keep_theirs():
    s2 = _spot2_cfg()
    assert L.W_SPOT2 == L.W_CLEAR == 10.0
    assert s2.rewards["jump_spot"].weight == L.W_SPOT2
    assert s2.rewards["jump_clawback"].params["spot_weight"] == L.W_SPOT2
    assert "jump_imitate" not in s2.rewards and "t_range" not in s2.events["reset_leap"].params
    s1 = L.make_leap_env_cfg(max_current=L.BAM_DEFAULT_CURRENT_A, bank="any_1a75", reward="spot")
    assert s1.rewards["jump_spot"].weight == L.W_SPOT == 5.0
    for cfg in (s1, L.make_leap_env_cfg(bank="any_1a0", reward="jump"), L.make_leap_env_cfg()):
        for sub in cfg.scene.terrain.terrain_generator.sub_terrains.values():
            assert (sub.w_min, sub.w_max) == (G.W_MIN, G.W_MAX)
    # the spot task's per-flight pay at the peak: W_SPOT2 units
    sums, _ = spot_episode(spot_jump(0.035) + REST_STEPS)
    assert sums["jump_spot"] * L.W_SPOT2 / L.W_SPOT == pytest.approx(L.W_CLEAR, rel=1e-4)
    assert L.SPOT2_TASKS[L.TASK_SPOT2_1A75] == (L.BAM_DEFAULT_CURRENT_A, "any_1a75")


def test_spot2_task_registered_with_the_warmup_runner():
    import rfs_sprint_tasks.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks, load_rl_cfg, load_runner_cls
    from rfs_sprint_tasks.tasks.warmup import CriticWarmupRunner

    assert L.TASK_SPOT2_1A75 in list_tasks()
    rl = load_rl_cfg(L.TASK_SPOT2_1A75)
    assert (rl.experiment_name, rl.max_iterations, rl.save_interval) == (
        "rfs_leapspot2_1a75", 1500, 100)  # fmt: skip
    assert load_runner_cls(L.TASK_SPOT2_1A75) is CriticWarmupRunner


def _amps(cfg) -> float:
    (act,) = cfg.scene.entities["robot"].articulation.actuators
    return float(act.max_current)


def test_spot2_demo_task_is_2_5_a_and_the_others_keep_their_current():
    import rfs_sprint_tasks.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg

    assert L.DEMO_CURRENT_A == 2.5
    assert L.SPOT2_DEMO_TASKS == {L.TASK_SPOT2_2A5_DEMO: (2.5, "any_1a75")}
    assert "Demo" in L.TASK_SPOT2_2A5_DEMO  # labelled demo-only everywhere
    assert L.TASK_SPOT2_2A5_DEMO in list_tasks()
    demo = load_env_cfg(L.TASK_SPOT2_2A5_DEMO)
    assert _amps(demo) == 2.5
    assert demo.events["reset_leap"].params["bank_path"].endswith("any_1a75.pt")  # 1.75 A sprint
    assert demo.rewards["jump_spot"].weight == L.W_SPOT2
    assert load_rl_cfg(L.TASK_SPOT2_2A5_DEMO).experiment_name == "rfs_leapspot2_2a5_demo"
    assert _amps(load_env_cfg(L.TASK_SPOT2_1A75)) == L.BAM_DEFAULT_CURRENT_A == 1.75
    assert _amps(load_env_cfg(L.TASK_JUMP_1A75)) == 1.75
    assert _amps(load_env_cfg(L.TASK_JUMP)) == L.MAX_CURRENT_A


# --- the built env (needs the bank: record_bank.py) ---------------------------------------------
BANK = Path(L.bank_path("any_1a75"))


@pytest.fixture(scope="module")
def env():
    if not BANK.exists():
        pytest.skip(f"no bank at {BANK} (record_bank.py)")
    # the bank's standing spawns (t = 0): both feet down, so the touch test has a known answer;
    # one 30 cm gap, wide enough to hang the whole robot inside it away from the faces
    cfg = L.make_leap_env_cfg(max_current=L.BAM_DEFAULT_CURRENT_A, bank="any_1a75",
                              t_range=(0.0, 0.01), reward="jump",
                              fixed_widths=(0.30,))  # fmt: skip
    cfg.scene.num_envs = 8
    e = ManagerBasedRlEnv(cfg=cfg, device=DEVICE)
    yield e
    e.close()


def test_dims_terms(env):
    obs, _ = env.reset()
    assert obs["actor"].shape == (8, 61)
    assert obs["critic"].shape == (8, 76)
    r = set(env.reward_manager.active_terms)
    assert {"jump_takeoff", "jump_flight", "jump_clear", "jump_landed", "jump_clawback",
            "fall"} <= r  # fmt: skip
    assert not ({"leap_progress", "leap_landed", "leap_clawback"} & r)
    assert not ({"sprint_progress", "yaw_rate_l2"} & r)
    assert "fell_in_pit" in env.termination_manager.active_terms
    names = env.reward_manager.active_terms
    assert names.index("jump_landed") < names.index("jump_clawback")


def test_hull_set_and_support_points(env):
    m = env.sim.mj_model
    robot = env.scene["robot"]
    h = M.robot_hull(env, robot)
    gids = h["gids"].tolist()
    want = [g for g in robot.indexing.geom_ids.tolist()
            if (m.geom_contype[g] | m.geom_conaffinity[g]) & 1]  # fmt: skip
    assert sorted(gids) == sorted(want) and len(gids) > 0
    rng = np.random.default_rng(0)
    q = rng.standard_normal((200, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    rot = np.stack([  # rows of R(q): only the third (world z) is needed
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], 1)  # fmt: skip
    worst = 0.0
    for i, g in enumerate(gids):
        full = M.hull_vertices(m, g)
        sup = h["pts"][i].cpu().numpy()
        worst = max(worst, float(((sup @ rot.T).min(0) - (full @ rot.T).min(0)).max()))
    assert worst < 1e-3, worst  # the lowest point in any orientation, to within 1 mm


def _body_names(env) -> list[str]:
    import mujoco

    m = env.sim.mj_model
    return [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(b)) or "" for b in m.geom_bodyid]


def test_touch_test_standing_lifted_and_over_the_pit(env):
    env.reset()
    for _ in range(3):  # the standing spawn hovers up to ~5 mm before the first physics step
        env.step(torch.zeros(8, 14, device=env.device))
    s = M.leap_state(env)
    robot = env.scene["robot"]
    touch, kind = M.jump_contact(env)
    assert bool(touch.all()) and bool((kind == M.KIND_RUNUP).all()), kind.tolist()
    # the geometric lowest point against MuJoCo's own robot-terrain contacts (signed distance)
    import warp as wp

    d = env.sim.wp_data
    n = int(d.nacon.numpy()[0])
    geom = wp.to_torch(d.contact.geom)[:n].long()
    world = wp.to_torch(d.contact.worldid)[:n].long()
    dist = wp.to_torch(d.contact.dist)[:n]
    is_terrain = torch.as_tensor([b == "terrain" for b in _body_names(env)], device=env.device)
    on = is_terrain[geom].any(1)
    mind = torch.full((8,), math.inf, device=env.device).scatter_reduce(
        0, world[on], dist[on], "amin"
    )
    _, z = M.hull_xz(env, robot)
    low = z.min(1).values - env.scene.env_origins[:, 2]
    has = torch.isfinite(mind)
    assert bool(has.any())
    assert float((low[has] - mind[has]).abs().max()) < 1.5e-3, (low.tolist(), mind.tolist())
    q = env.sim.data.qpos
    q[:, 2] = q[:, 2] + 0.05
    env.sim.forward()
    touch, kind = M.jump_contact(env)
    assert not bool(touch.any()) and bool((kind == M.KIND_NONE).all()), kind.tolist()
    # the robot's lowest point put at (x, z): mid-gap 2 cm below the platform tops is in the air;
    # 2 mm into the far face and below the plane is a face touch; on the pit floor is the pit
    # (short of the face: the fake-env test; here the rest of the foot reaches past the point)
    mid = s["x_near"] + s["w"] / 2
    # (which point, its x, its z, want): the lowest point mid-gap 2 cm below the plane is in the
    # air; the frontmost point 2 mm into the far face with the highest 2 cm below the plane (the
    # whole robot in the gap) is a far-face touch; the lowest point 2 mm into the pit floor is pit
    for ref, x_at, z_at, want in (
        ("low", mid, -0.02, M.KIND_NONE),
        ("front", s["x_far"] + 0.002, -0.02, M.KIND_PIT),
        ("low", mid, -G.GAP_DEPTH - 0.002, M.KIND_PIT),
    ):
        x, z = M.hull_xz(env, robot)
        oz = env.scene.env_origins[:, 2]
        if ref == "low":
            j = z.argmin(1, keepdim=True)
            px, pz = x.gather(1, j)[:, 0], z.gather(1, j)[:, 0] - oz
        else:
            px, pz = x.max(1).values, z.max(1).values - oz
        q[:, 0] = q[:, 0] + (x_at - px)
        q[:, 2] = q[:, 2] + (z_at - pz)
        env.sim.forward()
        touch, kind = M.jump_contact(env)
        assert bool((kind == want).all()), (ref, z_at, want, kind.tolist())
        assert bool((touch == (want != M.KIND_NONE)).all())
    assert bool((s["code"] == M.CODE_PIT).all())


def test_reward_terms_have_their_sign_and_events_count(env):
    env.reset()
    names = env.reward_manager.active_terms
    for _ in range(40):
        env.step(0.3 * torch.randn(8, 14, device=env.device))
        for n in names:
            v = env.reward_manager._step_reward[:, names.index(n)]
            assert torch.isfinite(v).all(), n
            if n.startswith("jump_") and n != "jump_clawback":
                assert float(v.min()) >= 0.0, n
            elif n not in ("body_ang_vel", "angular_momentum"):
                assert float(v.max()) <= 1e-9, (n, float(v.max()))
    s = M.leap_state(env)
    assert s["kind"].dtype == torch.long and not bool(s["fresh"].any())


def test_imitation_term_built_and_its_clock_resets(env):
    names = env.reward_manager.active_terms
    assert "jump_imitate" in names
    assert env.reward_manager.get_term_cfg("jump_imitate").weight == L.W_IMIT
    robot = env.scene["robot"]
    ref = M.imit_reference(env, robot, L.reference_path("any_1a75"))
    assert [robot.joint_names[i] for i in ref["ids"].tolist()] == list(M.IMIT_JOINTS)
    # the CPU HOME and the GPU default pose agree by name on the tracked joints
    z = np.load(L.reference_path("any_1a75"))
    cpu = [str(n) for n in z["names"]]
    home = torch.as_tensor([z["home"][cpu.index(j)] for j in M.IMIT_JOINTS], dtype=torch.float32)
    default = robot.data.default_joint_pos[0, ref["ids"]].cpu()
    assert torch.allclose(home, default, atol=1e-3), (home, default)
    # the sprint's running poses (bank t in [0.4, 0.8] s, held through the window) score far
    # below tracking (1) and below standing at HOME: qpos = 7 free-joint values, then the joints
    bank = M.load_bank(env, str(BANK))
    run = (bank["t"] >= 0.4) & (bank["t"] <= 0.8)
    q_run = bank["qpos"][run][::16][:, 7 + ref["ids"]]
    q_ref = ref["q"]

    def held(q):  # (S, J) poses held through the window -> mean score
        err = ((q[:, None, :] - q_ref[None]) ** 2).sum(-1)
        return float(torch.exp(-err / L.IMIT_SIGMA**2).mean())

    s_run, s_home = held(q_run), held(default.to(env.device)[None])
    assert s_run < 0.1 and s_run < s_home < 0.4, (s_run, s_home)
    env.reset()
    s = M.leap_state(env)
    s["x_near"][:] = robot.data.root_link_pos_w[:, 0]  # at the edge: the clock starts at once
    env.step(torch.zeros(8, 14, device=env.device))
    assert bool((s["iphase"] >= 0).all())
    v = env.reward_manager._step_reward[:, names.index("jump_imitate")]
    assert bool(torch.isfinite(v).all()) and float(v.min()) >= 0.0 and float(v.max()) <= L.W_IMIT
    env.reset()
    assert bool((s["iphase"] == -1).all()) and float(s["isum"].abs().max()) == 0.0


# --- the imitation prior (jump_imitate) ---------------------------------------------------------
CPU_NAMES = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
             "neck_pitch", "head_pitch", "head_yaw", "head_roll", "right_hip_yaw",
             "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"]  # fmt: skip
GPU_NAMES = [n for c in CPU_NAMES for n in (c, f"passive_{c}_backlash")]  # interleaved: mjlab's
K_REF, T_TO = 12, 0.2
SIGMA = L.IMIT_SIGMA
REAL_REF = Path(L.reference_path("any_1a75"))


def write_ref(path, perm=None) -> np.ndarray:
    """A fake reference (K_REF, 14) in CPU order (or permuted columns + names); returns it."""
    q = np.random.default_rng(0).uniform(-1, 1, (K_REF, 14))
    names = list(CPU_NAMES)
    if perm is not None:
        q, names = q[:, perm], [names[i] for i in perm]
    np.savez(path, names=np.array(names), q_actual=q, q_target=q + 0.5, t_takeoff=T_TO)
    return q if perm is None else q[:, np.argsort(perm)]


def imit_env(ref_path):
    env, com, root, vel, gpos = fake_env()
    asset = env.scene["robot"]
    asset.joint_names = tuple(GPU_NAMES)
    asset.data.joint_pos = torch.zeros(1, len(GPU_NAMES))
    ref = M.load_reference(str(ref_path))
    return env, asset, root, vel, ref


def imit_step(env, ref_path) -> float:
    env.common_step_counter += 1
    return float(M.jump_imitate(env, str(ref_path), SIGMA))


def set_q(asset, q_imit):
    """Put the IMIT_JOINTS at q_imit (J,), by name into the interleaved GPU layout."""
    for j, name in enumerate(M.IMIT_JOINTS):
        asset.data.joint_pos[0, GPU_NAMES.index(name)] = float(q_imit[j])


def test_reference_maps_joints_by_name(tmp_path):
    q = write_ref(tmp_path / "a.npz")
    perm = list(np.random.default_rng(1).permutation(14))
    assert write_ref(tmp_path / "b.npz", perm) == pytest.approx(q)
    a = M.load_reference(str(tmp_path / "a.npz"))
    b = M.load_reference(str(tmp_path / "b.npz"))
    np.testing.assert_allclose(a["q"], b["q"])
    np.testing.assert_allclose(a["q"], q[:, [CPU_NAMES.index(j) for j in M.IMIT_JOINTS]])
    env, asset, *_ = imit_env(tmp_path / "b.npz")
    r = M.imit_reference(env, asset, str(tmp_path / "b.npz"))
    assert [GPU_NAMES[i] for i in r["ids"].tolist()] == list(M.IMIT_JOINTS)


def test_imitation_zero_before_the_clock_and_after_the_window_one_on_the_reference(tmp_path):
    path = tmp_path / "r.npz"
    write_ref(path)
    env, asset, root, vel, ref = imit_env(path)
    root[:, 0] = -0.5  # live distance 0.5 m, standing: the clock starts at IMIT_D_OFFSET
    set_q(asset, ref["q"][0])  # even exactly on the reference's first pose
    for _ in range(3):
        assert imit_step(env, path) == 0.0
    assert int(M.leap_state(env)["iphase"]) == -1
    root[:, 0] = -(G.IMIT_D_OFFSET - 0.001)
    got = []
    for k in range(K_REF + 3):
        set_q(asset, ref["q"][min(k, K_REF - 1)])
        got.append(imit_step(env, path))
    assert all(abs(g - 1.0) < 1e-6 for g in got[:K_REF]), got
    assert got[K_REF:] == [0.0, 0.0, 0.0]
    s = M.leap_state(env)
    assert int(s["icount"]) == K_REF and abs(float(s["isum"]) - K_REF) < 1e-4
    # off the reference (every tracked joint 0.3 rad out) scores less, still in the window
    env, asset, root, vel, ref = imit_env(path)
    root[:, 0] = 0.0
    set_q(asset, ref["q"][0] + 0.3)
    assert imit_step(env, path) == pytest.approx(math.exp(-8 * 0.09 / SIGMA**2), rel=1e-5)


def test_the_clock_starts_earlier_when_faster_capped(tmp_path):
    path = tmp_path / "r.npz"
    write_ref(path)
    for v, d, starts in ((0.5, G.IMIT_D_OFFSET + 0.5 * T_TO - 0.002, True),
                         (0.5, G.IMIT_D_OFFSET + 0.5 * T_TO + 0.002, False),
                         (5.0, G.IMIT_D_OFFSET + G.IMIT_V_CAP * T_TO + 0.002, False),
                         (5.0, G.IMIT_D_OFFSET + G.IMIT_V_CAP * T_TO - 0.002, True)):  # fmt: skip
        env, asset, root, vel, ref = imit_env(path)
        root[:, 0], vel[:, 0] = -d, v
        imit_step(env, path)
        assert (int(M.leap_state(env)["iphase"]) == 0) == starts, (v, d)
    # latched: once started the clock runs on, even back out past the threshold
    root[:, 0] = -1.0
    imit_step(env, path)
    assert int(M.leap_state(env)["iphase"]) == 1


@pytest.mark.skipif(not REAL_REF.exists(), reason="no reference (imit_reference.py)")
def test_the_head_throw_reference_pays_tracking_over_holding_home():
    z = np.load(REAL_REF)
    ref = M.load_reference(str(REAL_REF))
    names = [str(n) for n in z["names"]]
    home = z["home"][[names.index(j) for j in M.IMIT_JOINTS]]

    def score(q):
        return float(np.mean(np.exp(-((q - ref["q"]) ** 2).sum(-1) / SIGMA**2)))

    assert score(ref["q"]) == pytest.approx(1.0)
    assert score(np.broadcast_to(home, ref["q"].shape)) < 0.4  # 0.318 at SIGMA 1.2
    assert len(ref["q"]) == int(round((ref["t_takeoff"] + 0.2) / DT)) + 1


def test_imitation_only_in_the_jump_tasks_and_slow_hand_off():
    jump = L.make_leap_env_cfg(max_current=L.BAM_DEFAULT_CURRENT_A, bank="any_1a75",
                               reward="jump")  # fmt: skip
    leap = L.make_leap_env_cfg(max_current=L.BAM_DEFAULT_CURRENT_A, bank="any_1a75")
    assert "jump_imitate" in jump.rewards and "imit_fade" in jump.curriculum
    assert jump.rewards["jump_imitate"].weight == L.W_IMIT > 0
    assert jump.rewards["jump_imitate"].params["ref_path"].endswith("headthrow_1a75.npz")
    assert jump.events["reset_leap"].params["t_range"] == L.JUMP_T_RANGE == (0.0, 0.4)
    assert jump.curriculum["imit_fade"].params["fade_steps"] == (600 * 24, 1200 * 24)
    assert "jump_imitate" not in leap.rewards and "imit_fade" not in leap.curriculum
    assert "t_range" not in leap.events["reset_leap"].params
    j0 = L.make_leap_env_cfg(bank="any_1a0", reward="jump")
    assert j0.rewards["jump_imitate"].params["ref_path"].endswith("headthrow_1a0.npz")
    # an explicit t_range (the eval grid) wins
    ev = L.make_leap_env_cfg(bank="any_1a0", reward="jump", t_range=(1.3, 3.0), play=True)
    assert ev.events["reset_leap"].params["t_range"] == (1.3, 3.0)


def test_imit_fade_is_linear_between_the_iterations():
    term = SimpleNamespace(weight=L.W_IMIT)
    env, *_ = fake_env()
    env.reward_manager = SimpleNamespace(get_term_cfg=lambda name: term)
    env.episode_length_buf = torch.ones(1, dtype=torch.long)
    a, b = 600 * 24, 1200 * 24
    for step, want in ((0, 1.0), (a, 1.0), ((a + b) // 2, 0.5), (b, 0.0), (b + 99, 0.0)):
        env.common_step_counter = step
        M.imit_fade(env, torch.tensor([0]), L.W_IMIT, (a, b))
        assert term.weight == pytest.approx(L.W_IMIT * want), step
