"""The gap-jump terms on scripted trajectories (a fake env: no physics, CPU)."""

import math
from types import SimpleNamespace

import pytest
import torch
from mjlab.terrains.terrain_entity import TerrainEntity
from rfs_duck_tasks.tasks import mdp_gap
from rfs_duck_tasks.tasks.gap_terrain import EDGE_X, FAR_EDGE_PATCH, TILE_SIZE, TOE_X

DT = 0.02
STAND_Z = 0.115
WIDTHS = (0.0, 0.10, 0.20, 0.30)  # fake terrain rows
PROGRESS_W, SUCCESS_W, FALL_UNITS = 1.0, 20.0, 5.0
D = 0.05


class FakeTerrain(SimpleNamespace):
    update_env_origins = TerrainEntity.update_env_origins  # the real level bookkeeping


class FakeEnv:
    """set(x, z, ...) then tick() = one control step. Every world follows the same script."""

    def __init__(self, n=2, row=1):
        self.num_envs, self.device, self.step_dt = n, "cpu", DT
        self.common_step_counter = 0
        self.episode_length_buf = torch.zeros(n, dtype=torch.long)
        self.max_episode_length = 150  # 3 s
        self.termination_manager = SimpleNamespace(terminated=torch.zeros(n, dtype=torch.bool))
        self.data = SimpleNamespace(
            root_link_pos_w=torch.zeros(n, 3),
            projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]] * n),
            site_pos_w=torch.zeros(n, 2, 3),
            data=SimpleNamespace(subtree_com=torch.zeros(n, 1, 3)),
        )
        self.feet = SimpleNamespace(data=SimpleNamespace(found=torch.ones(n, 2)))
        rows = len(WIDTHS)
        origins = torch.zeros(rows, 1, 3)
        origins[:, 0, 0] = torch.arange(rows) * TILE_SIZE[0]
        patches = origins.clone().unsqueeze(2)  # (rows, 1, 1, 3)
        patches[:, 0, 0, 0] += EDGE_X + torch.tensor(WIDTHS)
        levels = torch.full((n,), row, dtype=torch.long)
        self.terrain = FakeTerrain(
            terrain_origins=origins,
            terrain_levels=levels,
            terrain_types=torch.zeros(n, dtype=torch.long),
            max_terrain_level=rows,
            env_origins=origins[levels, 0].clone(),
            flat_patches={FAR_EDGE_PATCH: patches},
        )
        robot = SimpleNamespace(
            data=self.data,
            indexing=SimpleNamespace(root_body_id=0),
            find_sites=lambda names: ([0, 1], list(names)),
        )
        self.scene = _Scene(sensors={mdp_gap.FEET_SENSOR: self.feet}, terrain=self.terrain,
                            robot=robot)  # fmt: skip
        self.sim = SimpleNamespace(data=SimpleNamespace(qpos=torch.zeros(n, 21),
                                                        qvel=torch.zeros(n, 20)))  # fmt: skip

    def reset(self, d=D):
        self.episode_length_buf[:] = 0
        ids = torch.arange(self.num_envs)
        mdp_gap.reset_gap_state(self, ids, d_grid=(d,), yaw_max=0.0, y_noise=0.0, tilt_max=0.0,
                                standing_z_range=(STAND_Z, STAND_Z))  # fmt: skip
        self.termination_manager.terminated[:] = False
        self.set(x=float(self.sim.data.qpos[0, 0]))

    @property
    def s(self):
        return mdp_gap.gap_state(self)

    def set(self, x, z=STAND_Z, feet=(True, True), feet_x=None, tilt_deg=0.0, done=False):
        """x: trunk root = COM = both foot sites (unless feet_x), world frame."""
        self.data.root_link_pos_w[:, 0] = x
        self.data.root_link_pos_w[:, 2] = z
        self.data.data.subtree_com[:, 0, 0] = x
        self.data.data.subtree_com[:, 0, 2] = z
        self.data.site_pos_w[:, :, 0] = torch.tensor(feet_x if feet_x else (x, x))
        self.termination_manager.terminated[:] = done
        t = math.radians(tilt_deg)
        self.data.projected_gravity_b[:] = torch.tensor([math.sin(t), 0.0, -math.cos(t)])
        self.feet.data.found[:] = torch.tensor([float(f) for f in feet])

    def tick(self):
        self.common_step_counter += 1
        self.episode_length_buf += 1


class _Scene(SimpleNamespace):
    def __getitem__(self, key):
        return self.robot

    @property
    def env_origins(self):
        return self.terrain.env_origins


@pytest.fixture
def env():
    e = FakeEnv()
    e.reset()
    return e


def clawback(e):
    return mdp_gap.gap_clawback(e, progress_weight=PROGRESS_W, success_weight=SUCCESS_W)


TERMS = [mdp_gap.gap_progress, mdp_gap.gap_success, clawback, mdp_gap.gap_alive]


def run(env, traj, terms=TERMS):
    """traj: list of set() kwargs; returns {term: [per-step value of world 0]}."""
    out = {t.__name__: [] for t in terms}
    for kw in traj:
        env.tick()
        env.set(**kw)
        for t in terms:
            out[t.__name__].append(float(t(env)[0]))
    return out


def units(out, name):
    """Episode sum x dt (as mjlab does), before the weight."""
    return DT * sum(out[name])


def task_units(out):
    """Weighted progress + success - clawback, in reward units (the alive term excluded)."""
    return (PROGRESS_W * units(out, "gap_progress") + SUCCESS_W * units(out, "gap_success")
            - units(out, "clawback"))  # fmt: skip


def spawn_x(env):
    return float(env.s["x_near"][0]) - D - TOE_X


def stand(env, n, x=None):
    return [dict(x=spawn_x(env) if x is None else x)] * n


def jump_across(env, n=10, past=0.12):
    """COM from the spawn to `past` beyond the far edge, airborne in the middle."""
    x0, x1 = spawn_x(env), float(env.s["x_far"][0]) + past
    return [dict(x=x0 + (x1 - x0) * (i + 1) / n, feet=(False, False) if 0 < i < n - 1 else
                 (True, True)) for i in range(n)]  # fmt: skip


def land(env, n, past=0.12):
    return [dict(x=float(env.s["x_far"][0]) + past)] * n


# --- reset / bookkeeping -------------------------------------------------------------------
def test_reset_reads_the_tile(env):
    s = env.s
    origin_x = float(env.terrain.env_origins[0, 0])
    assert float(s["x_near"][0]) == pytest.approx(origin_x + EDGE_X)
    assert float(s["w"][0]) == pytest.approx(WIDTHS[1])
    assert float(env.sim.data.qpos[0, 0]) == pytest.approx(origin_x + EDGE_X - D - TOE_X)
    assert float(s["d"][0]) == pytest.approx(D)
    cmd = mdp_gap.gap_command(env)
    assert cmd.shape == (2, 4)
    assert cmd[0].tolist() == pytest.approx([WIDTHS[1], D, 0.0, 0.0])


def test_command_before_first_reset_is_zero():
    e = FakeEnv()
    assert mdp_gap.gap_command(e).abs().sum() == 0.0


# --- rewards -------------------------------------------------------------------------------
def test_staying_on_takeoff_pays_only_alive(env):
    out = run(env, stand(env, 140))
    assert units(out, "gap_progress") == 0.0
    assert units(out, "gap_success") == 0.0 and units(out, "clawback") == 0.0
    assert units(out, "gap_alive") == pytest.approx(140 * DT)


def test_walking_to_the_edge_and_stopping_pays_only_alive(env):
    # toe right at the take-off edge: the COM (= trunk root here) is TOE_X behind it
    x_edge = float(env.s["x_near"][0]) - TOE_X
    walk = [dict(x=spawn_x(env) + (x_edge - spawn_x(env)) * (i + 1) / 10) for i in range(10)]
    out = run(env, stand(env, 6) + walk + stand(env, 60, x=x_edge))
    assert units(out, "gap_progress") == 0.0 and units(out, "gap_success") == 0.0


def test_jump_and_land_pays_progress_and_success_once(env):
    out = run(env, stand(env, 6) + jump_across(env) + land(env, 60))
    assert min(out["gap_progress"]) >= 0.0 and min(out["gap_success"]) >= 0.0
    # frontier capped at far edge + PROGRESS_PAST, referenced to the take-off edge
    expected = (WIDTHS[1] + mdp_gap.PROGRESS_PAST) / 0.05
    assert units(out, "gap_progress") == pytest.approx(expected, rel=1e-4)
    assert units(out, "gap_success") == pytest.approx(1.0)
    assert sum(v > 0 for v in out["gap_success"]) == 1
    assert units(out, "clawback") == 0.0


def test_success_bonus_pays_once(env):
    # land, hold, step back onto the edge of the gap and land again: still one bonus
    traj = stand(env, 6) + jump_across(env) + land(env, 40)
    traj += [dict(x=float(env.s["x_far"][0]) - 0.005)] * 3 + land(env, 40)
    out = run(env, traj)
    assert units(out, "gap_success") == pytest.approx(1.0)


def test_success_needs_the_hold(env):
    hold = int(round(mdp_gap.HOLD_S / DT))
    out = run(env, stand(env, 6) + jump_across(env) + land(env, hold - 3))
    assert units(out, "gap_success") == 0.0
    # the trunk drops below the standing floor once (a stumble): the hold restarts
    env.reset()
    traj = stand(env, 6) + jump_across(env) + land(env, hold - 3)
    low = mdp_gap.SUCCESS_MIN_TRUNK_Z - 0.005
    traj += [dict(x=float(env.s["x_far"][0]) + 0.12, z=low)] + land(env, hold - 3)
    assert units(run(env, traj), "gap_success") == 0.0


def test_foot_contact_flicker_does_not_break_the_hold(env):
    """Regression (abandoned_drange_v2): under the exploration noise the feet flicker in and out
    of contact; a hold that needed both feet in contact on 25 consecutive steps almost never
    finished (sampled warm start at level 0: 0/64), so success was never learned."""
    hold = int(round(mdp_gap.HOLD_S / DT))
    x = float(env.s["x_far"][0]) + 0.12
    flicker = [dict(x=x, feet=((True, False), (False, True), (False, False))[i % 3])
               for i in range(2 * hold)]  # fmt: skip
    out = run(env, stand(env, 6) + jump_across(env) + flicker)
    assert units(out, "gap_success") == pytest.approx(1.0)
    # airborne steps over the landing platform do not count towards the hold
    env.reset()
    hop = [dict(x=x, feet=(False, False))] * (2 * hold) + land(env, hold - 3)
    assert units(run(env, stand(env, 6) + jump_across(env) + hop), "gap_success") == 0.0


def test_cross_then_crouch_until_timeout_nets_no_more_than_refusing(env):
    """Regression (abandoned_drange_v2): the policy crossed the level-0 gaps, then knelt with the
    trunk at ~0.07 m (below the success floor) and kept the whole progress frontier at every
    timeout. Crouching past the edge must net no more than refusing on the take-off platform,
    and the charge must come on the crouch step, not at the (discounted) timeout."""
    x_far = float(env.s["x_far"][0])
    crouch = dict(x=x_far + 0.12, z=0.071, tilt_deg=21.0)
    pre = stand(env, 6) + jump_across(env) + land(env, 5)
    traj = pre + [crouch] * (env.max_episode_length - len(pre))
    out = run(env, traj)
    assert units(out, "gap_progress") > 0.0 and units(out, "gap_success") == 0.0
    assert task_units(out) <= 1e-4
    k = len(pre)  # first crouch step
    assert out["clawback"][k] > 0.0 and sum(out["clawback"][k + 1 :]) == 0.0
    assert DT * out["clawback"][k] == pytest.approx(PROGRESS_W * units(out, "gap_progress"))
    env.reset()
    refusal = run(env, stand(env, len(traj)))
    assert task_units(out) <= task_units(refusal) + 1e-4


def test_rocking_and_crouching_pay_only_the_progress_finally_held(env):
    x_far = float(env.s["x_far"][0])
    x0 = spawn_x(env)
    cycle = [dict(x=x_far + 0.05), dict(x=x_far + 0.05, z=0.06), dict(x=x0),
             dict(x=x_far + 0.03)]  # fmt: skip
    out = run(env, stand(env, 6) + cycle * 10)
    assert min(out["gap_progress"]) >= 0.0 and min(out["clawback"]) >= 0.0
    held = (WIDTHS[1] + 0.03) / 0.05  # the last pose: COM 3 cm past the far edge
    assert task_units(out) == pytest.approx(held, rel=1e-4)
    assert units(out, "gap_progress") > 5 * held  # it paid (and charged back) every cycle


def test_success_needs_both_feet_on_the_landing_platform(env):
    x_far = float(env.s["x_far"][0])
    one_foot = dict(x=x_far + 0.12, feet_x=(x_far + 0.05, x_far - 0.02))
    out = run(env, stand(env, 6) + jump_across(env) + [one_foot] * 60)
    assert units(out, "gap_success") == 0.0


def test_success_needs_upright(env):
    x_far = float(env.s["x_far"][0])
    out = run(env, stand(env, 6) + jump_across(env) + [dict(x=x_far + 0.12, tilt_deg=40.0)] * 60)
    assert units(out, "gap_success") == 0.0


def test_jump_then_fall_into_the_pit_nets_at_most_the_fall_penalty(env):
    mid = 0.5 * (float(env.s["x_near"][0]) + float(env.s["x_far"][0]))
    x0 = spawn_x(env)
    dive = [dict(x=x0 + (mid - x0) * (i + 1) / 6, feet=(False, False)) for i in range(6)]
    dive += [dict(x=mid, z=-0.05, feet=(False, False), done=True)]
    out = run(env, stand(env, 6) + dive)
    assert units(out, "gap_progress") > 0.0 and min(out["clawback"]) >= 0.0
    assert task_units(out) == pytest.approx(0.0, abs=1e-4)
    assert task_units(out) - FALL_UNITS <= -FALL_UNITS + 1e-4
    # and it is worse than refusing for the same time (alive keeps paying on the take-off)
    jumper = task_units(out) - FALL_UNITS + 0.5 * units(out, "gap_alive")
    env.reset()
    stayer = run(env, stand(env, len(dive) + 6))
    assert jumper < 0.5 * units(stayer, "gap_alive")


def test_land_succeed_then_fall_nets_at_most_the_fall_penalty(env):
    traj = stand(env, 6) + jump_across(env) + land(env, 30)
    traj += [dict(x=float(env.s["x_far"][0]) + 0.12, tilt_deg=60.0, done=True)]
    out = run(env, traj)
    assert units(out, "gap_success") == pytest.approx(1.0)
    assert task_units(out) == pytest.approx(0.0, abs=1e-4)


def test_tilted_progress_does_not_pay(env):
    x_far = float(env.s["x_far"][0])
    out = run(env, stand(env, 6) + [dict(x=x_far, tilt_deg=35.0, feet=(False, False))] * 5)
    assert units(out, "gap_progress") == 0.0


def test_late_jump_pays_no_progress(env):
    # the frontier closes 1 s (50 steps) before the 150-step timeout
    out = run(env, stand(env, 101) + jump_across(env) + land(env, 30))
    assert units(out, "gap_progress") == 0.0


def test_alive_is_zero_when_tilted_or_terminating(env):
    out = run(env, [dict(x=spawn_x(env), tilt_deg=40.0)] * 3
              + [dict(x=spawn_x(env), done=True)])  # fmt: skip
    assert sum(out["gap_alive"]) == 0.0


# --- terminations --------------------------------------------------------------------------
def test_pit_and_platform_terminations(env):
    mid = 0.5 * (float(env.s["x_near"][0]) + float(env.s["x_far"][0]))
    env.set(x=mid, z=0.0)
    assert (
        not mdp_gap.fell_in_pit(env).any()
        and not mdp_gap.trunk_too_low_on_platform(env, minimum_height=0.05).any()
    )  # over the gap, falling: neither yet
    env.set(x=mid, z=-mdp_gap.PIT_MARGIN - 0.001)
    assert mdp_gap.fell_in_pit(env).all()
    env.set(x=spawn_x(env), z=0.04)  # on the take-off platform, trunk too low
    assert mdp_gap.trunk_too_low_on_platform(env, minimum_height=0.05).all()
    assert not mdp_gap.fell_in_pit(env).any()


# --- curriculum ----------------------------------------------------------------------------
def _end_episode(env, success=False, fell=False):
    env.episode_length_buf[:] = 40
    env.s["success"][:] = success
    env.termination_manager.terminated[:] = fell


def test_curriculum_moves_on_outcomes():
    e = FakeEnv(n=3, row=1)
    e.reset()
    ids = torch.arange(3)
    e.episode_length_buf[:] = 0  # initial reset: nobody moves
    mdp_gap.gap_levels(e, ids, explore_prob=0.0)
    assert e.terrain.terrain_levels.tolist() == [1, 1, 1]
    e.episode_length_buf[:] = 40
    e.s["success"][:] = torch.tensor([True, False, False])
    e.termination_manager.terminated[:] = torch.tensor([False, True, False])
    mdp_gap.gap_levels(e, ids, explore_prob=0.0)
    assert e.terrain.terrain_levels.tolist() == [2, 0, 1]  # success up, fall down, refusal stays
    assert e.s["level"].tolist() == [2, 0, 1]
    mdp_gap.reset_gap_state(e, ids, d_grid=(D,))
    assert e.s["w"].tolist() == pytest.approx([WIDTHS[2], WIDTHS[0], WIDTHS[1]])


def test_explore_episodes_are_harder_and_move_no_level():
    torch.manual_seed(0)
    e = FakeEnv(n=64, row=1)
    e.reset()
    ids = torch.arange(64)
    _end_episode(e)
    mdp_gap.gap_levels(e, ids, explore_prob=1.0)
    assert (e.terrain.terrain_levels > 1).all() and (e.s["level"] == 1).all()
    origins = e.terrain.terrain_origins[e.terrain.terrain_levels, 0]
    assert torch.equal(e.terrain.env_origins, origins)
    # an explore episode that falls does not drag the level down
    _end_episode(e, fell=True)
    mdp_gap.gap_levels(e, ids, explore_prob=0.0)
    assert (e.s["level"] == 1).all() and (e.terrain.terrain_levels == 1).all()


def test_top_level_never_explores():
    e = FakeEnv(n=4, row=len(WIDTHS) - 1)
    e.reset()
    _end_episode(e)
    mdp_gap.gap_levels(e, torch.arange(4), explore_prob=1.0)
    assert not e.s["explore"].any()
