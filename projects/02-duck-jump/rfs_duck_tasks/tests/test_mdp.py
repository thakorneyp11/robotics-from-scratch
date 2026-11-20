"""The jump reward terms on scripted trajectories (a fake env: no physics, CPU)."""

import math
from types import SimpleNamespace

import pytest
import torch
from rfs_duck_tasks.tasks import mdp

DT = 0.02
STAND_Z = 0.115


class FakeEnv:
    """Two worlds. set(z, vz, airborne, feet) then tick() = one control step."""

    def __init__(self, n=2):
        self.num_envs, self.device, self.step_dt = n, "cpu", DT
        self.common_step_counter = 0
        self.episode_length_buf = torch.zeros(n, dtype=torch.long)
        self.data = SimpleNamespace(
            root_link_pos_w=torch.zeros(n, 3),
            root_link_lin_vel_w=torch.zeros(n, 3),
            projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]] * n),
        )
        self.ground = SimpleNamespace(data=SimpleNamespace(found=torch.ones(n, 1)))
        self.feet = SimpleNamespace(data=SimpleNamespace(found=torch.ones(n, 2)))
        sensors = {mdp.ROBOT_GROUND_SENSOR: self.ground, mdp.FEET_SENSOR: self.feet}
        robot = SimpleNamespace(data=self.data)
        self.scene = _Scene(sensors=sensors, env_origins=torch.zeros(n, 3), robot=robot)
        self.sim = SimpleNamespace(data=SimpleNamespace(qpos=torch.zeros(n, 21),
                                                        qvel=torch.zeros(n, 20)))  # fmt: skip

    def reset(self, z=STAND_Z, midair_prob=0.0):
        self.episode_length_buf[:] = 0
        mdp.reset_jump_state(self, torch.arange(self.num_envs), stand_z=STAND_Z,
                             standing_z_range=(z, z), tilt_max=0.0,
                             midair_prob=midair_prob)  # fmt: skip
        self.data.root_link_pos_w[:, 2] = self.sim.data.qpos[:, 2]
        self.data.root_link_lin_vel_w[:, 2] = self.sim.data.qvel[:, 2]

    def set(self, z, vz=0.0, airborne=False, feet=(True, True), tilt_deg=0.0):
        self.data.root_link_pos_w[:, 2] = z
        self.data.root_link_lin_vel_w[:, 2] = vz
        t = math.radians(tilt_deg)
        self.data.projected_gravity_b[:] = torch.tensor([math.sin(t), 0.0, -math.cos(t)])
        self.ground.data.found[:] = 0.0 if airborne else 1.0
        self.feet.data.found[:] = torch.tensor([float(f) for f in feet])

    def tick(self):
        self.common_step_counter += 1
        self.episode_length_buf += 1


class _Scene(SimpleNamespace):
    def __getitem__(self, key):
        return self.robot


@pytest.fixture
def env():
    e = FakeEnv()
    e.reset()
    return e


def run(env, traj, terms):
    """traj: list of set() kwargs; returns {term: [per-step value of world 0]}."""
    out = {t.__name__: [] for t in terms}
    for kw in traj:
        env.tick()
        env.set(**kw)
        for t in terms:
            out[t.__name__].append(float(t(env)[0]))
    return out


def settle(n=6):
    return [dict(z=STAND_Z)] * n


def hop(apex, n_up=5, n_down=5):
    up = [dict(z=STAND_Z + (apex - STAND_Z) * (i + 1) / n_up, vz=0.5, airborne=True,
               feet=(False, False)) for i in range(n_up)]  # fmt: skip
    down = [dict(z=apex - (apex - STAND_Z) * (i + 1) / n_down, vz=-0.5, airborne=True,
                 feet=(False, False)) for i in range(n_down)]  # fmt: skip
    return up + down


def test_frontier_pays_a_record_once(env):
    traj = settle() + hop(STAND_Z + 0.03) + settle(10) + hop(STAND_Z + 0.03) + settle(5)
    out = run(env, traj, [mdp.jump_height_air])["jump_height_air"]
    assert min(out) >= 0.0
    # episode sum (x dt, as mjlab does) = height gained / height_scale; the 2nd hop pays 0
    total = sum(out) * DT
    assert total == pytest.approx(0.03 / 0.05, rel=0.05)
    first = len(settle()) + 10
    assert sum(out[first:]) == 0.0


def test_frontier_needs_flight(env):
    # trunk rises 3 cm but the robot never leaves the ground: no air frontier, a capped
    # ground frontier
    traj = settle() + [dict(z=STAND_Z + 0.03)] * 5
    out = run(env, traj, [mdp.jump_height_air, mdp.jump_height_ground])
    assert sum(out["jump_height_air"]) == 0.0
    assert sum(out["jump_height_ground"]) * DT == pytest.approx(0.02 / 0.05, rel=0.05)


def test_frontier_ignores_tilted_flight(env):
    traj = settle() + [dict(z=STAND_Z + 0.03, vz=0.5, airborne=True, feet=(False, False),
                            tilt_deg=60.0)] * 5  # fmt: skip
    assert sum(run(env, traj, [mdp.jump_height_air])["jump_height_air"]) == 0.0


def test_spawn_height_does_not_pay(env):
    env.reset(z=STAND_Z + 0.008)
    traj = [dict(z=STAND_Z + 0.008, airborne=True, feet=(False, False))] * 3 + settle(5)
    out = run(env, traj, [mdp.jump_height_air, mdp.jump_height_ground])
    assert sum(out["jump_height_air"]) == 0.0 and sum(out["jump_height_ground"]) == 0.0


def test_landing_only_after_apex(env):
    def jump_landing(e):
        return mdp.jump_landing(e, target_height=STAND_Z)

    terms = [jump_landing, mdp.jump_upright_after_apex]
    before = run(env, settle(20), terms)
    assert sum(before["jump_landing"]) == 0.0 and sum(before["jump_upright_after_apex"]) == 0.0
    after = run(env, hop(STAND_Z + 0.03) + settle(10), terms)
    assert sum(after["jump_landing"]) > 0.0 and min(after["jump_landing"]) >= 0.0
    assert sum(after["jump_upright_after_apex"]) > 0.0
    # in the air (no foot down) nothing pays, even after the apex
    assert after["jump_landing"][7] == 0.0


def test_landing_window_closes(env):
    s = mdp.jump_state(env)
    run(env, settle() + hop(STAND_Z + 0.03), [mdp.jump_upright_after_apex])
    assert bool(s["apex"][0])
    late = run(env, settle(60), [mdp.jump_upright_after_apex])["jump_upright_after_apex"]
    assert late[0] > 0.0 and late[-1] == 0.0  # 1 s window = 50 steps


def test_tiny_hop_buys_little_landing(env):
    run(env, settle() + hop(STAND_Z + 0.002), [mdp.jump_upright_after_apex])
    small = run(env, settle(5), [mdp.jump_upright_after_apex])["jump_upright_after_apex"]
    assert max(small) <= 0.1 + 1e-6  # 2 mm / 20 mm full height


def test_landing_penalty_is_nonpositive_and_gated(env):
    traj = settle() + hop(STAND_Z + 0.03) + [dict(z=STAND_Z, vz=0.0)] * 5
    out = run(env, traj, [mdp.landing_vertical_accel_penalty])["landing_vertical_accel_penalty"]
    assert max(out) <= 0.0
    flight = slice(len(settle()), len(settle()) + 10)
    assert sum(out[flight]) == 0.0  # take-off and free fall are not taxed
    assert min(out) < 0.0  # the touchdown is


def test_midair_spawn_momentum_does_not_pay(env):
    env.reset(midair_prob=1.0)
    s = mdp.jump_state(env)
    z, vz = env.data.root_link_pos_w[0, 2].item(), env.data.root_link_lin_vel_w[0, 2].item()
    assert z >= STAND_Z and float(s["zmax_air"][0]) >= z
    ballistic = z + max(vz, 0.0) ** 2 / (2 * mdp.GRAVITY)
    traj = [dict(z=ballistic, vz=0.0, airborne=True, feet=(False, False))] * 3
    assert sum(run(env, traj, [mdp.jump_height_air])["jump_height_air"]) == pytest.approx(0.0)
