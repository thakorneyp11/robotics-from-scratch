"""The one-foot terms (mdp_onefoot.py) on scripted trajectories (a fake env: no physics, CPU),
and the mirror that keeps the symmetry loss valid for the foot-choice command."""

from types import SimpleNamespace

import pytest
import torch
from rfs_duck_tasks.tasks import mdp
from rfs_duck_tasks.tasks import mdp_onefoot as of
from rfs_duck_tasks.tasks.onefoot_env_cfg import BONUS_W, COM_W, HOLD_W, WRONG_W
from test_mdp import DT, STAND_Z, FakeEnv, hop

FALL_W = -100.0
FOOT_Y = 0.043  # fake feet at y = +/-FOOT_Y (left / right); the COM at (0, 0) unless set
LIFT = 0.01  # a lifted foot's site height


class OneFootEnv(FakeEnv):
    """FakeEnv + the foot-choice command, per-foot sensors and the two foot sites."""

    def __init__(self, n=2, support=of.LEFT, max_len=200):
        super().__init__(n)
        self.max_episode_length = max_len
        self.left = SimpleNamespace(data=SimpleNamespace(found=torch.ones(n, 1)))
        self.right = SimpleNamespace(data=SimpleNamespace(found=torch.ones(n, 1)))
        self.scene.sensors[of.LEFT_FOOT_SENSOR] = self.left
        self.scene.sensors[of.RIGHT_FOOT_SENSOR] = self.right
        self.data.site_pos_w = torch.zeros(n, 2, 3)
        self.data.site_pos_w[:, 0, 1], self.data.site_pos_w[:, 1, 1] = FOOT_Y, -FOOT_Y
        self.scene.robot.find_sites = lambda name: ([of.FOOT_SITES.index(name)], [name])
        self.cmd = torch.zeros(n, 3)
        self.cmd[:, of.FOOT_SLOT] = support
        self.command_manager = SimpleNamespace(get_command=lambda name: self.cmd)

    def reset(self, **kw):
        super().reset(**kw)
        of.reset_onefoot_state(self, torch.arange(self.num_envs))

    def set(self, z=STAND_Z, feet=(True, True), foot_z=None, com_y=0.0, **kw):
        super().set(z=z, feet=feet, **kw)
        self.left.data.found[:] = float(feet[0])
        self.right.data.found[:] = float(feet[1])
        if foot_z is None:
            foot_z = tuple(0.0 if f else LIFT for f in feet)
        self.data.site_pos_w[:, 0, 2], self.data.site_pos_w[:, 1, 2] = foot_z
        self.data.data.subtree_com[:, 0, 1] = com_y


def stand_terms(close_s=0.5):
    def onefoot_hold(e):
        return of.onefoot_hold(e, mode="stand", close_s=close_s)

    def com_over_support(e):
        return of.com_over_support_foot(e, std=0.03, mode="stand", close_s=close_s)

    def wrong_foot(e):
        return of.onefoot_wrong_foot(e, mode="stand")

    def clawback(e):
        return of.onefoot_clawback(e, {"onefoot_hold": HOLD_W, "com_over_support": COM_W})

    def fall(e):
        return e.termination_manager.terminated.float()

    return [onefoot_hold, com_over_support, wrong_foot, clawback, fall]


def land_terms():
    kw = {"window_s": 2.0, "full_height": 0.02}

    def jump_height_air(e):
        return mdp.jump_height_air(e, close_s=2.0)

    def jump_height_ground(e):
        return mdp.jump_height_ground(e)

    def jump_clawback(e):
        return mdp.jump_clawback(e, air_weight=10.0, ground_weight=2.0)

    def onefoot_hold(e):
        return of.onefoot_hold(e, mode="land", **kw)

    def com_over_support(e):
        return of.com_over_support_foot(e, std=0.03, mode="land", **kw)

    def onefoot_landing_bonus(e):
        return of.onefoot_landing_bonus(e, confirm_s=1.0, **kw)

    def wrong_foot(e):
        return of.onefoot_wrong_foot(e, mode="land")

    def clawback(e):
        return of.onefoot_clawback(e, {"onefoot_hold": HOLD_W, "com_over_support": COM_W,
                                       "onefoot_landing_bonus": BONUS_W})  # fmt: skip

    def fall(e):
        return e.termination_manager.terminated.float()

    return [jump_height_air, jump_height_ground, jump_clawback, onefoot_hold, com_over_support,
            onefoot_landing_bonus, wrong_foot, clawback, fall]  # fmt: skip


WEIGHTS = {"onefoot_hold": HOLD_W, "com_over_support": COM_W, "onefoot_landing_bonus": BONUS_W,
           "wrong_foot": WRONG_W, "clawback": -1.0, "fall": FALL_W, "jump_height_air": 10.0,
           "jump_height_ground": 2.0, "jump_clawback": -1.0}  # fmt: skip


def run(env, traj, terms):
    """traj: list of set() kwargs; returns {term: [per-step value of world 0]}."""
    out = {t.__name__: [] for t in terms}
    for kw in traj:
        env.tick()
        env.set(**kw)
        for t in terms:
            out[t.__name__].append(float(t(env)[0]))
    return out


def total(out, names=None):
    """Weighted episode sum (x dt, as mjlab does) of the given terms (default: all)."""
    names = names or list(out)
    return DT * sum(WEIGHTS[n] * sum(out[n]) for n in names)


def ep_sum(out, name):
    return DT * sum(out[name])


TASK_A = ["onefoot_hold", "com_over_support", "clawback"]
TASK_B = ["jump_height_air", "jump_height_ground", "jump_clawback", "onefoot_hold",
          "com_over_support", "onefoot_landing_bonus", "clawback"]  # fmt: skip

LEFT_UP = dict(feet=(True, False), com_y=FOOT_Y)  # support (left) down, right lifted, COM over
RIGHT_UP_WRONG = dict(feet=(False, True), com_y=-FOOT_Y)  # on the right foot alone


def both(n):
    return [dict()] * n


@pytest.fixture
def env():
    e = OneFootEnv()
    e.reset()
    return e


# --- stage A -------------------------------------------------------------------------------
def test_standing_on_both_feet_pays_no_hold(env):
    out = run(env, both(190), stand_terms())
    assert sum(out["onefoot_hold"]) == 0.0 and sum(out["wrong_foot"]) == 0.0
    # centred COM, feet 2 x 4.3 cm apart: shaping baseline <= 0.13 of its weight per second
    assert max(out["com_over_support"]) <= 0.13


def test_hold_pays_one_per_step_on_the_support_foot(env):
    out = run(env, both(5) + [LEFT_UP] * 50, stand_terms())
    assert ep_sum(out, "onefoot_hold") == pytest.approx(50 * DT)
    assert min(out["onefoot_hold"]) >= 0.0 and sum(out["wrong_foot"]) == 0.0
    assert min(out["com_over_support"][5:]) == pytest.approx(1.0)


def test_wrong_foot_pays_nothing_and_costs(env):
    out = run(env, both(5) + [RIGHT_UP_WRONG] * 50, stand_terms())
    assert sum(out["onefoot_hold"]) == 0.0 and sum(out["com_over_support"][5:]) == 0.0
    assert ep_sum(out, "wrong_foot") == pytest.approx(50 * DT)
    assert total(out) < 0.0


def test_alternating_feet_nets_nothing(env):
    """A left-right stepping gait (what the VelStand warm start does under c = +/-1: one foot
    down on ~95 % of steps, measured) earns no hold net of the wrong-foot cost; only the COM
    shaping of its support-foot half is left, far below a real hold."""
    gait = ([LEFT_UP] * 10 + [RIGHT_UP_WRONG] * 10) * 8
    out = run(env, both(5) + gait, stand_terms())
    assert ep_sum(out, "onefoot_hold") > 0.0 and ep_sum(out, "wrong_foot") > 0.0
    assert total(out, ["onefoot_hold", "wrong_foot"]) == pytest.approx(0.0, abs=1e-6)
    other = OneFootEnv()
    other.reset()
    hold = run(other, both(5) + [LEFT_UP] * len(gait), stand_terms())
    # 80 support-foot steps + one armed two-foot step of COM shaping at most
    assert total(out) <= COM_W * 81 * DT < 0.25 * total(hold)


@pytest.mark.parametrize(
    "bad",
    [dict(feet=(True, False), foot_z=(0.0, 0.002)),  # lifted foot clear by only 2 mm
     dict(feet=(True, True), foot_z=(0.0, 0.01)),  # the lifted foot still touches
     dict(feet=(True, False), tilt_deg=35.0),  # tilted past 30 deg
     dict(feet=(True, False), z=0.08),  # trunk below HOLD_MIN_Z (kneeling / sitting)
     dict(feet=(False, False), airborne=True)],  # hopping: nothing down
    ids=["clearance", "touching", "tilted", "low", "airborne"],
)  # fmt: skip
def test_hold_needs_every_condition(env, bad):
    out = run(env, both(5) + [bad] * 20, stand_terms())
    assert sum(out["onefoot_hold"]) == 0.0


def test_hold_before_arming_and_after_closing_pays_nothing(env):
    out = run(env, [LEFT_UP] * 199, stand_terms(close_s=0.5))
    hold = out["onefoot_hold"]
    # steps 1..4 before ARM_STEPS; the window closes 25 steps (0.5 s) before step 200
    assert sum(hold[: mdp.ARM_STEPS - 1]) == 0.0 and sum(hold[175:]) == 0.0
    assert ep_sum(out, "onefoot_hold") == pytest.approx((175 - mdp.ARM_STEPS + 1) * DT)


def test_hold_then_fall_nets_the_fall_penalty(env):
    out = run(env, both(5) + [LEFT_UP] * 100 + [dict(z=0.04, tilt_deg=80.0, done=True)],
              stand_terms())  # fmt: skip
    assert ep_sum(out, "onefoot_hold") > 1.0 and min(out["clawback"]) >= 0.0
    assert total(out, TASK_A) == pytest.approx(0.0, abs=1e-4)
    assert total(out) <= FALL_W * DT + 1e-4


def test_hold_to_the_timeout_keeps_its_pay(env):
    out = run(env, both(5) + [LEFT_UP] * 100 + both(20), stand_terms())
    assert sum(out["clawback"]) == 0.0
    assert total(out, TASK_A) > HOLD_W * 1.9  # 100 steps = 2 s of hold


def test_right_support_mirrors_left_support():
    """Mirror of (left support, c = +1) is (right support, c = -1): the same pay."""
    a, b = OneFootEnv(support=of.LEFT), OneFootEnv(support=of.RIGHT)
    a.reset(), b.reset()
    traj = both(5) + [LEFT_UP] * 30 + [RIGHT_UP_WRONG] * 10 + both(5)
    mirrored = [dict(feet=kw.get("feet", (True, True))[::-1], com_y=-kw.get("com_y", 0.0))
                for kw in traj]  # fmt: skip
    oa, ob = run(a, traj, stand_terms()), run(b, mirrored, stand_terms())
    for name in oa:
        assert oa[name] == pytest.approx(ob[name]), name
    assert sum(ob["onefoot_hold"]) > 0.0 and sum(ob["wrong_foot"]) > 0.0


def test_reset_clears_the_state(env):
    run(env, both(5) + [LEFT_UP] * 20, stand_terms())
    s = of.onefoot_state(env)
    assert float(s["paid"]["onefoot_hold"][0]) > 0.0 and int(s["hold_steps"][0]) == 20
    env.reset()
    assert float(s["paid"]["onefoot_hold"].abs().sum()) == 0.0
    assert int(s["hold_steps"].sum()) == 0 and not bool(s["bonus_paid"].any())


# --- stage B -------------------------------------------------------------------------------
@pytest.fixture
def benv():
    e = OneFootEnv(max_len=200)
    e.reset()
    return e


def settle(n=6):
    return both(n)


def land_on_support(n):
    return [LEFT_UP] * n


def test_jump_then_one_foot_landing_pays_the_bonus_once(benv):
    out = run(benv, settle() + hop(STAND_Z + 0.03) + land_on_support(80), land_terms())
    assert ep_sum(out, "onefoot_landing_bonus") == pytest.approx(1.0)  # once, full scale
    assert sum(1 for v in out["onefoot_landing_bonus"] if v > 0) == 1
    # the bonus lands on the 50th consecutive hold step (1 s)
    first = len(settle()) + 10
    assert out["onefoot_landing_bonus"].index(max(out["onefoot_landing_bonus"])) == first + 49
    assert ep_sum(out, "onefoot_hold") == pytest.approx(80 * DT)
    assert sum(out["clawback"]) == 0.0 and sum(out["jump_clawback"]) == 0.0


def test_two_foot_landing_then_lift_gets_no_bonus(benv):
    out = run(benv, settle() + hop(STAND_Z + 0.03) + both(5) + land_on_support(80),
              land_terms())  # fmt: skip
    assert sum(out["onefoot_landing_bonus"]) == 0.0
    assert ep_sum(out, "onefoot_hold") > 0.0  # the dense hold shaping still pays


def test_wrong_foot_landing_pays_nothing(benv):
    out = run(benv, settle() + hop(STAND_Z + 0.03) + [RIGHT_UP_WRONG] * 80, land_terms())
    for name in ("onefoot_hold", "com_over_support", "onefoot_landing_bonus"):
        assert sum(out[name]) == 0.0, name
    assert ep_sum(out, "wrong_foot") == pytest.approx(80 * DT)


def test_stage_b_pays_no_one_foot_without_a_jump(benv):
    out = run(benv, settle() + land_on_support(150), land_terms())
    for name in ("onefoot_hold", "com_over_support", "onefoot_landing_bonus", "jump_height_air"):
        assert sum(out[name]) == 0.0, name


def test_take_off_on_one_foot_is_not_taxed(benv):
    # the lifted foot leaves first on the take-off (wrong foot alone) before the apex
    traj = settle() + [RIGHT_UP_WRONG] * 3 + hop(STAND_Z + 0.03) + land_on_support(10)
    assert sum(run(benv, traj, land_terms())["wrong_foot"]) == 0.0


def test_tiny_hop_buys_little_one_foot_pay(benv):
    out = run(benv, settle() + hop(STAND_Z + 0.002) + land_on_support(80), land_terms())
    assert max(out["onefoot_hold"]) <= 0.1 + 1e-6  # 2 mm / 20 mm full height
    assert ep_sum(out, "onefoot_landing_bonus") <= 0.1 + 1e-6


def test_one_foot_window_closes(benv):
    out = run(benv, settle() + hop(STAND_Z + 0.03) + both(5) + land_on_support(150),
              land_terms())  # fmt: skip
    since_apex = out["onefoot_hold"][len(settle()) + 5 :]
    assert since_apex[95] > 0.0 and sum(since_apex[101:]) == 0.0  # 2 s window = 100 steps


def test_jump_land_one_foot_then_fall_nets_the_fall_penalty(benv):
    traj = (settle() + hop(STAND_Z + 0.03) + land_on_support(60)
            + [dict(z=0.04, tilt_deg=80.0, done=True)])  # fmt: skip
    out = run(benv, traj, land_terms())
    assert ep_sum(out, "onefoot_landing_bonus") > 0.0 and ep_sum(out, "jump_height_air") > 0.0
    assert total(out, TASK_B) == pytest.approx(0.0, abs=1e-4)
    assert total(out) <= FALL_W * DT + 1e-4


def test_stage_b_trick_and_stand_keeps_its_pay(benv):
    out = run(benv, settle() + hop(STAND_Z + 0.03) + land_on_support(60) + both(20),
              land_terms())  # fmt: skip
    assert total(out, TASK_B) == pytest.approx(
        10 * 0.03 / 0.05 + 2 * 0.02 / 0.05 + BONUS_W + HOLD_W * 60 * DT
        + COM_W * 60 * DT, rel=0.05)  # fmt: skip


def test_gate_rejects_unknown_mode(env):
    with pytest.raises(ValueError):
        of.onefoot_hold(env, mode="hop")


# --- the mirror (microduck_rl's symmetry augmentation) -------------------------------------
def test_vendor_mirror_maps_left_support_onto_right_support():
    from mjlab_microduck.tasks.symmetry import _JOINT_PERM, microduck_vel_symmetry
    from tensordict import TensorDict

    actor = torch.randn(3, 61)
    actor[:, 48:51] = torch.tensor([0.0, of.LEFT, 0.0])
    obs = TensorDict({"actor": actor, "critic": torch.randn(3, 76)}, batch_size=[3])
    act = torch.randn(3, 14)
    aug, aug_act = microduck_vel_symmetry(None, obs, act)
    mirrored = aug["actor"][3:]
    assert of.FOOT_OBS_INDEX == 49
    assert torch.equal(mirrored[:, of.FOOT_OBS_INDEX], torch.full((3,), of.RIGHT))
    assert torch.equal(mirrored[:, 48], actor[:, 48])
    assert torch.equal(mirrored[:, 50], -actor[:, 50])
    # left leg (0-4) <-> right leg (9-13): mirrored action's left block is the right block
    assert _JOINT_PERM[:5] == [9, 10, 11, 12, 13] and _JOINT_PERM[9:] == [0, 1, 2, 3, 4]
    assert torch.allclose(aug_act[3:, :5].abs(), act[:, 9:].abs())
    assert torch.allclose(aug_act[3:, 9:].abs(), act[:, :5].abs())
    # mirror twice = identity
    twice, _ = microduck_vel_symmetry(None, TensorDict({"actor": mirrored, "critic": obs["critic"]},
                                                       batch_size=[3]), None)  # fmt: skip
    assert torch.allclose(twice["actor"][3:], actor)
