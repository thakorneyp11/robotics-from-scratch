"""Part 4 step 0: landing_roll.score (the gate, on synthetic arrays: no sim) and chain.py's
post-leap phases (one E3 trial in the CPU sim; skipped without the gitignored E3 ONNX).

03's code is the `experiments` package in its folder: the folder is appended to sys.path here.
"""

import sys
from pathlib import Path

import common  # noqa: F401  (headless GL setup; import before mujoco)

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.append(str(HERE))

pytest.importorskip("ducks.microduck", reason="rfs-01-duck-brain is not installed")
pytest.importorskip("bam", reason="BAM (better-actuator-models) is not installed")
from experiments.core import chain  # noqa: E402
from experiments.landing import landing_roll as LRL  # noqa: E402

DT = LRL.SIM_DT
STAND_Z = 0.1157


def rot(axis: int, angle: np.ndarray) -> np.ndarray:
    """(n, 3, 3) rotations about world axis 0 (x) / 1 (y) by angle (rad)."""
    c, s = np.cos(angle), np.sin(angle)
    R = np.zeros((len(angle), 3, 3))
    i, j = [(1, 2), (2, 0)][axis]
    R[:, axis, axis] = 1.0
    R[:, i, i], R[:, i, j], R[:, j, i], R[:, j, j] = c, -s, s, c
    return R


def arrays(R: np.ndarray, sup: bool | np.ndarray = True, z: float = STAND_Z) -> dict:
    """extract()-shaped arrays for a trunk following R, angular velocity from R as extract()
    computes it."""
    n = len(R)
    rel = R[1:] @ np.transpose(R[:-1], (0, 2, 1))
    v = 0.5 * np.stack([rel[:, 2, 1] - rel[:, 1, 2], rel[:, 0, 2] - rel[:, 2, 0],
                        rel[:, 1, 0] - rel[:, 0, 1]], -1)  # fmt: skip
    s = np.linalg.norm(v, axis=1)
    th = np.arctan2(s, (np.trace(rel, axis1=1, axis2=2) - 1) / 2)
    w = np.zeros((n, 3))
    w[:-1] = v * np.where(s > 1e-12, th / np.maximum(s, 1e-12), 1.0)[:, None] / DT
    base = np.zeros((n, 3))
    base[:, 2] = z
    return dict(R=R, w=w, wb=np.einsum("nji,nj->ni", R, w), base=base,
                sup=np.broadcast_to(np.asarray(sup), (n,)).copy(),
                jaw_top=np.zeros(n, bool), jaw_any=np.zeros(n, bool),
                head_z=np.zeros(n))  # fmt: skip


def full_turn(n_roll: int = 400, n_hold: int = 400) -> np.ndarray:
    return np.r_[np.linspace(0, 2 * np.pi, n_roll), np.full(n_hold, 2 * np.pi)]


def test_supported_forward_roll_reads_360():
    s = LRL.score(arrays(rot(1, full_turn())), 0, 0, STAND_Z)
    assert s["rot"] == pytest.approx(360.0, abs=0.5)
    assert s["rot_pollen"] == pytest.approx(360.0, abs=0.5)  # pure pitch: flat, body y = world y
    assert s["roll"] and s["upright"] and s["up_start_s"] == pytest.approx(380 * DT, abs=0.1)


def test_airborne_rotation_is_not_counted():
    s = LRL.score(arrays(rot(1, full_turn()), sup=False), 0, 0, STAND_Z)
    assert s["rot"] == pytest.approx(0.0, abs=1e-9)
    assert s["rot_ungated"] == pytest.approx(360.0, abs=0.5)
    assert not s["roll"] and s["upright_no_roll"]


def test_sideways_roll_is_not_forward_rotation():
    s = LRL.score(arrays(rot(0, full_turn())), 0, 0, STAND_Z)
    assert abs(s["rot"]) < 1e-6 and not s["roll"]


def test_backward_roll_reads_0_and_the_sign_is_nose_down():
    s = LRL.score(arrays(rot(1, -full_turn())), 0, 0, STAND_Z)
    assert s["rot"] == pytest.approx(0.0, abs=1e-9)
    R = rot(1, np.array([0.3]))  # +y: the up axis tilts to +x (forward lean) = +pitch
    assert LRL.signed(R)["pitch"][0] == pytest.approx(np.degrees(0.3))


def test_upright_needs_height_and_a_full_second():
    low = LRL.score(arrays(rot(1, full_turn()), z=0.8 * STAND_Z), 0, 0, STAND_Z)
    assert low["roll"] and not low["upright"]
    short = LRL.score(arrays(rot(1, full_turn(n_hold=150))), 0, 0, STAND_Z)
    assert short["roll"] and not short["upright"]


def test_walkon_measured_after_the_upright_hold():
    a = arrays(rot(1, full_turn(n_hold=1200)))
    a["base"][1000:, 0] = np.linspace(0, 0.35, 600)
    s = LRL.score(a, 0, 0, STAND_Z, walk=(999, 1599))
    assert s["walkon"] and s["recovered"] is False  # no head contact in the synthetic roll
    a["jaw_top"][100] = True
    assert LRL.score(a, 0, 0, STAND_Z, walk=(999, 1599))["recovered"]


def test_pollen_axis_counts_the_roll_in_the_ducks_own_frame_and_needs_the_head_latch():
    """Step 1a's gate (axis "pollen"): a forward roll about the duck's own y axis while it
    faces +y (heading 90 deg) is 0 deg about world y but 360 in its own frame; the head
    criterion is Pollen's latch (jaw contact, head-top axis down, accumulator in 20-170 deg)."""
    th = full_turn(n_hold=1200)
    rz = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # heading +90 deg
    a = arrays(rz @ rot(1, th))
    a["base"][1000:, 0] = np.linspace(0, 0.35, 600)
    a["jaw_top"][100] = True  # the world gate's head criterion only
    walk = (999, 1599)
    world = LRL.score(a, 0, 0, STAND_Z, walk)
    assert world["rot"] == pytest.approx(0.0, abs=1e-6) and not world["recovered"]
    assert "axis" not in world  # the default adds no key (step 0's rows unchanged)
    own = LRL.score(a, 0, 0, STAND_Z, walk, axis="pollen")
    assert own["rot_pollen"] == pytest.approx(360.0, abs=0.5)
    assert own["roll"] and own["upright"] and own["walkon"]
    assert own["head_top_world"] and not own["head_top"] and not own["recovered"]  # no latch
    a["jaw_any"][100], a["head_z"][100] = True, -0.5  # at ~90 deg into the roll: latched
    own = LRL.score(a, 0, 0, STAND_Z, walk, axis="pollen")
    assert own["latch_pollen"] and own["head_top"] and own["recovered"]
    assert own["axis"] == "pollen"
    with pytest.raises(ValueError):
        LRL.score(a, 0, 0, STAND_Z, walk, axis="body")


# --- chain.py post-leap phases (CPU sim) -----------------------------------------------------
E3 = HERE / "data/training/leapspot2_1a75/iter_1500.onnx"
SPRINT = HERE / "data/training/sprint_any_1a75/iter_1499.onnx"
needs_e3 = pytest.mark.skipif(
    not (E3.exists() and SPRINT.exists() and chain.ROULADE_ONNX.exists()),
    reason="E3 leap / sprint ONNX or roulade.onnx missing (gitignored data)",
)


def e3_trial(**kw) -> chain.Trial:
    """The probe's E3 seed 318, R 1.2 m (recovered with the roulade at touch + 0.1 s, W 3 s)."""
    return chain.Trial(0.25, 1.2, str(SPRINT), leap=str(E3), max_current=1.75, seed=318,
                       record=True, full=True, **kw)  # fmt: skip


def test_post_is_off_by_default():
    t = chain.Trial(0.25, 1.2, "x")
    assert t.post is None
    with pytest.raises(TypeError):  # keyword-only
        chain.Trial(0.25, 1.2, "x", None, "stand", 1.0, 0, True, True, 0.1, False, False, False,
                    "", None, False, "distance", None, 0.0, 1.0, None, "roulade")  # fmt: skip


@needs_e3
def test_roulade_phase_hand_off():
    base = chain.run(e3_trial())
    # the first control step that observes the first far touch, + 0.1 s (landing_roll's
    # "touch+0.1" trigger)
    k_land = next(s["k"] for s in base["steps"] if s["phase"] == "leap" and s["landing"]) + 6
    w = 3.0
    out = chain.run(e3_trial(post="roulade", post_trigger="step", post_k=k_land, post_w=w))
    s, steps = out["summary"], out["steps"]
    assert s["post_fired"] and s["post_k0"] == k_land and not s["fell_in_pit"]
    # everything before the swap is the leap-only trial, bit for bit
    n = 4 * k_land
    assert np.array_equal(out["qpos"][:n], base["qpos"][:n])
    phases = [st["phase"] for st in steps[k_land:]]
    n_post, n_stand = round(w / 0.02), round(1.0 / 0.02)
    assert phases[:n_post] == ["post"] * n_post
    assert phases[n_post : n_post + n_stand] == ["stand"] * n_stand
    walk = [st for st in steps if st["phase"] == "walkon"]
    assert len(walk) == round(3.0 / 0.02) and steps[-1]["phase"] == "walkon"
    for st in steps[k_land:]:
        c = st["command"]
        want = np.zeros(13)
        if st["phase"] == "walkon":
            want[0] = np.float32(0.3)  # the command is float32
        assert np.array_equal(c, want), (st["k"], st["phase"])
    # the roulade's first observation carries the leap's last action
    last = steps[k_land - 1]["action"]
    assert np.allclose(steps[k_land]["obs"][chain.FF_LAST], last)
    assert steps[k_land - 1]["command"][3] != 0.0  # the leap's live distance slot ...
    assert steps[k_land]["command"][3] == 0.0  # ... is zero for the roulade


def test_gate1a_heading_roll_matches_touch_state():
    """landing_gate1a.heading_roll (the step 1a diagnosis's switch / take-off states) on random
    rotations: the same yaw and own-frame roll as landing_roll.touch_state's td_yaw /
    td_roll_h."""
    from experiments.landing import landing_gate1a as G

    rng = np.random.default_rng(0)
    q = rng.standard_normal((50, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    R = np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], 1)  # fmt: skip
    yaw, roll = G.heading_roll(R)
    a = dict(R=R, w=np.zeros((50, 3)), wb=np.zeros((50, 3)), com=np.zeros((50, 3)),
             sup=np.ones(50, bool), i_to=None)  # fmt: skip
    scene = type("Scene", (), {"far_x": 0.0})()
    for i in range(1, 50):
        ts = LRL.touch_state({**a, "fi": i}, scene)
        assert abs(ts["td_yaw"] - yaw[i]) < 1e-9 and abs(ts["td_roll_h"] - roll[i]) < 1e-9


# --- step 1b-R: the hand-off out of the roll policy (landing_roll.PollenRun / RollExit) ---------
HOLD = round(LRL.EXIT_HOLD_S / DT)  # 100 physics states


def feed(a: dict, to_until: int, far_from: int, upto: int | None = None) -> LRL.PollenRun:
    """A PollenRun fed extract()-shaped arrays state by state: run-up contact on states
    [0, to_until], far contact from far_from on."""
    run = LRL.PollenRun(LRL.UPRIGHT_Z_FRAC * STAND_Z, HOLD)
    for i in range(len(a["R"]) if upto is None else upto):
        run.add(a["R"][i], a["sup"][i], i <= to_until, i >= far_from, a["jaw_any"][i],
                a["head_z"][i], a["base"][i, 2])  # fmt: skip
    return run


def rolled(latch_at: int | None = 100) -> dict:
    a = arrays(rot(1, full_turn(n_roll=400, n_hold=400)))
    if latch_at is not None:
        a["jaw_any"][latch_at], a["head_z"][latch_at] = True, -0.5
    return a


def test_online_rule_matches_the_offline_roll_latch_and_upright():
    a = rolled()
    run = feed(a, to_until=0, far_from=1)
    sc = LRL.score(a, 0, 1, STAND_Z, axis="pollen")
    assert sc["roll"] and sc["head_top"] and sc["upright"]
    assert run.fi == 1 and run.i_to == 0
    assert run.i270 == 1 + round(sc["t_roll_s"] / DT)  # the same 270-deg state
    assert run.latch == sc["latch_pollen"]
    assert run.ready()
    # it fires at the first state completing HOLD upright states at/after the 270-deg index
    ok = (LRL.signed(a["R"])["tilt"] < LRL.UPRIGHT_TILT) & (a["base"][:, 2] >= 0.9 * STAND_Z)
    s0 = max(run.fi, run.i270)
    first = next(i for i in range(s0 + HOLD - 1, len(ok)) if ok[i - HOLD + 1 : i + 1].all())
    for n in (first, first + 1):  # fed up to (excluding) state n
        assert feed(a, 0, 1, upto=n).ready() is (n > first)


def test_online_rule_needs_the_latch_and_the_roll():
    assert not feed(rolled(latch_at=None), 0, 1).ready()
    half = arrays(rot(1, np.r_[np.linspace(0, np.pi, 400), np.full(400, np.pi)]))
    half["jaw_any"][100], half["head_z"][100] = True, -0.5
    assert not feed(half, 0, 1).ready()  # 180 deg: never past 270


def test_online_rule_counts_from_the_take_off_not_from_the_start():
    a = rolled()
    # flight: no support from state 0 to 399 (the whole turn), far contact only at 400
    a["sup"][:400] = False
    run = feed(a, to_until=-1, far_from=400)
    assert run.i_to is None and not run.ready()  # no run-up contact: nothing accumulates
    assert not LRL.score(a, 0, 400, STAND_Z, axis="pollen")["roll"]


@needs_e3
def test_exit_rule_in_the_chain_agrees_with_the_offline_score():
    """E3 seed 317 R 1.205 at 25 cm, roulade.onnx from the touch (step 1b's one recovered gate
    trial): with chain.Trial.post_exit the roll window ends by the rule, after the offline 270-deg
    state, and the stand / walk-on follow; without it, the trial is the fixed-window one."""
    import functools

    base = chain.run(chain.Trial(0.25, 1.205, str(SPRINT), leap=str(E3), max_current=1.75,
                                 seed=317, record=True))  # fmt: skip
    a0 = LRL.extract(base["qpos"], chain.scene_for(chain.Trial(0.25, 1.205, str(SPRINT))))
    k_touch = a0["fi"] // LRL.DECIM + 1
    kw = dict(post="roulade", post_trigger="step", post_k=k_touch, post_w=LRL.EXIT_CAP_S,
              post_walk_onnx=LRL.VELSTAND_POLLEN)  # fmt: skip
    ex = functools.partial(LRL.RollExit, stand_z=STAND_Z)
    t = chain.Trial(0.25, 1.205, str(SPRINT), leap=str(E3), max_current=1.75, seed=317,
                    record=True, post_exit=ex, **kw)  # fmt: skip
    out = chain.run(t)
    s = out["summary"]
    assert s["post_exit_reason"] == "rule" and s["stand_k0"] == s["post_exit_k"]
    a = LRL.extract(out["qpos"], chain.scene_for(t))
    sc = LRL.score(a, a["i_to"], a["fi"], STAND_Z, axis="pollen")
    assert sc["roll"] and sc["head_top"]
    assert a["fi"] + round(sc["t_roll_s"] / DT) <= LRL.DECIM * s["post_exit_k"] - 1
    n = LRL.DECIM * s["post_exit_k"]
    fixed = chain.run(chain.Trial(0.25, 1.205, str(SPRINT), leap=str(E3), max_current=1.75,
                                  seed=317, record=True, **kw))  # fmt: skip
    assert "post_exit_k" not in fixed["summary"]
    assert np.array_equal(out["qpos"][:n], fixed["qpos"][:n])  # identical up to the exit


def test_gate1a_trial_start_keyword():
    """landing_gate1a.trial's start (step 1b-R full gate, keyword-only): "stand" by default (the
    report trial unchanged), "walk" = chain.Trial's walk-back start; nothing else differs."""
    import dataclasses

    from experiments.landing import landing_gate1a as G

    stand = G.trial(str(E3), 1.2, 500, 0.225)
    walk = G.trial(str(E3), 1.2, 500, 0.225, start="walk")
    assert stand.start == "stand" and walk.start == "walk"
    assert dataclasses.replace(walk, start="stand") == stand
