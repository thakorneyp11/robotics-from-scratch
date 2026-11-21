"""gap_perception: ToF geometry and noise, edge estimation, odometry memory, the planner.

Needs the Microduck vendor files (`uv run python fetch_vendor.py --duck micro` in
projects/01-duck-brain); skipped without them, so the suite never clones anything.
"""

import json
import math
import sys
from pathlib import Path

import common  # noqa: F401  (headless GL setup; import before mujoco)

import mujoco
import numpy as np
import pytest

md = pytest.importorskip("ducks.microduck", reason="rfs-01-duck-brain is not installed")
pytest.importorskip("bam", reason="BAM (better-actuator-models) is not installed")
if not (md.MICRO_RL.exists() and md.MICRO_WALK_ONNX.exists()):
    pytest.skip("Microduck vendor files missing (fetch_vendor.py --duck micro)",
                allow_module_level=True)  # fmt: skip

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gap_perception as gp  # noqa: E402
import gap_scene as gs  # noqa: E402

HEAD_PITCH = md.JOINTS.index("head_pitch")


def _pose(model, data, head_pitch: float = 0.0) -> None:
    """Static duck: HOME joints (+ head pitch), identity orientation, soles on z = 0."""
    fj = model.joint("trunk_base_freejoint")
    a = int(fj.qposadr[0])
    q = md.HOME.astype(float).copy()
    q[HEAD_PITCH] += head_pitch
    trn = model.actuator_trnid[:, 0]
    data.qpos[a : a + 7] = 0, 0, md.TRUNK_Z0, 1, 0, 0, 0
    data.qpos[[model.jnt_qposadr[j] for j in trn]] = q
    mujoco.mj_forward(model, data)
    feet = [model.geom(n).id for n in md.FOOT_GEOMS]
    low = min(p[:, 2].min() for p in gs.sole_world(data, feet, gs._home_toe()[1]))
    data.qpos[a + 2] -= low
    mujoco.mj_forward(model, data)


@pytest.fixture(scope="module")
def flat():
    model = md.load_model(bam=False)
    data = mujoco.MjData(model)
    _pose(model, data, head_pitch=0.6)
    return model, data


def test_tof_flat_floor_matches_analytic(flat):
    model, data = flat
    tof = gp.ToF(model, noise=False, quantize_mm=False)
    fr = tof.frame(data)
    o, u = fr.origin, fr.directions
    expect = np.where(u[:, 2] < 0, o[2] / np.maximum(-u[:, 2], 1e-12), np.inf)
    hit = expect <= gp.MAX_RANGE
    assert hit.sum() >= 40  # pitched down: most zones see the floor
    np.testing.assert_allclose(fr.distance[hit], expect[hit], atol=1e-9)
    assert np.all(fr.status[hit] == gp.STATUS_VALID)
    assert np.all(fr.status[~hit] == gp.STATUS_NO_TARGET)
    assert np.all(np.isnan(fr.distance[~hit]))
    # the rays never see the robot: every hit is the floor
    assert set(fr.geom[hit]) == {model.geom("floor").id}


def test_tof_layout_and_mount_error(flat):
    model, data = flat
    nominal = gp.zone_directions()
    # row 0 = top, column 0 = the sensor's left (tof.py)
    assert nominal[0, 2] > 0 and nominal[0, 1] > 0
    assert nominal[63, 2] < 0 and nominal[63, 1] < 0
    half = math.radians(gp.FOV_DEG / 2 * (1 - 1 / 8))  # outermost zone centre
    assert math.isclose(math.asin(nominal[0, 2] / 1.0), half, rel_tol=0.05)
    tilted = gp.ToF(model, noise=False, mount_pitch_deg=3.0)
    bore_n = nominal[27] + nominal[28] + nominal[35] + nominal[36]
    bore_t = tilted.actual[27] + tilted.actual[28] + tilted.actual[35] + tilted.actual[36]
    ang = math.degrees(math.acos(bore_n @ bore_t / np.linalg.norm(bore_n) / np.linalg.norm(bore_t)))
    assert ang == pytest.approx(3.0, abs=1e-6)
    assert bore_t[2] < bore_n[2]  # pitch > 0 tilts the sensor down
    r = gp.ToF(model, mount_error_deg=3.0, seed=4)
    assert abs(r.mount_pitch_deg) <= 3.0 and abs(r.mount_yaw_deg) <= 3.0
    assert r.mount_pitch_deg != 0.0


def test_tof_noise_has_stated_sigma(flat):
    model, data = flat
    tof = gp.ToF(model, seed=1, quantize_mm=True)
    true = tof.frame(data).true_distance
    hit = np.isfinite(true)
    res = np.array([tof.frame(data).distance - true for _ in range(1500)])[:, hit]
    sd = res.std(axis=0)
    # tof.py: sigma = 3 mm + 20 mm * d / 4 m, plus its millimetre truncation (uniform, 1 mm)
    expect = np.sqrt(gp.sigma(true[hit]) ** 2 + 1e-6 / 12)
    np.testing.assert_allclose(sd, expect, rtol=0.1)
    assert abs(res.mean() + 0.0005) < 3e-4  # truncation: -0.5 mm on average
    drop = gp.ToF(model, seed=2, dropout=0.2)
    st = np.array([drop.frame(data).status for _ in range(300)])[:, hit]
    assert (st == gp.STATUS_FAILED).mean() == pytest.approx(0.2, abs=0.02)


def _static_estimate(width: float, d: float, pitches) -> tuple[gp.EdgeEstimate, float]:
    """The estimator on noise-free frames of a static duck, looking down at each pitch."""
    sc = gs.build(width, d)
    data = mujoco.MjData(sc.model)
    trn = sc.model.actuator_trnid[:, 0]
    qidx = [int(sc.model.jnt_qposadr[j]) for j in trn]
    est = gp.StateEstimator(sc.model, sc.foot_geoms, sc.sole_verts, qidx)
    tof = gp.ToF(sc.model, noise=False, quantize_mm=False)
    emap = gp.EdgeMap()
    for hp in pitches:
        _pose(sc.model, data, head_pitch=hp)
        pose = est.update(np.array([0.0, 0.0, -1.0]), data.qpos[qidx])
        fr = tof.frame(data)
        emap.add(gp.EdgeMap.points(fr.distance, fr.valid, pose.tof_origin, pose.tof_R,
                                   tof.nominal), pose.tof_origin)  # fmt: skip
    return emap.estimate(pose.toe_x), gs.true_d(sc, data)


@pytest.mark.parametrize("width,d", [(0.08, 0.10), (0.15, 0.14)])
def test_edge_estimator_finds_known_edge(width, d):
    e, d_true = _static_estimate(width, d, np.linspace(0.2, 1.1, 40))
    assert e.seen and e.near_observed
    assert e.d_hat == pytest.approx(d_true, abs=0.01)
    assert e.w_src == "frames"
    assert e.w_hat == pytest.approx(width, abs=0.01)
    assert e.w_lo <= width + 1e-6 <= e.w_hi + 2e-6
    assert e.dz == pytest.approx(0.0, abs=0.01)
    assert e.conf_d > 0.5 and e.conf_w > 0.5


def test_edge_estimator_far_platform_out_of_view():
    # head steeply down only: the near edge is in view, the far platform of a wide gap is not
    e, _ = _static_estimate(0.30, 0.04, [1.1])
    assert e.seen
    assert not np.isfinite(e.w_hat) and e.conf_w == 0.0
    assert np.isfinite(e.w_min) and 0.0 < e.w_min < 0.30


def test_memory_keeps_edge_after_it_leaves_view():
    """Scripted walk, head fixed: the edge leaves the view, odometry carries the estimate."""
    sc = gs.build(0.10, 0.34)

    def cmd(t):
        c = np.zeros(13)
        c[0] = 0.3 if 0.5 <= t < 4.0 else 0.0
        c[gp.HEAD_PITCH_SLOT] = 0.3 if t >= 1.5 else 0.0
        return c

    sim = gs.make_sim(sc, md.Config(ort_threads=1, max_current=1.0, command=cmd))
    est = gp.StateEstimator(sim.model, sc.foot_geoms, sc.sole_verts, sim.qpos_idx)
    tof = gp.ToF(sim.model, seed=0)
    emap = gp.EdgeMap()
    last_seen, travel_seen, gyro = None, 0.0, sim.gyro_adr
    for k in range(round(5.0 / sim.control_dt)):
        pose = est.update(sim.projected_gravity(), sim.joint_pos())
        if k % 3 == 0:
            fr = tof.frame(sim.data)
            pts = gp.EdgeMap.points(fr.distance, fr.valid, pose.tof_origin, pose.tof_R,
                                    tof.nominal)  # fmt: skip
            c = emap.add(pts, pose.tof_origin)
            near_edge = np.abs(pts[:, 0] - emap.estimate(pose.toe_x).near_hi) < 0.03
            if c["n_below"] and near_edge.any():
                last_seen, travel_seen = k, est.odo.travel
        sim.run(
            sim.control_dt,
            stop_on_fall=False,
            on_physics=lambda s: est.on_gyro(s.data.sensordata[gyro : gyro + 3], md.SIM_DT),
        )
    e = emap.estimate(est.pose.toe_x)
    d_true = gs.true_d(sc, sim.data)
    walked_blind = est.odo.travel - travel_seen
    assert last_seen is not None and walked_blind > 0.05  # it did walk on without the edge
    assert 0.0 < d_true < 0.25
    assert e.d_hat == pytest.approx(d_true, abs=0.015)
    del sim


def _table(tmp_path, widths, rates, placeholder=True) -> gp.FeasibilityTable:
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"placeholder": placeholder, "widths_m": widths,
                             "success_rate": rates}))  # fmt: skip
    return gp.FeasibilityTable.load(p)


def _est(w_hat, d_hat=0.06, conf_w=1.0, w_min=None):
    return gp.EdgeEstimate(True, d_hat, w_hat, w_hat if w_min is None else w_min, 0.0, 1.0,
                           conf_w, 0.0, 0.0, 0.0, 0.0, d_hat, d_safe=d_hat)  # fmt: skip


def test_planner_refuses_beyond_table(tmp_path):
    t = _table(tmp_path, [0.0, 0.10, 0.12, 0.30], [1.0, 1.0, 0.0, 0.0])
    cfg = gp.PlannerConfig(margin=0.01, min_success=0.8)
    rng = (0.02, 0.10)
    ok = gp.decide(_est(0.08), t, cfg, rng)
    assert ok.jump and ok.w_cmd == pytest.approx(0.08) and ok.d_cmd == pytest.approx(0.06)
    cmd = gp.gap_command(ok.w_cmd, ok.d_cmd)
    assert np.allclose(cmd[3:5], [0.08, 0.06]) and not cmd[:3].any() and not cmd[5:].any()
    assert md.obs_slices()["command"].start == 48  # gap_command's obs -> command offset
    no = gp.decide(_est(0.15), t, cfg, rng)
    assert not no.jump and no.reason == "infeasible"
    # inside the table but not with the margin
    assert not gp.decide(_est(0.105), t, cfg, rng).jump
    # far platform never seen: unknown width is refused, a lower bound past the table too
    unk = gp.decide(_est(float("nan"), w_min=0.05), t, cfg, rng)
    assert not unk.jump and unk.reason == "width_unknown"
    wide = gp.decide(_est(float("nan"), w_min=0.2), t, cfg, rng)
    assert not wide.jump and wide.reason == "too_wide_lower_bound"
    assert not gp.decide(_est(0.08, conf_w=0.1), t, cfg, rng).jump
    assert not gp.decide(_est(0.08, d_hat=0.2), t, cfg, rng).jump


def test_placeholder_table_is_marked():
    p = Path(__file__).resolve().parent.parent / "data" / "gap_feasibility_placeholder.json"
    if not p.exists():
        pytest.skip("placeholder table not present")
    t = gp.FeasibilityTable.load(p)
    assert t.placeholder and "PLACEHOLDER" in json.loads(p.read_text())["note"]
