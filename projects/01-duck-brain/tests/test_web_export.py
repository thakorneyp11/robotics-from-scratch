"""web_export.py: the Duck Lab's exported scenes compile, meta.json lists 14 joints per duck, the
policy blobs have the ONNX shapes, and a numpy forward pass from each blob equals onnxruntime.

Runs the exporter into a temporary web folder (`--web`), so the real web/assets.json is never
touched. Needs each duck's vendor files (`uv run python fetch_vendor.py --duck all` in
projects/01-duck-brain); a duck whose files are missing is skipped.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import common  # noqa: F401  (headless GL setup; import before mujoco)

import mujoco
import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
fv = pytest.importorskip("fetch_vendor", reason="rfs-01-duck-brain is not installed")
from onnx import numpy_helper  # noqa: E402

HAVE = {
    "open": fv.SCENE_XML.exists() and fv.ONNX.exists() and fv.RUNTIME.exists(),
    "micro": fv.MICRO_RL.exists() and fv.MICRO_HW.exists() and fv.MICRO_WALK_ONNX.exists(),
}
DUCKS = [d for d, ok in HAVE.items() if ok]
if not DUCKS:
    pytest.skip("vendor files missing (fetch_vendor.py --duck all)", allow_module_level=True)

TOL = 1e-5
FIXTURE_MAX_BYTES = 2_000_000


def _load(name: str):
    """A project script by path: the project folder is not on sys.path from the repo root."""
    spec = importlib.util.spec_from_file_location(name, PROJECT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_exporter():
    return _load("web_export")


@pytest.fixture(scope="module")
def web(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("web")
    duck = DUCKS[0] if len(DUCKS) == 1 else "all"
    run = [sys.executable, "web_export.py", "--duck", duck, "--fixtures", "--web", str(out)]
    subprocess.run(run, cwd=PROJECT, check=True, capture_output=True, text=True)
    return out


@pytest.fixture(scope="module")
def wx():
    return _load_exporter()


def manifest(web: Path) -> dict:
    return json.loads((web / "assets.json").read_text())


def test_check_mode_passes(web):
    r = subprocess.run([sys.executable, "web_export.py", "--check", "--web", str(web)],
                       cwd=PROJECT, capture_output=True, text=True)  # fmt: skip
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize("duck", DUCKS)
def test_scenes_compile(web, duck):
    d = manifest(web)["ducks"][duck]
    assert d["entry"] in d["scenes"]
    for s in d["scenes"]:
        m = mujoco.MjModel.from_xml_path(str(web / "public" / "assets" / duck / s))
        assert m.nu == 14 and m.nmesh > 0


@pytest.mark.parametrize("duck", DUCKS)
def test_meta_joints(web, duck):
    meta = json.loads((web / "public" / "assets" / duck / "meta.json").read_text())
    assert len(meta["joints"]) == 14
    assert meta["numbers"]["n_joints"] == 14
    assert all(j["servo"]["bus_id"] is not None for j in meta["joints"])
    assert sum(1 for b in meta["bodies"] if b["group"]) == 15  # trunk + 14 jointed parts


@pytest.mark.parametrize("duck", DUCKS)
def test_blob_shapes_match_onnx(web, wx, duck):
    assets = web / "public" / "assets" / duck
    for name, path in wx.policies_of(duck).items():
        h = wx.load_blob(assets / "policies" / f"{name}.json")
        g = onnx.load(str(path)).graph
        init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
        gemms = [n for n in g.node if n.op_type == "Gemm"]
        assert len(gemms) == len(h["layers"])
        for layer, n in zip(h["layers"], gemms, strict=True):
            w = init[n.input[1]]
            trans_b = any(a.name == "transB" and a.i == 1 for a in n.attribute)
            expect = w.T if trans_b else w  # the blob stores every layer (in, out)
            assert layer["W"].shape == expect.shape, name
            np.testing.assert_array_equal(layer["W"], expect.astype(np.float32))
        n_init = sum(a.size for a in init.values())
        n_blob = sum(la["W"].size + la["b"].size for la in h["layers"]) + h["mean"].size + h[
            "scale"].size  # fmt: skip
        assert n_blob == n_init, name


@pytest.mark.parametrize("duck", DUCKS)
def test_blob_forward_matches_onnxruntime(web, wx, duck):
    assets = web / "public" / "assets"
    fx = web / "fixtures" / duck / "mlp.json"
    assert fx.stat().st_size < FIXTURE_MAX_BYTES
    mlp = json.loads(fx.read_text())
    obs = np.array(mlp["obs"], dtype=np.float32)
    assert len(obs) >= 20
    for name, path in wx.policies_of(duck).items():
        h = wx.load_blob(assets / duck / "policies" / f"{name}.json")
        ref = wx.ort_run(wx.ort_session(path), obs)
        np.testing.assert_allclose(np.asarray(mlp["policies"][name]["ort"]), ref, atol=0, rtol=0)
        diff = float(np.abs(wx.blob_forward(h, obs) - ref).max())
        assert diff < TOL, f"{duck}/{name}: blob forward vs onnxruntime max |diff| {diff:.2e}"


def test_rollout_fixture(web):
    if "open" not in DUCKS:
        pytest.skip("Open Duck vendor files missing")
    fx = web / "fixtures" / "open" / "rollout.json"
    assert fx.stat().st_size < FIXTURE_MAX_BYTES
    r = json.loads(fx.read_text())
    # the first control step runs after `decimation` physics steps: t = (k + 1) * control dt
    assert len(r["steps"]) == round(r["steps"][-1]["t"] / (r["sim_dt"] * r["decimation"]))
    s = r["steps"][0]
    assert (len(s["obs"]), len(s["action"]), len(s["ctrl"]), len(s["contacts"])) == (101, 14, 14, 2)


def test_fixtures_outside_public(web):
    """Fixtures are test data: never under public/, which the site build copies into dist/."""
    assert (web / "fixtures").is_dir()
    assert not (web / "public" / "assets" / "fixtures").exists()


@pytest.mark.parametrize("duck", DUCKS)
def test_scene_files(web, duck):
    """Each scene lists its own files, all in the union, and only the default scene's are needed
    to start (the Microduck's other scenes load on demand)."""
    d = manifest(web)["ducks"][duck]
    union = {e["path"] for e in d["files"]}
    assert set(d["scene_files"]) == set(d["scenes"])
    for s, own in d["scene_files"].items():
        assert s in own and set(own) <= union
    assert set().union(*map(set, d["scene_files"].values())) == union


MICRO_FIXTURES = ("rollout", "as_trained", "kick", "roulade", "models")


def test_micro_fixtures(web):
    if "micro" not in DUCKS:
        pytest.skip("Microduck vendor files missing")
    fx = web / "fixtures" / "micro"
    for name in MICRO_FIXTURES:
        assert (fx / f"{name}.json").stat().st_size < FIXTURE_MAX_BYTES, name
    r = json.loads((fx / "rollout.json").read_text())
    s = r["steps"][0]
    lens = (len(s["obs"]), len(s["action"]), len(s["target"]), len(s["command"]))
    assert lens == (61, 14, 14, 13)
    assert len(r["physics"]) == r["decimation"] * 50 and "frictionloss" in r["physics"][0]
    meta = json.loads((web / "public" / "assets" / "micro" / "meta.json").read_text())
    c = meta["control"]
    np.testing.assert_array_equal(np.float32(c["home_f32"]), c["home_f32"])
    assert c["bam"]["params_source"] == "bam/params/xl330/m6.json"
    assert len(c["delay_rng"]["first_draws"]) == 256
    keys = {p["key"] for p in meta["skills"]["presets"]}
    assert keys >= {"walk", "kick_left", "roulade", "roller"}
    assert all(e["readme"] in meta["readme"] for e in meta["experiments"])
    floor_pose = _load("floor_pose")  # the Puppet's floor default is its pose, as written
    np.testing.assert_array_equal(meta["puppet"]["floor_targets"], floor_pose.floor_targets())
    assert "floor_pose.py" in meta["puppet"]["source"]
