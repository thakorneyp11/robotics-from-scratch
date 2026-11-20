"""Gate: duck.DuckSim reproduces the vendor's MjInfer.run() exactly, and the themed scene
has the same physics as the vendor scene.

uv run python check_parity.py [--duck open]

The vendor class is imported for real. Only what the headless box can't provide is
stubbed: the viewer window (a fake whose sync() records qpos and stops after N steps),
real-time sleeps, and two jax-only imports (`base.get_assets`, `utils.LowPassActionFilter`,
which mujoco_infer.py constructs but never uses). Commands are set on the instance.
"""

import argparse
import contextlib
import os
import sys
import tempfile
import time
import types
from pathlib import Path

import common  # noqa: F401
from common import paths  # noqa: F401

import mujoco
import mujoco.viewer
import numpy as np
from duck import Config, DuckSim, const_command, load_model
from ducks import add_duck_arg, get_duck
from fetch_vendor import DUCK_V2, ONNX, PLAYGROUND, POLY_PKL, SCENE_XML, fetch

N_PHYSICS = 3000  # 6 s, 300 control steps
VX = 0.15


def _stub_jax_modules() -> None:
    def get_assets() -> dict[str, bytes]:
        # mujoco_playground's update_assets: {file name: bytes} for each glob
        assets = {}
        for d, glob in ((DUCK_V2 / "xmls", "*.xml"), (DUCK_V2 / "xmls" / "assets", "*")):
            for f in d.glob(glob):
                if f.is_file():
                    assets[f.name] = f.read_bytes()
        return assets

    base = types.ModuleType("playground.open_duck_mini_v2.base")
    base.get_assets = get_assets
    utils = types.ModuleType("playground.common.utils")
    utils.LowPassActionFilter = lambda *a, **k: None
    sys.modules["playground.open_duck_mini_v2.base"] = base
    sys.modules["playground.common.utils"] = utils
    try:
        import etils  # noqa: F401
    except ImportError:
        epath = types.ModuleType("etils.epath")
        epath.Path = Path
        etils_mod = types.ModuleType("etils")
        etils_mod.epath = epath
        sys.modules["etils"], sys.modules["etils.epath"] = etils_mod, epath
    sys.path.insert(0, str(PLAYGROUND))


class _Stop(KeyboardInterrupt):
    pass


def run_vendor() -> tuple[np.ndarray, np.ndarray]:
    _stub_jax_modules()
    from playground.open_duck_mini_v2 import mujoco_infer

    inf = mujoco_infer.MjInfer(str(SCENE_XML), str(POLY_PKL), str(ONNX), standing=False)
    inf.commands = [VX, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    qpos: list[np.ndarray] = []

    class FakeViewer:
        def sync(self):
            if inf.data.time and len(qpos) < N_PHYSICS:
                qpos.append(inf.data.qpos.copy())
            if len(qpos) >= N_PHYSICS:
                raise _Stop

    @contextlib.contextmanager
    def launch_passive(*a, **k):
        yield FakeViewer()

    real_sleep = time.sleep
    mujoco.viewer.launch_passive = launch_passive
    time.sleep = lambda s: None
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)  # run() pickles saved_obs into cwd on KeyboardInterrupt
        try:
            inf.run()
        finally:
            os.chdir(cwd)
            time.sleep = real_sleep
    return np.array(inf.saved_obs), np.array(qpos)


def run_port(themed: bool) -> tuple[np.ndarray, np.ndarray]:
    sim = DuckSim(Config(command=const_command(VX)), model=load_model(themed=themed))
    qpos = []
    recs = sim.run(N_PHYSICS * 0.002, on_physics=lambda s: qpos.append(s.data.qpos.copy()))
    return np.array([r["obs"] for r in recs]), np.array(qpos)


def main(duck: str = "open") -> None:
    get_duck(duck).require("check_parity")
    fetch(verbose=True)  # vendor/ is gitignored: clone it on a fresh checkout
    v_obs, v_q = run_vendor()
    p_obs, p_q = run_port(themed=False)
    t_obs, t_q = run_port(themed=True)
    print(f"vendor: {len(v_obs)} control steps, {len(v_q)} physics steps")
    print(f"port:   {len(p_obs)} control steps, {len(p_q)} physics steps")
    assert v_obs.shape == p_obs.shape, (v_obs.shape, p_obs.shape)
    assert v_q.shape == p_q.shape, (v_q.shape, p_q.shape)
    d_obs, d_q = np.abs(v_obs - p_obs).max(), np.abs(v_q - p_q).max()
    d_theme = np.abs(t_q - p_q).max()
    print(f"max |obs_vendor - obs_port|  = {d_obs:.3g}")
    print(f"max |qpos_vendor - qpos_port| = {d_q:.3g}")
    print(f"max |qpos_themed - qpos_port| = {d_theme:.3g}")
    secs = N_PHYSICS * 0.002
    print(f"base x after {secs:.0f} s: vendor {v_q[-1, 0]:.4f} m, port {p_q[-1, 0]:.4f} m")
    assert d_obs == 0 and d_q == 0, "port diverges from vendor"
    assert d_theme == 0, "themed scene changes physics"
    print("PARITY OK: port == vendor bit for bit; themed scene == vendor physics")


if __name__ == "__main__":
    main(add_duck_arg(argparse.ArgumentParser()).parse_args().duck)
