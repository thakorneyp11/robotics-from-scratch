"""Drive the vendor's own MjInfer.run() headless and measure its walk. No rfs deps, so it
runs in either environment:

  uv run python vendor_walk.py                                   # ours: mujoco 4.0.1, stubs
  vendor/Open_Duck_Playground/.venv/bin/python vendor_walk.py    # vendor's env (mujoco 3.3.4)

Open Duck only: --duck micro is accepted and refused with a message.

Same command as trace.py: stand 2 s, then 0.15 m/s forward; speed is measured 4-12 s.
In our env the jax-only imports are stubbed exactly as in check_parity.py.
"""

import argparse
import contextlib
import importlib.util
import os
import sys
import tempfile
import time

import mujoco
import mujoco.viewer
import numpy as np
from ducks import add_duck_arg
from fetch_vendor import ONNX, PLAYGROUND, POLY_PKL, SCENE_XML, fetch

SECONDS = 12.0


def main() -> None:
    duck = add_duck_arg(argparse.ArgumentParser()).parse_args().duck
    if duck != "open":
        sys.exit(f"vendor_walk.py --duck {duck}: Open Duck only (it drives Open Duck "
                 "Playground's MjInfer); use --duck open")  # fmt: skip
    fetch(verbose=True)
    if importlib.util.find_spec("ml_collections") is None:  # our env: stub jax-only modules
        import check_parity

        check_parity._stub_jax_modules()
    else:
        sys.path.insert(0, str(PLAYGROUND))
    from playground.open_duck_mini_v2 import mujoco_infer

    inf = mujoco_infer.MjInfer(str(SCENE_XML), str(POLY_PKL), str(ONNX), standing=False)
    log: list[tuple[float, float]] = []

    class FakeViewer:
        def sync(self):
            t = inf.data.time
            inf.commands[0] = 0.15 if t >= 2.0 else 0.0
            log.append((t, inf.data.qpos[0]))
            if t >= SECONDS:
                raise KeyboardInterrupt

    @contextlib.contextmanager
    def launch_passive(*a, **k):
        yield FakeViewer()

    mujoco.viewer.launch_passive = launch_passive
    real_sleep, time.sleep = time.sleep, lambda s: None
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            inf.run()
        finally:
            os.chdir(cwd)
            time.sleep = real_sleep
    t, x = np.array(log).T
    w = (t >= 4.0) & (t <= SECONDS)
    speed = (x[w][-1] - x[w][0]) / (t[w][-1] - t[w][0])
    print(f"mujoco {mujoco.__version__}: x(12 s) = {x[-1]:.4f} m, speed 4-12 s = {speed:.4f} m/s")


if __name__ == "__main__":
    main()
