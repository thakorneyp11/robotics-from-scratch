"""Headless render check: writes check.png in the repo root if MuJoCo can render.

Run via `make check` (also part of `make setup`).
"""

import os
import sys
import time

import common  # noqa: F401  (sets MUJOCO_GL=egl when headless, points mediapy at ffmpeg)
from common import paths, render, scene, video

import mujoco

xml = scene.themed('<body pos="0 0 0.3"><geom type="sphere" size="0.15" material="accent"/></body>')
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

t = time.time()
try:
    with render.Renderer(model, render.PREVIEW, camera=render.free_camera()) as r:
        frame = r.render(data)
except Exception as e:  # noqa: BLE001
    print(f"render FAILED with MUJOCO_GL={os.environ.get('MUJOCO_GL')!r}: {e}", file=sys.stderr)
    print("Try MUJOCO_GL=osmesa (needs libosmesa6) or run on a machine with a display.")
    sys.exit(1)

out = video.write_png(paths.REPO_ROOT / "check.png", frame)
print(
    f"ok: mujoco {mujoco.__version__}, MUJOCO_GL={os.environ.get('MUJOCO_GL', '(default)')}, "
    f"ffmpeg {common.FFMPEG.rsplit('/', 1)[-1]}, {time.time() - t:.2f} s -> {out.name}"
)
