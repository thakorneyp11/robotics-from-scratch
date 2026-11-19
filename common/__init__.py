"""Shared demo kit for robotics-from-scratch.

Importing ``common`` first does two pieces of environment setup:

* On a headless Linux box (no ``DISPLAY`` / ``WAYLAND_DISPLAY``), MuJoCo is told to
  render through EGL, so offscreen rendering works on WSL and servers. An explicit
  ``MUJOCO_GL`` in the environment always wins.
* On WSL, Mesa's D3D12 driver is pointed at the NVIDIA adapter instead of whichever GPU
  it enumerates first (usually the integrated one).
* mediapy is pointed at the ffmpeg binary bundled with ``imageio-ffmpeg``, so no
  system ffmpeg install is needed.

Import ``common`` (or any submodule) before ``mujoco`` in project scripts.
"""

import os
import sys
import warnings

if (
    sys.platform.startswith("linux")
    and not os.environ.get("DISPLAY")
    and not os.environ.get("WAYLAND_DISPLAY")
    and "MUJOCO_GL" not in os.environ
):
    if "mujoco" in sys.modules:
        # mujoco picks its GL backend at import time; setting it now is too late.
        warnings.warn(
            "mujoco was imported before common: headless rendering will fail. "
            "Import common first, or export MUJOCO_GL=egl.",
            stacklevel=2,
        )
    os.environ["MUJOCO_GL"] = "egl"


def _is_wsl() -> bool:
    try:
        with open("/proc/version") as f:
            return "microsoft" in f.read().lower()
    except OSError:
        return False


if _is_wsl():
    # WSLg's Mesa D3D12 driver picks the first adapter, often the integrated GPU. On the
    # dev box (Intel UHD 770 + RTX 4080) a 1080x1080 themed frame takes 64.5 ms on the
    # iGPU vs 8.5 ms on the NVIDIA card. An explicit setting wins.
    os.environ.setdefault("MESA_D3D12_DEFAULT_ADAPTER_NAME", "NVIDIA")

import imageio_ffmpeg  # noqa: E402
import mediapy  # noqa: E402

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
mediapy.set_ffmpeg(FFMPEG)

from . import cards, compose, paths, render, scene, theme, video  # noqa: E402

__all__ = ["FFMPEG", "cards", "compose", "paths", "render", "scene", "theme", "video"]
