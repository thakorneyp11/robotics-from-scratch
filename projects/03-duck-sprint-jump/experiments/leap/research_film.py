"""One gap trial of a trained leap on the CPU as-trained sim, as a side-view slow-motion GIF from
`--pre` s before take-off to `--post` s after it. Default: the v2 leap (leap_any_1a75 iteration
1499) at 25 cm from R 1.2 m, 0.25 s before to 0.6 s after, 4x slow (the research film).

  uv run --no-sync python -m experiments.leap.research_film SEED
  uv run --no-sync python -m experiments.leap.research_film SEED \
      --onnx data/training/RUN/iter_NNNN.onnx \
      --runup 1.23 --pre 1.0 --post 1.5 --speed 0.5 --name e3_25cm_s310
"""

import argparse
from dataclasses import replace

import common  # noqa: F401  (MUJOCO_GL before mujoco)
from common import compose, video

from ..core import chain
from ..core.kit02 import media as m02
from . import leap_media as lm
from . import leap_research as L

ap = argparse.ArgumentParser()
ap.add_argument("seed", type=int)
ap.add_argument("--onnx", help="the leap ONNX (default: the v2 leap)")
ap.add_argument("--width", type=float, default=0.25)
ap.add_argument("--runup", type=float, default=1.2)
ap.add_argument("--pre", type=float, default=0.25, help="s before take-off")
ap.add_argument("--post", type=float, default=0.6, help="s after take-off")
ap.add_argument("--speed", type=float, default=0.25, help="0.25 = 4x slow motion")
ap.add_argument("--name", help="GIF name (default leap25_seed<SEED>)")
ap.add_argument("--track", action="store_true", help="a camera following the trunk")
ap.add_argument("--gif-width", type=int, default=720)
ap.add_argument("--gif-fps", type=float, default=20)
ap.add_argument("--current", type=float, default=None,
                help="servo current limit A (default 1.75; 2.5 = E4, demo only: the real XL330 "
                "may not take it)")  # fmt: skip
a = ap.parse_args()

cfg = {**L.CONFIGS["leap_v2_R1.2"], "runup": a.runup}
if a.onnx:
    cfg["leap"] = a.onnx
if a.current is not None:
    cfg["max_current"] = a.current
t = L._trial_of(cfg, a.width, a.seed)
out = chain.run(t)
s = out["summary"]
row = L.replay(out, t)
themed = chain.run(replace(t, themed=True, probe=False))
film = m02.Film(themed.pop("model"), themed.pop("qpos"))
edge = out["scene"]["edge_x"]
# take-off: the first control step whose COM x reaches the measured take-off COM x
t_to = next(r["t"] for r in out["steps"] if r["com"][0] >= edge + row["to_com_x"])
size = (960, 540)
far = out["scene"]["far_x"]
t0, t1 = max(t_to - a.pre, 0.0), t_to + a.post
if a.track:  # a side camera following the trunk (leap_media's), stopping past the far edge
    cam = dict(lookat=(edge, 0.0, 0.07), distance=1.0, azimuth=90.0, elevation=-8.0,
               track_max=far + 0.15)  # fmt: skip
    frames = list(lm.tracked_frames({**themed, "film": film}, t0, t1, size, cam, a.speed,
                                    lambda i: [], True))  # fmt: skip
else:
    back = max(0.35, 1.3 * a.pre)  # m of run-up in view (about the distance covered in `pre`)
    cam = lm.view_cam(edge - back, far + 0.35, 0.02, size, elevation=-12.0)
    frames = list(film.frames(t0, t1, size, cam, speed=a.speed))
slow = f"{1 / a.speed:g}x slow" if a.speed < 1 else "real time"
cap = (f"{a.width * 100:g} cm gap, seed {a.seed}: take-off vz {s['jq_vz_to']:+.2f} m/s, rise "
       f"{s['jq_rise'] * 100:.1f} cm, {slow}")  # fmt: skip
if a.current is not None:
    cap += f", {a.current:g} A demo only"
frames = compose.label_clip(frames, cap)
name = a.name or f"leap25_seed{a.seed}"
p = video.write_gif(f"data/research/{name}.gif", frames, fps=30, gif_fps=a.gif_fps,
                    width=a.gif_width)  # fmt: skip
print(p, p.stat().st_size // 1024, "kB", "stayed", s.get("jq_stayed"), "at_rest", s.get("at_rest"),
      "vz", s.get("jq_vz_to"), "rise", s.get("jq_rise"))  # fmt: skip
