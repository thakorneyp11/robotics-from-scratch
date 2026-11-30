"""One 25 cm "jumped and stayed" trial of the trained leap (leap_any_1a75 iteration 1499, CPU
as-trained sim, R 1.2 m): a side-view 4x slow-motion GIF from 0.25 s before take-off to 0.6 s
after it, so the owner can judge whether it reads as a leap (leap_research.py decompose class j).

  uv run --no-sync python research_film.py SEED
"""

import sys
from dataclasses import replace

import common  # noqa: F401  (MUJOCO_GL before mujoco)
from common import compose, video

import chain
import leap_media as lm
import leap_research as L
from kit02 import media as m02

seed = int(sys.argv[1])
t = L._trial_of(L.CONFIGS["leap_v2_R1.2"], 0.25, seed)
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
cam = lm.view_cam(edge - 0.35, far + 0.35, 0.02, size, elevation=-12.0)
frames = list(film.frames(max(t_to - 0.25, 0.0), t_to + 0.6, size, cam, speed=0.25))
cap = (f"25 cm gap, seed {seed}: take-off vz {s['jq_vz_to']:+.2f} m/s, rise "
       f"{s['jq_rise'] * 100:.1f} cm, 4x slow")  # fmt: skip
frames = compose.label_clip(frames, cap)
p = video.write_gif(f"data/research/leap25_seed{seed}.gif", frames, fps=30, gif_fps=20, width=720)
print(p, p.stat().st_size // 1024, "kB", s.get("jq_stayed"), s.get("jq_vz_to"), s.get("jq_rise"))
