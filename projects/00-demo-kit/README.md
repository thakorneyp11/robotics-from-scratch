# 00 · demo-kit

![hero](media/hero.gif)

**Question:** can every demo in a 30-project series look like it belongs to the same series, and take about 20 minutes to render instead of 2 hours?

**Build:** a shared `common/` package that every project renders through.

| Module | What it does |
|---|---|
| `render` | MuJoCo → frames. `SQUARE` / `WIDE` presets, free and tracking cameras, `rollout(...)` that films a simulation, with `on_frame` for logging metrics in step with the frames and `speed` for true slow motion |
| `video` | MP4 (H.264) and palette-optimised GIF through a bundled ffmpeg; `slowmo`, `loop_crossfade`, `fade`, `hold`, `concat` |
| `theme` | The instrument-panel palette (`BG #08090A`, `PANEL #111214`, `LINE #24262A`, `DIM #4A4D52`, `FG #EDEDEA`, `MUTED #7D8085`, one `ACCENT #FF6B35`, `BAD #E5484D`), IBM Plex Sans + IBM Plex Mono, matplotlib rcParams (horizontal grid, end labels, `rfs_seq` heatmaps); see `common/assets/styleguide.png` |
| `scene` | `themed(worldbody)` wraps any MJCF snippet in the series skybox, floor, lights and a 1920 px offscreen buffer |
| `compose` | `label`, `side_by_side`, `grid`, `chart_strip` (a chart that grows under the video), `overlay`, `letterbox` |
| `cards` | Title and end cards with the `#RoboticsFromScratch NN` tag |

The demo renders the series sting (`hero.gif`) and a kit showcase (`long.mp4`): one pendulum with three dampings side by side, live energy readouts, an energy chart strip that grows in sync, and a 0.25× slow-motion replay.

**Result:** the whole demo (the sting plus the 18 s showcase) renders in 38.5 s headless on WSL2 (EGL on the RTX 4080; about 48 s before `common` stopped Mesa defaulting to the Intel iGPU). The hero GIF is 1.75 MB.

**Surprise:** the "undamped" pendulum first lost 98 % of its energy in 8 s. The arm was grinding against the pivot cylinder. The pivot is welded to the world, so MuJoCo's parent/child contact filter doesn't apply to it. With `contype="0"` on the pivot, it keeps 99.8 % after 8 s (damping 0.05 keeps 65 %, damping 0.2 keeps 16 %). Also, an orbiting camera made the GIF 7.6 MB, because every pixel of the checker floor changed each frame. A fixed camera brought it to 1.75 MB.

```bash
make demo P=00-demo-kit
```
