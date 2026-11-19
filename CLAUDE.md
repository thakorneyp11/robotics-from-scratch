# robotics-from-scratch: working notes

A series of 30 robotics projects, one folder each under `projects/NN-slug/`, all rendering through the shared kit in `common/`. Private planning docs live in `_docs/` (gitignored). Read `_docs/README.md` and the current week's build guide before starting a project.

## Conventions
- **Project contract:** `projects/NN-slug/demo.py` writes `media/hero.gif`, `media/long.mp4` and `media/chart.png`. `make demo P=NN-slug` runs it and fails if any of the three is missing. Each project also has `README.md` (hero GIF · question · build · result · surprise · `make demo`) and `pyproject.toml`.
- **New project:** `make new P=NN-slug`, which copies `projects/_template`. Add the project's own deps to *its* `pyproject.toml`, not the root.
- **Dependencies:** uv workspace. The root `pyproject.toml` = `rfs-common` (the `common` package plus core deps: mujoco, mediapy, numpy, matplotlib, pillow, imageio-ffmpeg). If two projects' deps clash in the shared lock, declare `[tool.uv] conflicts` or exclude that project from the workspace.
- **Import order:** `import common` before `mujoco`. mujoco picks its GL backend at import time, and `common` sets `MUJOCO_GL=egl` on headless Linux/WSL. The ruff isort config enforces this order.
- **Rendering:** build scenes with `common.scene.themed(...)`. For vendor MJCF, call `scene.apply_to_model(model)` before creating a Renderer. Run `mj_forward` before rendering a fresh `MjData`. Use `render.rollout(..., speed=0.25)` for true slow motion; `video.slowmo` only blends frames that were already rendered.
- **Style:** colours only from `common.theme` (`BG`, `FG`, `MUTED`, `ACCENT`; `ACCENT_2`/`BAD` sparingly). The result you want seen gets `ACCENT`; baselines get `MUTED`/`FG`. Live numbers use `mono=True`.
- **GIF size:** keep hero GIFs under ~5 MB. Moving cameras over the checker floor inflate GIFs badly, so prefer a fixed camera for the hero loop.
- **Numbers:** never put a number in a README, card or post that wasn't measured by the code in the repo.
- **Git:** `media/*.gif` and `media/chart.png` are committed; `*.mp4`, `vendor/` (third-party clones), `data/` and `*.parquet` are ignored.

## Commands
`make setup` · `make demo P=…` · `make new P=…` · `make test` · `make lint` · `make fmt`

## Environment
The dev machine is WSL2 with an RTX 4080. Rendering goes through EGL on Mesa's D3D12 driver; `common` sets `MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA`, because the default adapter is the Intel iGPU (64.5 vs 8.5 ms per 1080² frame). A WSLg display is available at `DISPLAY=:0` (agent shells don't export it) for `mujoco.viewer` windows. Project-local environments for vendor code (e.g. `projects/01-duck-brain/vendor/Open_Duck_Playground`) live in their own `.venv`, so heavy deps (jax, tensorflow) stay out of the workspace lock; resolve unpinned third-party repos with `uv sync --exclude-newer <their last commit date>`.

ffmpeg is the `imageio-ffmpeg` binary (v9; mediapy's reader passes `-vsync`, which v9 removed, so use `common.video.read_video`). The build guides assume macOS; translate `brew` steps accordingly.
