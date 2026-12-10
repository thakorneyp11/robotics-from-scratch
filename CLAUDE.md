# robotics-from-scratch: working notes

An open-ended series of robotics projects, one folder each under `projects/NN-slug/`, all rendering through the shared kit in `common/`. New projects are added over time; there is no fixed count or schedule. Private planning docs live in `_docs/` (gitignored). Read `_docs/README.md` and the current week's build guide before starting a project.

## Layout
```
common/               shared demo kit: render · video · theme · scene · compose · cards
common/web/           tokens.css, brand.ts and favicon.svg for web pages, generated from theme.py and brand.py (`make tokens`)
projects/NN-slug/     one project: demo.py, README.md, pyproject.toml (its own deps), media/
projects/_template/   copied by `make new`
scripts/              render check, project scaffolding
tests/                tests for common/ (a project's own tests: projects/NN-slug/tests/)
```

## Conventions
- **Project contract:** `projects/NN-slug/demo.py` writes `media/hero.gif` (6–15 s loop), `media/long.mp4` (30–60 s cut) and `media/chart.png`. `make demo P=NN-slug` runs it and fails if any of the three is missing. Each project also has `README.md` (hero GIF · question · build · result · surprise · `make demo`) and `pyproject.toml`.
- **New project:** `make new P=NN-slug`, which copies `projects/_template`. Add the project's own deps to *its* `pyproject.toml`, not the root.
- **Project code** (03's layout, the pattern for new projects): code lives in `experiments/{core,<part>,review}/` with relative imports, and `core/paths.py` holds the project folder as `HERE`. Shell pipelines go in `scripts/`; `demo.py` stays at the top. Run scripts from the project folder as modules: `uv run --no-sync python -m experiments.<part>.<name>`. A later project imports another as `rfsNN` (an editable install; `rfsNN/__init__.py` aliases `experiments/`, see 03's `pyproject.toml`).
- **Dependencies:** uv workspace. The root `pyproject.toml` = `rfs-common` (the `common` package plus core deps: mujoco, mediapy, numpy, matplotlib, pillow, imageio-ffmpeg). If two projects' deps clash in the shared lock, declare `[tool.uv] conflicts` or exclude that project from the workspace.
- **Import order:** `import common` before `mujoco`. mujoco picks its GL backend at import time, and `common` sets `MUJOCO_GL=egl` on headless Linux/WSL. The ruff isort config enforces this order.
- **Rendering:** build scenes with `common.scene.themed(...)` (flat `BG` sky, hairline-grid floor). For vendor MJCF, recolour the spec with `scene.theme_spec(spec)` and call `scene.apply_to_model(model)` before creating a Renderer. Run `mj_forward` before rendering a fresh `MjData`. Use `render.rollout(..., speed=0.25)` for true slow motion; `video.slowmo` only blends frames that were already rendered.
- **Style:** the instrument-panel look, on one sheet in `common/assets/styleguide.png` (`make styleguide`).
  - **Colour:** only from `common.theme`, the one file that may hold a colour literal (`tests/test_style.py`).
    - `BG` canvas and sky; `PANEL` lifted surfaces and heatmap zero.
    - `LINE` hairlines, grid and axes; `DIM` third-rank series.
    - `FG` primary text and series; `MUTED` secondary text, ticks, baselines and file paths.
    - `ACCENT` the one thing to look at in a frame; `BAD` explicit failure only.
    - `ACCENT_2` is retired.
    - `OBJECT_MATERIALS` (cardboard, aluminium, steel, chair plastic and fabric, stapler red...) is the one exception: muted real-material colours for props and objects in a 3D scene only (11's racers, `world.build(..., look="material")`). Overlays, charts, cards and text keep `BG`/`FG`/`MUTED`/`ACCENT`; opt-in, no default uses them.
  - **Type:** IBM Plex Sans for titles and sentences, IBM Plex Mono for live numbers (`mono=True`) and small labels (`label(..., caps=True)`: uppercase, letter-spaced). Nothing smaller than 1/40 of the frame height.
  - **Shape:** square corners, no pills or rounded boxes; separation is a 1 px `LINE` hairline. The lit panel or tile gets a left `ACCENT` bar (`compose.accent_bar`, `grid(..., highlight=k)`); its text stays `FG`. Labels over footage have no background (`backing=True` only if unreadable).
  - **Charts:** horizontal grid only, mono ticks (`theme.style_axes`), lines labelled at their end (`theme.end_label`) instead of a legend, `ACCENT` on the result, a title that states the finding, one finding per image. Heatmaps use `rfs_seq` (`PANEL → ACCENT`).
- **Web pages** (01's Duck Lab is the pattern): a project's site lives in `projects/NN-slug/web/` (Vite, React, TypeScript, Tailwind v4, shadcn/ui, npm). Styling comes only from `common/web/tokens.css`; `tests/test_style.py` fails on colour literals, Tailwind palette colours or rounded corners in web sources, and on a stale tokens.css. Large assets (meshes, policies) are not committed: an exporter writes them to the gitignored `web/public/assets/` and a committed `web/assets.json` lists each file's sha256, which the site checks as it loads. Deployed, those files are served content-addressed from `assets.thakorns.com` (R2 bucket `rfs-assets`, a prefix per app) and uploaded with `make upload-assets`; a `VITE_*` variable is public, so never a secret. A live sim in the browser is held to the Python port with parity tests. Dev server on 127.0.0.1 only; for remote review it is shared over the owner's tailnet with `tailscale serve`, never publicly. Deploys (Vercel, assets on Cloudflare R2) need the owner's go-ahead.
- **GIF size:** keep hero GIFs under ~5 MB. Moving cameras over the grid floor inflate GIFs, so prefer a fixed camera for the hero loop.
- **Numbers:** never put a number in a README, card or post that wasn't measured by the code in the repo.
- **Git:** `media/*.gif` and `media/chart.png` are committed; `*.mp4`, `vendor/` (third-party clones), `data/` and `*.parquet` are ignored.

## Commands
`make setup` · `make demo P=…` · `make new P=…` · `make styleguide` · `make test` · `make lint` · `make fmt`

## Environment
The dev machine is WSL2 with an RTX 4080. Rendering goes through EGL on Mesa's D3D12 driver; `common` sets `MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA`, because the default adapter is the Intel iGPU (64.5 vs 8.5 ms per 1080² frame). A WSLg display is available at `DISPLAY=:0` (agent shells don't export it) for `mujoco.viewer` windows. Project-local environments for vendor code (e.g. `projects/01-duck-brain/vendor/Open_Duck_Playground`) live in their own `.venv`, so heavy deps (jax, tensorflow) stay out of the workspace lock; resolve unpinned third-party repos with `uv sync --exclude-newer <their last commit date>`.

ffmpeg is the `imageio-ffmpeg` binary (v9; mediapy's reader passes `-vsync`, which v9 removed, so use `common.video.read_video`). The build guides assume macOS; translate `brew` steps accordingly.
