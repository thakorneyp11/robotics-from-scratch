# robotics-from-scratch

30 robotics projects in 12 weeks, none of them cartpole: uncommon physics (woks, spilled coffee, cloth, bottle flips), problems from everyday life, and frontier methods (learning from video, multilingual VLAs, playable world models). One folder per project; each ends with a demo. Tagged `#RoboticsFromScratch`.

![00 · demo-kit](projects/00-demo-kit/media/hero.gif)

## Projects

| # | Project | Question | Demo |
|---|---|---|---|
| 00 | [demo-kit](projects/00-demo-kit) | Can 30 demos share one look and render in minutes? | [GIF](projects/00-demo-kit/media/hero.gif) |
| 01 | [duck-brain](projects/01-duck-brain) | What happens between a walking robot's IMU and its motors, 50 times a second? Traced through two ducks: Open Duck Mini v2 and Pollen's Microduck | [GIF](projects/01-duck-brain/media/hero.gif) · [chart](projects/01-duck-brain/media/chart.png) · stack maps: [Open Duck](projects/01-duck-brain/media/open/stack_map.png), [Microduck](projects/01-duck-brain/media/micro/stack_map.png) |
| 02 | [duck-jump](projects/02-duck-jump) | How high and how far can a 0.74 kg robot duck jump? Pollen's Microduck learns three jumps: straight up, onto one foot, and across a gap | in progress |
| 03 | [duck-sprint-jump](projects/03-duck-sprint-jump) | Can the Microduck chain a sprint, a leap across a gap, a landing in any pose and a get-up into one stunt? Part one: how fast it can run on its 1.0 A servos | [GIF](projects/03-duck-sprint-jump/media/hero.gif) · [chart](projects/03-duck-sprint-jump/media/chart.png) · [limits](projects/03-duck-sprint-jump/media/limits.png) |

## Layout

```
common/               shared demo kit: render · video · theme · scene · compose · cards
projects/NN-name/     one project: demo.py, README.md, pyproject.toml (its own deps), media/
projects/_template/   copied by `make new`
scripts/              render check, project scaffolding
tests/                tests for common/ (a project's own tests: projects/NN-name/tests/)
```

Every `projects/NN-name/demo.py` writes `media/hero.gif` (6–15 s loop), `media/long.mp4` (30–60 s cut) and `media/chart.png`.

## Quick start

Needs [uv](https://docs.astral.sh/uv/). ffmpeg comes bundled through `imageio-ffmpeg`, so no system install is needed.

```bash
make setup                         # Python 3.12 env + headless render check (writes check.png)
make demo P=00-demo-kit            # render a project's demo into projects/00-demo-kit/media/
make new  P=03-bike-countersteer   # scaffold a new project
make test                          # tests for common/ and projects/*/tests/
```

The repo is a [uv workspace](https://docs.astral.sh/uv/concepts/projects/workspaces/): each project's `pyproject.toml` lists only the dependencies that project needs, and running inside a project folder syncs just those.

**Headless Linux / WSL:** `import common` sets `MUJOCO_GL=egl` when there's no display, so import `common` before `mujoco`. On macOS the default backend is used.
