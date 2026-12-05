# robotics-from-scratch

Robotics projects built from scratch, each ending in a demo: uncommon physics, problems from everyday life, and frontier methods. One folder per project, all rendered through one shared kit.

## Key demos

All in simulation (MuJoCo), on Pollen Robotics' [Microduck](https://github.com/pollen-robotics/microduck_rl), from [03 · duck-sprint-jump](projects/03-duck-sprint-jump).

| | | |
|---|---|---|
| ![walk back, sprint, jump 22.5 cm, forward roll, stand up, walk on](projects/03-duck-sprint-jump/media/roll/walkback_roll_22cm.gif) | ![the Microduck sprinting](projects/03-duck-sprint-jump/media/hero.gif) | ![standing head-throw jump over 20 cm](projects/03-duck-sprint-jump/media/jump0/standing_20cm_backlash.gif) |
| **[Jump a gap, roll out of the landing](projects/03-duck-sprint-jump#part-4--the-landing-roll).** The duck backs up, sprints and jumps a 22.5 cm gap, turns the landing into a forward roll to shed its speed, then stands up and walks on. | **[Running fast](projects/03-duck-sprint-jump).** A policy trained for nothing but speed: about 5× faster than the walk it started from. | **[The head-throw jump](projects/03-duck-sprint-jump#the-standing-head-throw-jump-where-the-head-comes-in).** Physics instead of stronger actuators: swinging the head, 38 % of the duck's mass, carries it over 20 cm from a standstill. |

## Projects

| # | Project | Question | Demo |
|---|---|---|---|
| 01 | [duck-brain](projects/01-duck-brain) | What happens between a walking robot's IMU and its motors, 50 times a second? Traced through two ducks: Open Duck Mini v2 and Pollen's Microduck | [GIF](projects/01-duck-brain/media/hero.gif) · [chart](projects/01-duck-brain/media/chart.png) · stack maps: [Open Duck](projects/01-duck-brain/media/open/stack_map.png), [Microduck](projects/01-duck-brain/media/micro/stack_map.png) |
| 02 | [duck-jump](projects/02-duck-jump) | How high and how far can a 0.74 kg robot duck jump? Pollen's Microduck learns three jumps: straight up, onto one foot, and across a gap | [GIF](projects/02-duck-jump/media/hero.gif) · [chart](projects/02-duck-jump/media/chart.png) |
| 03 | [duck-sprint-jump](projects/03-duck-sprint-jump) | Can the Microduck chain a sprint, a leap across a gap, a landing and a get-up into one stunt? Part 1 sprints, Part 2 leaps, Part 3 jumps 25 cm, Part 4 lands into a forward roll and walks on | [running fast](projects/03-duck-sprint-jump/media/hero.gif) · [head-throw jump](projects/03-duck-sprint-jump/media/jump0/standing_20cm_backlash.gif) · [jump a gap, roll, walk on](projects/03-duck-sprint-jump/media/roll/walkback_roll_22cm.gif) |

## Layout

```
common/               shared demo kit: render · video · theme · scene · compose · cards
projects/NN-name/     one project: demo.py, README.md, pyproject.toml (its own deps), media/
scripts/              render check, project scaffolding
tests/                tests for common/ (a project's own tests: projects/NN-name/tests/)
```

Every `projects/NN-name/demo.py` writes `media/hero.gif` (6–15 s loop), `media/long.mp4` (30–60 s cut) and `media/chart.png`.

## Quick start

Needs [uv](https://docs.astral.sh/uv/). ffmpeg comes bundled through `imageio-ffmpeg`, so no system install is needed.

```bash
make setup                         # Python 3.12 env + headless render check (writes check.png)
make demo P=00-demo-kit            # render a project's demo into projects/00-demo-kit/media/
make new  P=04-my-project          # scaffold a new project
make test                          # tests for common/ and projects/*/tests/
```

The repo is a [uv workspace](https://docs.astral.sh/uv/concepts/projects/workspaces/): each project's `pyproject.toml` lists only the dependencies that project needs, and running inside a project folder syncs just those.

**Headless Linux / WSL:** `import common` sets `MUJOCO_GL=egl` when there's no display, so import `common` before `mujoco`. On macOS the default backend is used.
