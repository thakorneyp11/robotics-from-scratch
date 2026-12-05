# robotics-from-scratch

Robotics projects built from scratch, each ending in a demo: uncommon physics, problems from everyday life, and frontier methods. One folder per project, all rendered through one shared kit. Tagged `#RoboticsFromScratch`.

## Latest demos

All in simulation (MuJoCo), on Pollen Robotics' [Microduck](https://github.com/pollen-robotics/microduck_rl) unless noted.

| | |
|---|---|
| ![03 · walk back, sprint, jump 22.5 cm, forward roll, stand up, walk on](projects/03-duck-sprint-jump/media/roll/walkback_roll_22cm.gif) | ![03 · walk back, sprint, jump 25 cm](projects/03-duck-sprint-jump/media/jump/walkback_25cm.gif) |
| **[03 · Part 4, the landing roll](projects/03-duck-sprint-jump#part-4--the-landing-roll).** Walk back, sprint, jump 22.5 cm, land into a forward roll, stand up and walk on, at 1.75 A. | **[03 · Part 3, the jump at 25 cm](projects/03-duck-sprint-jump#part-3--the-jump-at-25-cm).** Walk back, sprint and jump a 25 cm gap at 1.75 A. |
| ![03 · standing head-throw leap over 20 cm](projects/03-duck-sprint-jump/media/jump0/standing_20cm_backlash.gif) | ![03 · walk back, sprint, leap 22.5 cm](projects/03-duck-sprint-jump/media/leap/walkback_22cm.gif) |
| **[03 · the head-throw jump](projects/03-duck-sprint-jump#the-standing-head-throw-jump-where-the-head-comes-in).** Standing at the edge, swinging the head clears 20 cm and stays. | **[03 · Part 2, the leap](projects/03-duck-sprint-jump#part-2--the-leap).** The first walk-back, sprint and leap over 22.5 cm. |
| ![02 · duck-jump](projects/02-duck-jump/media/hero.gif) | ![01 · Open Duck Mini v2 and Microduck with their live sensor-to-motor stacks](projects/01-duck-brain/media/hero.gif) |
| **[02 · duck-jump](projects/02-duck-jump).** A high jump, a one-foot landing, and a gap jump it has to see first. | **[01 · duck-brain](projects/01-duck-brain).** Open Duck Mini v2 and the Microduck, with their live sensor-to-motor stacks. |

## Projects

| # | Project | Question | Demo |
|---|---|---|---|
| 01 | [duck-brain](projects/01-duck-brain) | What happens between a walking robot's IMU and its motors, 50 times a second? Traced through two ducks: Open Duck Mini v2 and Pollen's Microduck | [GIF](projects/01-duck-brain/media/hero.gif) · [chart](projects/01-duck-brain/media/chart.png) · stack maps: [Open Duck](projects/01-duck-brain/media/open/stack_map.png), [Microduck](projects/01-duck-brain/media/micro/stack_map.png) |
| 02 | [duck-jump](projects/02-duck-jump) | How high and how far can a 0.74 kg robot duck jump? Pollen's Microduck learns three jumps: straight up, onto one foot, and across a gap | [GIF](projects/02-duck-jump/media/hero.gif) · [chart](projects/02-duck-jump/media/chart.png) |
| 03 | [duck-sprint-jump](projects/03-duck-sprint-jump) | Can the Microduck chain a sprint, a leap across a gap, a landing and a get-up into one stunt? Part 1 sprints, Part 2 leaps, Part 3 jumps 25 cm, Part 4 lands into a forward roll and walks on | [Part 4 GIF](projects/03-duck-sprint-jump/media/roll/walkback_roll_22cm.gif) · [Part 4 chart](projects/03-duck-sprint-jump/media/roll/landing_roll_chart.png) · [Part 3 GIF](projects/03-duck-sprint-jump/media/jump/walkback_25cm.gif) · [sprint GIF](projects/03-duck-sprint-jump/media/hero.gif) |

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
