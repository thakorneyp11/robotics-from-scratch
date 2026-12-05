# robotics-from-scratch

Robotics projects built from scratch, each ending in a demo: uncommon physics, problems from everyday life, and frontier methods. One folder per project, all rendered through one shared kit.

## Key demos

All in simulation (MuJoCo), on Pollen Robotics' [Microduck](https://github.com/pollen-robotics/microduck_rl), from [03 · duck-sprint-jump](projects/03-duck-sprint-jump).

| | | |
|---|---|---|
| ![walk back, sprint, jump 22.5 cm, forward roll, stand up, walk on](projects/03-duck-sprint-jump/media/roll/walkback_roll_22cm.gif) | ![the Microduck sprinting](projects/03-duck-sprint-jump/media/hero.gif) | ![standing head-throw jump over 20 cm](projects/03-duck-sprint-jump/media/jump0/standing_20cm_backlash.gif) |
| **[Jump a gap, roll out of the landing](projects/03-duck-sprint-jump#part-4--the-landing-roll).** The duck backs up, sprints and jumps a 22.5 cm gap, turns the landing into a forward roll to shed its speed, then stands up and walks on. | **[Running fast](projects/03-duck-sprint-jump).** A policy trained for nothing but speed: about 5× faster than the walk it started from. | **[The head-throw jump](projects/03-duck-sprint-jump#the-standing-head-throw-jump-where-the-head-comes-in).** Physics instead of stronger actuators: swinging the head, 38 % of the duck's mass, carries it over 20 cm from a standstill. |

## Projects

Each project's README is its full report: the question, how it was built, the measured result, what surprised us, and the commands to reproduce it. The GIF shows the result; open the report for the detail.

| # | Project | Result | Question |
|---|---|---|---|
| 01 | **[duck-brain](projects/01-duck-brain)**<br>[read the report →](projects/01-duck-brain/README.md) | <img src="projects/01-duck-brain/media/hero.gif" width="320" alt="Open Duck Mini v2 and the Microduck walking, each with its live sensor-to-motor stack"> | What happens between a walking robot's IMU and its motors, 50 times a second? Traced through two ducks: Open Duck Mini v2 and Pollen's Microduck |
| 02 | **[duck-jump](projects/02-duck-jump)**<br>[read the report →](projects/02-duck-jump/README.md) | <img src="projects/02-duck-jump/media/hero.gif" width="320" alt="the Microduck's high jump, one-foot landing and gap jump"> | How high and how far can a 0.74 kg robot duck jump? Pollen's Microduck learns three jumps: straight up, onto one foot, and across a gap |
| 03 | **[duck-sprint-jump](projects/03-duck-sprint-jump)**<br>[read the report →](projects/03-duck-sprint-jump/README.md) | <img src="projects/03-duck-sprint-jump/media/roll/walkback_roll_22cm.gif" width="320" alt="the duck backs up, sprints, jumps a 22.5 cm gap, rolls out of the landing, stands up and walks on"> | Can the Microduck sprint, jump a gap, land and get back up in one go? Part 1 sprints, Part 2 leaps, Part 3 jumps 25 cm, Part 4 rolls out of the landing and walks on |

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
