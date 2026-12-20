# robotics-from-scratch

Robotics projects built from scratch, each ending in a demo: uncommon physics, problems from everyday life, and frontier methods. One folder per project, all rendered through one shared kit.

## Key demos

All in simulation (MuJoCo), on Pollen Robotics' [Microduck](https://github.com/pollen-robotics/microduck_rl), from [03 · duck-sprint-jump](projects/03-duck-sprint-jump).

| | | |
|---|---|---|
| ![walk back, sprint, jump 22.5 cm, forward roll, stand up, walk on](projects/03-duck-sprint-jump/media/roll/walkback_roll_22cm.gif) | ![the Microduck sprinting](projects/03-duck-sprint-jump/media/hero.gif) | ![standing head-throw jump over 20 cm](projects/03-duck-sprint-jump/media/jump0/standing_20cm_backlash.gif) |
| **[Jump a gap, roll out of the landing](projects/03-duck-sprint-jump#part-4--the-landing-roll).** The duck backs up, sprints and jumps a 22.5 cm gap, turns the landing into a forward roll to shed its speed, then stands up and walks on. | **[Running fast](projects/03-duck-sprint-jump).** A policy trained for nothing but speed: about 5× faster than the walk it started from. | **[The head-throw jump](projects/03-duck-sprint-jump#the-standing-head-throw-jump-where-the-head-comes-in).** Physics instead of stronger actuators: swinging the head, 38 % of the duck's mass, carries it over 20 cm from a standstill. |

## Projects

The full list, including side quests and what's coming next, is in [projects/README.md](projects/README.md). Each project's README is its full report: the question, how it was built, the measured result, what surprised us, and the commands to reproduce it. The GIF shows the result; open the report for the detail.

| # | Project | Result | Question |
|---|---|---|---|
| 01 | **[duck-brain](projects/01-duck-brain)** | <img src="projects/01-duck-brain/media/hero.gif" width="320" alt="Open Duck Mini v2 and the Microduck walking, each with its live sensor-to-motor stack"> | What happens between a walking robot's IMU and its motors, 50 times a second? Traced through two ducks: Open Duck Mini v2 and Pollen's Microduck<br>[read the report →](projects/01-duck-brain/README.md) |
| 02 | **[duck-jump](projects/02-duck-jump)** | <img src="projects/02-duck-jump/media/hero.gif" width="320" alt="the Microduck's high jump, one-foot landing and gap jump"> | How high and how far can a 0.74 kg robot duck jump? Pollen's Microduck learns three jumps: straight up, onto one foot, and across a gap<br>[read the report →](projects/02-duck-jump/README.md) |
| 03 | **[duck-sprint-jump](projects/03-duck-sprint-jump)** | <img src="projects/03-duck-sprint-jump/media/roll/walkback_roll_22cm.gif" width="320" alt="the duck backs up, sprints, jumps a 22.5 cm gap, rolls out of the landing, stands up and walks on"> | Can the Microduck sprint, jump a gap, land and get back up in one go? Part 1 sprints, Part 2 leaps, Part 3 jumps 25 cm, Part 4 rolls out of the landing and walks on<br>[read the report →](projects/03-duck-sprint-jump/README.md) |
| 10 | **[dog-anatomy](projects/10-dog-anatomy)** | <img src="projects/10-dog-anatomy/media/joints.gif" width="320" alt="every joint of the XGO robot dog moving through its range, one at a time, with its servo number, name and angle"> | What is a small wheel-legged robot dog (the XGO-mini2SW) made of, and can it get back up after a fall? Every kind of joint over the range it has in the model, the factory app and voice AI, and how little servo torque a get-up needs, in simulation<br>[read the report →](projects/10-dog-anatomy/README.md) |
| 11 | **[dog-balance](projects/11-dog-balance)** | <img src="projects/11-dog-balance/media/hero.gif" width="320" alt="four simulated XGO robot dogs on the same tilting board, shoved by orange arrows: two fall, the trained policy and the hand-written controller stay up"> | Can a small robot dog keep its feet on a board that tilts under it, while being shoved? Its factory balance mode, a controller written by hand and a policy we trained, on the same worlds, in simulation<br>[read the report →](projects/11-dog-balance/README.md) |
| 12 | **[dog-fall-recover](projects/12-dog-fall-recover)** | <img src="projects/12-dog-fall-recover/media/shoves.gif" width="320" alt="the same simulated XGO robot dog twice, shoved three times: with balance alone it falls at the second shove and stays down; with the catch and the get-up it catches itself, later rolls over, and stands up slowly both times"> | Can a small robot dog catch its fall, and then get up the way a person does: slowly, without thrashing? A calm motion found by search, a policy trained to correct it, and a community policy to compare with, in simulation<br>[read the report →](projects/12-dog-fall-recover/README.md) |
| 20 | **[humanoid-g1-anatomy](projects/20-humanoid-g1-anatomy)** | <img src="projects/20-humanoid-g1-anatomy/media/effort.gif" width="320" alt="a Unitree G1 doing Gangnam Style in simulation, each part glowing with the load on its joint"> | What is a Unitree G1 made of, and which joint runs out of strength first? Every joint, motor and limit, the factory software, and the load on each joint in walks and dances<br>[read the report →](projects/20-humanoid-g1-anatomy/README.md) |
| 21 | **[humanoid-g1-dance](projects/21-humanoid-g1-dance)** | <img src="projects/21-humanoid-g1-dance/media/hero.gif" width="320" alt="a grid of Unitree G1 robots doing the same dance in six test settings, with orange arrows where they are shoved"> | Can one small network get a Unitree G1 through a whole dance, shoves and all? Our work from the MIT Media Lab robot hackathon 2026, in four phases<br>[read the report →](projects/21-humanoid-g1-dance/README.md) |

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

## Credits and licence

- **Code:** Apache-2.0 (see [LICENSE](LICENSE)).
- **Media in `projects/*/media/`:** [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
- **Pollen Robotics' Microduck** ([microduck](https://github.com/pollen-robotics/microduck), [microduck_rl](https://github.com/pollen-robotics/microduck_rl), [microduck-policies](https://github.com/pollen-robotics/microduck-policies)): code and policies under Apache-2.0. The 3D meshes are © Pollen Robotics under CC BY-NC-SA 4.0.
- **Open Duck Mini v2** ([apirrone/Open_Duck_Mini](https://github.com/apirrone/Open_Duck_Mini), Apache-2.0, and its runtime and playground repos): their own licences apply to the cloned code, meshes and policies.
- **Luwu Dynamics' XGO-mini2SW** ([luwu_mjlab](https://github.com/LuwuDynamics/luwu_mjlab), [xgodog_firmware](https://github.com/LuwuDynamics/xgodog_firmware)): the robot model and protocol document copied into [projects/10-dog-anatomy](projects/10-dog-anatomy), and the firmware's balance mode rewritten in Python in [projects/11-dog-balance](projects/11-dog-balance), are under Apache-2.0.
- **robomotic/XGO** ([Hugging Face](https://huggingface.co/robomotic/XGO)): the get-up policy that [projects/12-dog-fall-recover](projects/12-dog-fall-recover) compares with, Apache-2.0.
- **Unitree G1** model and meshes, in the media of 20 and 21: © Unitree Robotics, BSD 3-Clause. 20 also films and measures Unitree's walking and dance controllers from [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) (Apache-2.0). None of these files are in this repo.
