# Projects

One folder per project, named `NN-slug`. The first digit of the number says which robot family a project belongs to, so each family has a band of ten and room to grow. Side quests sit at the end, in the 90s.

| Band | Family | What lives here |
|---|---|---|
| **0X** | Ducks | Small bipedal robot ducks: how their brains work, and the skills we train them from scratch. `00` is the shared demo kit every project renders through. |
| **1X** | Robot dogs | Quadrupeds, starting with the XGO dog. |
| **2X** | Humanoids | Full-size humanoids, starting with the Unitree G1. |
| **3X** | Autonomy and agents | Robots that explore a room on their own and take orders from AI agents. This band works across bodies, reusing policies from the bands above. |
| **9X** | Side quests | Fun one-off experiments that don't belong to a robot family. |

## Done

| # | Project | What it is |
|---|---|---|
| 00 | [demo-kit](00-demo-kit) | The shared `common/` kit: rendering, video, charts and the one visual style every project uses. |
| 01 | [duck-brain](01-duck-brain) | What happens between a walking robot's IMU and its motors, traced through two ducks (Open Duck Mini v2 and Pollen Robotics' Microduck), plus the [Duck Lab](https://duck-lab.thakorns.com) site to poke at them in the browser. |
| 02 | [duck-jump](02-duck-jump) | How high and how far the Microduck can jump: straight up, onto one foot, and across a gap it has to see first. |
| 03 | [duck-sprint-jump](03-duck-sprint-jump) | The Microduck sprints, jumps a gap, rolls out of the landing, stands up and walks on, built in four parts. |
| 21 | [humanoid-g1-dance](21-humanoid-g1-dance) | A Unitree G1 learns two dances for the MIT Media Lab robot hackathon 2026, and what it took to keep it upright on rough floors, under shoves and with late sensors. |
| 91 | [desk-derby](91-desk-derby) | Five office objects (a laptop, an office chair, a stapler, a filing cabinet, a cardboard box) learn to race using only their own motors. |

Each project's own README is its full report: the question, how it was built, the measured result, what surprised us, and how to reproduce it.

## Coming soon

These are plans, not results. Names and numbers may change when the work starts.

- **More duck tracks (04+).** Further skills for the Microduck, continuing from 03.
- **XGO robot dog (1X).** Bring up the XGO in simulation, then train its gaits and skills with RL from scratch.
- **More Unitree G1 (20, 22 to 25).** 20 takes the G1's anatomy apart. After the dance: balance, getting up after a fall, walking and parkour, then copying human motion.
- **Autonomous explorers (3X).** A dog, a duck or a humanoid that explores and maps a room by itself, with an interface so robot-use agents can send it tasks.
- **More side quests (9X).** Desk Derby Part 2 (sumo) and Part 3 (a brawl), and whatever else turns up.

## Adding a project

```bash
make new P=NN-slug    # copies projects/_template
```

Pick the next free number in the right band. See the root [README](../README.md) for setup and the project contract (`demo.py` writes `media/hero.gif`, `media/long.mp4` and `media/chart.png`).
