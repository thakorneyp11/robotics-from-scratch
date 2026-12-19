# 21 · humanoid-g1-dance

![A grid of simulated Unitree G1 robots. On the left, the dance to copy; on the right, our policy in six test settings, with orange arrows where it is shoved](media/hero.gif)

*The first 15 seconds of Temple: the dance on the left, our final policy in the six test settings on the right. Orange marks what the test does to it. It stands on one leg in four settings and keeps both feet down in the two with shoves.*

**Question:** can one small network get a Unitree G1 humanoid through a whole dance, on a rough floor, with shoves and with sensors that arrive late?

This is our own work from the MIT Media Lab robot hackathon 2026, cleaned up and measured again. There were two dances: **Street** (22 s), then **Temple** (34 s), where the robot has to stand on its left leg for seven seconds. Everything here is simulation. The final result is our latest model, the joined Temple policy in Phase 4.

**Build:**
- **The task:** one ONNX network, 80 numbers in (gyro, gravity, joints, a clock, its own last action), 23 joint targets out, 40 times a second. No memory is allowed between ticks.
- **The score:** the organizers' evaluator gives up to 100 points for joint angles (45), getting to the end (20), body tilt (15), the right feet on the floor (10) and not sliding (10).
- **Our trainer** ([`trainer/`](trainer/README.md)): PPO on 4,096 simulated robots at a time, on one GPU. The network starts from the dance's own poses and learns the corrections. Every 100 rounds it is exported and scored by the evaluator we would be judged with.
- **Our tests** (`experiments/measure/`): hundreds of unseen worlds per policy, because the 12 to 24 practice runs can't tell a policy that falls 2 % of the time from one that falls 10 %.

### What the tests do to the robot

| Setting | What happens | When |
|---|---|---|
| Baseline | Nothing | |
| Practice A and B | Shoves: the body suddenly moves sideways at 0.13 (A) or 0.22 m/s (B), in a random direction | every 2.5 s |
| | Less grip (0.82 and 0.65 instead of 0.90), small raised tiles up to 10 and 16 mm under the start, weaker motors, a heavier body, noisier sensors | all the time |
| Harder than B (ours, Street) | The same with shoves of 0.27 m/s, grip 0.58 and tiles up to 19 mm | as above |
| Entry stance (Temple) | Starts with the shoulders, elbows and knees out of place | at 0 s |
| Sensor delay (Temple) | Gyro, gravity and joint readings arrive 25 ms late; grip 0.80 | all the time |
| Support transfer (Temple) | An upward pull of 5 % of its weight that fades out, then a 0.055 m/s nudge as it shifts onto one leg; grip 0.72 | 0 to 0.5 s, then 3.8 s |

The floor itself never moves; it is slippery and uneven. In the films an arrow is a shove, a nudge or the pull, and its length follows the strength; a shove from behind is drawn in front of the robot, where you can see it. A shinier floor has less grip. A white streak is a loaded foot sliding faster than 3 cm/s, where the score starts to drop. Those slides come mostly from the dance's own steps: in these runs the final policies slide about as much in Baseline as on the slippery floors.

## Phase 1: Street, or train on the world you are tested in

| Setup, each trained on from the one before | Practice B | Harder than B |
|---|---|---|
| 1. Worlds drawn at random, round 1,600 | 5 | 59 |
| 2a. Worlds that get hard on everything together, round 300 | 6 | 28 |
| 2b. Plus a wider turn reward and off-balance starts, round 300 | 3 | 30 |
| 2c. Plus a computed turn to copy, round 300 | 2 | 18 |
| 2c, trained longer, round 1,000 | 0 | 3 |

Falls in 96 runs (24 worlds, 4 starting points), same worlds for every policy. Practice B is the organizers' hardest practice setting; "Harder than B" is ours.

![Street at six stages of training, all in the same harder world: the first four fall, the last two keep dancing](media/street-training.gif)

*One world, six stages of training. Rounds are counted from the very start: 1,900 is setup 2a at its round 300, and 3,200 is 2c at its round 1,000. The first two are down within 1.2 s. Under each title: how many of 96 runs it finished in this setting. The world is the first where every stage does what it did in most of its runs.*

![Falls in the harder setting for the five Street policies](media/street.png)

- **The first policy danced, but broke under shoves.** Its training worlds drew friction, weight, motor strength and roughness separately, so few of them were hard on everything at once, as the test was. Making them get harder together cut the falls from 59 to 28.
- **The robot starts facing the wrong way** for the dance and has to turn in the opening stand. Rewarding the turn did not work, twice. Computing a simple stepping pattern for it to copy did (2c).
- **On fresh worlds** (200 runs per setting, used once), round 1,000 of experiment 1 against round 1,000 of 2c: 22 falls against 1 in Practice B, and 103 against 14 in the harder setting.
- The changes came close together and each setup was trained once, so these numbers don't say how much each change did on its own.

![The final Street policy in the four test settings, with the shoves drawn as orange arrows](media/street-tests.gif)

*The final Street policy in all four settings. It takes every shove and keeps dancing.*

## Phase 2: biased sensors and late motors

A real robot's sensors are slightly off and its commands arrive late. We fine-tuned the finished Street policy with a constant sensor bias, with bias and late actions, and with disturbed starting poses on top, then tested each in mid-dance.

![Falls with biased sensors and late actions, for six policies](media/robust.png)

- **Practising with late actions is what helped.** The policy we started from fell in 134 of 180 runs. Bias alone left 126; bias with late actions left 21. A second training seed repeated the drop (33).
- **Disturbed starts didn't help.** Runs that begin with a nudge fell about as often as before (25 against 26 of 180).

## Phase 3: Temple, or a good score without the step

Our first strong Temple policy finished 790 of 804 runs on unseen worlds and scored 95.82. It also **never lifted its right foot**: 0 of 241 runs in every setting. The one-leg stand is about a fifth of the dance, so skipping it costs a few contact points, while trying it and falling costs the rest of the run.

Rewards for lifting the foot didn't fix that. Some runs looked as if they did, until we checked the forces and saw the robot catching itself on the other foot. What worked was to practise the stand on its own and add the lead-in backwards:

1. Hold the pose, starting already on one leg.
2. The same from disturbed poses.
3. Start just before the weight shift.
4. Start from the beginning of the dance.

![Share of one-leg stands held over training, from the exact pose and from disturbed ones](media/hold.png)

The first drill held 0 % of its stands at round 300, 64 % at round 500 and 97 % at round 1,000, but from doubly disturbed poses only 13 %. After the fourth drill the policy held 100 % of its stands from the dance's own start (256 stands each, on the version of the dance's path these drills were trained on).

![Temple at six stages of training: it falls, then finishes with both feet down, then learns the one-leg stand but falls after it, then does both](media/temple-training.gif)

*Temple in Baseline, where nothing is random. Under each title, out of 201 standing starts in the six settings: how many it finished, and in how many it held the one-leg stand (right foot off the floor for at least 230 of its 233 ticks). Round 0 is Street's policy. By round 1,000 it finishes every run and never lifts its foot. Rounds are counted from the start, so 5,700 is the end of the four drills: it holds the stand, then falls. The drills ended at 10.8 s, with the stand, so it never practised what follows. The joined policy of Phase 4 does both.*

## Phase 4: one file that knows who should lead

The drilled policy could lift but was easy to push over; another, trained on wider settings, was sturdy but never lifted. The rules allow one network. So [`experiments/join/graph.py`](experiments/join/graph.py) packs four policies into one ONNX graph and decides, from the 80 inputs alone, who leads:

| Seconds | Part | Leads while |
|---|---|---|
| 3.5 to 10.9 | lift: the one-leg stand | the robot is close to states the lift was trained on |
| 10.9 to the end | cross: right foot in front, heel to toe | close to its own states, or landing after a lift |
| 8.3 to 13.3 | a fourth policy, for runs that start at 8.3 s | the run began there, and close to its own states |
| otherwise | wide: both feet down, sturdy | always |

"Close" is a distance to the average state at that tick, scaled by how much good runs vary. Control blends over, so there is no jump when the robot strays.

![How often each policy holds the one-leg stand, by setting](media/chart.png)

The chart counts the one-leg stand alone, in 48 worlds per setting. The table counts the whole step and a finished dance, in 40 other worlds per setting.

**Final result**, on worlds opened once, after the joined file was frozen:

| Policy | Technical score | Finished | Finished, our Hard setting | Did the lift and the cross, then finished* |
|---|---|---|---|---|
| Two-feet policy | 95.82 | 790 of 804 | 118 of 160 | 0 |
| Wide | 96.05 | 797 of 804 | 147 of 160 | 0 |
| Earlier joined file | 96.34 | 792 of 804 | 152 of 160 | 114 |
| **Joined file (our latest model)** | 96.99 | 797 of 804 | 150 of 160 | 114 |

*Of the 201 standing starts in the six practice settings. The earlier joined file had no fourth policy.

- **The joined file scores as well as the sturdy policy and also dances.** In the calm settings it did the whole step in 81 of 81 standing starts, and in 33 of 40 with late sensors.
- **It doesn't dance under shoves.** In Practice A and B it did the step in 0 of 80. It puts the foot down and carries on, which is what the hand-over is for, but it isn't the dance.

## Surprise: it was facing the wrong way

Every Temple policy lost 2 to 3 of its 15 tilt points, however well it balanced. The evaluator compares the body's lean with the dance's **in world directions**. Our robots start at heading 0°, while the dance faces 117° to 129°. A robot that leans exactly as the dance does, but faces elsewhere, leans the wrong way.

![Tilt points as each policy faced, and with its lean turned to the dance's heading](media/heading.png)

Turning each recorded lean to the dance's heading, and changing nothing else, lifts the tilt score from 12.19–12.85 to 14.44–14.53. Two limits on that:

- It is arithmetic on one recorded run per policy, not a policy that turns.
- It is clearest for the joined policy, whose best single turn (95°) falls inside the roughly 90° to 120° it was off by. The other three would score even more turned right round (180°), so part of their loss is that they lean differently from the dance, not only that they face elsewhere.

We found it late: our own rebuild of the dance's path had the heading wrong between the known poses, so training had been told the wrong thing too.

## What we would keep

- **Look at the motion, not just the score.** The policy with the fewest risks scored well by leaving out the hardest step.
- **Confirm on worlds that played no part in choosing.** We kept separate seeds to train, to pick and to score.
- **When a reward doesn't teach it, change the starting point.** Both the turn and the one-leg stand came from something to copy or a smaller exercise, not from more reward.
- **Write down what loses points, per tick.** The heading error had been visible in the tilt score all along.

## What is not here

- **The organizers' kits** (evaluator, dance reference, settings): they have no licence we could pass on. Put the Street kit in `vendor/kit-R1` and the Temple kit in `vendor/kit-R2`.
- **Our policy files:** each carries the organizers' dance inside it as a table of poses. `policies.json` lists them with their sha256, and the scripts refuse any other file.
- **Our teammates' models and code**, and any result that depends on them.

So `make demo` needs the kits and the policies; without them you can read the code, run the tests for the joiner, and redraw the charts from `results/`.

```bash
uv run --no-sync python -m experiments.review.charts             # the charts, from results/*.json
uv run --no-sync python -m experiments.measure.temple            # re-score: also street, robust, stand, heading, "progress temple"
uv run --no-sync python -m experiments.join.pair7                # rebuild the joined file, compare it with the saved one
uv run --no-sync python -m experiments.review.record street      # record the filmed runs; then: temple
uv run --no-sync python -m experiments.review.grids street-tests # one film; also temple-tests, street-training, temple-training
make demo P=21-humanoid-g1-dance                                 # from the repo root
```

The robot model and meshes in the films are Unitree's G1 (BSD 3-Clause, © Unitree Robotics).
