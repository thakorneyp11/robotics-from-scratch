# 03 · duck-sprint-jump

![hero](media/hero.gif)

**Question:** how fast can Pollen Robotics' [Microduck](https://github.com/pollen-robotics/microduck_rl) (0.74 kg) run on its real 1.0 A servo current limit, if a policy is trained for nothing but speed? Part one of the stunt: sprint for momentum, leap the bridge gap from [02 · duck-jump](../02-duck-jump), land in any pose, stand up. This part is the sprint.

**Build:**
- **What exists:** `sprint.py` holds every walk policy we have at forward commands up to 1.0 m/s. `momentum.py` checks whether a forward roll or 02's leap at the end of a run-up adds speed. Both run in 01's CPU BAM sim.
- **Three RL sprints** in mjlab + rsl_rl PPO (`rfs_sprint_tasks/`), warm-started from 01's VelStand, 1500 iterations with a checkpoint every 100. They are built on 02's JumpHigh cfg: groundcontact + ±1° backlash robot, BAM XL330 servos with a current limit.
  - **Reward:** `sprint_progress` pays new forward ground of the whole-robot COM along the spawn heading. Only the record pays, so rocking and curving earn nothing. A small yaw-rate cost holds the line.
  - **Command:** constant twist vx 0.4, so the sprint is a triggered skill.
  - **`Rfs-Sprint-Any`** (1.0 A): any pose; the episode ends only on NaN.
  - **`Rfs-Sprint-Upright`** (1.0 A): the episode ends past 70° tilt.
  - **`Rfs-Sprint-Any-1A75`**: 1.75 A, mjlab's default.
- **Measured three ways:** a GPU eval (64 envs × one 5 s episode, `eval_sprint.py`), and CPU replays (3 seeds) in 01's sim in two settings (`sprint_replay.py`). The reference setting has no actuator delay; the training-like setting has a 3–6 physics-step command delay and a lagged joint velocity, as mjlab trains.
  - **Best checkpoint:** the one whose slower CPU sim is fastest (`sprint_results.py`).
  - **Speed:** the best 1 s average of forward COM speed from a standing start.
- **What caps it:** `limits.py` puts every servo's torque and speed against the XL330 envelope from BAM's own motor constants.

**Result:** about 4× faster than the walk, and the 1.0 A current limit is what caps it. All numbers are medians; "CPU" is the training-like setting unless it says reference.

| top speed (m/s) | GPU | CPU | CPU reference |
|---|---|---|---|
| velstand walk at its top command (0.4), 1.0 A | 0.173 | 0.210 | 0.174 |
| fastest existing policy without a fall, 1.0 A (`sprint.py`) | | 0.378 (heading off 96°) | 0.332 |
| **sprint, any pose, 1.0 A**: best (iteration 200) / peak per sim | 0.737 / 0.820 (it 900) | 0.759 / **0.874** (it 700) | 0.588 (it 200) |
| sprint, upright, 1.0 A: best (300) / peak | 0.783 / 0.822 (900) | 0.814 / 0.864 (800) | 0.576 (300) |
| sprint, any pose, 1.75 A: best (1000) / peak | 1.114 / 1.256 (1499) | 1.295 / **1.357** (1499) | 0.834 (1000) |

- **Time and distance to top speed:** the best checkpoints reach 90 % of top speed after 1.26 s and 0.74 m (any pose, 1.0 A, CPU), 1.16 s and 0.75 m (upright), and 1.3 s and 1.27 m (1.75 A). That is the 1 s average, so the instant speed got there up to 0.5 s sooner.
- **Gait:**
  - At 1.0 A both soles leave the floor 7.6–10 % of the time. That is a run with short flights; the walk never leaves the floor.
  - At 1.75 A the duck is airborne 41–42 % of the time (CPU and GPU), a bounding run.
  - **Given any pose, the 1.0 A policy chose to stay upright:** median tilt 4° (GPU), the same gait as the upright run.
- **What caps it at 1.0 A:** the motor's current limit (0.366 N·m), not its speed.
  - At the best sprint (CPU, seed 0) the knees sit on the torque–speed envelope 60 % and 48 % of the time.
  - Their peak speed is 10.5–10.8 rad/s, under the 12.5 rad/s where the supply voltage would start to bind.
  - The head's yaw servo is on its envelope 38 % of the time: the head swings to balance the trunk, like arms in a human sprint.
- **At 1.75 A:** the joints reach 14.3 rad/s, past that run's 6.8 rad/s corner. The voltage line (back-EMF) becomes part of the limit.
- See `media/chart.png` and `media/limits.png`.

![chart](media/chart.png)

![limits](media/limits.png)

**Surprise:** the sprint's speed depends on the servo latency it was trained with.
- **The two CPU settings disagree.** At 1.0 A the best checkpoint runs 0.759 m/s in the training-like setting but 0.588 in the reference one. At the last checkpoints the reference setting runs about 0.42 m/s.
  - In the reference setting the duck falls part-way: the trunk is past 45° for 17 % of the sprint at the best checkpoint, and for 44 % at 1.75 A.
  - In the training-like setting it never tips that far.
- **`sim_ablation.py` isolates the cause** (iteration 700, 1.0 A, 3 seeds):
  - The integrator (Euler vs implicitfast) and the solver iterations change nothing; the trajectories are bit-identical.
  - The 3–6 step (15–30 ms) BAM command delay alone takes the reference setting from 0.437 to 0.786 m/s.
  - The one-step joint-velocity lag adds the rest, to 0.874.
- **What this means:**
  - The policy has learned a gait timed to that delay. Without it, it hits the joints too early and stumbles.
  - Which number the real robot would see depends on its actual servo latency, which has not been measured here.
  - The robust fix is to train with the delay drawn from 0 to 6 steps.
- **The GPU and training-like CPU numbers agree** within 3–7 % at 1.0 A. The GPU sim is the one the policy learned in.

**What else was checked:**
- **The pilot gate** was set before the run: 300 iterations had to beat velstand in the same GPU eval. It reached 0.789 vs 0.162 m/s, with no NaN episodes.
- **Every checkpoint** has an ONNX export ([1, 61] → [1, 14]), a probe check against the torch actor (max diff ~2e-7), and a metrics row.
- **Body friction:** the sprint robot's trunk, head and legs collide with MuJoCo's default friction (1.0), so an any-pose gait cannot slide for free.
- **Roll and leap after a run-up** (`momentum.py`, before any training):
  - Pollen's forward roll covers 51–59 cm in 2 s from any entry speed and exits at 0.22–0.27 m/s. It does not carry the run-up's momentum.
  - 02's leap, trained from standing, reaches less far after a run-up than from standing.
  - So the leap must be trained from the sprint's own states. That is the next step.

**Expert check:** at the real 1.0 A limit the Microduck's speed is torque-limited at the knees: the policy spends about half the sprint on the servos' current ceiling, well below their speed limit. Raising the current to 1.75 A buys about 55 % more peak speed (1.357 vs 0.874 m/s), until back-EMF starts to bind.

Compute: three runs of 1500 PPO iterations (4096 envs) at 3289–3340 s each on an RTX 4080, plus a 300-iteration pilot (657 s).

```bash
make demo P=03-duck-sprint-jump
```

`demo.py` only renders. It needs the training exports and measurements first:

```bash
P=../01-duck-brain/vendor/microduck_rl/.venv/bin/python
$P train_sprint.py --task sprint_any_1a0 --launch           # or gpu_queue.sh <tasks...>
uv run --no-sync python sprint_results.py --gpu             # GPU evals, CPU replays, report
uv run --no-sync python sim_ablation.py --iter 700          # which sim setting matters
uv run --no-sync python demo.py --deliverables              # all media
uv run --no-sync python package.py                          # data/package/*.zip
```
