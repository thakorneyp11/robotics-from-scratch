# 03 · duck-sprint-jump

![hero](media/hero.gif)

**Question:** how fast can Pollen Robotics' [Microduck](https://github.com/pollen-robotics/microduck_rl) (0.74 kg) run on its real 1.0 A servo current limit, if a policy is trained for nothing but speed? Part one of the stunt: sprint for momentum, leap the bridge gap from [02 · duck-jump](../02-duck-jump), land in any pose, stand up. This part is the sprint.

**Build:**
- **What exists:** `sprint.py` holds every walk policy we have at forward commands up to 1.0 m/s. `momentum.py` checks whether a forward roll or 02's leap at the end of a run-up adds speed. Both run in 01's CPU BAM sim.
- **Three RL sprints** in mjlab + rsl_rl PPO (`rfs_sprint_tasks/`), 1500 iterations each with a checkpoint every 100. They are built on 02's JumpHigh cfg: groundcontact + ±1° backlash robot, BAM XL330 servos with a current limit.
  - **Warm start:** 01's VelStand retrain (iteration 2999), a walk-and-stand policy.
  - **Reward:** `sprint_progress` pays new forward ground of the whole-robot COM along the spawn heading. Only the record pays, so rocking and curving earn nothing. A small yaw-rate cost (−0.05·(rad/s)²) is the only other task term.
  - **Command:** constant twist vx 0.4, so the sprint is a triggered skill.
  - **`Rfs-Sprint-Any`** (1.0 A): any pose; the episode ends only on NaN.
  - **`Rfs-Sprint-Upright`** (1.0 A): the episode ends past 70° tilt.
  - **`Rfs-Sprint-Any-1A75`**: 1.75 A, mjlab's default.
- **Measured three ways:** a GPU eval (64 envs × one 5 s episode, `eval_sprint.py`), and CPU replays (3 seeds) in 01's sim in two settings (`sprint_replay.py`). The reference setting has no actuator delay; the training-like setting has a 3–6 physics-step command delay and a lagged joint velocity, as mjlab trains.
- **How it's scored:**
  - **Speed:** the best 1 s average of forward COM speed from a standing start.
  - **Best checkpoint:** the fastest in the training-like CPU sim, the one that tracks the GPU (`sprint_results.py`).
  - **Baseline:** the warm start itself, walking at its top trained command (0.4 m/s), measured the same three ways.
- **What caps it:** `limits.py` puts every servo's torque and speed against the XL330 envelope from BAM's own motor constants.

**Result:** about 5× faster than the walk it started from, and the 1.0 A current limit is what caps it. All numbers are medians; "CPU" means the training-like setting unless it says reference.

| top speed (m/s) | GPU | CPU | CPU reference (a burst, then a fall) |
|---|---|---|---|
| the warm start walking at 0.4 m/s, 1.0 A | 0.173 | 0.177 | 0.146 |
| fastest existing policy without a fall, 1.0 A (`sprint.py`) | | 0.378 (heading off 96°) | 0.332 |
| **sprint, any pose, 1.0 A** (best: iteration 700) | 0.806 | **0.874** | 0.437 |
| sprint, upright, 1.0 A (iteration 800) | 0.820 | 0.864 | 0.443 |
| sprint, any pose, 1.75 A (iteration 1499) | 1.256 | **1.357** | 0.797 |

- **Stable speed:** from iteration 500 on, the 1.0 A runs stay at 0.848–0.874 m/s (any pose) and 0.802–0.864 (upright) in the CPU sim. The 1.75 A run is still climbing at its last checkpoint (1.120–1.357 from iteration 500), so 1.357 m/s is a floor for that current, not its ceiling.
- **How 0.87 should be read:** it is the best found from a walking warm start, not the hardware's ceiling. The any-pose run never left an upright gait (median tilt 7.9° on the GPU), so a different start might find a different, possibly faster, gait.
- **Time and distance to top speed** (CPU): 90 % of top speed after 1.22 s and 0.82 m (any pose, 1.0 A), 1.20 s and 0.81 m (upright), and 1.34 s and 1.37 m (1.75 A). That is the 1 s average, so the instant speed got there up to 0.5 s sooner.
- **Gait:**
  - At 1.0 A both soles are off the floor 13–14 % of the time (CPU and GPU), a run with short flights. The warm-start walk never leaves the floor.
  - At 1.75 A it is 44–47 %, a bounding run.
- **Heading:** the run is not straight.
  - The median sideways offset after 5 s is −0.46 m (any pose, 1.0 A), +0.12 m (upright) and −2.0 m (1.75 A), CPU.
  - The heading change is +1°, +11° and −43°.
  - The yaw-rate cost alone does not hold the line, and a leap at the gap will need the run aimed.
- **What caps it at 1.0 A:** the motor's current limit (0.366 N·m), not its speed.
  - At the best any-pose sprint (CPU, seed 0) the knees sit on the torque–speed envelope 64 % and 51 % of the time, and the left hip pitch 50 %.
  - Their peak speeds, 9.1–11.8 rad/s, stay under the 12.5 rad/s where the supply voltage would start to bind.
  - The head's pitch and yaw servos also spend 45 % and 38 % of the sprint on their envelope (peak 11.0 and 12.1 rad/s). This was measured, but the reason was not studied.
- **At 1.75 A:** the joints reach 15.2 rad/s, past that run's 6.8 rad/s corner speed. The voltage line (back-EMF) becomes part of the limit.
- See `media/chart.png` and `media/limits.png`.

![chart](media/chart.png)

![limits](media/limits.png)

**Surprise:** the sprint only works with the servo latency it was trained with.
- **The two CPU settings disagree by about 2×.** In the reference setting every best sprint is a burst followed by a fall: the trunk is past 45° for 34–44 % of the 5 s.
- **`sim_ablation.py` isolates the cause** (any pose, 1.0 A, iteration 700, 3 seeds):
  - The integrator (Euler vs implicitfast) and the solver iterations change nothing; the trajectories are bit-identical.
  - The 3–6 step (15–30 ms) BAM command delay alone takes the reference setting from 0.437 to 0.786 m/s.
  - The one-step joint-velocity lag adds the rest, to 0.874.
- **What this means:**
  - The gait is fitted to that delay.
  - Whether the real robot would run it depends on its servo latency, which has not been measured here.
  - The robust fix is to train with the delay drawn from 0 to 6 steps.
- **The GPU and training-like CPU numbers agree** within 5–8 %, and the GPU sim is the one the policy learned in.

**What else was checked:**
- **The pilot gate** was set before the run: 300 iterations had to beat the warm start in the same GPU eval. It reached 0.789 vs 0.167 m/s, with no NaN episodes.
- **Every checkpoint** has an ONNX export ([1, 61] → [1, 14]), a probe check against the torch actor (max diff ~2e-7), and a metrics row.
- **Body friction:** the sprint robot's trunk, head and legs collide with MuJoCo's default friction (1.0), so an any-pose gait cannot slide for free.
- **Roll and leap after a run-up** (`momentum.py`, before any training):
  - Pollen's forward roll covers 51–59 cm in 2 s from any entry speed and exits at 0.22–0.27 m/s. It does not carry the run-up's momentum.
  - 02's leap, trained from standing, reaches less far after a run-up than from standing.
  - So the leap must be trained from the sprint's own states. That is the next step.

**Expert check:** at the real 1.0 A limit the Microduck's sprint is torque-limited at the knees: it spends about half the sprint on the servos' current ceiling, well below their speed limit. At 1.75 A it is at least 55 % faster (1.357 vs 0.874 m/s), until back-EMF starts to bind.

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
