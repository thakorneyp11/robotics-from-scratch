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

Compute: three runs of 1500 PPO iterations (4096 envs) at 3271–3320 s each on an RTX 4080, plus a 300-iteration pilot (640 s). Every compute line here is the wall time to a run's last iteration, from its `metrics.jsonl` (`readme_charts.py` prints them).

## Part 2 · the leap

![the 1.75 A leap: walk back, sprint, leap 22.5 cm](media/leap/walkback_22cm.gif)

*The whole stunt at 1.75 A (the XL330's factory current limit; the real Microduck runs at 1.0 A): walk back about 0.93 m from the edge, sprint, leap 22.5 cm, land on the right foot. Afterwards it tips onto its side (max tilt 138° in the 2 s after landing). It is the one clean landing in 96 walk-back trials at this width (`review_candidates.py`, A8).*

**Question:** chained to that sprint, how wide a gap can a trained leap cross, landing in any pose and staying on the far platform? And can the duck know its own limit: walk back to the run-up it needs, or refuse?

**Build:**
- **The stunt** (`chain.py`, 01's CPU sim):
  1. walk back from the edge with 01's walk policy at −0.4 m/s, with a heading hold;
  2. settle for 1 s;
  3. sprint;
  4. 0.4 m before the edge, switch to the leap, which reads the live distance to the edge.
  - The run-up is 1.6 m, the gap 5–50 cm, the landing platform 1.2 m wide, and the pit 30 cm deep.
- **The leap tasks** (`rfs_sprint_tasks`, `Rfs-Leap-*`): one per sprint it chains to.
  - 1.0 A after the upright sprint (iteration 800).
  - 1.0 A after the any-pose sprint (iteration 700).
  - 1.75 A after the 1.75 A sprint (iteration 1499).
  - Each warm-starts from its sprint and trains for 1500 iterations.
- **How an episode starts:** from a bank of 153k states of the frozen sprint, recorded from a standing start (`record_bank.py`). The state is placed 0.25–0.6 m before the edge, with its last action and the servo command-delay history restored.
  - Restoring the delay history is what makes the hand-off work. Without it, mjlab clears the buffer on reset, and many top-speed upright states tipped over within 0.5 s. With it, 1 of 256 did (`eval_leap.py handoff`), against none in the upright sprint's own episodes.
- **Reward:**
  - reach past the edge while the COM is still 5 cm above the platform tops;
  - +20 for crossing and coming to rest;
  - a pit fall costs 5 and takes back the landing bonus.
- **Knowing its limit** (`feasibility.py`):
  - A table of the chain, measured from walk-back starts: gap width × run-up, 3 trials per cell, 15 where any crossed.
  - The planner jumps from the shortest run-up whose cell at w + 2 cm crossed and stayed on in ≥ 80 % of runs; otherwise it refuses (02's rule).
- **The physics ceiling** (`leap_ceiling.py`): CMA-ES over an open-loop take-off (crouch, push, neck, timing) added to the frozen sprint at the switch, with no learning.

**Result:** in the training-like CPU sim the duck crosses and stays on 15 cm gaps at its real 1.0 A limit and 20 cm at 1.75 A, and its planner refuses what it can't do. Every number is from `leap_results.py` (`data/leap/report.txt`), `feasibility.py`, `leap_ceiling.py` and `eval_leap.py`.

| | 1.0 A, upright run-up | 1.0 A, any-pose run-up | 1.75 A |
|---|---|---|---|
| widest gap crossed and stayed on in ≥ 80 % (table, best run-up) | 12.5 cm (R 0.6 m) | 15 cm (12/15, R 0.6 m) | 20 cm (12/15, R 0.3 m) |
| the planner jumps up to | 10 cm | 12.5 cm | 15 cm |
| planner trials at that width, crossed and stayed | 12/15 | 10/15 (1 in the pit) | 12/15 (3 in the pit) |
| GPU, top-speed hand-off, crossed of 64 at 15 cm (1.75 A: 25 cm): leap / sprint alone | 41 / 7 | 32 / 13 | 45 / 10 |
| the sprint alone, standing at 1.2 m, widest crossed in ≥ 2 of 3 | 10 cm | 10 cm | 20 cm |
| open-loop ceiling, crossed of 5 on fresh seeds | 15 cm 4/5, 20 cm 0/5 | not run | 20 cm 5/5, 25 cm 1/5 |

![crossed and stayed on, by gap width](media/leap/chart.png)

**Wider, from the walk-back** (`review_candidates.py --round 2`): the 1.75 A leap at 20, 22.5 and 25 cm, walking back to 4 run-ups (0.3–1.2 m) × 24 seeds = 96 trials per cell. It also ran at 2.5 A with the same policy, trained at 1.75 A and not retrained (**2.5 A demo, sim only; the real XL330 may not take it**).
- **Jumped and stayed** uses Part 3's jump test: an upward take-off, a flight, the first touch on the far top, then staying there. A dive that strikes the far wall and still gets across doesn't count, so these counts are lower than "crossed and stayed".
- **Clean:** a foot touches the far top first, nothing touches the far wall, and no other body part strikes within 3 cm of the far edge in the next 0.5 s (`landing_rank.edge_strike`).

| of 96 walk-back trials: jumped and stayed / of those, a foot first / clean | 20 cm | 22.5 cm | 25 cm |
|---|---|---|---|
| 1.75 A | 13 / 6 / 1 | 8 / 2 / 1 | 2 / 0 / 0 |
| 2.5 A demo, the same policy | 20 / 10 / 4 | 11 / 5 / 2 | 5 / 2 / 0 |

- The film above is the 1.75 A clean landing at 22.5 cm. The 20 cm one has the same run-up and seed (0.9 m, seed 13). Both take off upward (0.31 m/s), unlike the median crossing below.
- More current gives more jumps that stay but few more clean landings, and none at 25 cm.

![clean landings from the walk-back](media/leap/walkback_chart.png)

![the feasibility tables the planner reads](media/leap/feasibility.png)

**Surprise:** the leap doesn't jump. In the median crossing of each run (CPU, standing at 1.2 m), the COM doesn't rise after the edge (0.0 cm), and its vertical speed at the edge is negative (−0.02 to −0.35 m/s). The duck launches its body forward and lands on its front (the hero). The ceiling explains why:
- at 1.0 A the best scripted take-off reaches 19.5 cm against 15.2 cm for the sprint alone, so lift adds about 4 cm;
- at 1.75 A it is 28.2 against 25.8 cm.

The run-up matters less than expected. At 1.75 A the best run-up is the shortest (0.3 m), where the leap policy does its own approach.

**What didn't work, and what changed:**
- **Two pilots failed their gates.** Each was 300 iterations, with the gate fixed before the run.
  - v1 crossed 15 cm 1/16 on the GPU and 1/5 on the CPU, with no lift.
  - v2 started paying reach on a miss, not only on a cross. It had no measurable effect, but it was kept.
  - The full runs then kept climbing slowly, which the pilots were too short to show.
- **The first CPU "crossed" was wrong.** A duck that crossed and then ran off the landing box was scored as a pit fall. It is now latched, with "stayed" as a separate test.
- **The planner's first table was measured from standing starts.** Its 10 cm jumps then crossed 11/15 where the table said 15/15. The table now starts from the walk-back, the way the stunt does.
- **The leap inherits the sprint's latency dependence.** In the reference CPU sim (no servo delay) it crosses at most 10 cm once in 3 runs.

**Not done:** the landing pose and the get-up (next), the real robot's servo latency, and perception (the gap width and distance here are ground truth).

**More films** (walk-back starts, both cross and stay, neither is a jump by Part 3's test):
- `media/leap/hero.gif`: 1.75 A, 20 cm, from a 0.3 m run-up. Its right ankle strikes the far wall first.
- `media/leap/hero_1a0.gif`: 1.0 A, the real servos' current, 15 cm, from 0.6 m. It takes off downward (−0.40 m/s).

Compute: three leap runs of 1500 PPO iterations (4096 envs) at 3637–4062 s each on an RTX 4080, plus two 300-iteration pilots (739 and 809 s).

### The standing head-throw jump: where the head comes in

![the 1.75 A standing head-throw leap over 20 cm on the training robot, 0.25x](media/jump0/standing_20cm_backlash.gif)

*Standing at the edge, 1.75 A, on the training robot (±1° backlash), in the CPU setting without servo delay: the head throw clears 20 cm and stays. The trunk touches the far top first, and the duck stays within 33° of upright for the next 2 s (`review_candidates.py`, B6).*

**Question:** the leap above crosses without rising. The head (the neck and everything on it) is 0.280 kg of the duck's 0.737 kg, 38 %. Can swinging it give the duck the lift its legs don't? Part 2's ceiling search already moved the neck at the end of the sprint. This study isolates the head: standing still, no run-up, no learning (`jump_ceiling.py`).

**Build:**
- **The program:** 02's open-loop standing jump (crouch, push, land), searched by CMA-ES on 02's bench (BAM XL330 servos, no backlash). Seven head parameters are added: the neck and head pitch in the crouch, push and landing poses, and when the head swings relative to the hip push.
- **Two arms with the same budget**, 6 CMA-ES seeds each:
  - **head free** searches the head parameters with the legs;
  - **head locked** holds the neck and head at stance.
- **Feet only:** any contact other than the feet before take-off scores −5 cm. The first searches found programs that knelt, with the jaw and both shins on the floor, and pushed off them; at a gap edge the head then rested on the far side.
- **Two objectives:**
  - rise: how far the COM climbs after take-off;
  - distance: how far the trunk flies, counted only when the take-off is upward.
- **The edge test:** each distance program at a real gap, with the toes 0, 1 and 2 cm behind the edge. A width counts if the duck stays on the far side in 2 of the 3.

**Result:** on 02's bench the head adds lift at both currents, and distance at 1.75 A.

| standing jump, feet only, 02's bench (best of 6 seeds) | 1.0 A head locked | 1.0 A head free | 1.75 A head locked | 1.75 A head free |
|---|---|---|---|---|
| rise | 0.64 cm | 1.06 cm | 2.07 cm | 3.34 cm |
| trunk distance | 13.0 cm | 13.2 cm | 17.3 cm | **22.0 cm** |
| widest gap stayed on, edge test | 0 cm | 5 cm | 15 cm | **22.5 cm** |

- **The same legs with the head held still** (`jump_ceiling.py headstill`) lose most of the jump. The 1.75 A distance program drops from 22.0 cm to 0.8 cm, and its flight from 190 ms to 10 ms. The rise programs drop from 1.06 to 0.66 cm (1.0 A) and from 3.34 to 1.71 cm (1.75 A).
  - These legs were tuned around the swing, so this overstates what the head alone is worth. The fair comparison is against the head-locked search in the table.
- **On the training robot** (±1° backlash), the 1.75 A program from 02's bench reaches only 13.8 cm. Searched again on that robot (`leap_research.py standbl`, head free only, 3 seeds), it reaches 23.0 cm, and 12.4 cm at 1.0 A. Held still, that 1.75 A program drops to 1.5 cm.
  - **Head locked on the same robot** (`leap_research.py standbl --arm locked`, same 3 seeds and budget): 16.6 cm at 1.75 A, against 23.0 cm head free. At 1.0 A the locked search reaches 13.3 cm, against 12.4 cm head free, so the head helps only at 1.75 A here.
  - **At a real edge**, in the CPU reference setting (no servo delay), toes 0, 1 and 2 cm behind it:
    - head free stays on 15 cm 3 of 3 times and 20 cm 1 of 3;
    - head locked stays on neither: at 15 cm it ends wedged across the gap once and falls in twice, and at 20 cm it hits the pit wall and falls in all 3 times.
  - The edge test in the training-like setting is broken (the same outcome at both currents), so it isn't reported.
- **At 2.5 A** (`current_test.py stand`, the training robot; **2.5 A demo, sim only; the real XL330 may not take it**): the head-free search reaches 22.7 cm, against 23.0 cm at 1.75 A. At a real edge it stays on none of 20, 25 or 30 cm. The XL330 model stalls at 2.63 A (7.4 V / 2.811 Ω), so a 2.5 A limit binds only near stall.

![head free vs head locked, standing](media/jump0/head_chart.png)

![head throw vs 02's legs-only jump over 15 cm on the training robot](media/jump0/head_vs_legs_only_15cm.gif)

*15 cm on the training robot, 1.75 A. Left (lit): the head-throw jump above crosses and stays. Right: project 02's legs-only standing jump, replayed unchanged, hits the far wall with its trunk and ends wedged across the gap, neither over nor in the pit (`review_candidates.py`, B8). 02's jump was searched on 02's bench, where it flies 17.2 cm, so this film shows the head throw against 02's jump, not a like-for-like ablation. The head-locked search above is the fair comparison.*

- The 22.5 cm head-free film on 02's bench (no backlash) is `media/jump0/standing_leap_1a75.gif`.

**What this led to:** a duck standing still can use its head to jump. Part 3 tries to carry that onto the run.

## Part 3 · the jump at 25 cm

![the whole stunt at 1.75 A: walk back, sprint, jump 25 cm](media/jump/walkback_25cm.gif)

![the same trial on a tracking camera](media/jump/walkback_25cm_tracked.gif)

*The whole stunt at 1.75 A (the XL330's factory current limit; the real Microduck runs at 1.0 A): walk back about 1.25 m from the edge, sprint, jump 25 cm.*
- *It takes off upward at 0.40 m/s, rises 0.8 cm, and lands left foot first on the far top, clear of the far wall.*
- *It then tips over (max tilt 118° in the 2 s after landing).*
- *Fixed cameras above, the same trial on a tracking camera below (`review_candidates.py`, C12 and C13).*
- *This kind of landing is rare. From the walk-back, 4 of 65 trials at 25 cm jump and stay. Of the 61 trials at this width that stay (from either start), 4 land this cleanly, and this is one of them.*

**Question:** Part 3 puts the pieces together: Part 1's sprint for speed, Part 2's leap for the hand-off at the edge, and the standing head throw for lift. Part 2's leap crosses by diving. With all three, can the duck really jump 25 cm: rise at take-off, leave the ground with both feet, and land on the far side without its body striking the far edge and sliding across?

**Build:**
- **A jump metric** (`chain.jump_quality`, `leap_research.classify`): take-off with upward speed, flight of at least 10 ms, first touch on the far platform top, centre of mass across, and staying there. A body landing counts; hitting the far face or falling in does not.
- **Research first** (`leap_research.py`): it found that staying depends mostly on where the duck takes off. With the Part 2 leap at 25 cm (65 trials), the duck stayed in 5 of the 9 trials whose COM took off 2–5 cm past the edge, and 2 of the 41 that took off less than 1 cm past it (`leap_research.py lip`).
- **The take-off spot reward** (`mdp_leap.jump_spot`, `Rfs-LeapSpot2-*`): a one-off payment for take-offs 3.5 ± 1.5 cm past the edge, trained on 20–30 cm gaps.
  - A critic warm-up keeps the first PPO update from damaging the warm start (`warmup.py`).
- **A 2.5 A demo** (`Rfs-LeapSpot2-2A5-Demo-MicroDuck`): the same task with the servo current limit raised from 1.75 A to 2.5 A. **Sim only; the real XL330 may not take it.**

**Result:** at 25 cm the duck jumps and stays in 57 of 130 trials at 1.75 A, and in 91 of 130 with the 2.5 A demo. The trials are fresh seeds, never used for selection: 13 run-ups from 1.200 to 1.260 m × 10 seeds.

| jumped and stayed, of 130 | 20 cm | 25 cm | 30 cm |
|---|---|---|---|
| Part 2 leap, 1.75 A | 68 | 12 | 0 |
| take-off spot, 1.75 A (iteration 1500) | 100 | 57 | 6 |
| take-off spot, 2.5 A demo, sim only (iteration 700) | 112 | 91 | 51 |

![jumped and stayed at 25 cm](media/jump/chart.png)

- **Selection** used other seeds (300–304 and 310–314, the same 13 run-ups, 130 trials) and picked the checkpoint with the most jumps that stayed at 25 cm. The 1.75 A run climbed from 22 of 130 before training to 45 at iteration 1500. The 2.5 A demo starts from that checkpoint and peaked at 73 of 130 at iteration 700, against 57 before training.

![the selection grid over training](media/jump/training_chart.png)

- **From the walk-back** (the whole stunt, `review_candidates.py`, seeds 315–319 × the same 13 run-ups, 65 trials per current), far fewer jumps stay than from a standstill:

| at 25 cm: jumped and stayed / of those, a foot first / clean | sprint from a standstill, of 130 | walk back first, of 65 |
|---|---|---|
| take-off spot, 1.75 A | 57 / 7 / 3 | 4 / 2 / 1 |
| take-off spot, 2.5 A demo, sim only | 91 / 36 / 17 | 14 / 3 / 1 |

**Surprise:** the landing.
- None of the 417 trials that jumped and stayed lands upright. The test is a foot touching first, then the body staying within 45° of upright for the next 2 s; the lowest maximum tilt in any trial is 66° (`landing_rank.py`).
- The policy was rewarded only for getting across and staying, so it lands and tips over: the 2.5 A demo (`media/jump/hero.gif`) comes down on its hip and ends nose-down, and the films above tip onto their side.
- Even the clean landings are close: both films above touch down within 1 mm of the far edge.
- **At 25 cm alone** (the 195 trials per current above, standstill and walk-back): at 1.75 A, 61 jump and stay, 9 of them land a foot first, 4 land clean, and none stays upright; the lowest maximum tilt is 102°. With the 2.5 A demo it is 105, 39, 18 and none (lowest 73°).

![the 25 cm landings, from jumped-and-stayed to upright](media/jump/landing_chart.png)

**How the pieces combined:** the sprint and the leap carried over, and the head throw did not. Every attempt to put the standing head throw on the run failed. What took the duck over 25 cm was the take-off spot and, for the demo, more current.
- **An open-loop take-off fired from the sprint**, searched head free and head locked (`jump_ceiling.py run`, `check`):
  - at 1.75 A both arms reach 20 cm, so the head added nothing;
  - at 1.0 A neither arm jumps and stays in 3 of 5 trials at any width.
- **An imitation reward toward the standing program** (`imit_reference.py`, `mdp_leap`): in a 300-iteration pilot the policy never moved toward it, and the pilot failed its gate.
- **The standing program played after a short run-up**, alone or with the policy adding to it (`chain.py`, `FeedforwardSession`): it failed its gate at 20 cm.
- Both of these used the program found on 02's bench, which reaches only 13.8 cm on the training robot (see Part 2). The program re-searched on that robot came later; the running take-off search below starts from its joint directions.
- **A scripted running take-off with a head throw** (`takeoff_search.py`): it stayed 0 of 65 times at 25 cm on the gate seeds, and 5 and 2 of 65 on two other seed sets.
- **Not measured:** whether the trained jump throws its head.

**Every Part 3 pilot and gate.** Each gate was fixed before its run. "Stayed" is jumped and stayed at 25 cm; the CPU grid is 13 run-ups × 5 seeds = 65 trials.

| attempt | what changed | result against its gate |
|---|---|---|
| v3 pilots 1–3 (`leapjump_1a75`, 300 iterations each) | a jump reward on top of Part 2's leap, three tunings | GPU, of 64: 0 → 0, 2 → 2, 0 → 2. Pilot 3 passes by the letter, but it starts from the same checkpoint that read 2 in pilot 2, so the rise is noise. Stopped. |
| imitation pilot (`leapjump_1a75_imit_pilot`) | a reward toward the standing head-throw program | CPU median rise 0.00 cm; GPU 1 → 1 of 64. Failed. |
| standing program after a short run-up | open loop, alone or with the policy adding to it | failed at 20 cm |
| take-off spot, pilot 1 (`leapspot_1a75`, 300) | pay for take-offs 3.5 ± 1.5 cm past the edge | stayed 8/65, in the spot 10/65, against 16 and 16 needed. Failed. The first PPO update damaged the warm start (3/65 after it). |
| take-off spot, pilot 2 (350, critic warm-up 50) | the critic trains alone first | 13/65 and 8/65. Failed, but the warm-up worked: the warm start and iteration 0 score the same (8/65). |
| scripted running take-off (`takeoff_search.py`) | no learning; CMA-ES from the re-searched program's joint directions | 0/65 at 25 cm and 0/65 at 30 cm, against 16/65 (or 7/65 at 30 cm) needed. Failed. |
| take-off spot v2, pilot (`leapspot2_1a75`, 350) | trained on 20–30 cm gaps | 14/65 and 14/65 in the spot, against 20 and 16 needed. **Failed by the letter.** Every measure rose on both seed sets (from 13 and 8), so the full run went ahead anyway. |
| take-off spot v2, full run (1550) | | 45/130 at iteration 1500 on the selection seeds; 57/130 on fresh seeds (the result above) |
| 2.5 A demo, pilot (350) | the current limit raised to 2.5 A | 44/65 and 32/65 on two seed sets, against 25 and 30 needed. Passed. |
| 2.5 A demo, full run (1550) | | 73/130 at iteration 700 on the selection seeds; 91/130 on fresh seeds |

- **More current alone doesn't make a jump** (`current_test.py`, 2.5 A demo, sim only): with no retraining, the sprint reaches the switch to the leap at 1.56 m/s against 1.50 m/s. Part 2's leap stays at 25 cm 13 times of 65 instead of 8, and the second take-off spot pilot 9 instead of 13. No trial rises 1 cm.
- **A tuck after take-off** (`leap_research.py tuck`): the best version stayed 4 of 10 times at 25 cm, against 3 of 10 without it. A tuck that waits until the body is past the edge never beat 3 of 10.

**Not done:** an upright landing (the next stage), the real robot, and the real servo's tolerance of 2.5 A.

**Other media:** the earlier hero picks `media/jump/hero.gif` (2.5 A demo) and `media/jump/hero_1a75.gif`; frame strips in `media/jump/stills/`; and the map of how the pieces stack, `media/jump/stack_map_jump.png`.

Compute: the two full take-off spot runs took 4055 s (1.75 A) and 4249 s (2.5 A demo) on an RTX 4080, each 1550 PPO iterations with 4096 envs. The eight pilots took 758–1328 s each.

## Part 4 · the landing roll

![the whole stunt at 1.75 A: walk back, sprint, jump 22.5 cm, roll, stand, walk on](media/roll/walkback_roll_22cm.gif)

![the same trial on a tracking camera](media/roll/walkback_roll_22cm_tracked.gif)

*The whole stunt at 1.75 A (the XL330's factory current limit; the real Microduck runs at 1.0 A), in the sim: walk back to a 1.22 m run-up, sprint, jump 22.5 cm, land left foot first, roll forward over the head, stand up and walk on.*
- *It rolls 312° in its own frame, is upright 1.49 s after the first far touch, and then walks on 0.38 m in 3 s.*
- *Fixed cameras above, the same trial on a tracking camera below (`review_p4.py`, D1 and D1t). The walk back runs at 2×, and everything from just before take-off to the hand-over to velstand at 0.25×.*
- *This is rare. From the walk-back, 2 of 65 trials recover end to end, and 15 of the 65 jump and stay. The two recoveries, seeds 502 and 503, are near-twins: both hand over at the same control step and stand at the same moment. Seed 500 gives the same outcome on all 13 of its run-ups, so the 65 trials are effectively 53 distinct ones.*

**Question:** Part 3's jump lands and tips over. Can the duck land into a forward roll that sheds the momentum, stand back up, and walk on? The owner's rule for a **recovery** was fixed before any run. After a jump that stays, the duck must:
1. roll forward at least 270° in its own frame, with the head touching down on the way (Pollen's head latch);
2. then, within 4 s of the first far touch, stay upright for 1 s: tilt under 20°, with the trunk at least 0.9 × its standing height of 0.1157 m;
3. then walk on at least 0.3 m in 3 s without tilting past 45°.

"Own frame" is Pollen's measure: the trunk's body-frame pitch rate, counted only while the duck touches a surface. The owner chose it after step 0.

**Build:**
- **The sequence** (`chain.py`, 01's CPU sim in the training-like setting): Part 3's take-off spot jump at 1.75 A (iteration 1500), unchanged. At the first far touch a roll policy takes over, then Pollen's `velstand.onnx` stands 1 s and walks at 0.3 m/s. The chain's own walk failed the walk-on (step 0), so velstand does it.
- **Step 0, the touchdown** (`landing_roll.py`; 25 cm, the 57 trials of 130 that jump and stay, seeds 315–324):
  - The duck lands on the lip (first touch 0.0 cm past the edge, median).
  - In its own heading frame it leans back 22° and is rolled 44° onto its left side.
  - Its yaw is −69° at touch against −32° at take-off, so it twists in flight.
  - It arrives at 1.41 m/s forward and 1.28 m/s down.
  - The first body on the far top is a hip in 38 of the 57.
- **Step 0, Pollen's roll:** `roulade.onnx`, Microduck's trained forward roll, recovers 5 of 5 times from standing in our sim.
  - Handed the landing duck anywhere from the apex to 0.1 s after the touch, it recovers at most 2 of 57 (step 0's world-axis count; 1 of 57 by the own-frame rule).
  - In 50–55 of the 57 it falls back into the gap.
  - Its actor loads exactly into our trainer's shape (max difference 2e-6), so it is the warm start for every roll policy below.
- **Step 1a, land square first** (`Rfs-LeapSquare-1A75`): a fine-tune of the jump.
  - **Reward:** pays once at the clear for a small yaw and side roll, pays for landing past the lip, and costs twisting in flight.
  - **The pilot passed its gate by the letter:** 63 jumped and stayed (57 before), the median own-frame roll at touch fell from 44.2° to 35.5°, and roulade recovered 13 instead of 1.
  - **But the yaw did not move:** 66.9° against 68.6° at touch, 0 of 63 within 20°. The first touch moved only from 1.2 to 1.6 mm past the lip.
  - **The 13 did not replicate:** on fresh seeds 400–409 it was 6 of 64, against 4 of 61 before. The full-run gate (yaw and roll at touch ≤ 20°, ≥ 11 % recovered) failed there at 63.9°, 35.5° and 9.4 %, so no full run.
- **Why it stayed yawed** (`landing_gate1a.py --diag`, `eval_leap.py square`): a GPU-vs-CPU sim gap.
  - On the CPU the sprint has already turned about 28° right by the switch to the leap, and the flight adds about 40° more.
  - On the GPU, where it trains, the same policy approaching yawed takes off rolled and turns back toward square in flight.
- **Step 1b, train the roll from the CPU's own landings** (`landing_bank.py`, `landroll_bank.py`, `Rfs-LandRoll-1A75`):
  - **The bank:** 79,948 landing states, 11 around the first far touch from each of the 7,268 CPU trials that jumped (seeds 0–299, 22.5, 25 and 27.5 cm). They are moved into the GPU robot with a body-position error of at most 5.5e-7 m (spawns not shifted sideways to fit the tile).
  - **Reward:** Pollen's roll rewards (own frame, the head latch, a landing term, a stand term), and −10 for a pit fall.
  - **Warm start:** roulade.onnx's actor, with a critic warm-up.
- **The feasibility search** (`landing_feas.py`; CPU, no learning): asks whether these 1.75 A, 25 cm landings can be recovered at all.
  - **Method:** 20 landings fixed before the search; CMA-ES over a correction added to roulade.onnx from the hand-off; scored by the full rule, walk-on included.
  - **7 of 20 recover** (roulade alone: 1). By the first body to touch, feet or leg first recover 6 of 6, and hip or trunk first 1 of 14.
  - **The motions it found** crawl 0.4–0.6 m onto the platform on their side for about 2 s, then roll on flat ground, upright 2.7–3.8 s after the touch.
  - **They are knife-edge:** 0 of 5 work on a neighbouring landing. Open-loop programs alone recover 0 of the 13 failures.
- **The redesign** (`Rfs-LandRoll3-1A75`), from that evidence:
  - gaps of 20 and 22.5 cm instead of 25;
  - training only from feet- or leg-first landings: a new 20 cm bank plus the 22.5 cm rows, 4,292 trials × 11 = 47,212 states;
  - a crawl reward for moving the COM from 0 to 0.4 m past the far edge, taken back on a pit fall;
  - a 6 s episode;
  - in the chain, an exit rule instead of a fixed 3 s window: the roll policy runs until the 270° roll, the head latch and 0.5 s upright, capped at 5 s, then velstand takes over.
- **The full run** resumes the redesign's pilot at iteration 349 and trains to 1499 (1151 more iterations).
  - **Checkpoint:** chosen on the tuning seeds by a rule fixed before the run (the most recoveries at 22.5 cm). That was 1499, with 29 of 86.
  - **The sweep is noisy:** 16–20 at most checkpoints from 500 to 1300, 26 at 1100, 15 at 1400.

**Every Part 4 pilot and gate.** Each gate was fixed before its run. Pilots are 350 iterations (50 of them critic-only) on seeds 315–324; "recovered" is the owner's rule; "pit" is a fall into the gap after the hand-off to the roll policy.

| attempt | what changed | result against its gate |
|---|---|---|
| roulade.onnx at the touch (25 cm) | nothing trained | 1 recovered of 57, 56 pit |
| 1a: land square, pilot (`leapsquare_1a75_pilot`) | the jump fine-tuned to land square | 63 stayed, roll at touch 35.5°, 13 recovered. **Passed by the letter**, but the yaw stayed at 67°. On fresh seeds 400–409, 6 of 64; the full gate failed, so no full run. |
| 1b pilot 1 (`landroll_1a75_pilot`, 25 cm) | a roll policy trained from the CPU landings | 2 recovered (≥ 10 needed), 50 pit (≤ 40). Failed. 49 of the 50 fall in after the swap to velstand: the policy lies still on the lip. |
| 1b pilot 2 (`landroll2_1a75_pilot`) | + an end-of-episode reward: +20 for roll and upright, else −10 | 2 recovered (the same 2 trials), 45 pit. Failed; the stop rule sent it to the owner. |
| 1b 2.5 A demo pilot (`landroll2_2a5_demo_pilot`; **sim only, the real XL330 may not take it**) | Part 3's 2.5 A jump, its own bank (85,129 states) | 7 of 91 recovered (≥ 25 needed), 58 pit (≤ 45); roulade alone 6, 82 pit. Failed. |
| feasibility search (CPU) | no learning | 7 of 20 recoverable; feet or leg first 6 of 6, hip or trunk 1 of 14 |
| redesign pilot (`landroll3_1a75_pilot`) | 20–22.5 cm, feet/leg-first states, the crawl reward, the exit rule | 22.5 cm: 15 of 86 = 17.4 %, against 25 % needed (**failed**); the second test, at least 2× roulade's 4, passed. Every recovery landed feet or leg first (15 of 40; 0 of 46 others). The owner ran the full run anyway. |
| redesign full run (`landroll3_1a75_full`, 1151 more) | | **37 of 98 = 37.8 % on fresh seeds 500–509, against 25 %. Passed.** |

**Result:** at 1.75 A in the sim, the roll policy recovers 37 of the 98 landings that stay at 22.5 cm and 67 of 99 at 20 cm. Pollen's roll recovers 12 and 15 of the same trials. Fresh seeds 500–509 × 13 run-ups from a standstill, never used for selection (`data/landroll/step1b_full/full_gate.json`).

| recovered / jumped and stayed, fresh seeds 500–509 | 20 cm | 22.5 cm |
|---|---|---|
| **our roll policy** (iteration 1499) | **67 / 99** | **37 / 98** |
| of those, landing feet or leg first | 66 / 84 | 36 / 55 |
| of those, landing hip or trunk first | 1 / 15 | 1 / 43 |
| Pollen's roulade.onnx, the same trials | 15 / 99 | 12 / 98 |
| fell into the gap after the hand-off: ours / roulade | 15 / 58 | 33 / 79 |
| the whole stunt from the walk-back start (seeds 500–504), recovered of **all** 65 trials: ours / roulade | not run | 2 of 65 / 0 of 65 |

- **The gate** was 25 % of the jumps that stay at 22.5 cm, fixed at the redesign, before the full run. It is set at 22.5 cm, not the 25 cm that Part 4 started at. 37.8 % passes.
  - The 50 % target proposed at the start of Part 4 is not met (49 of 98 needed). The owner never confirmed it.
- **From the walk-back** (the whole stunt, seeds 500–504 × the same 13 run-ups, 65 trials at 22.5 cm): 23 jump, 15 stay and 2 recover, so 2 of 65 end to end and 2 of 15 that stayed. Roulade recovers none.
- **The failures at 22.5 cm** (61): 33 fall into the gap, 28 of them in velstand's stand after the roll policy reached its 5 s cap. They lie on the lip, and standing up pulls them in.

![recovered share at 20 and 22.5 cm](media/roll/landing_roll_chart.png)

**Surprise:** the roll was never the hard part; getting off the lip was.
- Every failed pilot learned the same thing: lie still on the lip. Nearly every pit fall came after the hand-over to velstand, rarely inside the roll.
- The GPU episode is the roll policy alone, with no velstand, so lying still scored well there.
- The feasibility search showed what works instead: crawl onto the platform first, then roll.
- What touches first decides it. Feet or leg first recover 6 of 6 in the search and 36 of 55 in the result; hip or trunk first 1 of 14 and 1 of 43.

**What is not claimed:**
- **The real robot.** Everything is in the sim.
- **A hardware trigger.** The sim hands over at the true first far touch; the robot would need to sense it.
- **25 cm at 1.75 A.** It is not solved there; the result is at 20 and 22.5 cm.
- **Hip- or trunk-first landings.** They almost never recover (1 of 43 at 22.5 cm), and the jump lands that way in 43 of 98 trials at 22.5 cm.
- **That training and the CPU agree.** At the end of training, 0.70 of the GPU episodes that start from a banked landing succeed (`data/landroll/step1b_full/curve.json`, iterations 1450–1499). Those are feet- or leg-first landings at 20 and 22.5 cm, with the roll policy alone and no walk-on, so this is not the same population as the CPU's 37 of 98. The CPU's feet- or leg-first rates (66 of 84, 36 of 55) are closer to it.
  - Whether the two sims agree trial by trial was not measured.
  - The step 1a yaw gap was measured, but its cause inside the sims was not found.
- **A 2.5 A roll.** The 2.5 A demo pilot failed, and a 2.5 A roll is not done.
- **The 50 % target.** It is a proposal, not confirmed by the owner.

Compute: the full run took 3255 s on an RTX 4080 (1151 PPO iterations, 4096 envs). The five 350-iteration pilots took 971–1124 s each. The CPU feasibility search took 4729 s (residual, 6 processes) and 5726 s (open loop, 5 processes).

## Code layout

```
demo.py              make demo's entry point
experiments/         the code, one package; reused by later projects as rfs03 (from rfs03.core import chain)
  core/              chain (the whole stunt on the CPU), kit02 (02's film kit), limits, paths
  sprint/            Part 1: replays, results, films, the sprint trainer and GPU eval
  leap/              Part 2: leap geometry and research, banks, the leap trainer and GPU eval
  jump/              Part 3 and the head throw: jump searches, take-off search, landing ranking, films
  landing/           Part 4: the landing roll, its banks, gates, feasibility search and trainer
  review/            demo candidates, README charts, packaging
rfs_sprint_tasks/    the mjlab tasks, installed editable in microduck_rl's venv
scripts/             shell pipelines (GPU queue, pilot gates, selection grids)
tests/               make test
```

## Commands

```bash
make demo P=03-duck-sprint-jump
```

`demo.py` only renders. It needs the training exports and measurements first. Every command below runs from this folder (`cd projects/03-duck-sprint-jump`); the `$P` lines run in microduck_rl's venv. Part 1, the sprint:

```bash
P=../01-duck-brain/vendor/microduck_rl/.venv/bin/python
$P -m experiments.sprint.train_sprint --task sprint_any_1a0 --launch   # or scripts/gpu_queue.sh <tasks...>
uv run --no-sync python -m experiments.sprint.sprint_results --gpu     # GPU evals, CPU replays, report
uv run --no-sync python -m experiments.sprint.sim_ablation --iter 700  # which sim setting matters
uv run --no-sync python demo.py --deliverables                         # all media
uv run --no-sync python -m experiments.review.package                  # data/package/*.zip
```

Part 2, the leap, and the standing head throw:

```bash
$P -m experiments.leap.record_bank --bank any_1a75                                # the sprint states the leap starts from
TRAIN=experiments.leap.train_leap scripts/gpu_queue.sh leap_upright_1a0 leap_any_1a0 leap_any_1a75
$P -m experiments.leap.eval_leap handoff --task leap_upright_1a0                  # the hand-off check
$P -m experiments.leap.eval_leap grid --task leap_any_1a75 --run <run dir> --iters ...  # GPU grid
uv run --no-sync python -m experiments.leap.feasibility table --run leap_any_1a75 --iter 1499
uv run --no-sync python -m experiments.leap.leap_results --cpu                    # data/leap/report.txt
uv run --no-sync python -m experiments.leap.leap_ceiling --sprint upright_1a0
uv run --no-sync python -m experiments.leap.leap_media                            # chart, feasibility, hero, compare
uv run --no-sync python -m experiments.leap.research_film SEED                    # one gap trial, slow-motion side view
uv run --no-sync python -m experiments.jump.jump_ceiling stand --objective distance_feet --arms head locked
uv run --no-sync python -m experiments.jump.jump_ceiling standgap                 # the edge test
uv run --no-sync python -m experiments.jump.jump_ceiling headstill                # the same legs, head held still
uv run --no-sync python -m experiments.jump.jump_ceiling run --sprint any_1a75 --arm head  # then check: fired from the sprint
uv run --no-sync python -m experiments.leap.leap_research standbl [--arm locked]  # on the training robot
```

Part 3, the jump (pilots: add `--iterations 300` or `350 --run-name NAME`):

```bash
$P -m experiments.leap.train_leap --task leapspot2_1a75 --launch --iterations 1550 --critic-warmup 50
$P -m experiments.leap.train_leap --task leapspot2_2a5_demo --launch --iterations 1550 --critic-warmup 50
$P -m experiments.leap.train_leap --task leapjump_1a75 --launch --iterations 300 --run-name leapjump_1a75_pilot  # v3; also leapspot_1a75
scripts/jump_pilot_gate.sh leapjump_1a75_pilot leapjump_1a75 any_1a75        # a v3 pilot's gate
scripts/jump_spot_gate.sh leapspot_1a75_pilot                                # a take-off spot pilot's gate
scripts/jump_spot_select.sh select leapspot2_1a75                            # the selection grid per checkpoint
scripts/jump_spot_select.sh report leapspot2_1a75 1500                       # fresh seeds 315-324
scripts/jump_spot_select.sh select leapspot2_2a5_demo 2.5                    # the same for the 2.5 A demo
uv run --no-sync python -m experiments.leap.leap_research lip                # also tuck, decompose, budget
uv run --no-sync python -m experiments.jump.takeoff_search search            # then gate: the scripted running take-off
uv run --no-sync python -m experiments.jump.current_test stand               # also sprint, leaps: what 2.5 A changes untrained
uv run --no-sync python -m experiments.jump.landing_rank                     # landing poses, upright test
uv run --no-sync python -m experiments.review.review_candidates [--round 2]  # the films and the walk-back grids
uv run --no-sync python -m experiments.review.review_candidates --publish    # copy the owner's picks to media/
uv run --no-sync python -m experiments.jump.jump_media                       # chart, training chart, heroes
uv run --no-sync python -m experiments.review.readme_charts                  # the three README charts, from data/
```

Part 4, the landing roll (pilots: `--iterations 350 --critic-warmup 50 --memory-max 12G --run-name NAME`):

```bash
uv run --no-sync python -m experiments.landing.landing_roll touchdown          # also stand, probe: step 0
$P -m experiments.leap.train_leap --task leapsquare_1a75 --launch --iterations 350 --critic-warmup 50 --run-name leapsquare_1a75_pilot
uv run --no-sync python -m experiments.landing.landing_gate1a run --key p349 --onnx data/training/leapsquare_1a75_pilot/iter_0349.onnx
uv run --no-sync python -m experiments.landing.landing_gate1a run --key e3_w20 --width 0.20 --diag --out data/landroll/step1a_diag --onnx ...  # the twist
uv run --no-sync python -m experiments.landing.landing_bank record --procs 12  # the 22.5-27.5 cm CPU landing bank; then fk
$P -m experiments.landing.landroll_bank build                                  # then check: the GPU bank, the transplant check
$P -m experiments.landing.train_landroll init                                  # the warm start from roulade.onnx
$P -m experiments.landing.landroll_eval baseline [--ckpt PT]                   # also parity, matched: a roll policy in the GPU env
$P -m experiments.landing.train_landroll --task landroll_1a75 --launch ...     # pilots 1 and 2 (landroll2_1a75), 2.5 A demo (landroll2_2a5_demo)
uv run --no-sync python -m experiments.landing.landing_bank gate --onnx data/training/landroll_1a75_pilot/iter_0349.onnx --name p0349
uv run --no-sync python -m experiments.landing.landing_feas search --variant a --procs 6  # then --variant b --failed-of a; summary
uv run --no-sync python -m experiments.landing.landing_bank record --widths 0.20 --out data/landroll/step1b_R --procs 6  # the 20 cm bank
uv run --no-sync python -m experiments.landing.landing_bank fk --landroll-r
$P -m experiments.landing.landroll_bank build --landroll-r                     # then check --landroll-r: feet/leg-first only
$P -m experiments.landing.train_landroll --task landroll3_1a75 --launch --iterations 350 --critic-warmup 50 --memory-max 12G --run-name landroll3_1a75_pilot
$P -m experiments.landing.train_landroll --task landroll3_1a75_full --launch --memory-max 12G  # resumes the pilot's model_349
uv run --no-sync python -m experiments.landing.landing_bank gate-r --onnx data/training/landroll3_1a75_full/iter_1499.onnx --name s1499 --out data/landroll/step1b_full/fresh --gate-seeds 500 509
uv run --no-sync python -m experiments.landing.landing_bank gate-r --onnx ... --name s1499 --out data/landroll/step1b_full/walk --gate-seeds 500 504 --widths 0.225 --start walk
uv run --no-sync python -m experiments.landing.landing_bank gate-r --name roulade --out data/landroll/step1b_full/fresh --gate-seeds 500 509  # no --onnx: roulade.onnx
uv run --no-sync python -m experiments.review.review_p4 --rerun                # then the films, --chart, --pick-list
uv run --no-sync python -m experiments.review.review_p4 --publish              # copy the owner's picks to media/roll/
```

The tuning sweep, the checkpoint selection and the full gate's summary ran in helper scripts under `data/landroll/step1b_full/scripts/` (gitignored); each checkpoint was gated with the `gate-r` line above, with `--widths 0.225 --out data/landroll/step1b_full/tuning` and the default seeds 315–324.
