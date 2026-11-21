# 02 · duck-jump

![hero](media/hero.gif)

**Question:** how high and how far can a 0.74 kg robot duck jump? Pollen Robotics' [Microduck](https://github.com/pollen-robotics/microduck_rl) learns three jumps: a vertical high jump, a jump that lands on one foot, and a jump across a gap it has to see first.

**Build:**
- **Step 0, the physical limit** (below): CMA-ES over scripted open-loop jumps in 01's verified CPU sim (BAM XL330 servos), at the real robot's 1.0 A servo current limit and at mjlab's 1.75 A.
- **Three RL tasks** in mjlab (MuJoCo Warp) + rsl_rl PPO, our package `rfs_duck_tasks/`, each trained at 1.0 A and at 1.75 A, warm-started from 01's VelStand policy: `Rfs-JumpHigh` (COM-height frontier, flight required, land upright, the frontier clawed back on a fall), `Rfs-JumpOneFoot` (land on the commanded foot and hold it), `Rfs-JumpGap` (gap width and distance in the command; refusing an infeasible gap is allowed). Each is a Roulade-style episodic skill: a 61-D observation, a constant command, the ±1° backlash robot, domain randomisation.
- **Perception and planning on the CPU** (`gap_perception.py`, `gap_trial.py`): the head's 8×8 ToF sensor (the vendor's `tof.py` model, dropouts, mounting error) → an edge map in the odometry frame (IMU + leg odometry, no ground-truth pose) → a planner that walks up, looks down, stops, and jumps only if a feasibility table measured on the gap policy says it can.
- **Transfer check** (`replay.py`): every exported checkpoint replayed in 01's CPU BAM sim at the same current limit, triggered the way 01's scheduler triggers Roulade, and measured the same way as the GPU eval.
- The duck, its BAM servo model and the vendor clones come from [01 · duck-brain](../01-duck-brain), installed as the `rfs-01-duck-brain` workspace package (`from ducks import get_duck`), not copied.

**Result:** the high jump works, the gap jump works at 5 cm, the one-foot landing does not.
- **High jump: yes.** At the real robot's 1.0 A the best checkpoint (iteration 1800) rises 1.73 cm above its take-off COM (median of surviving jumpers, GPU eval, 50 Hz) with 120 ms of flight, and 63/64 episodes survive. Replayed in 01's CPU sim it survives 3/3 and rises 1.19 cm at 200 Hz, above the 0.8 cm best open-loop jump of Step 0, which could not land upright at all. At 1.75 A: 3.21 cm on the GPU, 64/64 survive.
- **Landing on one foot: no.** The duck jumps and lands, but holds the commanded foot alone for a median 0.4 s (longest GPU episode 0.70 s); no episode reaches the 1 s that confirms a one-foot landing, at either current, with either reward. Standing on one foot without a jump works: 3.9 s of a 4 s episode on the GPU, 2.1–3.6 s in the CPU sim.
- **Gap: 5 cm.** The 1.0 A gap policy (v2, iteration 1200) crosses 5 cm 9/9 and 10 cm 7/9 on the GPU, and 5 cm 3/3 in both CPU sims from a standing start. In the full sense → estimate → plan → jump loop, from the ToF sensor only (median width error 0.33 cm, distance error 0.23 cm), the planner jumps the 5 cm gap in all 4 trials and refuses every gap from 10 cm up (16/16). Three of the four jumps land with the trunk past the far edge, but none holds the standing test (trunk above 8 cm and tilt under 30° for 0.5 s): the trunk sinks low or the duck tips forward after landing; one falls. The first gap reward collapsed in training; why, and the fix, below.

See `media/chart.png`.

![chart](media/chart.png)

The chart's RL high-jump bars and every film are CPU replays in the "as trained" sim setting (implicitfast, BAM command delay, lagged joint velocity; see Transfer below); the reference setting reads lower, 1.19 cm at 1.0 A and 0.34 cm at 1.75 A (median).

**Surprise:** the first reward was hackable, and the standard height metric hid it. With reward v1 (a trunk-height frontier, no clawback), iteration 200 jumps and lands: 63/64 GPU episodes survive, COM +3.15 cm above standing (median), 100 ms of flight. By iteration 1999 the median "jump" is +4.28 cm and 0/64 survive: it learned to dive. Most of either number is leg extension, not flight: measured above the take-off height (GPU eval, 50 Hz samples, which read high because the reference sample can be up to 20 ms before lift-off), iteration 200's surviving jumpers rise 0.49 cm (median), iteration 1999's jumpers 1.87 cm. The chart's RL bars therefore use the CPU replay's 200 Hz take-off rise, the definition step 0 uses. Reward v2 pays only for COM height a fall cannot keep: from iteration 400 on, 59–64/64 episodes survive at 1.0 A and 64/64 at 1.75 A (above).

**Transfer to the CPU sim:** every v2 high-jump checkpoint from iteration 400 on survives 3/3 CPU replays (reward v1's iteration 200 survives 63/64 on the GPU but 0/3 CPU replays). Height transfers less well than survival, and depends on the sim settings: at 1.75 A the GPU's best (iteration 1999) rises 0.34 cm at 200 Hz in the reference CPU sim but 2.61 cm in the "as trained" one (implicitfast, 3–6 step command delay, lagged joint velocity), while iterations 400 and 600 rise 1.59 cm in the reference sim and land at 1–4° tilt. Picking a checkpoint on GPU numbers alone would ship the wrong one.

**Expert check:** at a 1.0 A current limit the XL330s leave a 0.74 kg duck 0.8 cm of COM rise in the best open-loop jump found (2.1 cm at 1.75 A); a policy can only shape the push and the landing within what the current allows. Measure jump height above the take-off COM, not above standing, or leg extension and diving look like progress.

```bash
make demo P=02-duck-jump
```

`demo.py` only renders (CPU); it needs the training exports and the measurements first:

```bash
uv run --no-sync python results.py --gpu   # missing GPU evals (eval_jumps / eval_gap, 64 envs),
                                           # CPU replays, ceilings, gap table, gap_trial v0 vs v1
                                           # -> data/results.parquet, data/results.json
uv run --no-sync python report.py --rl     # every RL number in this README
make demo P=02-duck-jump                   # media/hero.gif, long.mp4, chart.png
```

`make demo` also writes `media/progress_<run>.mp4` (each run's checkpoints side by side, then its best take-off and landing in true slow motion). Every frame is a CPU BAM sim replay with a fixed camera; the gap chapter draws the ToF rays from `gap_perception`'s ray origins and directions, the true edges (white), the estimated edge brackets (orange), the planned arc (orange dots: a ballistic arc from the decision's w and d with the best measured take-off rise, a drawing of the plan, not a simulation) and the COM path. It shows the planner jumping a 5 cm gap, refusing a 15 cm one, and, with the planner overridden, a jump into the pit at 20 cm.

## The three tricks, measured

Every number here is printed by `report.py --rl`, from `results.py` (GPU eval: 64 episodes per checkpoint, 63 for the gap grid; CPU replay: 3 seeds per sim setting). "Best" is results.py's rule per task: highest take-off rise of surviving jumpers, longest one-foot hold, highest success over gaps > 0.

| | 1.0 A (real robot) | 1.75 A (mjlab) |
|---|---|---|
| **High jump**, best checkpoint | iteration 1800 | iteration 1999 |
| survived (GPU) | 63/64 | 64/64 |
| COM rise above take-off, surviving jumpers (GPU, 50 Hz) | 1.73 cm median, 2.69 cm max | 3.21 cm, 4.78 cm |
| flight (GPU, median) | 120 ms | 160 ms |
| CPU reference sim: survived, rise at 200 Hz | 3/3, 1.19 cm | 3/3, 0.34 cm |
| CPU "as trained" sim: survived, rise at 200 Hz | 3/3, 1.27 cm | 3/3, 2.61 cm |
| peak servo current (CPU) | 1.00 A | 1.75 A |
| Step 0 best open-loop jump (any landing) | 0.8 cm | 2.1 cm |
| **Jump onto one foot**, best checkpoint | v2 iteration 100 | v1 iteration 750 |
| commanded-foot hold after the jump, survivors (GPU) | 0.42 s median, 0.54 s max | 0.38 s, 0.54 s |
| COM rise above take-off, surviving jumpers (GPU) | 0.96 cm | 3.09 cm |
| **Stand on one foot** (stage A), best checkpoint | iteration 700 | iteration 600 |
| commanded-foot hold, survivors (GPU / CPU ref / CPU as trained) | 3.88 / 2.14 / 3.52 s | 3.90 / 3.56 / 3.48 s |
| **Gap jump** (v2), best checkpoint | iteration 1200 | iteration 900 |
| success by gap width 0 / 5 / 10 / 15 / ≥ 20 cm (GPU, 9 each) | 8 / 9 / 7 / 2 / 0 of 9 | 8 / 8 / 2 / 0 / 0 of 9 |
| into the pit, all widths (GPU) | 0.43 | 0.65 |
| CPU replay from standing, success at 5 / 10 / ≥ 15 cm (ref; as trained; 3 each) | 3 / 0 / 0; 3 / 1 / 0 | 3 / 0 / 0; 2 / 0 / 0 |
| planner trials, true gap (v0): jumped / refused | 2 / 8 (both 5 cm: across, unconfirmed) | 0 / 10 |
| planner trials, estimated gap (v1): jumped / refused | 2 / 8 (5 cm: 1 across unconfirmed, 1 fell) | 0 / 10 |
| perception: median width / distance error (v1) | 0.33 / 0.23 cm | 0.42 / 0.11 cm |

The planner jumps when the table rate at w_hat + 2 cm is at least 80 %. At 1.75 A the 10 cm rate (2/9) pulls 5 cm + 2 cm below the bar, so it refuses everything.

What didn't work, and what was tried:
- **One foot.** Stage B v1 (JumpHigh's reward plus one-foot hold, landing bonus and wrong-foot terms; 1500 iterations at each current) never paid its landing bonus: the height frontier paid ~2.6 per episode against ~0.8 for the hold, and the jump kept rising. v2 capped the height pay at 3 cm and continued from v1's last checkpoint: the jump came down (COM rise above standing 5.6 → 3.9 cm by iteration 600) but the hold did not get longer. A machine reboot stopped v2 at iteration 649; it was not repeated at 1.75 A. The hold counts only the commanded foot alone on the ground, upright: counting either foot credited VelStand's side-step gait with ~1 s.
  Is it possible at all? `ceiling.py --hop` searched 69,120 open-loop one-legged hops (21 left-leg parameters) from a one-foot stance taken from the stage A policy: at 1.0 A the longest hold after a hop is 0.30 s and no hop flies 60 ms; at 1.75 A one program hops 35 ms (COM +0.32 cm) and stays on its foot, 1 of 10,718 candidates that flew at least 20 ms. At the real robot's current limit the trick looks out of reach; at 1.75 A it exists only on a knife-edge. (`uv run --no-sync python ceiling.py --hop-report`)
- **Gap.** The first two gap runs learned nothing: the duck crossed, then crouched below the success height and kept its progress reward, and the success hold needed both feet down on every step, which sampled actions never managed. Fixed (progress paid only while standing and clawed back if lost; the hold counts grounded steps). That run (v1) then learned and collapsed: success over gaps > 0 peaked at iteration 400 (0.15: 5 cm 6/9, 10 cm 2/9) and was 0 at most checkpoints from 1000 on, where any commanded gap > ~3 cm made the duck drop its trunk within 9 steps. `diag_gap_rewards.py` sums every reward term per episode, noise-free and with the checkpoint's own exploration noise. Noise-free, crossing 5 cm earns +20 and the collapse -5.1, so the collapse is not what the reward wants. With the noise (std 1.3–2.0 per joint), `action_rate_l2` costs 13–31 per episode at width 0 for iterations 400–1000 (mean of 18 episodes per checkpoint, nearly all surviving to the timeout) even at its first weight (0.36 noise-free), against 5 for a fall: ending the episode beats any attempt the noise makes uncertain. JumpHigh's schedule doubles that weight at iterations 600 and 1200, where v1 dipped and then collapsed. (The export probe's |a| ≈ 1600 at iteration 1000 came from its synthetic inputs; real rollouts stay at 5–10.) v2 keeps the weight at −0.05 and lowers PPO's entropy coefficient from 0.01 to 0.002: the noise falls from 0.63 to 0.43, an episode under it returns +14 to +20 at 0–5 cm, and nothing collapses through 1500 iterations.
  The planner's jump hand-off was checked too: holding still 1 s with the head level before triggering (`PlannerConfig.ready_s`) did not help at 5 cm (0/12 confirmed vs 2/12 without), so it is off by default.
- **Refusing.** The gap command lets the policy stay put on an infeasible gap; it never learned to (refusal ≤ 0.08 at every checkpoint). The planner does the refusing instead.

The real robot's firmware cannot pass a per-jump gap width to a skill (`robotctl` triggers a constant command), so the gap loop is sim-only.

## Step 0: what the hardware can do

Before any learning: how high and how far can the Microduck jump at all? `ceiling.py` writes the servos' position targets at 50 Hz from a 14-number scripted jump (crouch, push with knee/ankle timing offsets, landing pose; symmetric legs) and searches it with CMA-ES in 01's verified CPU sim (BAM XL330 servos, `groundcontact` robot, no backlash). It tries three firmware current limits: 1.0 A (the real robot), 1.75 A (Pollen's mjlab training default) and none. Each objective × limit gets the same budget: 6 seeds × 80 generations × 16 candidates = 7,680 rollouts. Upright runs start from the best near-upright candidate of their unconstrained run.

![ceiling chart](media/ceiling_chart.png)

These are the **best open-loop jumps found**, so they are lower bounds on the hardware, not its maximum. A closed-loop policy may do better. Every number below is printed by `report.py`.

| best found | 1.0 A (real robot) | 1.75 A (mjlab) | no limit |
|---|---|---|---|
| **Real jump**: COM rise above takeoff, any landing | 0.8 cm (125 ms flight) | 2.1 cm (180 ms) | 2.1 cm (140 ms) |
| ... landing upright, still upright 1 s later | 0.3 cm (25 ms) | 0.3 cm (30 ms) | 0.7 cm (20 ms) |
| Trunk apex over standing height, any landing | 2.6 cm (15 ms flight) | 2.7 cm (20 ms) | 2.7 cm (10 ms) |
| ... landing upright | −1.0 cm (never above standing) | 1.5 cm | 2.4 cm |
| **Longest jump**: trunk x, takeoff to touchdown (feet) | 12.5 cm (8.0) | 17.2 cm (11.1) | 16.6 cm (10.6) |
| ... landing upright | −0.2 cm (no forward jump) | 0.4 cm | 0.8 cm |
| Peak motor current, peak torque (best long jump) | 1.00 A, 0.366 N·m | 1.75 A, 0.641 N·m | 3.05 A, 0.963 N·m |
| One foot held ≥ 0.5 s, open loop (1.0 A) | no: 0.405 s without a jump, 0.220 s landing a jump | | |

"Upright" means that from touchdown, only the soles touch the floor for 1 s, tilt stays under 20° and ends under 10°, and 0.5 s later it is still under 20°. Upright rows are the best of all upright candidates at that limit, whichever run found them.

- **Open loop, the duck can jump or land, not both.** Only 18 of the ~138,000 jump candidates land upright, and none of them flies longer than 30 ms. Not one of the 22,805 candidates with ≥ 50 ms of flight lands upright. Every best jump with real flight (≥ 95 ms) dives forward and tilts 68–81° within a second of touchdown.
- **"Trunk apex" is mostly leg extension.** The best trunk-apex jumps fly 10–20 ms and the COM barely rises. Straightening the legs above the standing crouch gives the 2.6–2.7 cm. Even among jumps with ≥ 50 ms of flight, the best trunk apex (2.5 / 2.7 / 2.7 cm) comes with only 0.5 / 0.1 / 0.0 cm of COM rise. COM rise in flight is the number to beat, and for every best it matches v_z²/2g at takeoff (no contact-spring exploits).
- **The real robot's 1.0 A limit costs a lot; above 1.75 A there is little to gain.** 1.0 A cuts the real jump from 2.1 to 0.8 cm and the long jump from 17.2 to 12.5 cm. With no limit the motors hit their 0.963 N·m stall torque. The no-limit "current" (up to 3.63 A) is BAM's `ctrl / kt`: it reads high when a joint is back-driven, while the applied torque stays capped. No candidate's joints passed 16.5 rad/s, below the ~24 rad/s where BAM's 1.0 A limiter stops holding.
- **The jumps are knife-edge.** A long jump found under one limit mostly fails under another: 1.75 A's 17.2 cm becomes 0.8 cm with no limit. On the ±1° backlash robot the 1.0 A long jump drops from 12.5 to 0.7 cm, and none of the upright landings stays upright.
- **The home pose doesn't stand open-loop.** Held open-loop it tips forward past 20° after 0.96 s; the policies keep it balanced. Every jump starts from home + hip pitch −0.025 + ankle 0.075 rad, which holds 10 s (max tilt 1.24°).

Compute: 140,800 rollouts at 28.1 ms each (one core), 65.9 core-minutes on 4 workers.

```bash
uv run --no-sync python ceiling.py --selftest   # reset == fresh sim, current-limit switch, cost
uv run --no-sync python ceiling.py              # search (resumable shards in data/ceiling_runs/),
                                                # checks, media/ceiling_*.mp4, chart, report
uv run --no-sync python report.py               # every number above, from data/ceiling.parquet
```
