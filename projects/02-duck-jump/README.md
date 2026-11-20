# 02 · duck-jump

![hero](media/hero.gif)

**Question:** how high and how far can a 0.74 kg robot duck jump? Pollen Robotics' [Microduck](https://github.com/pollen-robotics/microduck_rl) learns three jumps: a vertical high jump, a jump that lands on one foot, and a jump across a gap it has to see first.

**Build:**
- **Step 0, the physical limit** (below): CMA-ES over scripted open-loop jumps in 01's verified CPU sim (BAM XL330 servos), at the real robot's 1.0 A servo current limit and at mjlab's 1.75 A.
- **Three RL tasks** in mjlab (MuJoCo Warp) + rsl_rl PPO, our package `rfs_duck_tasks/`, each trained at 1.0 A and at 1.75 A, warm-started from 01's VelStand policy: `Rfs-JumpHigh` (COM-height frontier, flight required, land upright, the frontier clawed back on a fall), `Rfs-JumpOneFoot` (land on the commanded foot and hold it), `Rfs-JumpGap` (gap width and distance in the command; refusing an infeasible gap is allowed). Each is a Roulade-style episodic skill: a 61-D observation, a constant command, the ±1° backlash robot, domain randomisation.
- **Perception and planning on the CPU** (`gap_perception.py`, `gap_trial.py`): the head's 8×8 ToF sensor (the vendor's `tof.py` model, dropouts, mounting error) → an edge map in the odometry frame (IMU + leg odometry, no ground-truth pose) → a planner that walks up, looks down, stops, and jumps only if a feasibility table measured on the gap policy says it can.
- **Transfer check** (`replay.py`): every exported checkpoint replayed in 01's CPU BAM sim at the same current limit, triggered the way 01's scheduler triggers Roulade, and measured the same way as the GPU eval.
- The duck, its BAM servo model and the vendor clones come from [01 · duck-brain](../01-duck-brain), installed as the `rfs-01-duck-brain` workspace package (`from ducks import get_duck`), not copied.

**Result:** high jump at 1.0 A: TBD (pending final run). At 1.75 A: TBD (pending final run). One foot: TBD (pending final run). Widest gap cleared: TBD (pending final run). Open-loop ceiling for comparison: 0.8 cm COM rise at 1.0 A, 2.1 cm at 1.75 A (Step 0). See `media/chart.png`.

![chart](media/chart.png)

**Surprise:** the first reward was hackable, and the standard height metric hid it. With reward v1 (a trunk-height frontier, no clawback), iteration 200 jumps and lands: 63/64 GPU episodes survive, COM +3.15 cm above standing (median), 100 ms of flight. By iteration 1999 the median "jump" is +4.28 cm and 0/64 survive: it learned to dive. Most of either number is leg extension, not flight: measured above the take-off height (GPU eval, 50 Hz samples, which read high because the reference sample can be up to 20 ms before lift-off), iteration 200's surviving jumpers rise 0.49 cm (median), iteration 1999's jumpers 1.87 cm. The chart's RL bars therefore use the CPU replay's 200 Hz take-off rise, the definition step 0 uses. Reward v2 pays only for COM height a fall cannot keep. Its numbers: TBD (pending final run).

**Transfer to the CPU sim:** GPU eval vs CPU replay at the best checkpoint of each final run: TBD (pending final run). (Reward v1's iteration 200 survives 63/64 on the GPU but 0/3 CPU replays.)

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

`make demo` also writes `media/progress_<run>.mp4` (each run's checkpoints side by side, then its best take-off and landing in true slow motion). Every frame is a CPU BAM sim replay with a fixed camera; the gap chapter draws the ToF rays from `gap_perception`'s ray origins and directions, the true edges (white), the estimated edge brackets (orange), the planned arc (orange dots: a ballistic arc from the decision's w and d with the best measured take-off rise, a drawing of the plan, not a simulation) and the COM path, and includes a jump into the pit with the planner overridden.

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
