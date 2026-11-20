# 02 · duck-jump

![hero](media/hero.gif)

**Question:** how high and how far can a 0.74 kg robot duck jump? Pollen Robotics' [Microduck](https://github.com/pollen-robotics/microduck_rl) learns three jumps: a vertical high jump, a jump that lands on one foot, and a jump across a gap.

**Build:** TODO. The duck, its BAM servo model and the vendor clones come from [01 · duck-brain](../01-duck-brain), installed as the `rfs-01-duck-brain` workspace package (`from ducks import get_duck`), not copied.

**Result:** TODO, with a number you measured. See `media/chart.png`.

**Surprise:** TODO, the thing that didn't go as expected.

**Expert check:** TODO, the core idea in two sentences.

```bash
make demo P=02-duck-jump
```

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
