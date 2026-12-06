# 01 · duck-brain

![Open Duck Mini v2 and Pollen's Microduck walking towards the camera, each with its live sensor-to-motor stack](media/hero.gif)

**Question:** what happens between a walking robot's IMU and its motors, 50 times a second? This project traces it through two small bipeds whose training code and trained policies are public: [Open Duck Mini v2](https://github.com/apirrone/Open_Duck_Mini), a 3D-printed open-source duck, and Pollen Robotics' [Microduck](https://github.com/pollen-robotics/microduck_rl), its commercial successor.

**Build:**
1. Clone each duck's repos (and the Microduck's published policies) at pinned commits.
2. Port each sim inference loop so it runs headless, and prove the port matches the original **bit for bit** (`check_parity.py`).
3. Log every stage of every control step, and read each robot's onboard loop next to its sim to map every arrow to a file and line.
4. Measure what each sim-vs-robot difference does, retrain both from scratch with their own training code, and test every checkpoint.
5. Put the two side by side (`compare.py`).

## Duck Lab (interactive)

![Duck Lab's Walk mode: Open Duck walking, with its sense, observation, policy and act panels live](media/lab/walk.png)

[`web/`](web/README.md) runs both ducks live in the browser: MuJoCo compiled to WASM, each published policy in TypeScript, in the same loop as the Python ports. Built by Thakorn Swaengkit ([ThakornS](https://thakorns.com)). It opens on the Pollen Microduck. In it you can:

- **Dissect** a duck: explode it, click a part for its joint, servo and mass, and see where each sensor sits.
- **Puppet** it: move each servo by hand, policy off, and watch target vs angle. On the floor the Microduck falls from HOME, so it starts with its neck pitched further back. That holds it up for a while, not for good: the loaded servos sag slowly and it tips in the end ([`floor_pose.py`](floor_pose.py) measures both).
- **Walk** it: steer, shove and drag the duck while its control loop runs on screen, step by step if you like. The experiments below are switches.
- **Compare** them: both ducks on the protocol below, side by side, with one shove for both.

```bash
uv run --no-sync python web_export.py --duck all --fixtures   # here, in projects/01-duck-brain
cd web && npm ci && npm run dev                                # http://127.0.0.1:5173/
```

It is not deployed yet.

## Two ducks

![comparison chart](media/chart.png)

Every number in this table is printed by `compare.py` (which reads the per-duck results) or by `report.py --duck open|micro`. The walk and shove tests are the same protocol for both: stand 1 s, then walk forward at each duck's working command (Open Duck 0.15 m/s, Microduck 0.3 m/s: from a standstill the shipped Microduck policy doesn't step at 0.15). Microduck tests run in `as_trained` physics, with each policy on the robot it was trained on.

| | Open Duck Mini v2 | Pollen Microduck |
|---|---|---|
| Hardware (sim model) | 14 joints, Feetech STS3215 serial-bus servos; 2.107 kg in the MJCF | 14 joints, Dynamixel XL330 servos; 0.737 kg in the MJCF |
| What the policy senses | BNO055 gyro + raw accelerometer, **2 foot switches**, a **gait phase clock** | LSM6DSV16X gyro + its on-chip SFLP fusion, read as **projected gravity**; no foot switches, no clock |
| Observation | **101**: gyro 3 · accel 3 · command 7 · q−q₀ 14 · q̇ 14 · last three actions 42 · motor targets 14 · foot contacts 2 · phase 2 | **61**: gyro 3 · projected gravity 3 · q−q₀ 14 · q̇ 14 · last action 14 · command 13 |
| Network (from the ONNX) | 101 → 512 → 256 → 128 → 28, SiLU, tanh on the first 14 outputs; 220,060 weights + biases | 61 → 512 → 256 → 128 → 14, ELU, outputs used raw (no tanh, no clip); 197,774 weights + biases |
| Actuator in sim | MuJoCo position actuator, kp 13.37 N·m/rad, ±3.23 N·m; target = q₀ + 0.25·action | BAM model of the XL330 (firmware P loop → PWM → DC motor), ≤ 0.963 N·m at 7.4 V; training adds 14 backlash hinges of ±1°; target = q₀ + 1.0·action |
| Left knee behind its target (hero walk, 4–9 s) | 80 ms, amplitude ×0.82 | 80 ms, amplitude ×0.34 |
| Training stack | `Open_Duck_Playground`: MJX (JAX) + Brax PPO | `microduck_rl`: mjlab (MuJoCo Warp) + rsl_rl PPO |
| Training cost (RTX 4080) | 8192 envs, 1,000 iterations × 163,840 = 163,840,000 env steps in 21.4 min | walk: 2048 envs, 4,000 iterations × 49,152 = 196,608,000 env steps in 3:07:41 · VelStand: 3,000 iterations, 147,456,000 env steps in 2:53:52 |
| What it learned first | stands by iteration 100 (reward 14.8 → 208.3), walks by 400 | walk run: stands by iteration 250 (reward −0.1 → 90.1), walks by 500 · VelStand run: gets up from all 24 lying starts by iteration 250 (0 at iteration 0) |
| Walk test (12 s, 5 starts): net forward speed, mean \|turn\| | published `BEST_WALK_ONNX_2`: 0.110 m/s (73 % of the command), 1.8° · our retrain (1000): 0.112 m/s (74 %), 16.2° | shipped `velstand`: 0.134 m/s (45 %), 13.1° · our VelStand (2999): 0.104 (35 %), 34.6° · shipped `alpha_walking`: 0.134 (45 %), 20.8° · our walk (3999): 0.086 (29 %), 77.9° |
| Shove test (40 shoves, 0.3–1.0 m/s): falls past 70° tilt | published 16/40 · our retrain 21/40 | shipped `velstand` 15/40 · our VelStand 15/40 · `alpha_walking` 15/40 · our walk 20/40 |
| ... and up again by 12 s | n/a: only the soles collide, so a fallen duck can't get up in this sim | `velstand` 15 of 15 · our VelStand 14 of 15 · `alpha_walking` 0 of 15 · our walk 0 of 20 |
| Get-up test (24 lying starts) | n/a | `velstand` 23/24 · our VelStand 23/24 · `alpha_walking` 0/24 · our walk 0/24 (all four on the VelStand robot, so the two walk policies are not on their own training robot here) |
| Published skills | 1 policy (walk) | 10 policies: walk + stand, the earlier walk/stand pair, sit-stand, ground pick, two kicks, roulade, roller skates and crouch (see [Skills](#skills)) |
| Known sim-vs-robot mismatch | `mujoco_infer.py` adds +1.3 m/s² to the accelerometer's x axis, training and robot add nothing: without it the sim walks 15 % faster (0.1101 vs 0.0959 m/s) | the robot's runtime scales actions by 0.9 and low-passes the targets (head 0.5, legs 0.7), training and `infer_policy.py` don't: −9 % at 0.3 m/s (scale alone −14 %, low-pass alone +13 %) |

What the comparison shows:
- **Both stand before they walk.** Open Duck stands by iteration 100 and steps by 400; the Microduck walk run stands by 250 and steps by 500. In both, the reward has already jumped (14.8 → 208.3, −0.1 → 90.1) before a single step is taken.
- **They fall about as often; what differs is what happens next.** Under the same shoves, every policy falls in 15–21 of 40. The two VelStand policies are back up after 14 and 15 of their 15 falls. The walk-only policies never get up, and Open Duck can't in this sim at all.
- **Open Duck tracks its command closer.** Its walks reach 73–74 % of 0.15 m/s. The Microduck reaches 29–45 % of 0.3 m/s, and all four of its policies turn more (a mean of 13.1–77.9° by 12 s, against 1.8° for Open Duck's published one).
- **The Microduck costs far more wall-clock per step.** Open Duck's 164 M steps took 21.4 min with 8192 envs; the Microduck walk's 197 M took 3:07:41 with 2048: 127,413 against 17,459 env steps per second (VelStand: 14,135).

`media/long.mp4` (2 min 8 s, 1280×720, 25 fps; not committed, `make demo` writes it): the two ducks walking with their live stacks; what each senses; the two observation layouts; the two networks; the two actuator models with each knee's target and angle; the walk test and a 1.0 m/s shove side by side (Open Duck freezes at the fall, the Microduck gets back up); training progress on a shared env-steps axis and a shared wall-clock axis; what each learned first, as renders of those checkpoints; a few seconds of four Microduck skills from `skills.mp4`; the mismatch each project has; and the chart. Every Microduck frame carries the meshes' attribution.

```bash
uv run python compare.py               # media/hero.gif, media/long.mp4, media/chart.png + the table's numbers
uv run python compare.py --no-media    # the numbers only
uv run python compare.py --only walk   # one long.mp4 section -> media/compare_walk.mp4, to check it
```

## Choosing the duck

Every script takes `--duck open|micro` (default `open`):

- `open`: Open Duck Mini v2, the [Open Duck](#open-duck-mini-v2) sections below.
- `micro`: Pollen Robotics' Microduck, the [Microduck](#pollen-microduck) sections. `ducks/microduck.py` is a headless port of its CPU rehearsal script, `scripts/infer_policy.py`, with the same BAM actuator model of the XL330 servos. `check_parity.py`, `trace.py`, `experiments.py`, `report.py`, `stack_map.py`, `explainer.py`, `how_it_works.py`, `training_eval.py`, `training_video.py` and `skills.py` (Microduck only) all work for it; `train_progress.py` trains it in `microduck_rl`'s own venv.

Each duck reads and writes its own folders, named by its `--duck` value:

| Path | Contents |
|---|---|
| `data/open/`, `data/micro/` | parquet files and training checkpoints (gitignored) |
| `media/open/`, `media/micro/` | that duck's renders (`.gif`/`.png` committed, `.mp4` ignored) |
| `media/hero.gif`, `media/long.mp4`, `media/chart.png` | the project contract `make demo` checks: the two-duck comparison (`compare.py`) |

```bash
uv run python report.py --duck open
uv run python report.py --duck micro
uv run python fetch_vendor.py --duck micro    # the two Pollen repos + the published policies
```

`demo.py` renders the Open Duck set and then runs `compare.py`. The Microduck's own videos come from their scripts (`explainer.py`, `how_it_works.py`, `skills.py`, `training_video.py`, each with `--duck micro`), and `compare.py` reuses their data and `skills.mp4` as they are, so re-run those when their inputs change.

## Open Duck Mini v2

![Open Duck walking towards the camera with its live stack](media/open/hero.gif)

The Open Duck's training code, trained policy and onboard runtime are all public. Its stack, sim and robot side by side:

![stack map](media/open/stack_map.png)

### Result

The published policy (`BEST_WALK_ONNX_2.onnx`) walks in MuJoCo straight from the checkpoint. Its 101-number observation matches the layout read from the code:

`gyro 3 · accel 3 · command 7 · q−q₀ 14 · 0.05·q̇ 14 · last 3 actions 42 · motor targets 14 · foot contacts 2 · phase [cos, sin] 2`

Commanded 0.15 m/s, it walks at **0.096 m/s** (64 % of the command) and never falls.

The policy is a small MLP, read from the ONNX graph: 101 → 512 → 256 → 128 → 28 with SiLU (`x·sigmoid(x)`) activations, 220,060 parameters. The observation is normalised inside the graph (a baked-in mean and std), and the 28 outputs are split in two, with `tanh` on the 14 actions. That is why every action stays in (−1, 1).

**Videos** (`media/open/`, not committed; `make demo` writes them):
- `long.mp4` (64 s): the traced walk with the live stack, then **0.1× slow motion**, re-simulated at 2 ms resolution. One 20 ms control step spans 5 frames, one stage per frame, and a translucent orange "ghost" shows the duck posed at its motor targets, so you can see the motors chasing them. After that come the control-rate race, the ablation race, the chart and the stack map.
- `explainer.mp4` (59 s): one stage per chapter, each with its own overlay and live numbers:
  1. the loop
  2. IMU, shown as the measured acceleration arrow inside a see-through body
  3. joint encoders, one dot per servo
  4. foot contacts and forces, plus the gait clock dial
  5. the 101-number observation
  6. the network
  7. action → target, with the target ghost
  8. the PD motors at 0.1×, knee target vs actual at 2 ms resolution
- `how_it_works.mp4` (261 s): the slow, deep version, meant for understanding the whole machine. Nine chapters, in slow motion (0.1–0.25×) wherever something moves:
  1. **Anatomy:** callouts anchored at the real 3D positions of the IMU, all 14 joints (with servo bus IDs and rotation axes) and both foot soles, then a sim-vs-robot table for every input. Saved as `media/open/sensor_map.png`, below.
  2. **IMU:** gyro and accelerometer, with live traces and arrows. Standing still, the accelerometer reads +9.64 m/s² on z, because gravity counts.
  3. **Joint encoders:** all 14 angles and speeds, as the policy sees them.
  4. **Foot contacts:** the switches. The policy only gets 1 or 0, never MuJoCo's contact force.
  5. **The two inputs that aren't sensors:** the command and the gait clock.
  6. **The observation:** the 101 numbers of one real step, filled slice by slice from their sources.
  7. **The policy, layer by layer:** raw → normalised → 512 → 256 → 128 → 28 → tanh, as heatmaps. The 14 dropped spread outputs are marked, and each layer-3 unit's exact share of the left-knee action is shown.
  8. **Actuators:** action → target → speed clip → torque = kp·(ctrl − q), for the left knee at 2 ms resolution. In 4–12 s its torque peaks at 3.01 of the ±3.23 N·m allowed.
  9. **The whole loop,** then the live stack at real time.

![sensor map](media/open/sensor_map.png)

Every number in `how_it_works.mp4` is read from the run, the compiled model, the ONNX file or the pinned vendor sources. GPIO pins, servo IDs, baud rate, kp registers and every `file:line` are parsed out of the vendor code, so a changed pin fails the build instead of going stale. Before drawing anything, `how_it_works.py` asserts four things:
- The network, re-implemented in numpy from the ONNX initializers, matches onnxruntime on all 800 traced observations (max |diff| 4.17e-07).
- Every observation slice equals its source: the sensors, the previous three actions, the previous targets and the clock.
- MuJoCo's `actuator_force` equals clip(kp·(ctrl − q), ±3.23 N·m).
- The 128 layer-3 shares plus the bias add up to the knee's pre-activation.

![chart](media/open/chart.png)

| Experiment (5 seeds each, 16 s, 0.15 m/s command) | Speed | vs baseline | Falls |
|---|---|---|---|
| Baseline: vendor sim settings, 50 Hz | 0.0959 m/s | | 0/5 |
| **41.7 Hz control, phase clock ticks once per step** (as both loops are written) | 0.0562 | −41 % | 0/5 |
| 41.7 Hz control, phase clock kept in real time | 0.0918 | −4 % | 0/5 |
| 31.2 Hz control, phase clock per step | 0.0196 | −80 % | 0/5 |
| Accelerometer x offset 0 instead of +1.3 (what the training and robot code add) | 0.1101 | **+15 %** | 0/5 |
| Robot phase order (build obs, then advance the clock) | 0.0959 | 0 % | 0/5 |
| No speed clip (the robot has it commented out) | 0.0943 | −2 % | 0/5 |
| All three robot settings together | 0.1074 | +12 % | 0/5 |
| **Last three actions zeroed in the observation** | 0.0147 | **−85 %** | 0/5 |

All 115 runs stayed upright: the base never dropped below 0.152 m (0.154 m standing), and the up-vector test never fired. The seeds add ±0.05 m/s of base velocity at reset, which moves speed by at most 0.0013 m/s. The vendor's own `MjInfer` walks at 0.0962 m/s under MuJoCo 4.0.1 and 0.0981 m/s under MuJoCo 3.3.4, so effects within about 2 % (phase order, speed clip) are within the version spread.

### Watching it learn

![training](media/open/training.gif)

I retrained the policy from scratch with the vendor's own training code, unchanged: `joystick.Joystick` with the imitation reward, `randomize.domain_randomize`, and Brax PPO with the vendor runner's hyperparameters. The only change is the schedule: 1,000 PPO iterations of 163,840 simulated control steps each (164 M in total), with a checkpoint every 100. It took **21.4 minutes on the RTX 4080** (`metrics.jsonl`, at the last evaluation). Every exported checkpoint matches its JAX policy to within 0.0024 on fixed probe inputs.

Each checkpoint then gets two tests in `DuckSim`, with the observation built as in training (accelerometer +0):
- **Walk test:** 0.15 m/s forward, 12 s, 5 starts.
- **Shove test:** 0.3–1.0 m/s added to the base velocity at 4 s and 8 s, from 8 directions, the same kind of push training uses.

| Iteration | Training reward | Training episode (of 1,000 steps) | Walk test | Speed (m/s) | Falls at a 0.6 m/s shove |
|---|---|---|---|---|---|
| 0 | 14.8 | 55 | falls forward (3/5) | 0.000 | 5/8 |
| 100 | 208.3 | 510 | stands, never steps | −0.001 | 4/8 |
| 200 | 204.2 | 466 | stands, never steps | 0.000 | 5/8 |
| 400 | 274.8 | 600 | walks, drifts off course | 0.116 | 2/8 |
| 600 | 252.0 | 538 | walks, drifts off course | 0.116 | 7/8 |
| 800 | 284.3 | 608 | walks, drifts off course | 0.105 | 3/8 |
| 1000 | 272.4 | 585 | walks, drifts off course | 0.112 | 5/8 |
| published `BEST_WALK_ONNX_2` | n/a | n/a | walks | 0.110 | 3/8 |

What the numbers show:
- **It learns to stand before it learns to walk.** By iteration 100 the reward has jumped from 15 to 208 without a single step. The +20 per-step "alive" reward pays for not falling, and standing still is the cheapest way to collect it (alive is 9,328 of the iteration-200 episode's per-term totals). Stepping appears between iterations 300 and 400.
- **After that, the walk test is solved and drift is what fails.** From iteration 400 on, every checkpoint walks at 0.105–0.116 m/s (18 strides in 11 s). Most end up 0.3–0.5 m off to the side or turned 15–48°: the command asks for vy = 0 and yaw = 0, and the policy only roughly holds them. Iterations 700 and 900 stay on course.
- **Shoves are what keep the training score from improving.** No checkpoint falls at 0.3 m/s, every one falls at 1.0 m/s (the published policy too), and at 0.6 m/s it's a coin flip that doesn't improve with training. Training shoves are uniform in 0.1–1.0 m/s every 5–10 s, so most 20 s episodes include one that topples the duck. That is why the training episode length plateaus near 600/1,000 and the reward plateaus with it.
- **Only the foot soles have collision geometry** (2 of the model's 46 robot geoms). A fallen duck would sink through the floor, which training never sees, because it ends the episode as soon as the trunk tips past horizontal. The video freezes there too.

`training.mp4` (71 s) shows:
- every checkpoint side by side on the walk test, then on the 0.6 m/s shove test
- one close-up per checkpoint: its training score, where that score comes from, our test results, how it fails, and falls replayed at 0.25×
- the chart

```bash
vendor/Open_Duck_Playground/.venv/bin/python train_progress.py   # ~22 min on an RTX 4080 -> data/open/training/
uv run python training_eval.py                                    # walk + shove tests -> data/open/training_*.parquet
uv run python training_video.py                                   # media/open/training.{mp4,gif}, training_chart.png
```

![training chart](media/open/training_chart.png)

### Sim vs real: the diff table

Sim means `Open_Duck_Playground/playground/open_duck_mini_v2/` at `b9be205`. Real means `Open_Duck_Mini_Runtime/` at `376de65`, where `scripts/v2_rl_walk_mujoco.py` (class `RLWalk`) is the loop that runs on the duck's Raspberry Pi. The Microduck column is from `pollen-robotics/microduck_rl` at `0daab16`, `tasks/microduck_velocity_env_cfg.py`, which is Pollen Robotics' commercial successor; "not checked" means I didn't verify it there.

| Stage | Sim | Real | Why it differs | Microduck (`microduck_rl`) |
|---|---|---|---|---|
| IMU source | MuJoCo `gyro` + `accelerometer` sensors, read at the control instant (`mujoco_infer_base.py:239,242`) | BNO055 over I2C in NDOF mode with an axis remap. A thread samples at the control rate; the loop takes the latest queued sample (`raw_imu.py:123,150`) | The real IMU has its own clock, mounting and fusion mode. Sim has none of that. | The actor sees angular velocity + **projected gravity**, not the raw accelerometer (`USE_PROJECTED_GRAVITY = True`). IMU mounting error randomised up to 6°; 0–1 step delay. |
| Accelerometer offset | `accel[0] += 1.3` (`mujoco_infer.py:74`). The training env writes `accelerometer.at[0].set(...)` and discards the result, so its code adds +0 (`joystick.py:502`) | `accelero[0] -= x_offset`, with `x_offset = 0` in code because `tare_x()` is commented out (`raw_imu.py:139`). Any physical sensor bias is not modelled. | Only the inference script adds the offset. Measured: removing it makes the sim walk **15 % faster** with less drift. | n/a (no raw accelerometer in the actor) |
| Joint velocity | `qvel`, exact (`mujoco_infer.py:77`) | Servo-reported velocity over the serial bus, rounded to 0.001 (`rustypot_position_hwi.py:148`) | Sim gives true velocity for free; the robot has to read it from the servo. Training adds ±2.5 rad/s of uniform noise to cover the gap. | Noise ±0.25 rad/s, fixed 1-step delay |
| Joint position | `qpos` of the 14 actuated joints | Servo position minus a per-joint calibration offset, rounded to 0.001 (`rustypot_position_hwi.py:146`) | Calibration error exists only on the robot. Training adds 0.03–0.08 rad of noise. | Per-joint encoder bias ±0.015 rad, noise ±0.001 |
| Foot contacts | Any MuJoCo contact between a foot body and the floor body (`mujoco_infer_base.py:259`) | Two GPIO switches with pull-ups, pins D22 and D27 (`feet_contacts.py:18`) | Sim reports exact contact; a switch is a binary threshold with its own bounce. | not checked |
| Phase clock | Advance `imitation_i`, then build obs (`mujoco_infer.py:176`) | Build obs, then advance, plus a `phase_frequency_factor_offset` from `duck_config.json` (`v2_rl_walk_mujoco.py:257`) | Order differs by one tick. Measured: no effect on speed. | no phase term in this file (the mjlab base template wasn't checked) |
| Action → target | `q₀ + 0.25·action`, q₀ = keyframe `home` (`mujoco_infer.py:212`) | `init_pos + 0.25·action` (`v2_rl_walk_mujoco.py:290`); `init_pos` equals `home` exactly | Same. | not checked |
| Filtering | Clip to ±5.24 rad/s × 20 ms; low-pass commented out (`mujoco_infer.py:217`) | Clip commented out. Optional low-pass on *targets* (only with `--cutoff_frequency`), after 1 s. Head targets += gamepad (`v2_rl_walk_mujoco.py:301,310`) | The robot smooths at the servo instead. The clip binds on only 0.8 % of joint-steps in the trace. Measured: removing it has no effect beyond the version spread. | not checked |
| Loop timing | 10 × `mj_step(2 ms)` per control step, exactly 50 Hz in sim time (`mujoco_infer_base.py:15-16`) | `sleep(1/50 − took)`; prints a warning when a step overruns (`v2_rl_walk_mujoco.py:325-328`) | The robot can be late; sim never is. Training adds a 0–2 step random action delay. | Trained at 50 Hz (README) |
| Servo control | `<position>` actuator, kp 13.37, torque ≤ 3.23 N·m, damping 0.56, armature 0.027 (`xmls/open_duck_mini_v2.xml:49`) | Feetech STS3215's own PD: register kp 30 (head 8), kd 0 (`v2_rl_walk_mujoco.py:179`) | Different units: sim kp is N·m/rad, the servo's is a register value. The MuJoCo knee lags its target by **80 ms** (4 control steps). | BAM actuator model; joint friction and armature randomised ±10 %; kp randomisation present but switched off |
| Randomisation | Training: gyro ±0.1, accel ±0.05, joint pos/vel noise, pushes, 0–2 step action delay. Its 0–2 step IMU delay is applied to gravity, which **is not in the actor's observation** (`joystick.py:522`) | n/a | The IMU delay never reaches the policy as written. | CoM ±3 mm (curriculum to ±8 mm), mass/inertia ±5 %, foot friction 0.7–1.3, pushes ±0.3 m/s, encoder bias, IMU tilt; backlash model variants (`config_mjcf_walk_backlash.json`); PPO via rsl_rl on mjlab 1.3.0 |

### Surprise

- **The official sim script doesn't match the training code.** `mujoco_infer.py` adds 1.3 m/s² to the accelerometer's x axis. The training env tries the same with JAX's `.at[0].set(...)` but never assigns the result, so as written it adds nothing, and the robot code adds nothing either.
  - `joystick.py` last changed on 2025-03-24, nine days before `BEST_WALK_ONNX_2.onnx` was uploaded (2025-04-02). The checkpoint was most likely trained with this code, but the repo doesn't record that.
  - Taking the offset out makes the simulated duck walk **15 % faster** (0.110 vs 0.096 m/s) and drift less sideways (0.12 vs 0.19 m over 15 s).
- **The sim code no longer installs as written.** `Open_Duck_Playground` ships without a lockfile and pins `playground>=0.0.3`. Today that resolves to MuJoCo Playground 1.0.1, which no longer has `mujoco_playground._src.mjx_env` or `ml_collections`, so `mujoco_infer.py` dies at import. Resolving dependencies as of the repo's last commit fixed it:
  ```bash
  uv sync --exclude-newer 2025-08-06T00:00:00Z
  ```
  That gives playground 0.0.5, MuJoCo 3.3.4 and jax 0.7.0. The script then ran unmodified in a window under WSLg: 1,393 control steps of 101-D observations, standing upright.
- **MuJoCo 3.3.4 and 4.0.1 differ from the first 20 ms.** The difference shows before the policy acts: the accelerometer z reads 12.8 vs 8.8 m/s² at step 0. Both settle into the same stance (difference 6e-5 after 28 s) and walk within 2 % of each other.

### Expert check

1. **Why offsets around a default pose, not absolute angles?** Action 0 means "stand in `home`", so a fresh network starts upright and only has to learn corrections. In the trace, |action| ≤ 0.955, so every target stays within 0.24 rad of a known-safe pose. The servos still need absolute targets, which `q₀ + 0.25·a` provides.
2. **Why feed the last three actions back in?** The joints lag their commands: the knee follows its target 80 ms late, at 0.83 of the amplitude. The policy can't tell what is still in flight unless it sees what it sent. Zeroing that history cut speed by 85 %, and the left foot never left the ground for 80 ms or more: the duck shuffled instead of stepping.
3. **What is phase `[cos, sin]` for, and why not a raw counter?** It is the gait's metronome: the policy steps in time with it. In 21 of the 22 configurations where the duck steps, measured stride frequency is within 5 % of the clock's (1.538 vs 1.543 Hz at 41.7 Hz). The exception is 31 Hz with the per-step clock: the clock says 1.16 Hz and the stride falls apart to 0.52 Hz. On a circle, step 26 sits next to step 0. A raw counter would jump from 26 to 0, and a lone sine takes each value twice per cycle.
4. **What breaks first at 40 Hz?** Not balance: none of the 85 control-rate runs fell between 31 and 62 Hz. MuJoCo at 2 ms can't do exactly 40 Hz, so I used 41.7 and 38.5 Hz. What breaks is the gait clock. Both loops advance the phase once per control step, so at 41.7 Hz the clock runs 17 % slow, stride drops from 1.84 to 1.54 Hz, steps shorten from 5.2 to 3.7 cm, and speed falls 41 %. Advancing it by `50/41.7` per step brings speed back to within 4 %. At 31 Hz the per-step clock breaks the gait outright (−80 %), while the corrected clock still walks at 0.093 m/s.

**Timing on this PC** (wall-clock, not robot timing): one control step takes 44–47 µs (median, three runs) from sense to ctrl, against a 20 ms budget. The ONNX forward pass is 21–23 µs, and 10 physics steps 110–125 µs.

## Pollen Microduck

Pollen Robotics' commercial successor to Open Duck. Its training code (`microduck_rl`, on mjlab), its published policies and its robot runtime (`robotd`) are public.

### What the trace shows

All from `report.py --duck micro`; the side-by-side with Open Duck is [Two ducks](#two-ducks). The walk policy is `velstand.onnx`, the "walk" entry of Pollen's published policy set.

- **The port matches Pollen's script bit for bit.** `check_parity.py --duck micro` runs the real `infer_policy.py`, with the viewer, terminal and wall clock stubbed out. In eleven cases (0.15 and 0.3 m/s, zero command, a sit-stand flip, a ground pick, a mid-run joystick change, the raw-accelerometer and no-BAM paths, a left kick in the ball scene, a 2 s roulade, and the roller with its crouch) observations, actions, motor targets, joint state and BAM torques are identical to the last bit. The script's own 100-step BAM check also passes on MuJoCo 4.0.1.
- **From a standstill, it doesn't walk at 0.15 m/s.** In the 16 s trace (the Open Duck schedule) it moves 4 mm forward and turns at 0.003 rad/s against 0.6 commanded. No five-seed config walks at 0.15 m/s except one with a broken sensor input (see the raw-accelerometer result below). Already moving, it keeps going: after 3 s at 0.3 m/s it holds 0.0502 m/s at 0.15 (E8). The training command sampler has no deadband: it draws uniformly in ±0.4 m/s.
- **At 0.3 m/s it walks at 0.0985 m/s, 33 % of the command**: 2.50 strides per second, 3.9 cm steps, no falls.
- **The last action is the gait.** Zero it in the observation and the duck stands still at 0.3 m/s (−100 %). On Open Duck, zeroing the three-action history cost 85 %.
- **There is no clock to break.** Unlike Open Duck, the Microduck observation has no phase input. Changing the control rate shifts speed smoothly: −25 % at 66.7 Hz, +13 % at 40 Hz, +25 % at 33.3 Hz. Slower control gives longer steps (5.5 vs 3.9 cm) at a lower stride rate.
- **Raw accelerometer in place of projected gravity** (the script's `--raw-accelerometer`): at 0.3 m/s it steps faster (3.17 Hz) and turns 72° off course, tipping up to 71.5°. Along its own heading it covers 0.230 m/s; its net world-x speed is −0.0731 m/s. It is also the only config that moves at 0.15 m/s (0.0894 m/s, 1 fall in 5).
- **Sim vs training vs robot, at 0.3 m/s:**
  - The training setup (`as_trained`: backlash, velstand's training robot with its 70 colliding geoms, implicitfast, 3–6 step command delay) walks 34 % faster, with 7.1 cm steps (heading turns 24°).
  - Backlash alone: +11 %.
  - MuJoCo's position actuator instead of BAM: +15 %, but its heading turns 43° and it drifts 0.745 m sideways.
  - The robot's action path (`as_deployed`: scale 0.9, low-pass 0.5/0.7): −9 %. Scale 0.9 alone is −14 %, the low-pass alone +13 %.
  - A 6.5 V pack: −12 %. With the robot's voltage compensation on, +1 %.
- **It gets back up.** In Open Duck's shove test (shoves at 4 s and 8 s, 8 directions), the duck falls past horizontal in 33 of 96 runs. All 33 count as recovered by 12 s under velstand's own definition (tilt under 25°, trunk above 0.09 m). At 0.15 m/s: no falls up to 0.6 m/s, 2/8 at 0.75, 6/8 at 1.0, 7/8 at 1.2. Velstand is trained to get up, and here it does.
- **Timing on this PC:** sense, observation, ONNX and action take 79.5 µs (median) of the 20 ms budget. The four 5 ms physics steps, with BAM updating the friction every step, take 336 µs.

Two things to know when reading these numbers:

- **The low-pass filter.** The robot's runtime says its 0.5/0.7 low-pass is "the values the alpha policies are TRAINED with" (`deploy/robotd.toml:232-235`, `robotd/src/control.rs:63-67`). The training configs at the pinned `microduck_rl` commit have no action filter, and Pollen's notes there say the policies are unfiltered.
- **The training model.** The published walk policy trained on the all-collisions robot with backlash, on which mjlab makes 70 robot geoms collide (`as_trained` uses that robot). `infer_policy.py` loads the ground-contact robot without backlash, so `reference` mode does too.

The stack map, drawn from the pinned sources: `media/micro/stack_map.png`.

### Explainers

![Microduck sensor map](media/micro/sensor_map.png)

The Microduck has its own pair of explainer videos, built on the same plumbing as Open Duck's (`explainer.py --duck micro`, `how_it_works.py --duck micro`; the content is in `micro_story.py`). Both replay the 0.3 m/s walk in `reference` mode:
- `media/micro/explainer.mp4` (70.5 s): one stage per chapter, from the IMU's projected gravity to the BAM servo model.
- `media/micro/how_it_works.mp4` (286.7 s): the slow version. Anatomy (the poster above), the IMU, joint encoders, the feet (simulated contact, which the policy never sees), the 13-number command, the 61-number observation, the policy layer by layer, the BAM actuators and the backlash the training adds (`as_trained`, on velstand's 70-geom training robot), then the live stack. Before drawing, `micro_story.py` asserts that its numpy forward pass equals onnxruntime on every traced observation, that every observation slice equals its source, and that BAM's torque law and friction budget, recomputed in numpy, equal what BAM wrote.

### Skills

![Microduck skills](media/micro/skills.gif)

Pollen publishes ten policies for the Microduck ([`pollen-robotics/microduck-policies`](https://huggingface.co/pollen-robotics/microduck-policies) at `236d183`, Apache-2.0). `skills.py --duck micro` runs each one in its own scene through the same bit-exact port of `infer_policy.py`, the ball scene for kicks and the rollers scene for the roller pair. It writes `media/micro/skills.mp4` (2 min 10 s: one chapter per skill, each with a 0.25× slow-motion replay), the GIF above, and `data/micro/skills.parquet` (86 runs). `check_parity.py` now also covers a kick in the ball scene, a roulade and the roller with its crouch.

Timing comes from `manifest.json`, the file the robot's daemon reads. The sit cycle and roulade chaining follow `robotd`. Physics and the action path follow `infer_policy.py`: action scale 1.0, except 0.8 for the roller and crouch (from the manifest). The pass criteria are mine, and every number below comes from the run in the video.

| Skill | Policy | What the 13-D command carries | Measured |
|---|---|---|---|
| Walk and stand | `velstand.onnx` | twist (vx, vy, wz); body roll/pitch tilt the trunk when standing | 0.36 m in 4 s at vx 0.3 (0.09 m/s); +31° in 2 s at wz 0.6; body pitch 0.3 rad tilts the trunk 15°, roll 0.3 rad 14° |
| Previous pair | `alpha_walking.onnx` + `alpha_stand.onnx` | twist; at \|twist\| ≤ 0.05 `infer_policy.py` switches to the stand net, which reads body pose | 0.33 m in 3.5 s; body z −3 cm moves the trunk 0.0 cm; roll 0.3 rad tilts it 15°, pitch −0.3 rad 16° |
| Sit and stand | `alpha_sitstand.onnx` | vx slot = posture flag (1 sit, 0 stand), head slots live | trunk 11.6 → 6.0 cm seated; rise peaks at 6° tilt, then velstand takes over |
| Ground pick | `alpha_ground_pick.onnx` | twist slots = phase clock (cos 2πφ, sin 2πφ, 0), period 4 s, ends at φ 0.7 | mouth tip 2.7 cm above the floor, 1.4 s in; back upright (0.2°) |
| Kick, left / right | `ball_kick_left.onnx` / `ball_kick_right.onnx` | all zero | ball peaks at 0.88 / 0.79 m/s and rolls 2.93 / 2.82 m in 4.5 s, 11° / −12° off the heading; robot tilt peaks at 2.8° / 4.1° |
| Roulade | `roulade.onnx` | all zero | one press: 0 full rolls in 11 trigger times; button held: 9 in 11 |
| Roller skates | `roller.onnx` | vx push/back, wz slot = heading error | 1.53 m of path, top speed 0.27 m/s; +150° in 1.5 s at heading error +0.3 |
| Roller crouch | `roller_crouch.onnx` | phase clock, period 5 s, ends at φ 0.7 | entered at 0.22 m/s, glided 12 cm, trunk 7.1 cm lower and back up |

What surprised me:

- **One roulade press doesn't roll.** The manifest gives the roulade a 1.0 s window, and `robotd` hands back to the gait when it ends. In this sim the roll needs about 2 s. Pressed once, the duck gets its head down (peak 285°) and falls back onto its feet. I triggered it at 11 times between 1 and 3 s and it never completed a roll. Holding the button chains a second 1.0 s window, and then 9 of 11 complete. `infer_policy.py`'s default is one 2.0 s window, which also rolls (359°).
- **The kick is over in half a second.** The manifest's 0.5 s window and `infer_policy.py`'s 3.0 s window give the same ball: 2.93 m for the left foot. Triggered at 5 times between 1 and 3 s, both feet pass every time, and ball travel varies by 0.05 m at most.
- **Standing up from the seat tips backward half the time.** I ran the same walk → sit → stand cycle with 18 timings (walk 0–3 s, settle 1–3 s, seat 2–4 s). Sitstand's rise tipped past 60° in 9 of them. `robotd` hands over to velstand after the 1 s rise, and velstand got up all 18 times. `infer_policy.py` keeps running sitstand, which ended upright in only 9.
- **The roller has a dead zone and no brake.** `roller.onnx` was trained as `Velocity-Swizzle`, according to its ONNX metadata. Held for 8 s from standstill, vx 0.2 and 0.4 go nowhere (+0.00 and +0.01 m), vx 0.6 covers +1.35 m, and vx −0.5 rolls it backward (−0.35 m). The Swizzle config at the pinned commit says the same thing: negative vx means go backward, not brake. At vx 0 it stops within 1.3 s, because `infer_policy.py` gives the wheel bearings 0.003 N·m of friction.
- **alpha_stand ignores the body height command.** A ±3 cm body z command doesn't move the trunk, while roll and pitch tilt it by about 15°.

**Licence:** the Microduck meshes are © Pollen Robotics, CC BY-NC-SA 4.0. Every rendered Microduck frame (`skills.mp4`, `skills.gif`) carries that attribution, and these media are for non-commercial use only. The policies are Apache-2.0.

```bash
uv run python skills.py --duck micro              # ~5 min: metrics, video, GIF
uv run python skills.py --duck micro --no-media   # metrics only, ~30 s
```

`demo.py` doesn't re-render it; `compare.py` cuts four short clips from `skills.mp4` for the comparison film, so re-run `skills.py` if its inputs change.

### Watching it learn (walk)

![Microduck training](media/micro/training_walk.gif)

I retrained the Microduck's walk from scratch with Pollen's own training code (`microduck_rl` on mjlab): the task `Mjlab-Velocity-Rough-Backlash-MicroDuck`, 2048 parallel envs (4096 didn't fit in the RTX 4080's 16 GB), seed 42, 4,000 PPO iterations. That is 196,608,000 simulated control steps (49,152 per iteration = 2048 envs × 24 steps) in **3 h 07 min 41 s**. A checkpoint every 250 iterations, from iteration 0 (after the first update) to 3999, was exported to ONNX; every export matches its torch policy to within 4.8e-7 on fixed probe inputs.

Each checkpoint, plus the two shipped walking policies (`velstand.onnx`, `alpha_walking.onnx`), then gets the Open Duck tests in `MicroduckSim`, in two physics modes:
- **reference**: `infer_policy.py`'s loop (the shipped groundcontact robot with its 11 collision geoms, no backlash, Euler).
- **as_trained**: the walk task's robot: ±1° backlash, implicitfast, a 3–6 physics-step command delay, and the 5 collision geoms mjlab gives this robot (the soles, the trunk's power support and both legs). Not matched: the rough floor, domain randomization and observation noise. The shipped policies run on this robot too, although velstand was trained on a different one: this table compares everything on one robot. ([Two ducks](#two-ducks) instead takes each shipped policy from the run whose robot it was trained on.)
- **Walk test:** stand 1 s, then forward at 0.3 m/s (the speed the shipped velstand walks at) and at 0.15 m/s (Open Duck's speed), 12 s, 5 starts.
- **Shove test:** 0.3–1.2 m/s added to the base velocity at 4 s and 8 s, from 8 directions, walking at 0.15 and at 0.3 m/s.

A fall is the trunk passing horizontal (projected gravity z > 0), as for Open Duck; "recovered" means upright again at 12 s (tilt < 25°, trunk above 9 cm).

| Iteration | Training reward | Training episode (of 1,000) | 0.3 m/s, as_trained | Speed along heading (m/s) | Mean \|turn\| by 12 s | 0.3 m/s, reference | 0.15 m/s, as_trained | Falls at a 0.6 m/s shove (as_trained, 0.3 m/s) |
|---|---|---|---|---|---|---|---|---|
| 0 | −0.1 | 23 | falls forward (5/5) | n/a | n/a | slumps, never steps (not upright at 12 s) | falls forward (5/5) | 8/8 |
| 250 | 90.1 | 960 | stands, never steps | 0.000 | 0.5° | stands, never steps | stands, never steps | 5/8 |
| 500 | 84.2 | 867 | walks, drifts off course (3/5) | 0.148 | 53.7° | walks, drifts off course (4/5) | walks (3/5) | 5/8 |
| 1000 | 95.5 | 893 | walks, drifts off course (4/5) | 0.177 | 44.0° | walks, drifts off course | walks, drifts off course | 3/8 |
| 2000 | 88.7 | 889 | walks, drifts off course (4/5) | 0.138 | 19.6° | walks | walks (4/5) | 5/8 |
| 2250 | 85.0 | 902 | stands, never steps | 0.000 | 0.8° | stands, never steps | stands, never steps | 5/8 |
| 3000 | 87.9 | 860 | walks, drifts off course | 0.166 | 120.1° | walks, drifts off course | stands, never steps | 4/8 |
| 3250 | 93.3 | 916 | walks (3/5) | 0.181 | 4.3° | walks, drifts off course | stands, never steps | 4/8 |
| 3999 | 90.2 | 867 | walks, drifts off course | 0.136 | 77.9° | walks, drifts off course | stands, never steps | 4/8 |
| shipped `velstand.onnx` | n/a | n/a | walks (3/5) | 0.141 | 15.7° | walks | stands, never steps | 2/8 |
| shipped `alpha_walking.onnx` | n/a | n/a | walks (3/5) | 0.142 | 20.8° | walks | stands, never steps | 2/8 |

The verdict is the most common of the 5 starts (the count is given when it isn't 5/5); speed and turn are 5-start means. `report.py --duck micro` prints all 17 checkpoints.

What the numbers show:
- **It stands first, again.** By iteration 250 the reward has gone from −0.05 to 90.1 and episodes last 960 of 1,000 steps, without a step taken. Walking appears by iteration 500. After that the training reward only wanders (84–99 at the checkpoints; 96.6 averaged over the last 50 iterations).
- **Our walks move as fast as Pollen's, but most of them turn.** At 0.3 m/s in as_trained physics, the checkpoints from 500 on that step move 0.135–0.181 m/s along their own heading (0.107 for iteration 2500, which stands on 2 of its 5 starts; the shipped pair: 0.141 and 0.142). But for 11 of those 14 checkpoints the mean heading change by 12 s is 40–133°, against 16–21° for the shipped pair. The exceptions are 2000 (20°), 2500 (9°) and 3250 (4°, though 2 of its 5 starts still end more than 0.3 m to the side). Iteration 3999 turns 78° (as_trained) and 107° (reference).
- **Somewhere after iteration 2000 it stops walking at 0.15 m/s.** Checkpoints 500–2000 walk at 0.15 m/s in as_trained physics. From 2250 on, every checkpoint stands still at 0.15, which is what both shipped policies do. Over the same iterations the training curriculum raised the share of envs commanded to stand still from 2 % to 25 % (reached by iteration 2000) and the action-rate penalty weight from −0.1 to −1.0 (by 1500). That is a coincidence in time; I haven't tested whether it is the cause. Iteration 2250 doesn't step even at 0.3 m/s.
- **The rough floor never got rough.** mjlab's terrain curriculum starts the envs spread over levels (mean 2.4 at iteration 0). By iteration 250 the mean level is 0.000, and at every later checkpoint it is at most 0.007: the "Rough" run spent almost all of its training on the lowest terrain level.
- **Shoves: no better than at iteration 250.** Walking at 0.3 m/s in as_trained physics, a 0.6 m/s shove fells 2–5 of 8 for every checkpoint from 250 on, and the shipped pair 2/8. None of the 1,071 shove falls in as_trained physics ends upright, for any policy, shipped velstand included. In reference physics, shipped velstand is upright again after all 33 of its falls, and our checkpoints after 7 of 731. So shipped velstand does get back up on the groundcontact robot (11 collision geoms) but never on the walk task's robot (5), which is not the robot it was trained on either.

How this retrain differs from the Open Duck one:

| | Open Duck | Microduck (walk) |
|---|---|---|
| Training code | `Open_Duck_Playground`, unchanged | `microduck_rl` at `0daab160d`, unchanged |
| Simulator / algorithm | MJX (JAX) / Brax PPO | mjlab (MuJoCo Warp) / rsl_rl PPO |
| Envs × steps per iteration | 163,840 control steps | 2048 × 24 = 49,152 |
| Iterations / total steps | 1,000 / 164 M | 4,000 / 197 M |
| Wall time (RTX 4080) | 21.4 min | 3 h 07 min 41 s |
| Checkpoints | every 100 | every 250, from 0 |
| Training shoves | 0.1–1.0 m/s every 5–10 s | ±0.3 m/s in x and y every 3–6 s |
| Robot extras | — | backlash, rough-terrain curriculum, domain randomization |

`training_walk.mp4` (73 s) shows every checkpoint side by side on the 0.3 m/s walk test and then on the 0.6 m/s shove test (as_trained physics), one close-up per checkpoint with its training score, where that score comes from (`Episode_Reward/*` × the 20 s episode) and our test results, and then the chart. Every Microduck frame carries the meshes' attribution.

```bash
vendor/microduck_rl/.venv/bin/python train_progress.py --duck micro --task walk   # ~3 h 08 min on an RTX 4080
vendor/microduck_rl/.venv/bin/python train_progress.py --duck micro --export <run dir>
uv run python training_eval.py --duck micro --run walk    # ~12 min, 2 processes -> data/micro/training_*_walk.parquet
uv run python training_video.py --duck micro --run walk   # ~5 min -> media/micro/training_walk.{mp4,gif}, training_walk_chart.png
uv run python report.py --duck micro                       # every number above
```

![Microduck training chart](media/micro/training_walk_chart.png)

### Walk + recover (VelStand)

![Microduck VelStand training: every checkpoint getting up from its back](media/micro/training_velstand.gif)

Next I trained Pollen's walk-and-recover task, `Mjlab-VelStand-Rough-Backlash-MicroDuck`, warm-started from our walk's final checkpoint (`model_3999.pt`: weights, observation normalizers and optimizer; the iteration counter and curricula restart at 0). The run used 2048 envs, seed 42 and 3,000 PPO iterations: 147,456,000 simulated control steps in **2 h 53 min 52 s** on the RTX 4080. The 13 checkpoints (0, 250, …, 2750, 2999) match their torch policies to within 3.6e-7 on the probe inputs. The first launch was OOM-killed at about iteration 330 and was restarted from scratch, so the run that counts is a clean one.

This is not "our walk plus getting up". VelStand behaviour-clones its upright frames towards a *walk anchor* and its fallen frames towards a *stand expert*. Both teachers are Pollen's (Hugging Face `pollen-robotics/microduck-training` @ `64d28ce`; the walk anchor is `441tzs6d@3750`, the checkpoint behind `alpha_walking.onnx`). So its walking is distilled towards Pollen's walk, not ours. Our walk supplies only the starting weights.

The tests are the walk-run tests plus a get-up test, with one change: **as_trained here is the VelStand robot, with the 70 robot geoms mjlab makes collide** (checked geom by geom against mjlab's own build). The walk section's as_trained robot had 5. On this robot a duck lying on its side rests at 70–90° of tilt, so here a fall is tilt past 70° (mjlab's `fell_over`), and "up again" means upright at 12 s (tilt < 25°, trunk above 9 cm). Each test also runs our walk's `iter_3999` (the warm start) as a baseline.
- **Get-up test** (CPU, `MicroduckSim`): Pollen's six rise families from `velstand_bench.py`. The trunk lies at ±90° (face down, on its back, or on its side) with a random yaw, 5–9 cm up, with the HOME joints or with every servo drawn over the central 90 % of its range. 4 starts per family, 10 s at zero command. Upright means tilt < 30° and trunk above 8 cm, as in the bench.
- **Pollen's own benchmark** (`scripts/velstand_bench.py --only probe,rise,push --envs-per-group 32`, GPU): VelStand all-collisions + backlash on a flat floor, terminations and pushes removed, domain randomization on, every curriculum at its final stage. It has 32 envs per case and 12 s per test, and its tables round values of 10 or more to integers.

| Policy | Training reward | 0.3 m/s, as_trained | Speed along heading (m/s) | Mean \|turn\| by 12 s | Shoves, walking 0.3 m/s (as_trained): falls / up again, of 48 | Get-up, as_trained: upright of 24 (median s) | Get-up, reference: upright of 24 | Pollen bench rise, HOME face-down / back / side (%) | Pollen bench push 1.0 m/s: fell % / % of those up |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 1.1 | walks, drifts off course | 0.144 | 47.8° | 33 / 0 | 0 | 0 | 0 / 0 / 0 | 91 / 3 |
| 250 | 31.7 | walks, drifts off course | 0.147 | 32.0° | 26 / 25 | 24 (0.59) | 24 | 100 / 91 / 100 | 88 / 82 |
| 500 | 14.6 | walks (4/5) | 0.106 | 14.9° | 22 / 18 | 22 (0.63) | 24 | 100 / 84 / 91 | 78 / 84 |
| 1000 | −2.8 | walks | 0.113 | 10.9° | 30 / 30 | 24 (0.57) | 24 | 100 / 94 / 94 | 84 / 96 |
| 2000 | −1.2 | walks, drifts off course | 0.121 | 36.7° | 29 / 27 | 24 (0.59) | 24 | 100 / 97 / 100 | 84 / 85 |
| 2999 | −3.0 | walks (3/5) | 0.112 | 34.6° | 23 / 22 | 23 (0.60) | 24 | 100 / 81 / 88 | 91 / 72 |
| shipped `velstand.onnx` | n/a | walks (4/5) | 0.141 | 13.1° | 23 / 23 | 23 (0.50) | 24 | 100 / 100 / 97 | 88 / 93 |
| shipped `alpha_walking.onnx` | n/a | walks (4/5) | 0.142 | 19.6° | 26 / 0 | 0 | 0 | 0 / 0 / 0 | 97 / 0 |
| our walk `iter_3999` | n/a | walks, drifts off course | 0.137 | 82.7° | 31 / 0 | 0 | 0 | 0 / 0 / 0 | 88 / 0 |

`report.py --duck micro` prints all 13 checkpoints, both physics modes, both speeds, every shove magnitude, all six get-up families, and the bench's random-joint families and probe.

What the numbers show:
- **It learns to get up almost at once, and then stops improving.** Iteration 0 gets up from none of the 24 lying starts. By iteration 250 it gets up from all 24, in a median of 0.59 s, and every later checkpoint gets 22–24 (shipped velstand: 23). Pollen's bench agrees. From 250 on, every checkpoint rises from 100 % of the face-down spawns, as shipped velstand does, but from its back only 78–97 % (shipped: 100 %). The face-down rise time also matches across the two sims: a median of 0.24–0.30 s per checkpoint in the bench, and 0.26 s over checkpoints 250–2999 in ours (as_trained).
- **Shoves: it falls about as often as before, but now gets back up.** Walking at 0.3 m/s in as_trained physics, the checkpoints from 250 on fall in 20–30 of 48 shoves, against 31 for our walk and 23 for shipped velstand. Across both speeds they are upright again after 534 of 587 falls (reference physics: 455 of 468). Our walk gets up after 1 of 58, `alpha_walking` after none. In the bench's 1.0 m/s push, our checkpoints get up after 72–96 % of their falls (2999: 72 %), and shipped velstand after 93 %.
- **The walk turns less than ours did, but it is slower.** At 0.3 m/s in as_trained physics every checkpoint walks without falling. The mean heading change is 8–50°, against 82.7° for our walk and 13.1° for shipped velstand. The speed along the heading is 0.103–0.147 m/s (our walk 0.137, shipped 0.141). In the bench's straight-walk probe at vx 0.2, iteration 2999 makes 0.04 m/s and shipped velstand 0.10. At 0.15 m/s no policy steps, ours or Pollen's.
- **The training reward collapses while the policy improves.** The reward peaks at 91.6 at iteration 105, just after `fell_over` switches off (iteration 100), and is already down to 31.7 at 250 and 14.6 at 500, while the prone-spawn share is still 0. It ends near 0 (the 50-iteration mean at the end is −0.9). Over the same span the get-up and shove numbers above go from nothing to near shipped. The largest single term at each of the checkpoints `report.py` breaks down (250, 500, 1000, 2000, 2999) is the action-rate penalty, −52 to −60 per episode. I haven't tested what drives the fall.

Caveats:
- **Distilled towards Pollen's walk** (above): the upright behaviour is pulled towards `alpha_walking`'s checkpoint, not ours.
- **Warm start from our walk**, while shipped velstand came from Pollen's own chain of runs (v7/v9). The run used the Hub v7/v9 recipe (`ENABLE_ANCHOR_YAW_REMAP = False`, patched in for training and since reverted). Pollen's bench ran on the checkout as it is, with the flag `True`. In the bench, which writes fixed commands, I expect that to change only reward terms and command sampling, not what is measured, but I haven't checked.
- **2048 envs, not 4096**: half the samples per iteration of Pollen's setup (4096 doesn't fit in 16 GB).
- **Contact-sensor overflow**: the training log has 1,023 `contact match overflow: please increase Option.contact_sensor_maxmatch` lines (the walk run had none), and the bench log has 13,476. These are truncated *contact-sensor* matches, which feed the contact reward and critic terms. They are not dropped physics contacts.
- **Our sim is not the training env**: a flat floor, no domain randomization, no observation noise, and 4 seeded starts per get-up family. The `reference` robot (groundcontact, 11 collision geoms) is not what VelStand trained on, though every checkpoint from 250 on still gets up on it.

```bash
vendor/microduck_rl/.venv/bin/python train_progress.py --duck micro --task velstand --offline   # ~2 h 54 min
uv run python training_eval.py --duck micro --run velstand   # ~12 min, 2 processes -> data/micro/training_{eval,push,getup}_velstand.parquet
# Pollen's benchmark, from vendor/microduck_rl with the ONNX files copied as velstand_iter_NNNN / walk_iter_3999 / shipped_*.onnx:
HF_HUB_OFFLINE=1 uv run scripts/velstand_bench.py <dir>/*.onnx --only probe,rise,push --envs-per-group 32 --device cuda:0 > data/micro/velstand_bench.log   # ~18 min
uv run python training_eval.py --bench-log data/micro/velstand_bench.log   # -> data/micro/velstand_bench.parquet
uv run python training_video.py --duck micro --run velstand  # -> media/micro/training_velstand.{mp4,gif}, training_velstand_chart.png
uv run python report.py --duck micro                         # every number above (both runs)
```

`training_velstand.mp4` shows every checkpoint side by side: walking at 0.3 m/s, shoved at 1.0 m/s and played on past the fall, and getting up from its back (at 0.25×). Then each policy gets a close-up of a get-up from its side with random joints, in real time and replayed at 0.25×, next to its training score and test results. The chart comes last.

![Microduck VelStand training chart](media/micro/training_velstand_chart.png)

## Caveats

- **Our sim is not either training env.** Both ducks are tested on a flat floor with no domain randomization and no observation noise, and Open Duck without its training's action delay. The Microduck's `as_trained` mode matches its training robot (backlash, collision geoms, integrator, command delay) but not the rough terrain, the randomized masses, frictions and voltages, or the IMU delay.
- **2048 envs, not 4096.** Both Microduck retrains ran half the parallel envs of Pollen's setup, because 4096 doesn't fit in the RTX 4080's 16 GB. Open Duck ran the vendor's 8192.
- **VelStand is distilled towards Pollen's walk.** Its upright frames are behaviour-cloned towards Pollen's walk checkpoint (`alpha_walking`'s), and its fallen frames towards Pollen's stand expert. Our walk run only supplies its starting weights (see [Walk + recover](#walk--recover-velstand)).
- **Contact-sensor overflow.** The VelStand training log has 1,023 `contact match overflow` warnings, and Pollen's bench log 13,476; the walk run had none. They are truncated contact-*sensor* matches (reward and critic inputs), not dropped physics contacts.
- **Different fall tests in the per-duck sections.** The comparison uses one test for every policy (tilt past 70°). The Open Duck and Microduck walk sections count a fall when the trunk passes horizontal, and the VelStand section uses 70°, as `compare.py`'s docstring explains.

## Licence and attribution

- **Microduck meshes:** © Pollen Robotics, CC BY-NC-SA 4.0. Every rendered Microduck frame in this project (in `media/hero.gif`, `media/long.mp4` and the videos and GIFs in `media/micro/`) carries that attribution, and those media are for non-commercial use only.
- **Microduck policies and code:** Apache-2.0 (`pollen-robotics/microduck-policies`, `microduck_rl`).
- **VelStand teachers:** the walk anchor and stand expert come from Hugging Face `pollen-robotics/microduck-training` @ `64d28ce`. They were used locally for training only; nothing from that repo is redistributed here.
- **Open Duck Mini v2:** its repos' own licences apply to the cloned code, meshes and policy in `vendor/` (gitignored, fetched by `fetch_vendor.py`).

## Files

| File | What it does |
|---|---|
| `fetch_vendor.py` | Clones each duck's repos into `vendor/` at pinned SHAs (idempotent; `vendor/` is gitignored). `--duck micro` also downloads the Microduck policies from Hugging Face at a pinned revision, and refuses any file whose sha256 doesn't match the pinned table. |
| `ducks/` | The duck registry: `get_duck(name)`, `add_duck_arg(parser)`, and the `Duck` interface (`base.py`) with one adapter per robot (`open_duck.py`, `microduck.py`) |
| `ducks/open_duck.py` | `DuckSim`, a headless port of `MjInfer` with experiment knobs, plus a per-stage record of every control step. `duck.py` re-exports it for old imports. |
| `ducks/microduck.py` | `MicroduckSim`, a headless port of microduck_rl's `infer_policy.py`. It uses the BAM actuators and the skill state machine (sit-stand, ground pick, kicks, roulade), and has three modes: `reference` (the script), `as_trained` and `as_deployed`. |
| `check_parity.py` | Gate: the port equals the vendor loop bit for bit (Open: `MjInfer.run()`; Microduck: `infer_policy.py`), and the themed scene has identical physics. `demo.py` runs it first. |
| `trace.py` | One 16 s walk → `data/<duck>/trace.parquet` (Open: 800 rows × 236 columns; Microduck: 800 × 217). `--view` opens a live viewer paced to real time (needs a display, e.g. `DISPLAY=:0` on WSLg); same trajectory, but `us_physics` then includes the sleeps. |
| `experiments.py` | The sweep → `data/<duck>/experiments.parquet` (Open: 115 runs; Microduck: 145 runs at 0.15 and 0.3 m/s, plus the 96-run shove test → `shove.parquet`). `--duck micro --only <config>` reruns just those configs and splices them in, after checking that the reference rows rerun bit for bit |
| `vendor_walk.py` | Drives the vendor's own `MjInfer` headless. Run it in either environment to compare MuJoCo versions. |
| `stack_map.py` | `media/<duck>/stack_map.png`, drawn from the duck's `stack_map` rows |
| `skills.py` | Microduck only: every published policy in its own scene (default, ball, rollers) → `media/micro/skills.mp4`, `media/micro/skills.gif`, `data/micro/skills.parquet`, with the metrics printed. `--only roulade --out x.mp4 --stills dir` renders a single chapter. |
| `train_progress.py` | Retrains with the vendor code in the vendor env, a checkpoint every 100 PPO iterations. `--duck micro --task walk\|velstand` runs `microduck_rl`'s trainer with our exact flags (`--dry-run` prints them) and saves a checkpoint every 250; `--duck micro --export <run dir>` turns each checkpoint into an ONNX file, a probe check and a metrics row |
| `training_eval.py` / `training_video.py` | Walk + shove tests per checkpoint; `training.mp4`, `training.gif`, `training_chart.png`. `--duck micro --run walk`: the same in two physics modes and at two speeds → `data/micro/training_{eval,push}_walk.parquet`, `media/micro/training_walk.{mp4,gif}`, `training_walk_chart.png` (frames are streamed to the encoder, never held as a whole film) |
| `report.py` | Prints every number quoted in this README from the parquet files |
| `viz.py` | The traced walk replayed at every 2 ms physics step, plus duck renders with overlays (IMU arrow, joint dots, contacts, target ghost, x-ray) and a 3D-to-pixel projection for callouts. Visual only: frames are re-rendered from recorded state. |
| `explainer.py` | `media/<duck>/explainer.mp4`, the step-by-step chapters |
| `how_it_works.py` | `media/<duck>/how_it_works.mp4` and `media/<duck>/sensor_map.png`: the slow walkthrough, from sensors to policy layers to actuators. It includes a numpy re-implementation of the policy, checked against onnxruntime. `uv run python how_it_works.py policy` renders a single chapter to check it. |
| `micro_story.py` | The Microduck's chapters for `explainer.py` / `how_it_works.py` `--duck micro` |
| `compare.py` | The two-duck comparison: `media/hero.gif`, `media/long.mp4` (streamed, never held in memory), `media/chart.png`, and every number of [Two ducks](#two-ducks). Reads the per-duck parquets, checkpoints and `media/micro/skills.mp4`, and stops with a list of what is missing |
| `demo.py` | The Open Duck set (parity gate, trace, experiments, then `hero.gif`, `long.mp4`, `explainer.mp4`, `how_it_works.mp4` and `chart.png` into `media/open/`), then `compare.py` for the root `media/` files |

`make demo` re-renders the Open Duck set from scratch, but `compare.py` needs the gitignored per-duck results first: both ducks' training checkpoints and eval parquets (`train_progress.py`, `training_eval.py`), `experiments.py --duck micro`, and `media/micro/skills.mp4` (`skills.py --duck micro`). It stops with a list of whatever is missing.

```bash
make demo P=01-duck-brain        # ~8.5 min here; first run also clones the vendor repos (~260 MB)

# the guide's Step 2, literally (own env, resolved as of the repo's last commit):
cd projects/01-duck-brain/vendor/Open_Duck_Playground
uv sync --python 3.12 --exclude-newer 2025-08-06T00:00:00Z   # ~5 min (jax, tensorflow)
# first import of mujoco_playground clones mujoco_menagerie: another ~5 min, once
DISPLAY=:0 uv run --no-sync playground/open_duck_mini_v2/mujoco_infer.py -o ../Open_Duck_Mini/BEST_WALK_ONNX_2.onnx
```
