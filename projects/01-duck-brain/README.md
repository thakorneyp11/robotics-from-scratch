# 01 · duck-brain

![hero](media/hero.gif)

**Question:** what happens between a walking robot's IMU and its motors, 50 times a second? This project traces it through [Open Duck Mini v2](https://github.com/apirrone/Open_Duck_Mini), a 3D-printed open-source biped whose training code, trained policy and onboard runtime are all public.

**Build:**
1. Clone the three Open Duck repos at pinned commits.
2. Port the sim inference loop so it runs headless, and prove the port matches the original **bit for bit**.
3. Log every stage of every control step to `trace.parquet`.
4. Read the robot's onboard loop next to the sim's to map each arrow to a file and line.
5. Run 115 simulated walks to measure what each sim-vs-robot difference does.

![stack map](media/stack_map.png)

## Result

The published policy (`BEST_WALK_ONNX_2.onnx`) walks in MuJoCo straight from the checkpoint. Its 101-number observation matches the layout read from the code:

`gyro 3 · accel 3 · command 7 · q−q₀ 14 · 0.05·q̇ 14 · last 3 actions 42 · motor targets 14 · foot contacts 2 · phase [cos, sin] 2`

Commanded 0.15 m/s, it walks at **0.096 m/s** (64 % of the command) and never falls.

The policy is a small MLP, read from the ONNX graph: 101 → 512 → 256 → 128 → 28 with SiLU (`x·sigmoid(x)`) activations, 220,060 parameters. The observation is normalised inside the graph (a baked-in mean and std), and the 28 outputs are split in two, with `tanh` on the 14 actions. That is why every action stays in (−1, 1).

**Videos** (`media/`, not committed; `make demo` writes them):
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

![chart](media/chart.png)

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

## Sim vs real: the diff table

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

## Surprise

- **The official sim script doesn't match the training code.** `mujoco_infer.py` adds 1.3 m/s² to the accelerometer's x axis. The training env tries the same with JAX's `.at[0].set(...)` but never assigns the result, so as written it adds nothing, and the robot code adds nothing either.
  - `joystick.py` last changed on 2025-03-24, nine days before `BEST_WALK_ONNX_2.onnx` was uploaded (2025-04-02). The checkpoint was most likely trained with this code, but the repo doesn't record that.
  - Taking the offset out makes the simulated duck walk **15 % faster** (0.110 vs 0.096 m/s) and drift less sideways (0.12 vs 0.19 m over 15 s).
- **The sim code no longer installs as written.** `Open_Duck_Playground` ships without a lockfile and pins `playground>=0.0.3`. Today that resolves to MuJoCo Playground 1.0.1, which no longer has `mujoco_playground._src.mjx_env` or `ml_collections`, so `mujoco_infer.py` dies at import. Resolving dependencies as of the repo's last commit fixed it:
  ```bash
  uv sync --exclude-newer 2025-08-06T00:00:00Z
  ```
  That gives playground 0.0.5, MuJoCo 3.3.4 and jax 0.7.0. The script then ran unmodified in a window under WSLg: 1,393 control steps of 101-D observations, standing upright.
- **MuJoCo 3.3.4 and 4.0.1 differ from the first 20 ms.** The difference shows before the policy acts: the accelerometer z reads 12.8 vs 8.8 m/s² at step 0. Both settle into the same stance (difference 6e-5 after 28 s) and walk within 2 % of each other.

## Expert check

1. **Why offsets around a default pose, not absolute angles?** Action 0 means "stand in `home`", so a fresh network starts upright and only has to learn corrections. In the trace, |action| ≤ 0.955, so every target stays within 0.24 rad of a known-safe pose. The servos still need absolute targets, which `q₀ + 0.25·a` provides.
2. **Why feed the last three actions back in?** The joints lag their commands: the knee follows its target 80 ms late, at 0.83 of the amplitude. The policy can't tell what is still in flight unless it sees what it sent. Zeroing that history cut speed by 85 %, and the left foot never left the ground for 80 ms or more: the duck shuffled instead of stepping.
3. **What is phase `[cos, sin]` for, and why not a raw counter?** It is the gait's metronome: the policy steps in time with it. In 21 of the 22 configurations where the duck steps, measured stride frequency is within 5 % of the clock's (1.538 vs 1.543 Hz at 41.7 Hz). The exception is 31 Hz with the per-step clock: the clock says 1.16 Hz and the stride falls apart to 0.52 Hz. On a circle, step 26 sits next to step 0. A raw counter would jump from 26 to 0, and a lone sine takes each value twice per cycle.
4. **What breaks first at 40 Hz?** Not balance: none of the 85 control-rate runs fell between 31 and 62 Hz. MuJoCo at 2 ms can't do exactly 40 Hz, so I used 41.7 and 38.5 Hz. What breaks is the gait clock. Both loops advance the phase once per control step, so at 41.7 Hz the clock runs 17 % slow, stride drops from 1.84 to 1.54 Hz, steps shorten from 5.2 to 3.7 cm, and speed falls 41 %. Advancing it by `50/41.7` per step brings speed back to within 4 %. At 31 Hz the per-step clock breaks the gait outright (−80 %), while the corrected clock still walks at 0.093 m/s.

**Timing on this PC** (wall-clock, not robot timing): one control step takes 45–47 µs (median, two runs) from sense to ctrl, against a 20 ms budget. The ONNX forward pass is 21–23 µs, and 10 physics steps 110–112 µs.

## Files

| File | What it does |
|---|---|
| `fetch_vendor.py` | Clones the three repos into `vendor/` at pinned SHAs (idempotent; `vendor/` is gitignored) |
| `duck.py` | `DuckSim`, a headless port of `MjInfer` with experiment knobs, plus a per-stage record of every control step |
| `check_parity.py` | Gate: the port equals the vendor's `MjInfer.run()` bit for bit, and the themed scene has identical physics. `demo.py` runs it first. |
| `trace.py` | One 16 s walk → `data/trace.parquet` (800 rows × 236 columns). `--view` opens a live viewer paced to real time (needs a display, e.g. `DISPLAY=:0` on WSLg); same trajectory, but `us_physics` then includes the sleeps. |
| `experiments.py` | The 115-run sweep → `data/experiments.parquet` |
| `vendor_walk.py` | Drives the vendor's own `MjInfer` headless. Run it in either environment to compare MuJoCo versions. |
| `stack_map.py` | `media/stack_map.png` |
| `report.py` | Prints every number quoted in this README from the parquet files |
| `viz.py` | The traced walk replayed at every 2 ms physics step, plus duck renders with overlays (IMU arrow, joint dots, contacts, target ghost, x-ray). Visual only: frames are re-rendered from recorded state. |
| `explainer.py` | `media/explainer.mp4`, the step-by-step chapters |
| `demo.py` | All of the above, then `hero.gif` (duck walking toward the camera), `long.mp4`, `explainer.mp4` and `chart.png` |

```bash
make demo P=01-duck-brain        # ~4 min; first run also clones the vendor repos (~260 MB)

# the guide's Step 2, literally (own env, resolved as of the repo's last commit):
cd projects/01-duck-brain/vendor/Open_Duck_Playground
uv sync --python 3.12 --exclude-newer 2025-08-06T00:00:00Z   # ~5 min (jax, tensorflow)
# first import of mujoco_playground clones mujoco_menagerie: another ~5 min, once
DISPLAY=:0 uv run --no-sync playground/open_duck_mini_v2/mujoco_infer.py -o ../Open_Duck_Mini/BEST_WALK_ONNX_2.onnx
```
