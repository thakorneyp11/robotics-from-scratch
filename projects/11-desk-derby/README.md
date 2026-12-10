# 11 · desk-derby

![hero](media/hero.gif)

*The race, replayed on the CPU: a fixed wide shot over the 3.0 m course, a camera following each racer below, an orange marker over the leader. It runs until the fourth racer is home (15.1 s).*

**Question:** five office objects, each moved only by its own motors (a laptop lid, a chair's seat and backrest, a stapler arm, a filing cabinet's drawers, a cardboard box's flaps), all trained with the same PPO recipe. Which one learns to race fastest down a lane?

**Build:**
- **The racers** are MJCF built from primitives by `experiments/core/objects.py` (written to `assets/mjcf/`). The films add visual-only detail parts (a keyboard, drawer handles, armrests: no mass, no contact) and muted material colours; the physics is the same model. Each motor is a model input, not something learned:

| racer | mass | motors |
|---|---|---|
| laptop | 1.4 kg (base 1.0, lid 0.4) | lid hinge 0–135°, ±3 N·m |
| office chair | 12.25 kg | seat spin (unlimited) ±4 N·m, back tilt −5 to 25° ±40 N·m; casters passive |
| stapler | 0.35 kg (base 0.15, arm 0.2) | arm hinge 0–180°, ±0.7 N·m |
| filing cabinet | 30.5 kg (shell 20, three drawers 3.5 each) | 3 drawer slides 0–0.45 m, **±150 N each** (was ±60 N, see Surprise) |
| cardboard box | 0.61 kg | 4 flap hinges 0–260°, ±0.3 N·m each |

- **One task per racer** in mjlab + rsl_rl PPO (`rfs_office_tasks/`): 4096 envs, 10 s episodes, a 15° yaw jitter at spawn, and any pose allowed (an episode ends only on the timeout or a NaN state).
  - **Reward:** `race_progress` pays +10 per metre of new forward ground along the lane. Only the record pays, so rocking in place earns nothing (`tests/test_race.py` checks this).
  - **Small costs:** lane drift (−0.5·m²), action rate (−0.01) and motor effort (−0.05·(force/limit)²).
  - **Domain randomisation:** friction ×0.7–1.3, mass ×0.85–1.15, motor strength ×0.8–1.2 (not on the chair).
- **Runs:** a 200-iteration pilot each, then 1500 iterations (147M env steps) each, saving a checkpoint every 100. Every checkpoint has an ONNX export, a probe check against the torch actor and a metrics row.
- **How it's scored:** every checkpoint is replayed on the CPU in plain MuJoCo (`experiments/race/cpu_eval.py`) from 7 spawn yaws (−15° to +15°) for 20 s. A checkpoint's score is its mean distance along the lane, and the best one races. The CPU replay feeds the policy the same observations the GPU task does (`tests/test_parity.py`).
- **The race** (`experiments/race/race.py`): five lanes, each racer on its own collision layer so no two touch, and a finish line at 3.0 m. The finish line was set after the evals, from the measured distances.

**Result:** the filing cabinet wins the race in 9.52 s. That is on ±150 N drawer motors; at ±60 N it never learned to move.

| place | racer | time to 3.0 m | best checkpoint | mean distance in 20 s (7 yaws) |
|---|---|---|---|---|
| 1 | filing cabinet (±150 N) | **9.52 s** | iteration 200 | 6.41 m |
| 2 | stapler | 13.57 s | iteration 500 | 4.55 m |
| 3 | office chair | 13.70 s | iteration 1499 | 4.46 m |
| 4 | laptop | 15.10 s | iteration 100 | 4.09 m |
| 5 | cardboard box (seed 43) | did not finish, 1.29 m at 24 s | iteration 1300 | 1.06 m |

- **How they move** (from the clips):
  - The cabinet stays upright and slams its drawers in and out, so the shell stick-slips forward.
  - The stapler tumbles; only 5 of its 7 eval runs end upright.
  - The chair works its seat and backrest and rolls on its casters.
  - The laptop flaps its lid and scoots.
  - The box beats its flaps and shuffles.
- **Each racer alone:** the checkpoint it races with, filmed solo on its lane for 10 s from a spawn yaw of 0°, with a camera that follows it. The numbers on screen are the replay's own: time, distance along the lane, forward speed, and `up` (+1 upright, −1 upside down).

| laptop | office chair | stapler |
|---|---|---|
| ![laptop](media/run_laptop.gif) | ![office chair](media/run_office_chair.gif) | ![stapler](media/run_stapler.gif) |
| iteration 100 (9.9M env steps): **2.05 m** in 10 s | iteration 1499 (147M): **2.20 m** | iteration 500 (49M): **2.25 m** |

| filing cabinet (±150 N) | cardboard box (seed 43) |
|---|---|
| ![filing cabinet](media/run_filing_cabinet.gif) | ![cardboard box](media/run_cardboard_box.gif) |
| iteration 200 (20M): **3.20 m** in 10 s | iteration 1300 (128M): **0.52 m** |

  These 10 s distances are from the single 0° film (`data/race/runs.json`); the table above scores each checkpoint as the mean of 7 yaws over 20 s.

- **Most of the learning is early.** The laptop, chair and cabinet reach at least 90 % of their best distance by iteration 100 (9.9M env steps); the stapler reaches 84 % and the box 51 %. The laptop and the cabinet peak early (iterations 100 and 200) and then lose 9 % and 12 % by iteration 1499 as the cost terms smooth their motion. See `media/chart.png`.

![chart](media/chart.png)

**Surprise:** one motor number decided the race.
- **At ±60 N per drawer**, the cabinet's full run never learned to move on the CPU: every checkpoint ends between −0.34 and +0.08 m after 20 s, and from iteration 1100 it sits still. Its GPU training reward was small but not zero (about 0.22 by the end). Why that does not show in the CPU replay was not tested: the GPU sim, or the friction and motor-strength randomisation in training, could each explain it.
  These ±60 N numbers were measured before commit `a38b6e2` raised the motor force; replaying that run at a later commit loads the ±150 N model and gives different numbers (`data/eval/race_filing_cabinet_full_s42/` holds the original eval).
- **At ±150 N** (the only change, to the cabinet's model only), it covered 5.88 m in 20 s by iteration 100 and won. Three drawers at full force push hard enough on the 30.5 kg shell to beat the floor's grip.
- **The box's first full run collapsed to standing still.** Its action noise fell from 0.99 to 0.015 by iteration 150, and its progress reward stayed at 0.000 for all 1500 iterations. A second run with the same config and seed 43 learned to move (1.06 m in 20 s), and the race uses that one. The pilot (seed 42, 200 iterations) had moved 0.53 m in 10 s, so the task was learnable; the full run just fell into the do-nothing optimum.

**What else was checked:**
- **Drop tests:** each racer settles upright after spawning, moving 2.0–2.5 mm (`experiments/review/models_check.py`).
- **Unit tests:** rocking earns no progress, new ground pays, a NaN state ends the episode, and lanes never touch (`tests/`, `rfs_office_tasks/tests/`).
- **Speed:** 101k–156k env steps/s with random actions at 4096 envs (`data/speed_4096.json`).

**Expert check:** a pure progress reward with any pose allowed turns each object's single motor into whatever locomotion its contact geometry allows: stick-slip for the cabinet, tumbling for the stapler, rolling for the chair. Whether a racer learns at all can hinge on the motor force (the cabinet) or on the seed (the box).

Compute: seven full runs of 1500 PPO iterations (4096 envs) at 1357–1612 s each on an RTX 4080, plus five 200-iteration pilots. These are wall times to each run's last iteration, from its `metrics.jsonl`.

```bash
make demo P=11-desk-derby
```

`demo.py` only renders: it needs the training exports and the CPU evals first (`experiments/race/train_race.py`, then `experiments/race/cpu_eval.py --run …` per racer).
