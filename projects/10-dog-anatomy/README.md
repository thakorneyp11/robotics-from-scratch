# 10 · dog-anatomy

![hero](media/hero.gif)

*The simulated dog gets up from its side and from its back, at the torque limit its maker's model gives its servos. Both motions are played blind: nothing on the dog tells them how it is going.*

**Question:** we bought a small wheel-legged robot dog, the XGO-mini2SW. Before training anything for it: what is it made of, what can we read and command, where are its limits, and can its servos get it back on its feet after a fall?

Everything here is simulation and reading source code. **No number below has been checked on the real dog yet.** The list of what to measure first is at the end.

**Build:**
- **The body** (`experiments/anatomy/`): Luwu's own MuJoCo model, checked against the geometry inside the firmware. The same joint angles go into both, and the feet and gripper should land in the same place.
- **Getting up** (`experiments/rollover/`): a get-up is four poses of 15 servo angles with a time for each, then back to standing. A random search (the cross-entropy method) looks for one that ends standing, at 0.45 N·m and then at lower and lower torque limits.
  - A motion counts only if the dog is upright with nothing but its wheels on the floor for the last second.
  - Luwu's model lets legs pass through the body. So we test the real surfaces for crossings at 50 poses a second, and a try where two parts cross counts as a failure.
  - The score is the number of clean get-ups in 200 worlds the search never saw: floor friction 0.5 to 1.2, weight ±10 %, lying up to 15° differently, joints up to 0.1 rad off.
- **The wire** (`experiments/link/`): our own serial client, written from Luwu's protocol document. One class can only read. The other may move joints, behind fixed rules (wheels stopped first, start from the measured pose, small steps inside both ranges, let go when it tips or goes silent). It has only ever talked to a fake dog (`fake_dog.py`).
- **The stock brain**: what the phone app, the tricks and the voice AI already do, traced from microphone to servo in [STOCK_BRAIN.md](STOCK_BRAIN.md).

## The dog on one page

| | |
|---|---|
| weight | 1163 g in the model: body 354, legs 457, wheels 240, arm 112 |
| joints | 12 in the legs, 4 wheels, 3 in the arm, 1 gripper |
| servo torque | 0.45 N·m limit in the model |
| computers | Raspberry Pi CM5 for apps and AI, ESP32 for servos and balance, one serial wire between them |
| we can read | every joint angle, the IMU (tilt, gyro, acceleration), battery, as a 50 Hz stream |
| we can command | body motion, tricks, one foot, or every joint angle |

Leg servos are numbered by leg (front left 1x, front right 2x, back right 3x, back left 4x) and by joint:

| joint | servo IDs | range in the firmware | range in the model |
|---|---|---|---|
| hip | 13, 23, 33, 43 | −35 to 35° | −34 to 34° |
| thigh | 12, 22, 32, 42 | −70 to 120° | −70 to 109° |
| calf | 11, 21, 31, 41 | −70 to 60° | −65 to 60° |
| wheel | 10, 20, 30, 40 | spins | spins |
| arm turn | 54 | −180 to 180° | −180 to 180° |
| arm shoulder | 53 | −93 to 86° | −94 to 74° |
| arm elbow | 52 | −55 to 96° | −54 to 90° |
| gripper | 51 | −80 to 80° | not modelled |

**Result:** RESULT_TODO

![chart](media/chart.png)

TABLE_TODO

- **Falling over is the normal case.** Dropped 200 times at random orientations, holding its standing pose, the dog lands on its wheels 26 times. It ends on a side 92 times, on its back 59 times, and somewhere in between 23 times.
- **Standing is cheap.** The busiest servo holds 0.11 N·m in the default pose, a quarter of its limit.
- **Signs and zeros agree.** For all 12 leg joints and the arm's shoulder and elbow, the model and the firmware put the foot or gripper in the same place to within 3.1 mm, apart from a constant 7.9 mm sideways offset at the feet. Flipping any one sign misses by 15 mm or more. The arm's turn joint is not covered by this check.

**Surprise:**
- **The two disagree on the length of the lower leg:** 68.5 mm in the firmware, 75.3 mm in the model. The agreement above needs the model's length. A ruler on the real dog settles it.
- **60 % of the weight is in the legs and wheels,** so swinging the legs moves the whole dog. SURPRISE_TODO
- **The stock voice AI should turn the dog too little.** Asked for 90°, it commands 64° to the left and 66° to the right, from the formulas in Luwu's code.
- **Luwu's Python library and firmware scale thigh angles differently.** Ask for 60° and the servo is told 80.5°; the worst case is 27° off. Our client uses the newer command, which takes degrees.
- **The model's IMU sits back to front:** its x and y axes point the opposite way from the body's. A policy that mixes its gyro with body-frame gravity gets two signs wrong.
- **The 50 Hz stream does not fit the default serial speed.** One 254-byte message takes 22 ms at 115200 baud, and 50 Hz leaves 20 ms. The client has to raise the speed first.

**Not known until we touch the dog:** the firmware version it runs; real servo torque, speed and delay (the model predicts a 0.3 rad step rises in about 70 ms and overshoots by 31 to 34 %); weight; lower-leg length; whether the wheels keep turning after a crash of our program; the arm turn's sign.

**Expert check:** an open-loop get-up found by search is an existence proof for this model at that torque, not a controller, and "none found" at a lower torque is only a statement about this search budget. EXPERT_TODO

```bash
make demo P=10-dog-anatomy
```

The demo fetches Luwu's model into `vendor/` on its first run and replays the stored motions. To search again: `uv run --no-sync python -m experiments.rollover.search`, then `experiments.rollover.audit` to replay the motions in a changed simulator.

Luwu's robot model is fetched, not redistributed: [luwu_description](https://github.com/LuwuDynamics/luwu_description) carries no licence file. The pictures here are renders of it.
