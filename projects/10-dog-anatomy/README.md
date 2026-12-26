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
- **The wire** (`experiments/link/`): our own serial client, written from Luwu's protocol document. One class can only read. The other may move joints, behind fixed rules (wheels stopped first, start from the measured pose, small steps inside both ranges, let go when it tips or goes silent). How strict the steps and the tilt cut are comes in three sets: `FIRST` for the first tests (3° steps, let go past 45° of tilt, refuse anything else), `RECOVERY` for getting up (no tilt cut, 5° steps, a target outside the rules is cut short instead of refused) and `WITH_CATCH`, which adds the catch's large steps for at most 0.7 s, and at most once every 2 s. Going silent or the dog shutting down lets go in all three. It has only ever talked to a fake dog (`fake_dog.py`).
- **The factory brain**: what the phone app, the tricks and the voice AI already do, traced from microphone to servo in [FACTORY_BRAIN.md](FACTORY_BRAIN.md).
- **The library**: the robot's model files, its protocol and every useful document, repo, real-robot report and paper we found, sorted by project, in [REFERENCES.md](REFERENCES.md).

## The dog on one page

![Every joint of the dog moving through its range, one at a time, with its servo number, name and angle](media/joints.gif)

*Every kind of joint, one at a time, over the range it has in the model. The moving part is lit, with the number of its servo. The gripper (servo 51) is missing because the model has it fixed.*

| | |
|---|---|
| weight | 1163 g in the model: body 354, legs 457, wheels 240, arm 112 |
| joints | 12 in the legs, 4 wheels, 3 in the arm, 1 gripper |
| servo | 0.45 N·m limit in the model; its drag then caps the speed at 11 rad/s |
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

**Result:** yes, in simulation, and with room to spare. It still gets up with every servo cut to 0.15 N·m, a third of the model's 0.45 limit. At 0.10 N·m the search found nothing.

![chart](media/chart.png)

Clean get-ups out of 200, best motion found at each torque limit:

| servo torque limit | 0.45 | 0.35 | 0.25 | 0.20 | 0.15 | 0.10 N·m |
|---|---|---|---|---|---|---|
| from its side | 199 | 200 | 200 | 200 | 162 | 0 |
| from its back | 193 | 193 | 193 | 187 | 163 | 0 |

- Every motion at 0.20 N·m and below was found by starting from the one that worked a level higher. Searches from scratch failed there.
- **The same motions in a changed simulator** (stood up, out of 200; torque at the rated limit, then at the lowest one that worked):

| changed | side, 0.45 | back, 0.45 | side, 0.15 | back, 0.15 |
|---|---|---|---|---|
| nothing | 200 | 195 | 162 | 170 |
| physics step 1 ms instead of 2 | 200 | 196 | 162 | 169 |
| wheels locked | 200 | 195 | 147 | 174 |
| servo stiffness doubled | 200 | 197 | 156 | 182 |
| servo stiffness halved | 141 | 177 | 153 | 115 |
| servo drag doubled | 200 | 175 | **0** | **0** |

  This table uses a second set of 200 worlds and counts every try that stands, so its first row differs a little from the table above, which also rejects crossings.

- **Servo speed is the number to measure, as much as torque.** In the model a servo's drag grows with its speed, so its top speed is its torque divided by its drag: 11 rad/s at 0.45 N·m, 3.8 at 0.15. Cutting the torque therefore also made the dog slower, and doubling the drag halves the top speed again. These motions run on a fixed clock: at full torque they survive servos half as fast, at a third of the torque they fail every time.
- **A slower dog can still get up at full torque.** Searching again with twice the drag finds motions that work 200 (side) and 191 (back) times out of 200. We did not search for one at low torque and low speed together.

- **Falling over is the normal case.** Dropped 200 times at random orientations, holding its standing pose, the dog lands on its wheels 26 times. It ends on a side 92 times, on its back 59 times, and somewhere in between 23 times.
- **Standing is cheap.** The busiest servo holds 0.11 N·m in the default pose, a quarter of its limit.
- **Signs and zeros agree.** For all 12 leg joints and the arm's shoulder and elbow, the model and the firmware put the foot or gripper in the same place to within 3.1 mm, apart from a constant 7.9 mm sideways offset at the feet. Flipping any one sign misses by 15 mm or more. The arm's turn joint is not covered by this check.

**Surprise:**
- **The two disagree on the length of the lower leg:** 68.5 mm in the firmware, 75.3 mm in the model. The agreement above needs the model's length. A ruler on the real dog settles it.
- **60 % of the weight is in the legs and wheels,** so swinging the legs moves the whole dog.
- **The get-ups need the arm.** It plants itself on the floor and pushes. Replay any of the four motions above with the arm kept folded and the dog stands up 0 times out of 200. (Another motion might manage without it; we did not search for one.)
- **The factory voice AI should turn the dog too little.** Asked for 90°, it commands 64° to the left and 66° to the right, from the formulas in Luwu's code.
- **Luwu's Python library and firmware scale thigh angles differently.** Ask for 60° and the servo is told 80.5°; the worst case is 27° off. Our client uses the newer command, which takes degrees.
- **The model's IMU sits back to front:** its x and y axes point the opposite way from the body's. A policy that mixes its gyro with body-frame gravity gets two signs wrong.
- **The 50 Hz stream does not fit the default serial speed.** One 254-byte message takes 22 ms at 115200 baud, and 50 Hz leaves 20 ms. The client has to raise the speed first.

**Not known until we touch the dog:** the firmware version it runs; the servos' real stall torque, no-load speed and delay (the rated-torque get-ups use the model's full 11 rad/s; the model predicts a 0.3 rad step rises in about 70 ms and overshoots by 31 to 34 %); weight; lower-leg length; whether the wheels keep turning after a crash of our program; the arm turn's sign.

**Expert check:** an open-loop get-up found by search is an existence proof for this model at that torque, not a controller, and "none found" at a lower torque is only a statement about this search budget. How much of the margin is real depends on the servos' stall torque and no-load speed together, so both get measured before any recovery policy is trained.

```bash
make demo P=10-dog-anatomy
```

The demo replays the stored motions. To search again: `uv run --no-sync python -m experiments.rollover.search`, then `experiments.rollover.audit` to replay the motions in a changed simulator.

The robot model in [assets/xgo_mini2sw](assets/xgo_mini2sw) and the protocol in [docs/xgodog_firmware](docs/xgodog_firmware) are Luwu Dynamics' work, unchanged, under Apache-2.0. The pictures here are renders of that model.
