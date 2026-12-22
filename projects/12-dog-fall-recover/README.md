# 12 · dog-fall-recover

![hero](media/hero.gif)

*The same hard shove for both dogs, in simulation. Left: a get-up policy somebody in the community trained. Right: ours. The lines underneath are the commands each one sends to its 12 leg servos (hips, thighs, calves).*

**Question:** can a small robot dog catch its fall, and then get up the way a person does: slowly, without thrashing?

This is the simulation half of the project. **Nothing here has run on the real dog yet.**

**Build:** one controller made of stages (`experiments/control/stages.py`): balance, catch, hold still, get up, balance again.
- **Balance** is the hand-written controller of [11-dog-balance](../11-dog-balance).
- **The catch** (`control/catch.py`) is the only fast move. When the dog is about to lean past 24°, the body drops low and the legs spread towards the side it is falling to. It is decided once and then held, with the servos kept soft. Its 13 numbers were tuned by search.
- **The slow get-up** (`motion/`): fold the legs, feel which way the body lies, then play a motion found by search for lying on the side or on the back. Every command runs along a smooth curve that never asks a servo for more than 4° per 20 ms, so it cannot flicker.
- **The trained get-up** (`trainer/`): a small network (256-128-64) that watches tilt, turn rate and joint angles, and adds small, slow corrections to that same motion. PPO in mjlab, 4096 dogs at once, with servos, friction, weight and load varied.
- **The opponent** (`control/community.py`): a get-up policy from Hugging Face ([robomotic/XGO](https://huggingface.co/robomotic/XGO)), trained with the maker's own recipe. It is not part of the factory software.
- **The test** (`bench/`): the dog is dropped on the floor at a random angle, or shoved once while it balances. It has to stand for the last second before a small nudge at 17 s, and again for the last second of the 20. Weight, servos, sensors, delays and friction differ from dog to dog, every contestant meets the same dogs, and the legs cannot pass through each other.
- **Three sets of falls that never mix:** one to search and tune on, one to choose among the training checkpoints, one for the scores below. The trained get-up was scored on that last one twice, see "What to keep in mind".

**Result:** in simulation our dog stands at the end of 2197 of 2200 attempts, and of 179 in 200 when everything about the dog is worse at once. The community policy manages 1373 and 43.

![chart](media/chart.png)

Set before building, and what was measured:

| | target | by hand | trained |
|---|---|---|---|
| stands after being dropped on the floor, of 200 | at least 190 | 200 | 200 |
| ... with weak servos, little torque, a slippery floor, 300 g on its back or rolling wheels | | 199 to 200 | 197 to 200 |
| ... with all of that at once | | 161 | **179** |
| seconds until it stands | 3 to 8 | 5.1 (6.7) | 5.1 (6.7) |
| direction changes per joint and second | at most 1 | **0.55** (0.61) | 0.62 (0.70) |
| largest command step in 20 ms | at most 5° | **4.0°** (4.0°) | 4.2° (4.3°) |

The last three rows are for dogs dropped on the floor: the middle dog, and in brackets the value nine in ten stay under. The community policy there: 117 of 200 stand, 1.3 s (9.6 s), 4.0 direction changes (5.4), steps of 63° (84°).

**The catch:**

![catch](media/catch.gif)

*One shove, four times slower. The catch drops the body between the wheels, and the dog never rolls over.*

| toppled, of 200 | 1.6 N·s | 1.9 | 2.5 | 3.2 | 4.0 | all 1000 |
|---|---|---|---|---|---|---|
| balance alone | 6 | 28 | 88 | 128 | 162 | 412 |
| with the catch | 0 | 4 | 47 | 81 | 125 | 257 |

- **This target was missed.** We wanted topples cut by more than half; they drop by 38%. Up to 1.9 N·s the catch stops nearly all of them. Against harder shoves from the side it often does not.
- **It costs next to no balance.** In project 11's worlds, run through this project's controller, the dog survives 3029 of 3600 attempts with the catch and 3037 without. The largest drop is at four shoves of 1.6 N·s: 139 of 200, down from 150 (`results/balance.json`).

**The alternatives, side by side:** each with the catch before it, except the community policy.

| get-up | stood, of 2200 | all of it at once, of 200 | direction changes | largest step |
|---|---|---|---|---|
| **written by hand** (first on the real dog) | 2199 | 161 | 0.55 (0.61) | 4.0° |
| trained, iteration 150 (the one we keep) | 2197 | 179 | 0.62 (0.70) | 4.2° |
| trained, iteration 1050 (kept first, then dropped) | 2199 | 181 | 0.89 (1.08) | 4.3° |
| community policy | 1373 | 43 | 4.02 (5.39) | 63.4° |

The two trained versions differ by two dogs in each count, which is too few to call one of them better at standing up. The difference in calm is clear. The scores of the dropped one are in `results/dropped.json`, and all ten checkpoints on the choosing falls are in `results/pick.json`.

**What the real dog may still add:** five errors the other tests leave out, each on the same 200 dogs and falls as its plain row of the scoreboard, then all five at once (`experiments/bench/robust.py`, `results/robust.json`). The sizes are guesses until the dog is measured, and nothing was tuned on these tests. The last two rows send every command through our connection's safety limits (see below), which are rules, not guesses.

- **turn rate:** the gyro is off by up to 2°/s on each axis, and a turn slower than 2°/s reads as none, as the firmware does after its calibration.
- **lost messages:** 5 to 20% of the readings and commands are lost, in runs of 60 ms on average.
- **play in the gears:** 2 to 5° of free play in every joint.
- **tilt from its own filter:** which way is down comes from the dog's own estimate, a copy of the firmware's filter, instead of the truth. It lags, and it is wrong while the dog is thrown about.
- **uneven floor:** smooth bumps about 5 cm across and 1 to 2.5 cm high.

| stood, of 200 | balance alone, shoved 2.5 N·s | by hand, dropped | by hand, shoved | trained, dropped | trained, shoved | community policy, dropped |
|---|---|---|---|---|---|---|
| nothing different | 101 | 200 | 200 | 200 | 200 | 117 |
| turn rate | 101 | 200 | 200 | 200 | 200 | 118 |
| lost messages | 98 | 200 | 200 | 200 | 200 | 115 |
| play in the gears | 108 | 200 | 200 | 200 | 200 | 125 |
| tilt from its own filter | **24** | 200 | 200 | 200 | 200 | 104 |
| uneven floor | 81 | 196 | 200 | 197 | 200 | 118 |
| all five at once | 35 | 197 | 199 | 197 | 199 | 111 |
| our connection's recovery limits | 99 | 200 | 200 | 200 | 200 | 101 |
| the same, with the catch allowed | 99 | 200 | 200 | 200 | 200 | 101 |

"By hand" and "trained" are the two get-ups, with the catch before them when shoved. The catch itself, after the 2.5 N·s shove, against the same program without it (with the catch, the hand-written and the trained program give the same counts):

| shoved 2.5 N·s, of 200 | nothing | turn rate | lost messages | play | own filter | uneven floor | all five | recovery limits | with the catch allowed |
|---|---|---|---|---|---|---|---|---|---|
| toppled, without the catch | 87 | 86 | 86 | 73 | 87 | 93 | 77 | 87 | 87 |
| toppled, with the catch | 47 | 47 | 50 | 31 | 47 | 55 | 45 | 62 | 51 |
| went down, without the catch | 93 | 93 | 93 | 85 | 94 | 103 | 90 | 93 | 93 |
| went down, with the catch | 73 | 73 | 78 | 60 | 83 | 85 | 91 | 85 | 77 |

- **The get-ups do not care.** Both stand 196 to 200 times in 200 under every error. The bumps cost three or four dogs that were dropped.
- **The dog's own tilt filter is the one that matters, and only for balancing alone.** After the shove, 24 dogs stand instead of 101. They do not fall more often (94 go down, against 93): 82 end neither down nor standing, against 6 without the filter. The ones we looked at were still on their wheels, leaning and at rest, a pose the balance controller holds instead of leaving. The full program, with the same filter, stands 200 times. So the first thing to measure on the real dog is what it reports for tilt while it is pushed.
- **The catch still stops topples, but fewer dogs stay off the floor.** It saves 32 to 42 topples under every error. Of the dogs that go down, it saves 20 without errors and 11 with the dog's own filter; with all five at once, one more goes down with the catch than without it. Bumps and free play change the fall itself: with play, fewer topple with or without the catch.
- **Our connection's limits cost the get-ups nothing,** and the catch little when its large steps are allowed: 77 went down, against 85 when they are not and 73 with no limits at all.

**Surprise:**
- **Slow is also surer.** Calm did not cost reliability: the slow motion stands up more often than the fast policy in every test.
- **Training helped, but only where the dog is unusual.** On ordinary dogs, and with any one thing wrong, the slow motion alone does as well. With everything wrong at once the corrections save 18 more dogs in 200.
- **A penalty for jerky answers was not enough.** The first training run stood up about as often, but changed direction about 1.5 times a second in our practice falls. The second run moves its corrections only 8% of the way per command. It still got busier the longer it trained: 8 of its 10 checkpoints were over our calm limit, so the one we keep is the earliest.
- **The first motions cheated.** In the maker's model the dog's parts pass through each other, and the search used that: left and right legs crossed on the way up. After making the dog solid and searching again, 99 of 100 get-ups have no crossing on the real surfaces, against 65 for the community policy (`results/crossings.json`).

**What to keep in mind:**
- The community policy was trained on an earlier model of the dog, without the weak and late servos of our test. It was never meant to pass it.
- How strong, fast and late the real servos are has not been measured. The test varies them widely because of that.
- "All of it at once" was added after the targets were set, when every other test had become too easy for the slow motion, and its ranges are close to those the policy trained on. So it shows what training can add, not how the policy copes with surprises.
- We first chose a later checkpoint by standing alone (181 of 200 with everything wrong at once). On the choosing falls one get-up in ten was already over the calm limit, which we had overlooked. So we put the limit into the rule (`bench/pick.py`), chose again on the same falls, and scored the new choice. Nothing else was scored twice.
- The floor is flat. Carpets, steps and walls next to the dog are not tested.

![three shoves](media/shoves.gif)

*One dog, three shoves, each harder than the last. Left: balance alone, from project 11. Right: all stages together; the row below shows which one is at work. This dog was picked because every shove wakes another stage.*

**On the robot:** balance, catch and get-up are one program, and only one of them sends commands at a time. It would run on the dog's Raspberry Pi: 50 times a second it reads tilt, turn rate and joint angles, and answers with 15 joint angles for the board that drives the servos. None of this has been done yet. The order we suggest:

1. **Measure** the servos with the dog hanging, and repeat the tests here with those numbers.
2. **Listen:** run the program on the dog without sending anything.
3. **In the air:** play the hand-written get-up while the dog hangs. It goes first because every command it can send is known in advance.
4. **Balance** on the floor, then small pushes by hand. Every get-up ends in balancing, so this has to work before the next step.
5. **Get up** on a soft mat, from the side and from the back.
6. **Catch**, last. Its commands jump by about 98° from one to the next, the get-up's by about 4° (`results/steps.json`).
7. **The trained get-up**, only if the hand-written one needs correcting.

Our connection to the dog ([10-dog-anatomy](../10-dog-anatomy)) now has three sets of limits. `FIRST`, for the first tests, lets go of every servo past 45° of tilt and refuses commands more than 3° apart. `RECOVERY` allows a lying dog and 5° steps, and cuts a command short instead of refusing it: past the end of a servo's range, or further than one step. `WITH_CATCH` adds the catch's large steps, for at most 0.7 s and at most once every 2 s, and is only used once you allow it. Going silent for 0.15 s, or the dog shutting down, still lets go of every servo in all three, which the tests against the fake dog check. Cutting short is needed: the get-ups ask for hips up to 50° (by hand) and 55° (trained) past the ±35° the firmware allows, and for thighs and calves up to 20° past theirs (`results/reach.json`). The simulated joint stops at its own range anyway. Cut short by these limits, the get-ups still stand every time (the table above). The servos' speed setting is the same in all three sets: 20 on the firmware's scale of 0 to 255, whose unit is not documented. Whether it lets the get-up's 4° per 20 ms through, and what the catch needs, is measured on the hanging dog first.

**Expert check:** a get-up is quasi-static if the servos can hold every pose on the way, so a slow open-loop reference is strong, and learning a bounded, low-pass-filtered residual on top of it keeps that smoothness by construction instead of by reward. The catch lowers the centre of mass and widens the support polygon before the tipping point; since the dog never steps, a large lateral impulse still carries it over.

```bash
make demo P=12-dog-fall-recover
```

The demo films the stored controllers and draws the stored scores. `experiments.review.explain` makes a short video that explains how the parts work together. To redo them, run each as `uv run --no-sync python -m ...` from this folder: `experiments.motion.search` (motions), `experiments.control.tune` (catch), `experiments.bench.score` and `experiments.bench.still_balances` (scores), `experiments.motion.crossings`. Training has its own environment: make the starting poses with `experiments.motion.bank`, then see `trainer/rfs_dog_getup/run.py`.

`policies/community_getup.onnx` is from robomotic/XGO, revision `1646bc6`. It and Luwu Dynamics' robot model (see [10-dog-anatomy](../10-dog-anatomy)) are under Apache-2.0.
