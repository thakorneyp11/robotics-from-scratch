# 11 · dog-balance

![hero](media/hero.gif)

*One world, four contestants, in simulation. The board leans up to 18° and the orange arrows are shoves. "Body touched" means something other than a wheel hit the board, which ends the attempt.*

**Question:** can a small robot dog keep its feet on a board that tilts under it, while being shoved? And does it take a trained policy?

This is the simulation half of the project. **Nothing here has run on the real dog yet**, and the project counts as finished only once it has.

**Build:**
- **The test** (`experiments/bench/`): a 60 x 60 cm board leaning like a board in somebody's hands, four shoves from random sides, or both at once, each in six steps from easy to hard. An attempt lasts 10 s. It is lost when anything but a wheel touches the ground, a wheel leaves the board, or the body leans past 60°. In every world the dog's weight, balance point, servos, sensors and delays are a little different, and every contestant meets the same worlds.
- **Do nothing:** hold the default standing pose.
- **The factory balance mode** (`control/factory.py`): the dog's own "IMU stabilization", copied from its firmware's source into Python. The copy has not been compared with the real dog.
- **Written by hand** (`control/leveller.py`): works out from the joint angles and gravity how the board leans, then keeps the body level and its weight between the feet. Its nine numbers were tuned by search.
- **Trained** (`trainer/`): a small network (256-128-64) that sees only tilt, turn rate, the 12 leg angles and its own last answers, and sets 12 leg targets 50 times a second. Trained with PPO in mjlab, 4096 dogs at once, with servo strength, delay, friction and weight varied.
- **Three sets of worlds that never mix:** one to tune the hand-written controller, one to choose among the training checkpoints, and one for the scores below, run once.

**Result:** in simulation our trained policy clearly beats doing nothing and the factory mode on tilt and shoves, but **the controller written by hand beats the policy**. So that is the one to try first on the real dog.

![chart](media/chart.png)

Attempts survived, out of 200:

| | tilt 20° | tilt 25° | tilt 30° | tilt 35° | shove 1.0 | shove 1.3 | shove 1.6 | shove 1.9 N·s |
|---|---|---|---|---|---|---|---|---|
| do nothing | 151 | 52 | 1 | 0 | 53 | 0 | 0 | 0 |
| factory balance mode | 14 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| trained | 200 | 199 | 164 | 91 | 200 | 183 | 92 | 19 |
| wide stance, held still | 200 | 200 | 168 | 92 | 200 | 200 | 151 | 49 |
| **written by hand** | 200 | 200 | **180** | **134** | 200 | 200 | 150 | 41 |

![ground](media/ground.gif)

*The same four on flat ground, shoved four times with 1.0 N·s (the orange arrows). The factory mode falls at the second shove, doing nothing at the third.*

One change at a time, with the board leaning up to 18° and shoves of 0.8 N·s:

| | as it is | slippery | 300 g on its back | soft ground | weak, sticky, late servos | wheels that roll |
|---|---|---|---|---|---|---|
| do nothing | 42 | 35 | 1 | 19 | 27 | 52 |
| factory balance mode | 1 | 2 | 0 | 0 | 0 | 2 |
| trained | 197 | 43 | 200 | 9 | 198 | 181 |
| wide stance, held still | 199 | 45 | 175 | 0 | 199 | 191 |
| **written by hand** | 199 | 57 | 200 | 0 | 199 | 193 |

- **The policy does win on keeping the body level.** On the board leaning up to 20°, where both survive every attempt, the body leans 2.0° (rms) with the policy and 3.2° with the hand-written controller; the board itself leans 10.9°. With weak, sticky, late servos it is 2.8° against 7.5°. It pays with a little more servo torque.
- **Soft ground beats everyone.** The wheels sink in and the lower legs touch, which our strict rule counts as a loss. Doing nothing does best there (19 of 200), because the default pose stands taller.

**Surprise:**
- **The stance does most of the work.** The search that tuned the hand-written controller moved the feet apart and lowered the body. Hold that stance with no feedback at all and it beats our policy on hard shoves, and does at least as well as the factory mode in every test. What the feedback adds is a level body and survival on the steepest boards.
- **The factory balance mode does not help the dog stay up.** It does level the body, but over the whole test it survives slightly fewer attempts than its own pose held still, and fewer than doing nothing in our default pose.
- **Six training runs did not find what the search found.** The first three worked around the default pose. The last three started from the wide stance, and did worse on hard shoves than never moving. One cause was ours: a penalty for low knees charged the wide stance for standing still. With that and several other settings changed, the sixth run improved on shoves but still missed the bar we had set before it started (114 of 180 hard shoves survived on the practice worlds; holding still manages 122), so it does not count. The policy here is the best of the earlier five, from the fourth run. It survives only 83 of those 180, and 1050 of all 1440 practice attempts against the sixth run's 1060. We kept it because the rule came first.
- **No stance we tried does both jobs.** Of 12 heights and widths around the tuned one, none survived more than 1 of 40 attempts on soft ground (`results/stances.json`).

**What to keep in mind:**
- The strict contact rule matters: in the wide stance the lower legs clear the ground by only 7 mm. On the real dog a light brush may be harmless.
- How the simulator models friction changes how many hard shoves are survived, so trust the order of the contestants more than the exact counts.
- What the wheels do when nothing drives them is a guess, tested both ways (held by friction, or rolling).
- The simulator lets legs pass through each other. Replaying 80 attempts each against the real surfaces finds no crossing for the hand-written controller, 6 of 7512 poses for the policy and 25 of 2276 for the factory mode (`results/crossings.json`).

**Next, with the real dog:** measure how strong, fast and late its servos really are, put those numbers into the simulator, then try the hand-written controller on a board tilted by hand. If it falls short there, the policy gets retrained on the measured servos.

**Expert check:** a static stance with a wide support polygon and a low centre of mass is a strong baseline for quasi-static tilt and short impulses, so always score a policy against its own zero action. PPO losing to that zero action here is a statement about our reward and training budget, not about what a policy could reach.

```bash
make demo P=11-dog-balance
```

The demo films the stored policy and draws the stored scores. To redo them: `experiments.control.tune` (tuning), `experiments.bench.score` (scores), `experiments.review.stances` (stances), each run as `uv run --no-sync python -m ...` from this folder. Training has its own environment, see `trainer/rfs_dog_tasks/run.py`. The settings there are the sixth run's; those of the policy kept here are in `policies/balance.json`.

`control/factory.py` is derived from Luwu Dynamics' xgodog_firmware, and the robot model is theirs too (see [10-dog-anatomy](../10-dog-anatomy)), both under Apache-2.0.
