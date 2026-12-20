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
- **Three sets of falls that never mix:** one to search and tune on, one to choose among the training checkpoints, one for the scores below, run once.

**Result:** in simulation our dog stands at the end of 2199 of 2200 attempts, and of 181 in 200 when everything about the dog is worse at once. The community policy manages 1373 and 43.

![chart](media/chart.png)

Set before building, and what was measured:

| | target | by hand | trained |
|---|---|---|---|
| stands after being dropped on the floor, of 200 | at least 190 | 200 | 200 |
| ... with weak servos, little torque, a slippery floor, 300 g on its back or rolling wheels | | 199 to 200 | 199 to 200 |
| ... with all of that at once | | 161 | **181** |
| seconds until it stands (middle dog) | 3 to 8 | 5.1 | 4.9 |
| direction changes per joint and second (middle dog) | at most 1 | **0.55** | 0.89 |
| largest command step in 20 ms (middle dog) | at most 5° | **4.0°** | 4.3° |

The community policy, for comparison: 117 of 200, 1.3 s, 4.0 direction changes, 63° steps. One trained dog in ten is a little over our limit, at about 1.1 direction changes.

**The catch:**

![catch](media/catch.gif)

*One shove, four times slower. The catch drops the body between the wheels, and the dog never rolls over.*

| toppled, of 200 | 1.6 N·s | 1.9 | 2.5 | 3.2 | 4.0 | all 1000 |
|---|---|---|---|---|---|---|
| balance alone | 6 | 28 | 88 | 128 | 162 | 412 |
| with the catch | 0 | 4 | 47 | 81 | 125 | 257 |

- **This target was missed.** We wanted topples cut by more than half; they drop by 38%. Up to 1.9 N·s the catch stops nearly all of them. Against harder shoves from the side it often does not.
- **It costs next to no balance.** On project 11's own tests the dog survives 3029 of 3600 attempts with the catch and 3037 without. The largest drop is at four shoves of 1.6 N·s: 139 of 200, down from 150 (`results/balance.json`).

**Surprise:**
- **Slow is also surer.** Calm did not cost reliability: the slow motion stands up more often than the fast policy in every test.
- **Training helped, but only where the dog is unusual.** On ordinary dogs, and with any one thing wrong, the slow motion alone does as well. With everything wrong at once the corrections save 20 more dogs in 200.
- **A penalty for jerky answers was not enough.** The first training run stood up about as often, but changed direction about 1.5 times a second in our practice falls. The second run moves its corrections only 8% of the way per command, so it cannot twitch.
- **The first motions cheated.** In the maker's model the dog's parts pass through each other, and the search used that: left and right legs crossed on the way up. After making the dog solid and searching again, 99 of 100 get-ups have no crossing on the real surfaces, against 65 for the community policy (`results/crossings.json`).

**What to keep in mind:**
- The community policy was trained on an earlier model of the dog, without the weak and late servos of our test. It was never meant to pass it.
- How strong, fast and late the real servos are has not been measured. The test varies them widely because of that.
- The floor is flat. Carpets, steps and walls next to the dog are not tested.

**Next, with the real dog:** hang it up and play the motion in the air, then on a soft mat. The hand-written get-up goes first, because every command it can send is known in advance; the trained one follows if the real dog needs correcting.

**Expert check:** a get-up is quasi-static if the servos can hold every pose on the way, so a slow open-loop reference is strong, and learning a bounded, low-pass-filtered residual on top of it keeps that smoothness by construction instead of by reward. The catch lowers the centre of mass and widens the support polygon before the tipping point; since the dog never steps, a large lateral impulse still carries it over.

```bash
make demo P=12-dog-fall-recover
```

The demo films the stored controllers and draws the stored scores. To redo them, run each as `uv run --no-sync python -m ...` from this folder: `experiments.motion.search` (motions), `experiments.control.tune` (catch), `experiments.bench.score` and `experiments.bench.still_balances` (scores), `experiments.motion.crossings`. Training has its own environment: make the starting poses with `experiments.motion.bank`, then see `trainer/rfs_dog_getup/run.py`.

`policies/community_getup.onnx` is from robomotic/XGO, revision `1646bc6`. It and Luwu Dynamics' robot model (see [10-dog-anatomy](../10-dog-anatomy)) are under Apache-2.0.
