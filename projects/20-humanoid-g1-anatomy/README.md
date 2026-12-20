# 20 · humanoid-g1-anatomy

![hero](media/hero.gif)

*Every kind of joint on the Unitree G1, one at a time, with its motor number and range. The part it moves is lit.*

**Question:** what is the Unitree G1 made of, and which joint runs out of strength first?

**Nothing here has been checked on a real G1, and we don't have one.** Every number comes from files Unitree publishes or from simulation. The robot is the 29-joint "rev 1.0".

**Build:**
- **The body** (`experiments/body/`): weights, sizes, motors and limits read from Unitree's own description files, for nine published versions of the robot.
- **The joint map** (`experiments/core/g1.py`): number, motor, limits and gains of all 29 joints in one file, with tests that compare it with Unitree's files. Projects 22 to 25 can import it as `rfs20.core.g1`.
- **The strength test** (`experiments/strength/`): the torque every joint needs to stand, squat, stand on one leg, walk and dance. Poses and the squat come from inverse dynamics. Walking, *Dance 102* and *Gangnam Style* are Unitree's own published controllers. *Street* and *Temple* are our dances from [project 21](../21-humanoid-g1-dance), run on the 23-joint robot they were made for.
- **Weakening** (`measure.py weaken`): the same walks and dances with one kind of joint made weaker step by step, ten tries at each step, until the robot falls.
- **The factory software:** what the app, remote, built-in walking, arm gestures and voice already do, and what we may replace, in [FACTORY_SOFTWARE.md](FACTORY_SOFTWARE.md).
- **The library:** papers, code and models sorted by the project that will need them, in [REFERENCES.md](REFERENCES.md).

## The G1 on one page

| | |
|---|---|
| weight | 33.3 kg in the model: legs 14.4, torso and head 8.1, arms 7.0, pelvis 3.8 |
| size | 1.32 m tall; hip to knee 0.34 m, knee to ankle 0.30 m; contact points 0.17 m apart from heel to toe |
| centre of mass | 0.70 m above the floor, standing straight |
| motors | four types, 29 in total |
| sensors | one IMU in the pelvis, one in the torso; a depth camera and a 3D lidar in the head |
| we can read | angle, speed, estimated torque and two temperatures for each motor; IMU; battery; the remote |
| we can command | walking speed and gestures, or every motor: target angle, speed, torque and two gains |
| command rate | 500 Hz in Unitree's low-level example |

| motor number (left, right) | joint | motor | range, left side | torque limit: model / URDF | speed limit |
|---|---|---|---|---|---|
| 0, 6 | hip pitch | 7520-14.3 | −145 to 165° | 88 N·m | 32 rad/s |
| 1, 7 | hip roll | 7520-22.5 | −30 to 170° | 139 | 20 |
| 2, 8 | hip yaw | 7520-14.3 | −158 to 158° | 88 | 32 |
| 3, 9 | knee | 7520-22.5 | −5 to 165° | 139 | 20 |
| 4, 10 | ankle pitch | two 5020-16 | −50 to 30° | **50 / 35** | 30 |
| 5, 11 | ankle roll | the same two | −15 to 15° | **50 / 35** | 30 |
| 12 | waist yaw | 7520-14.3 | −150 to 150° | 88 | 32 |
| 13 | waist roll | two 5020-16 | −30 to 30° | **50 / 35** | 30 |
| 14 | waist pitch | the same two | −30 to 30° | **50 / 35** | 30 |
| 15, 22 | shoulder pitch | 5020-16 | −177 to 153° | 25 | 37 |
| 16, 23 | shoulder roll | 5020-16 | −91 to 129° | 25 | 37 |
| 17, 24 | shoulder yaw | 5020-16 | −150 to 150° | 25 | 37 |
| 18, 25 | elbow | 5020-16 | −60 to 120° | 25 | 37 |
| 19, 26 | wrist roll | 5020-16 | −113 to 113° | 25 | 37 |
| 20, 27 | wrist pitch | 4010-25 | −93 to 93° | 5 | 22 |
| 21, 28 | wrist yaw | 4010-25 | −93 to 93° | 5 | 22 |

- Roll ranges are mirrored on the right side. A 23-joint G1 has no 13, 14, 20, 21, 27 or 28; the numbers stay reserved.
- "Model" is the simulation model we use, from MuJoCo Menagerie. "URDF" is Unitree's description file. They agree except where bold.

**Result:** the ankle. In all 13 runs of a walk or dance it comes closest to the 29-joint robot's limits, whichever published set of limits we use. Asked to do *Gangnam Style*, it needs slightly more than its two motors can give.

![chart](media/chart.png)

*Each dot is one motion: Unitree's two walks and two dances, and our two dances in their calmest setting. The level shown is the one a joint is above for 1 % of the time. "Waist lean" is waist roll and pitch.*

![Unitree's Gangnam Style, each part of the robot glowing with the load on its joint](media/effort.gif)

*Unitree's Gangnam Style controller in simulation. A part glows more the harder its joint works.*

The busiest joint and its share of the limit, for three published sets of limits:

| motion | model limits | URDF limits | motor curves at that speed |
|---|---|---|---|
| stand | ankle 11 % | ankle 16 % | ankle 9 % |
| squat, held (worst depth) | knee 21 % | waist pitch 27 % | knee 22 % |
| squat, down and up in 2 s | knee 23 % | knee 23 % | knee 29 % |
| one leg, flat foot | hip roll 26 % | ankle 32 % | hip roll 27 % |
| one leg, on the toes | ankle 77 % | **ankle 110 %** | ankle 61 % |
| walk, 0.5 m/s | ankle 34 % | ankle 48 % | ankle 37 % |
| walk, 1 m/s | ankle 41 % | ankle 59 % | ankle 49 % |
| Dance 102 | ankle 66 % | ankle 95 % | ankle 62 % |
| Gangnam Style | **ankle 107 %** | **ankle 152 %** | **ankle 111 %** |

These runs let a motor give whatever the controller asks, so a share above 100 % is possible. It means the real motor could not follow. In *Gangnam Style* the ankle's lead is clear by the first two sets of limits. By the motor curves the waist lean is right behind it, at 107 %, and both of those numbers rest on an assumption about paired motors (see the end).

**Asking for more than the limit is not the same as falling.** So we ran the motions again with the limits switched on, and made one kind of joint weaker at a time, on both sides, ten tries at each level.

![Unitree's Gangnam Style three times side by side, with the ankles at 100, 50 and 30 % of their limit; the last one falls](media/weak.gif)

*Gangnam Style with the ankles (lit) at full, half and 30 % strength. Only the last one falls.*

![How weak each kind of joint can get before a run ends in a fall](media/weakened.png)

*The weakest level at which all ten tries still finished, as a share of the model's limit. 10 % is the lowest we tried. Walking at 0.5 m/s with weak ankles is noisy: 8 of 10 finished at 20 %, and all 10 at 10 %.*

With every joint weakened at once, both walks finish down to 30 %, Dance 102 to 50 % and Gangnam Style to 60 %.

- **In the dances, the ankle is also the joint that brings the robot down first.** Both still finish with the ankles at half strength, and neither survives once at 30 %.
- **In walking it isn't.** At 1 m/s the robot still walks with its ankles held to a tenth of the model's limit, and covers over 90 % of the distance. It needs its hip pitch and knees more.

## Surprise

- **On the robot they were made for, our own dances may lean on the hip instead.** Project 21 dances on the first G1, whose hip roll is rated 88 N·m in Unitree's URDF instead of 139. By the motor curves, hip roll is then the busiest joint in 5 of our 9 runs, at up to 59 %, and the ankle in the other 4. By the URDF limits the ankle still leads in all 9. (Unitree doesn't say which motor that hip roll has. We took the one behind every other joint rated 88.)
- **Unitree's files disagree about the ankle by a factor of two.** Its limit is 35 N·m in the URDF, 50 in their MuJoCo file and the dance training setup, and 25 in the walking training setup. For a policy that uses its ankles, that choice decides whether a motion is possible.
- **The big motors give less than their rating.** Unitree's training code has torque curves that its comments call test values. They put the hip and knee motors at 71 and 111 N·m when pushing, about 80 % of the 88 and 139 in the model. Braking, they give 83 and 131.
- **Standing on the toes of one foot is nearly all ankle:** 39 N·m, which is the whole weight times the distance from ankle to toe.
- **Newer robots keep the weak ankle.** Motor limits for the hips, waist and wrists went up in newer 29-joint versions, but the URDF ankle stays at 35 N·m. Only the 31-joint G1+ raises it, to 61.5. The same Gangnam Style would then need 87 % of it instead of 152 %.

| version (machine type) | joints | weight | hip pitch / roll | knee | ankle | waist lean | wrist pitch |
|---|---|---|---|---|---|---|---|
| first, retired (1) | 23 | 34.1 kg | 88 / 88 | 139 | 35 | none | none |
| rev 1.0 (4) | 23 | 32.1 | 88 / 139 | 139 | 35 | none | none |
| **rev 1.0 (5), used here** | 29 | 33.3 | 88 / 139 | 139 | 35 | 35 | 5 |
| newer (10) | 23 | 32.1 | 139 / 139 | 139 | 35 | none | none |
| newer hips (11) | 29 | 36.7 | 139 / 139 | 139 | 35 | 35 | 5 |
| newer wrists (13) | 29 | 36.7 | 88 / 139 | 139 | 35 | 35 | 13.4 |
| both (15) | 29 | 36.7 | 139 / 139 | 139 | 35 | 35 | 13.4 |
| 2026 (18) | 29 | 36.7 | 139 / 139 | 139 | 35 | 100 | 13.4 |
| G1+ (23) | 31 | 35.3 | 121 / 121 | 121 | 61.5 | 90 | 13.4 |

Torque limits in N·m, from Unitree's URDF files. The robot reports its machine type in every status message, so a program can check which one it is talking to.

## What this does not tell us

- **How the two ankle motors really share the load.** They move pitch and roll together through a linkage Unitree doesn't publish. The "motor curves" column assumes each motor carries half, at 1:1. The other two columns don't depend on it.
- **Rising from the floor.** Not measured here. It is the subject of project 23, fall recovery.
- **Friction.** The table uses the model's small joint friction. With the friction in Unitree's motor table instead, the ankle needs 40 %, 54 %, 72 % and 116 % of its motor curve in the two walks and two dances.
- **Heat, battery sag and wear.** The shares are about one moment, not an hour of dancing.
- **Our dances on this robot.** They were run on the 23-joint one. Comparing them with the 29-joint robot's limits uses the same torques; it isn't a new run.

**Expert check:** the ranking is by the 99th percentile of torque demand, with each controller's own gains, because single-step peaks at foot strike depend on the contact model. Demand belongs to a controller as much as to a robot: the walking policy keeps going with its ankles held far below what it asks for.

```bash
make demo P=20-humanoid-g1-anatomy
```

The demo downloads the robot model and Unitree's controllers on its first run. To measure again, from this folder:

```bash
uv run --no-sync python -m experiments.core.vendor --all              # every source, at the commits used here
uv run --no-sync python -m experiments.body.versions                  # weights and versions
uv run --no-sync python -m experiments.strength.measure demand        # torque in every motion
uv run --no-sync python -m experiments.strength.measure weaken        # one joint weaker at a time
uv run --no-sync python -m experiments.strength.versions              # the same demand, other versions
```

Our two dances need project 21's evaluator and policy files, which are not in the repo. Without them the saved numbers are kept.

The robot model and meshes in the films are Unitree's G1 (BSD 3-Clause, © Unitree Robotics). The walking and dance controllers are from Unitree's [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) (Apache-2.0). Neither is copied into this repo.
