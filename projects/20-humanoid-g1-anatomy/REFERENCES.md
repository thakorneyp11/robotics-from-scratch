# References, sorted by the project that needs them

Papers are described from their abstracts, not reproduced. "Real G1" means the authors report tests on one. Licences were read from the repository in December 2026; check again before copying anything.

## Start here: the robot

| what | why | licence |
|---|---|---|
| [MuJoCo Menagerie, unitree_g1](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1) | the model used here, 29 joints | BSD-3-Clause |
| [unitree_ros, g1_description](https://github.com/unitreerobotics/unitree_ros/tree/master/robots/g1_description) | every version's URDF, and the table of machine types | BSD-3-Clause |
| [unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2), [unitree_sdk2_python](https://github.com/unitreerobotics/unitree_sdk2_python) | messages, services, examples | BSD-3-Clause |
| [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco) | a simulated G1 that speaks the real robot's messages | BSD-3-Clause |
| [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) | Unitree's training code, motor curves, and ready walking and dance policies | Apache-2.0 |
| [Unitree's G1 page](https://www.unitree.com/g1) | size, weight, battery, what EDU adds | |

## Training tools

| what | why | licence |
|---|---|---|
| [mjlab](https://github.com/mujocolab/mjlab) | training in MuJoCo on a GPU; comes with the G1 | Apache-2.0 |
| [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) | Unitree's own tasks on mjlab | Apache-2.0 |
| [mujoco_playground](https://github.com/google-deepmind/mujoco_playground) | G1 walking task, with a trained policy to compare with | Apache-2.0 |
| [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym) | older and simpler; the deployment code is easy to read | BSD-3-Clause |

## 22 · balance

- [Proprioceptive Capture Points for Humanoid Single-Leg Balance](https://arxiv.org/abs/2608.00500): one-leg stance, real G1. The authors release the policy, the data and a MuJoCo benchmark, so this is the one to measure against.
- [Agility Meets Stability](https://arxiv.org/abs/2511.17373): one policy for dancing and extreme balance poses, real G1.
- [RecoverFormer](https://arxiv.org/abs/2604.22911): recovery from shoves of 100 to 300 N. The abstract reports simulation only.
- From this project: standing on the toes of one foot needs 77 % of the model's ankle limit and 110 % of the URDF's, so decide which limit to train with first.

## 23 · fall recovery

- [HoST: Learning Humanoid Standing-up Control across Diverse Postures](https://arxiv.org/abs/2502.08378): real G1. [Code](https://github.com/Sage-PhysicalAI/HoST), MIT, for the 23-joint version, without trained policies.
- [Learning Getting-Up Policies for Real-World Humanoid Robots](https://arxiv.org/abs/2502.12152): from the back and from the front, real G1, also on grass and snow. Finds a motion first, then makes it slow and smooth.
- [Unified Humanoid Fall-Safety Policy](https://arxiv.org/abs/2511.07407): avoid the fall, soften it, get up, in one policy. Real G1.
- [UniReLo](https://arxiv.org/abs/2606.08922): getting up and walking on, across outdoor terrain, tested on real robots.
- [ROOF](https://arxiv.org/abs/2610.42097): getting up under furniture. Real G1, 95 of 150 attempts.

## 24 · walking, jumping, parkour

- [Hiking in the Wild](https://arxiv.org/abs/2601.07718): depth camera to joints, real G1, up to 2.5 m/s.
- [Perceptive Humanoid Parkour](https://arxiv.org/abs/2602.15827): climbs obstacles up to 1.25 m, real G1.
- [Deep Whole-body Parkour](https://arxiv.org/abs/2601.07701): vaults and dive rolls.
- [Echo in the Steps](https://arxiv.org/abs/2609.28960): stepping where footholds are few, from a depth camera only.
- [Unified Walking, Running, and Recovery](https://arxiv.org/abs/2605.18611): one policy from only three motion clips, tested on hardware.
- [Towards Adaptive Humanoid Control](https://arxiv.org/abs/2511.06371): several behaviours joined into one policy, then tuned on more terrain. Real G1.

## 25 · copying human motion

- [whole_body_tracking](https://github.com/HybridRobotics/whole_body_tracking) (BeyondMimic), MIT: the method most of the work above builds on. The repository is archived; mjlab has its own version.
- [GMR, General Motion Retargeting](https://github.com/YanjieZe/GMR), MIT: turns human motion into G1 motion. Its [paper](https://arxiv.org/abs/2510.02252) shows that errors made here cost the policy later.
- [KungfuAthleteBot](https://arxiv.org/abs/2602.13656): fast motions learned from video, with fall recovery.
- Motion data has its own licences. We have not checked those of AMASS or LAFAN1; do that before training on them or publishing a clip.

## The ankle

- [A Framework for Optimal Ankle Design of Humanoid Robots](https://arxiv.org/abs/2509.16469): why two motors share an ankle, and what each linkage costs.
- [Extended URDF](https://arxiv.org/abs/2504.04767): how to describe such a linkage, which a plain URDF cannot.
- Unitree does not publish the G1's linkage. mjlab takes the two motors as 1:1, and so do we.

## Security

- [Cybersecurity AI: Humanoid Robots as Attack Vectors](https://arxiv.org/abs/2509.14139): what runs on a G1, and what it sends home.
