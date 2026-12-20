# Reference library for the XGO-mini2SW

Everything we found that is worth coming back to for the dog projects (10 to 13 and later): model files, documents, source code, real-robot reports, tools and papers. Links and versions were checked on 20 December 2026.

**In this repo:** the robot model ([assets/xgo_mini2sw](assets/xgo_mini2sw)) and the serial protocol ([docs/xgodog_firmware](docs/xgodog_firmware)), both Apache-2.0.
**One command away:** everything marked `vendor` below, at the exact version listed.

```bash
cd projects/10-dog-anatomy
uv run --no-sync python -m experiments.core.vendor                     # list them
uv run --no-sync python -m experiments.core.vendor luwu_mjlab policies # fetch some into vendor/
uv run --no-sync python -m experiments.core.vendor --all               # fetch all (about 300 MB)
```

Several sources carry **no licence**. We may read them, but not copy their code or files into this repo. Those stay in `vendor/`, which git ignores.

## Start here, by project

| Project | Read first |
|---|---|
| **11 · balance** | Our servo and wire notes in [README](README.md). Luwu's training setup: `vendor/luwu_mjlab/src/tasks/velocity/` (observations, rewards, pushes, and `latency.py`, which delays joint readings and commands by 1 to 2 steps). The real-robot reports [below](#what-others-measured-on-a-real-dog). |
| **12 · fall recovery** | Our get-ups in `results/rollover.json`. Luwu's recovery task `config/mini2sw_turn/`, and its trained policy `vendor/policies/mini2sw_turn/`. Paper: Lee 2019. |
| **13 · walk and wheels** | Walk task `config/mini2sw_walk/`, and its trained policy `vendor/policies/mini2sw_walk/`. Wheel commands: [api_en.md](docs/xgodog_firmware/api_en.md) section 4.5. The line to patch: `vendor/xgodog_firmware/src/motion/control.cpp:217`, where wheel commands are only acted on in whole-body mode. Control panel: our client in `experiments/link/`, and `vendor/luwu_xgo_rl/deploy/xgo_web_control.py`. Paper: Lee 2024. |
| **later · camera, lidar, arm, voice** | [FACTORY_BRAIN.md](FACTORY_BRAIN.md), `vendor/luwu_os/apps/`, `vendor/luwu_xgo_nav/src/`, and the ROS 2 image. |

## Robot model files

| File | Where | Notes |
|---|---|---|
| MJCF, URDF, 17 meshes, with and without lidar | [assets/xgo_mini2sw](assets/xgo_mini2sw) | from luwu_mjlab, Apache-2.0. **Use this one.** |
| The same model | [luwu_description](https://github.com/LuwuDynamics/luwu_description) `dd5a12d`, `vendor` | no licence. Compiles to the same numbers. Also has the mini2S, lite3 and Luwu's other robots |
| Full CAD assembly (STEP, 173 MB) | [download](https://downloads.xgorobot.com/cad/xgo-mini2sw/XGO-mini2SW_Assembly_v2026.09.18.step), [page](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/xgo-mini2sw-resource-d68666b21dca82a6def15eb65), `vendor` (`cad`) | for brackets, true link lengths and better collision shapes. No licence |
| September zips on the wiki | [page](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/xgo-mini2sw-simulation-models) | **older than the 7 December fix. Do not use.** The "XGO-Model" GitHub link on that page is dead |

## Electronics and firmware

| What | Where | Why |
|---|---|---|
| Serial protocol | [docs/xgodog_firmware/api_en.md](docs/xgodog_firmware/api_en.md) | every message, joint limits, the 50 Hz stream |
| ESP32 firmware source | [xgodog_firmware](https://github.com/LuwuDynamics/xgodog_firmware) `546eae5`, Apache-2.0, `vendor` | gait, leg geometry, servo bus, IMU. `AGENTS.md` and `CHANGELOG.md` explain the layout and what changed |
| Driver board schematic (PDF) | [download](https://downloads.xgorobot.com/hardware/xgo-mini2s/XGO-mini2S_DriverBoard_Schematic_v2026.09.18.pdf), [page](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/xgo-mini2sw-resource-d1ab2d6cae6796314bb6f70f0), `vendor` (`schematic`) | shared with the mini2S. Shows an ESP32, an ICM-42670 IMU and one shared data line to the servo connectors |
| Firmware flasher, in the browser | [tools.xgorobot.com](https://tools.xgorobot.com/), [guide](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/xgo-mini2sw-firmware-tool) | the way back to factory firmware. The cable goes to the board in the body, not the one in the head |
| Older protocol page | [wiki](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/cmsra8x9q004zjilgdu8gc1rp) | register table dated 2023, before the wheels and the angle commands. Useful only for an old firmware |

## Software on the dog

| What | Where |
|---|---|
| Luwu-OS, the screen apps and voice AI | [luwu_os](https://github.com/LuwuDynamics/luwu_os) `dc8f785`, Apache-2.0, `vendor`. Ready SD card images: [releases](https://github.com/LuwuDynamics/luwu_os/releases) |
| xgolib, the factory Python library | [xgo_doglib](https://github.com/LuwuDynamics/xgo_doglib) `cf72514`, `vendor`; [PyPI](https://pypi.org/project/xgolib/). Its README shows an MIT badge but the repo has no licence file |
| ROS 2 image for the CM5 | [luwu-ros](https://github.com/LuwuDynamics/luwu-ros) `7b8ffd0`, MIT, `vendor` (documents only; the 2.2 GB image is linked there). Luwu says it was tested on a mini2SW with firmware `MW-7.1.3b` |
| SD card writer | [Luwu Imager guide](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/xgo-mini2sw-image-install) |
| Phone app | [download page](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/xgo-mini2sw-mobile-app); old sources: [Android](https://github.com/LuwuDynamics/xgo_android), [iOS](https://github.com/LuwuDynamics/xgo_ios) |
| Smart-home and browser demos for the voice AI | [xiaolu_mcp_ha](https://github.com/LuwuDynamics/xiaolu_mcp_ha), [mcp-demo-browser](https://github.com/LuwuDynamics/mcp-demo-browser) |

## Training and ready-made policies

| What | Where | Notes |
|---|---|---|
| Luwu's training repo | [luwu_mjlab](https://github.com/LuwuDynamics/luwu_mjlab) `a4f2c08`, Apache-2.0, `vendor` | tasks `Mini2SW-Walk-Flat` and `Mini2SW-Turn-Flat` (get up). Built on mjlab 1.6.0. No code for the real robot |
| Trained policies for both tasks | [robomotic/XGO](https://huggingface.co/robomotic/XGO) `1646bc6`, Apache-2.0, `vendor` (`policies`) | community, simulation only, uploaded before the 7 December model fix. Baselines to beat, not to deploy |
| Luwu's training and deployment tutorial | [wiki, English](https://wiki.xgorobot.com/kb/the-xgo-series-robot/cmqcbagh700138ffsq1nqs63g?model=mini2sw) | describes a `deploy/` folder for the real robot that is **not** in the public repo |
| XGO-BD training | [xgobd_rl](https://github.com/LuwuDynamics/xgobd_rl) `433e39f`, Apache-2.0, `vendor` | Luwu's biped, with a servo model fitted to hardware and gear play. The pattern to copy for our servos |
| Luwu's other robots | [xgorider2_rl](https://github.com/LuwuDynamics/xgorider2_rl), [xgorider2-firmware](https://github.com/LuwuDynamics/xgorider2-firmware), [xgoduck_rl](https://github.com/LuwuDynamics/xgoduck_rl), [rig_hover_rl](https://github.com/LuwuDynamics/rig_hover_rl) (all Apache-2.0), [rig_tars_rl](https://github.com/LuwuDynamics/rig_tars_rl) (no licence) | policies running on the ESP32 itself, and balancing on wheels |

Both trained policies take 56 numbers and return 15. In order: body turn rate (3), gravity direction (3), command (3), gait phase (2), joint angles minus the default pose (15), joint speeds (15), last action (15). Servo target = default pose + 0.25 × action. Joint order is `dog.POSITION_JOINTS`; the default pose is `dog.STAND`.

## What others measured on a real dog

By another owner, on a **mini2S** (the version without wheels) with firmware `M-7.0.0b8`, on 20 November 2026. These are their numbers, not ours, and our dog may differ. They are the best warning we have of what 11 to 13 will meet. Both repos have no licence.

| They found | Source |
|---|---|
| Asked to move 2.5°, one servo's reading changed by about a fifth of that. Running a policy, the joints moved a third to two thirds as far as asked, and were off by up to 8 to 10° | [luwu_xgo_rl](https://github.com/lidongyao95/luwu_xgo_rl) `875e2c6`, `vendor`: `results/2026-11-20/hardware-feedback/` |
| Reading tilt and joints one request at a time took 17 ms (median) at 115200 baud, most of a 20 ms control step | same, `uart_readonly.json` |
| Running the policy on the Pi took 0.19 ms: the computer is not the bottleneck | same, `onnx_readonly_on_robot.json` |
| Roll and pitch were quiet (0.02° noise at rest). Heading did not change at all at rest, and about 6° was left over after turning the dog by hand and back | [luwu_xgo_nav](https://github.com/lidongyao95/luwu_xgo_nav) `ab10e95`, `vendor`: `docs/reports/` |
| The library's raw IMU read returned garbage | same |
| Optional lidar (YDLidar Tmini Plus): 10 scans a second, 410 points each | same |

## Luwu's wiki

In Chinese unless marked. Start at the [mini2SW index](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw).

- **The robot:** [overview and specifications](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/8ac4222a65d84067a610b47e7c6660a6) · [AI module and connectors](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/cmsra8x8t0045jilglejntf5s) · [product page (English)](https://www.xgorobot.com/en/miniw.html) · [manuals](https://www.xgorobot.com/manuals.html)
- **First use:** [power on and charging](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/cmsra8x7w003hjilg2srw7fa3) · [first start and Wi-Fi](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/cmsra8x81003ljilg1jl8yed4) · [buttons and screens](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/cmsra8x8c003vjilgywwkihj4) · [network](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/cmsra8x8f003xjilgdlu398qd)
- **Factory features:** [phone app](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/cmsra8x7z003jjilgwyj8w7l7) · [remote control, video and servo calibration](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/cmsra8x8i003zjilgxs4q9jq1) · [voice AI](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/cmsra8x8n0041jilgz4ozif4d) · [vision](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/xgo-mini2sw-vision) · [show mode and group dance](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/xgo-mini2sw-performance) · [lidar](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/xgo-mini2sw-sensors) · [block coding](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/xgo-mini2sw-coding-guide)
- **Development:** [roadmap](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/xgo_dev_zh_mini2sw_23b8e86c02ed030d) · [1 SSH and setup](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/xgo_dev_zh_mini2sw_90dcd57d64b2ad13) · [2 system architecture](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/xgo_dev_zh_mini2sw_4844f35ee5436064) · [3 screen apps](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/xgo_dev_zh_mini2sw_f516d40f03c2488a) · [4 xgolib](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/xgo_dev_zh_mini2sw_19d33c00c0acc504) · [5 group messages](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/xgo_dev_zh_mini2sw_1622068c36765592) · [6 swapping AI models](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/xgo_dev_zh_mini2sw_ea534beb221f1f77)
- **Training and ROS:** [training entry page](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/xgo-mini2sw-rl-guide) · [ROS 2 entry page](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/xgo-mini2sw-ros2-guide) · [ROS 2 tutorial (English)](https://wiki.xgorobot.com/kb/the-xgo-series-robot/cmqcb93y800118ffs7q9nytyc?model=mini2sw)
- **When something breaks:** [updating](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/xgo-mini2sw-upgrade-guide) · [versions](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/xgo-mini2sw-version-guide) · [troubleshooting](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/xgo-mini2sw-troubleshooting) · [flashing problems](https://wiki.xgorobot.com/xgo/kb/zh-mini2sw/xgo-mini2sw-flash-troubleshooting) · [Discord](https://discord.gg/pfWrJeJRh6)

**Before the first power-on, from those pages:**
- Lay the dog belly-down on a flat floor, and do not hold or shake it while it starts. The IMU calibrates itself then, and a bad calibration can make the motors shake.
- Servo calibration in the phone app overwrites the factory zero and cannot be undone. Our joint signs and limits depend on that zero.
- Luwu's spec page gives 4.5 kg·cm leg servos at 6 V (0.44 N·m, in line with the model's 0.45), about 1200 g, and a 3800 mAh two-cell battery.

## Simulators, training tools and other robots

| What | Use |
|---|---|
| [MuJoCo XML reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html) | every tag in the MJCF |
| [mjlab](https://github.com/mujocolab/mjlab) ([docs](https://mujocolab.github.io/mjlab/)), Apache-2.0 | the GPU training framework Luwu builds on, and we used for the ducks |
| [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp), Apache-2.0 | the GPU physics under mjlab |
| [rsl_rl](https://github.com/leggedrobotics/rsl_rl) | the PPO implementation mjlab uses |
| [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground), Apache-2.0 | get-up, handstand and joystick tasks for other dogs |
| [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) | well-made models of other dogs to compare ours with; a licence per model |
| [BAM](https://github.com/Rhoban/bam), Apache-2.0 | fits a friction model to a hobby servo from a pendulum test. For our servo measurements |
| [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab), Apache-2.0 | Unitree's mjlab tasks, with code for the real robot |
| [microduck_rl](https://github.com/pollen-robotics/microduck_rl), Apache-2.0 | the ducks' training repo, on similar small servos |

## Papers

| Paper | For |
|---|---|
| Tan 2018, [Sim-to-Real: Learning Agile Locomotion For Quadruped Robots](https://arxiv.org/abs/1804.10332) | 11: servo model and delay come before randomization |
| Hwangbo 2019, [Learning agile and dynamic motor skills for legged robots](https://arxiv.org/abs/1901.08652) | 11: a learned motor model |
| Duclusaud 2024, [Extended Friction Models for the Physics Simulation of Servo Actuators](https://arxiv.org/abs/2410.08650) | 11: the paper behind BAM |
| Tobin 2017, [Domain Randomization](https://arxiv.org/abs/1703.06907) | 11: the original idea |
| Rudin 2021, [Learning to Walk in Minutes](https://arxiv.org/abs/2109.11978) | 11, 13: thousands of robots at once |
| Lee 2020, [Learning Quadrupedal Locomotion over Challenging Terrain](https://arxiv.org/abs/2010.11251) | 11, 13: rough ground without seeing it |
| Kumar 2021, [RMA: Rapid Motor Adaptation](https://arxiv.org/abs/2107.04034) | 11: adapting to load and friction while walking |
| Lee 2019, [Robust Recovery Controller for a Quadrupedal Robot](https://arxiv.org/abs/1901.07517) | 12: getting up from any fall |
| Margolis 2022, [Walk These Ways](https://arxiv.org/abs/2212.03238) | 13: one policy, many gaits on command |
| Lee 2024, [Learning Robust Autonomous Navigation and Locomotion for Wheeled-Legged Robots](https://arxiv.org/abs/2405.01792) | 13: wheels and legs together |
| Zakka 2025, [MuJoCo Playground](https://arxiv.org/abs/2502.08844) | general |
