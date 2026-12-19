# What a G1 already does, and what we can replace

Read from Unitree's public code, not tried on a robot. Each part says how sure it is:

- **[code]**: in Unitree's own [unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2), [unitree_sdk2_python](https://github.com/unitreerobotics/unitree_sdk2_python) or [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab), at the commits in `experiments/core/vendor.py`.
- **[third party]**: a reseller's manual, a paper or somebody's project. Firmware changes these, so check on the robot.

Unitree's own support pages could not be read by our tools, so nothing here cites them.

## In short

- **Three levels of control.** Tell the built-in controller where to walk; move only the arms while it keeps the balance; or switch it off and command all 29 motors.
- **Only the last level lets us run our own walking, balance or dance policy.** It also removes everything that keeps the robot up.
- **The SDK is for the EDU version.** Unitree's [product page](https://www.unitree.com/g1) lists secondary development for the EDU only.

## The three levels

| level | how | who keeps the balance |
|---|---|---|
| 1. Ask | the `sport`, `arm` and `voice` services: "walk at 0.3 m/s", "wave", "say this" | the robot |
| 2. Arms and waist only | targets on the topic `rt/arm_sdk`, blended in by a weight from 0 to 1 | the robot |
| 3. Every motor | release the built-in controller, then send `rt/lowcmd` yourself | **our program** |

There is also `rt/user_lowcmd` with "switch to user control" and "switch to internal control" calls, for handing over without releasing the service. [code]

## Level 1: built-in movement [code]

The `sport` service takes a state number, a walking speed and a few settings.

| state | what |
|---|---|
| 0 | no torque: the robot goes limp |
| 1 | damping: joints resist motion, the robot sinks |
| 2, 3, 4 | squat, sit, stand up (C++ client) |
| 702, 706 | lie to stand, and squat to stand or back (Python client) |
| 500 | start: balance and walk |

- **Velocity:** forward, sideways and turning, each command with a duration (1 s unless given). "Continuous" sends one lasting 864,000 s, or ten days. We take that to mean the robot keeps walking if the program dies, so always send durations.
- **Settings:** stand height, swing height, balance mode, speed mode.
- **Tasks:** wave (with or without a turn) and shake hands.

The `arm` service plays 15 ready gestures by number (and one number to let go), plus custom ones taught on the robot:

| | | | |
|---|---|---|---|
| 11 two-hand kiss | 12 left kiss | 13 right kiss * | 15 hands up |
| 17 clap | 18 high five | 19 hug | 20 heart |
| 21 right heart | 22 reject | 23 right hand up | 24 x-ray |
| 25 face wave | 26 high wave | 27 shake hand | 99 release the arm |

*The C++ client says 12 for the right kiss too. The Python client says 13.*

The `voice` service speaks text, plays and stops audio, sets the volume and the colour of the robot's light. Recognised speech arrives on `rt/audio_msg`. The microphones are sent over the network as 16 kHz mono to 239.168.123.161, port 5555.

## Level 3: from a command to a motor [code]

1. **Release the built-in controller** with the motion switcher, and check that it has gone. Two programs sending `rt/lowcmd` at once fight each other.
2. **Read `rt/lowstate`.** It has the machine type, the pelvis IMU, 35 motor slots and the remote's buttons. The torso IMU is on `rt/secondary_imu`.
3. **Send `rt/lowcmd`**, every 2 ms in Unitree's example, with the machine type copied from the state and a checksum.
4. **Each motor does the rest itself:**

   `torque = kp × (target angle − angle) + kd × (target speed − speed) + extra torque`

   A walking policy usually sends only the target angles, with fixed gains. Those gains are in `experiments/core/g1.py`.

| motor slots | |
|---|---|
| 0 to 28 | the 29 joints, numbered as in the [README](README.md) |
| 13, 14, 20, 21, 27, 28 | not valid on a 23-joint G1 |
| 29 | no motor: on `rt/arm_sdk` it carries the blending weight |
| 30 to 34 | not used |

**The ankles have two modes.** Two motors move each ankle's pitch and roll together. In mode PR (0) we command pitch and roll, and the robot works out the two motors. In mode AB (1) we command the two motors directly. Simulators only know PR. The waist's roll and pitch work the same way.

**Unitree's suggested reasons to stop** (`terminations.hpp`):

| check | limit |
|---|---|
| body tilt | 1 rad (57°) |
| any joint's speed | 10 rad/s |
| body turning | 6 rad/s |
| motor winding, motor casing | 120 °C, 85 °C |
| battery | 20 % |
| no state message | 1 s |

These are starting points: a fast dance can exceed the joint speed on purpose.

## Remote and app [third party]

From a reseller's [manual](https://docs.quadruped.de/projects/g1/html/operation_1.4.html), for firmware 1.0.4. **The combinations differ between firmware versions**, so test damping first, with the robot on its hanger.

| buttons | what |
|---|---|
| L2 + B | damping (L1 + A on firmware 1.0.2) |
| L2 + Y | no torque |
| L2 + up | stand, locked |
| R1 + X | main walking control |
| R2 + A | running control |
| Start | switch between standing and stepping |
| L2 + A, L2 + left, L2 + X | squat, sit, lie or stand up |
| Select + Y, Select + A, Select + X | wave, shake hands, turn and wave |
| L2 + R2 | debug mode, for level 3 |

The same manual says the built-in walking does not climb stairs. The phone app, Unitree Explore, binds the remote and shows the machine type under Device > Data > Robot.

## Computers and network [third party]

From the same reseller's [driver page](https://docs.quadruped.de/projects/g1/html/g1_ros2_driver.html).

| | address |
|---|---|
| the robot's own controller (the reseller calls it the MCU) | 192.168.123.161 |
| development computer (Orin NX, EDU), where our code runs | 192.168.123.164 |
| lidar | 192.168.123.120 |

## Voice assistant, privacy and security [third party]

- The voice assistant is a separate program (`chat_go`) that talks to a cloud service. Its wake mode is set in the app, and projects that use the microphones report silence without it.
- **The robot sends data out.** A security [study](https://arxiv.org/abs/2509.14139) of one G1 found status (battery, IMU, joint torque and temperature) sent every 300 s, and the voice connection not checking certificates.
- **It can be taken over by radio.** CVE-2025-35027 (September 2025) gives full control of the robot over Bluetooth. Keep the firmware current, and the robot on its own network.

## What to use for what

| we want | use |
|---|---|
| a walking robot that takes orders (3X projects) | level 1 |
| our own arm motion while it stands or walks | level 2 |
| our own balance, get-up, walking or dance (22 to 25) | level 3, in simulation first |
| to test a level 3 program without a robot | [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco): the same topics, on a simulated G1 |
